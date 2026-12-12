"""Portabilidad y modos de muestreo. Es lo que decide si el dataset es valido.

Lo que NO se prueba aqui, y conviene saberlo: no hay ninguna generacion real con
el checkpoint cientifico. No hay GPU ni pesos en el entorno donde se escribio
esto. Lo que si se prueba es que pedirlo sin dependencias FALLE RUIDOSO en vez de
caer al surrogate, que es la unica propiedad que protege el dataset.
"""

import importlib
import inspect
import re

import numpy as np
import pyarrow.parquet as pq
import pytest

from biolab.config import REPO_ROOT, Settings, load_settings
from biolab.dataset import SAMPLING_FIELDS, SOLUTION_SCHEMA, build_row, is_clean, write_solutions
from biolab.inference import (
    CellGemmaSampler,
    InferenceUnavailable,
    SyntheticSmokeSampler,
    get_sampler,
    replicate_snr,
)

ENV_KEYS = (
    "BIOLAB_DATA_DIR",
    "BIOLAB_BASAL_PROFILES",
    "BIOLAB_DATASET_DIR",
    "BIOLAB_CACHE_DIR",
    "HF_HOME",
    "BIOLAB_PLAYER_SALT",
    "INFERENCE_BACKEND",
    "SYNTHETIC_SMOKE_TEST",
    "CELLGEMMA_MODEL_ID",
    "CELLGEMMA_LOAD_4BIT",
    "CELLGEMMA_TEMPERATURE",
    "CELLGEMMA_N_GENES",
    "CELLGEMMA_DEVICE",
    "CELLGEMMA_CPU_OFFLOAD",
    "STRING_API_URL",
    "STRING_CACHE_DIR",
)


@pytest.fixture
def clean_env(monkeypatch):
    for k in ENV_KEYS:
        monkeypatch.delenv(k, raising=False)
    return monkeypatch


# ------------------------------------------------------------- rutas portables
def test_sin_entorno_todo_cuelga_del_repositorio(clean_env):
    s = Settings()
    for p in (s.data_dir, s.cache_dir, s.dataset_dir, s.basal_profiles, s.hf_home):
        assert REPO_ROOT in p.parents or p == REPO_ROOT


def test_el_ancla_es_el_fichero_no_el_cwd(clean_env, tmp_path, monkeypatch):
    """Usar os.getcwd() como ancla es el motivo clasico de que algo funcione en
    local y no en la nube: pytest, uvicorn y docker lo lanzan desde sitios
    distintos."""
    monkeypatch.chdir(tmp_path)
    assert Settings().data_dir == REPO_ROOT / "shared_data"


def test_las_variables_de_entorno_mandan(clean_env, tmp_path):
    clean_env.setenv("BIOLAB_DATA_DIR", str(tmp_path / "datos"))
    clean_env.setenv("BIOLAB_DATASET_DIR", str(tmp_path / "ds"))
    clean_env.setenv("HF_HOME", str(tmp_path / "hf"))
    s = Settings()
    assert s.data_dir == (tmp_path / "datos").resolve()
    assert s.dataset_dir == (tmp_path / "ds").resolve()
    assert s.hf_home == (tmp_path / "hf").resolve()
    assert s.basal_profiles == (tmp_path / "datos" / "basal_profiles.json").resolve()


def test_basal_profiles_se_puede_apuntar_aparte(clean_env, tmp_path):
    clean_env.setenv("BIOLAB_BASAL_PROFILES", str(tmp_path / "otro.json"))
    assert Settings().basal_profiles == (tmp_path / "otro.json").resolve()


def test_no_quedan_rutas_absolutas_de_windows_en_el_codigo():
    """Un C:\\ o un /home/alguien/ en el codigo rompe el despliegue en la nube."""
    # (?<![A-Za-z]) evita casar el "p:/" de "http://"
    patron = re.compile(r"""['"](?<![A-Za-z])[A-Za-z]:[\\/]|['"]/(?:home|Users|mnt)/""")
    ofensores = []
    for f in sorted((REPO_ROOT / "biolab").rglob("*.py")):
        for i, linea in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            if patron.search(linea):
                ofensores.append(f"{f.relative_to(REPO_ROOT)}:{i}")
    assert ofensores == []


def test_ensure_dirs_no_toca_hf_home(clean_env, tmp_path):
    """Crear HF_HOME a ciegas enmascara un HF_HOME mal apuntado: la libreria de
    modelos descargaria gigabytes al sitio equivocado sin avisar."""
    clean_env.setenv("BIOLAB_CACHE_DIR", str(tmp_path / "c"))
    clean_env.setenv("BIOLAB_DATA_DIR", str(tmp_path / "d"))
    clean_env.setenv("BIOLAB_DATASET_DIR", str(tmp_path / "ds"))
    clean_env.setenv("HF_HOME", str(tmp_path / "hf"))
    s = Settings()
    s.ensure_dirs()
    assert s.cache_dir.is_dir() and s.dataset_dir.is_dir()
    assert not s.hf_home.exists()


def test_load_settings_relee_el_entorno(clean_env):
    """Un singleton congelado al importar hace mentir a los tests y a cualquier
    proceso que cambie el entorno en caliente."""
    clean_env.setenv("INFERENCE_BACKEND", "cellgemma")
    assert load_settings().backend == "cellgemma"
    clean_env.setenv("INFERENCE_BACKEND", "surrogate")
    assert load_settings().backend == "surrogate"


def test_as_dict_no_filtra_la_sal(clean_env):
    clean_env.setenv("BIOLAB_PLAYER_SALT", "secreto-que-no-debe-salir")
    d = load_settings().as_dict()
    assert d["player_salt_set"] is True
    assert "secreto-que-no-debe-salir" not in repr(d)


def test_flags_mal_puestos_fallan_pronto(clean_env):
    clean_env.setenv("SYNTHETIC_SMOKE_TEST", "quizas")
    with pytest.raises(ValueError, match="booleano"):
        Settings()


# ------------------------------------------------------- validacion de modos
def test_los_dos_modos_son_excluyentes(clean_env):
    clean_env.setenv("INFERENCE_BACKEND", "cellgemma")
    clean_env.setenv("SYNTHETIC_SMOKE_TEST", "1")
    assert any("excluyentes" in p for p in load_settings().validate())
    with pytest.raises(ValueError, match="excluyentes"):
        get_sampler(lambda *a: {})


def test_backend_desconocido_se_rechaza(clean_env):
    clean_env.setenv("INFERENCE_BACKEND", "gpt-casero")
    with pytest.raises(ValueError, match="no reconocido"):
        get_sampler(lambda *a: {})


def test_la_sal_ausente_se_reporta_pero_no_bloquea(clean_env):
    """Sin sal los seudonimos no son estables entre despliegues, pero bloquear el
    arranque por eso dejaria el entorno de desarrollo inservible."""
    problems = load_settings().validate()
    assert any("PLAYER_SALT" in p for p in problems)
    assert get_sampler(lambda *a: {}) is not None


def test_temperatura_fuera_de_rango_se_reporta(clean_env):
    clean_env.setenv("CELLGEMMA_TEMPERATURE", "3.5")
    assert any("TEMPERATURE" in p for p in load_settings().validate())


# ---------------------------------------------------- modo prueba de tuberia
def _delta_fn(cell_line, parts):
    """Motor determinista de juguete: depende de la dosis de forma suave."""
    base = sum(d for _, _, d in parts)
    return {f"G{i}": float(np.sin(base + i) * 2.0) for i in range(12)}


def test_el_modo_smoke_nunca_admite_limpio(clean_env):
    clean_env.setenv("SYNTHETIC_SMOKE_TEST", "1")
    smp = get_sampler(_delta_fn)
    assert isinstance(smp, SyntheticSmokeSampler)
    assert smp.admits_clean is False
    assert smp.snr_provenance == "synthetic_smoke"


def test_solo_el_modo_cientifico_admite_limpio(clean_env):
    """La propiedad que protege el dataset: no es un umbral, es estructural.
    (cellgemma + smoke no se prueba aqui porque la exclusividad salta antes, y
    eso tiene su propio test.)"""
    clean_env.setenv("SYNTHETIC_SMOKE_TEST", "1")
    clean_env.setenv("INFERENCE_BACKEND", "surrogate")
    assert get_sampler(_delta_fn).admits_clean is False

    clean_env.setenv("SYNTHETIC_SMOKE_TEST", "0")
    assert get_sampler(_delta_fn).admits_clean is False  # surrogate a secas

    clean_env.setenv("INFERENCE_BACKEND", "cellgemma")
    assert get_sampler(_delta_fn).admits_clean is True  # el unico


def test_el_smoke_declara_admits_clean_en_la_clase(clean_env):
    """Ninguna variable de entorno lo alcanza: es un atributo de clase."""
    assert SyntheticSmokeSampler.admits_clean is False
    clean_env.setenv("SYNTHETIC_SMOKE_TEST", "1")
    for valor in ("1", "0", "true", "yes"):
        clean_env.setenv("CELLGEMMA_LOAD_4BIT", valor)
        assert get_sampler(_delta_fn).admits_clean is False


def test_el_smoke_produce_replicas_reproducibles(clean_env):
    clean_env.setenv("SYNTHETIC_SMOKE_TEST", "1")
    smp = get_sampler(_delta_fn)
    parts = [("perturbation", "TP53", 1.0)]
    a = smp.sample_delta("HEK293T", parts, n_samples=6, rng_seed=7)
    b = smp.sample_delta("HEK293T", parts, n_samples=6, rng_seed=7)
    assert a.n == 6
    assert [dict(d) for d in a.deltas] == [dict(d) for d in b.deltas]
    c = smp.sample_delta("HEK293T", parts, n_samples=6, rng_seed=8)
    assert [dict(d) for d in a.deltas] != [dict(d) for d in c.deltas]


def test_el_snr_del_smoke_es_absurdo_y_por_eso_no_se_usa(clean_env):
    """Perturbar la semilla de una funcion determinista da desviacion ~0 y por
    tanto SNR enorme: medido, 100.0, el tope del estimador. Cualquier puerta
    basada en umbral de SNR lo dejaria pasar. El criterio tiene que ser la
    PROCEDENCIA, no el valor."""
    clean_env.setenv("SYNTHETIC_SMOKE_TEST", "1")
    smp = get_sampler(_delta_fn)
    rs = smp.sample_delta("HEK293T", [("perturbation", "TP53", 1.0)], n_samples=8, rng_seed=1)
    genes = list(rs.deltas[0])
    matriz = np.array([[d[g] for g in genes] for d in rs.deltas])
    snr = replicate_snr(matriz)
    assert np.median(snr) > 50.0
    assert smp.admits_clean is False  # y aun asi no entra


# ------------------------------------------------------- modo cientifico
def test_el_modo_cientifico_falla_ruidoso_sin_dependencias(clean_env, monkeypatch):
    """LA propiedad critica. Un respaldo silencioso al surrogate meteria ruido de
    nuestras propias formulas en el dataset con is_clean=True."""
    clean_env.setenv("INFERENCE_BACKEND", "cellgemma")
    smp = get_sampler(_delta_fn)
    assert isinstance(smp, CellGemmaSampler)

    real_import = importlib.__import__

    def sin_torch(name, *args, **kwargs):
        if name.split(".")[0] in {"torch", "transformers"}:
            raise ImportError(f"simulado: {name} no instalado")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", sin_torch)
    with pytest.raises(InferenceUnavailable, match="dependencia"):
        smp._load()


def test_el_mensaje_de_fallo_dice_que_no_cae_al_surrogate(clean_env, monkeypatch):
    clean_env.setenv("INFERENCE_BACKEND", "cellgemma")
    smp = get_sampler(_delta_fn)
    real_import = importlib.__import__

    def sin_torch(name, *args, **kwargs):
        if name.split(".")[0] in {"torch", "transformers"}:
            raise ImportError("simulado")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", sin_torch)
    with pytest.raises(InferenceUnavailable) as exc:
        smp._load()
    assert "surrogate" in str(exc.value).lower()


def test_el_modo_cientifico_exige_al_menos_dos_replicas(clean_env):
    clean_env.setenv("INFERENCE_BACKEND", "cellgemma")
    smp = get_sampler(_delta_fn)
    with pytest.raises(ValueError, match="n_samples >= 2"):
        smp.sample_delta("HEK293T", [("perturbation", "TP53", 1.0)], n_samples=1, rng_seed=1)


def test_el_panel_de_genes_es_determinista_y_del_tamano_pedido(clean_env):
    clean_env.setenv("INFERENCE_BACKEND", "cellgemma")
    clean_env.setenv("CELLGEMMA_N_GENES", "7")
    smp = CellGemmaSampler(load_settings())
    basal = {f"G{i}": float(20 - i) for i in range(20)}
    a = smp.gene_panel("X", basal)
    assert len(a) == 7
    assert a == smp.gene_panel("X", basal)  # determinista
    assert a == smp.gene_panel("X", dict(reversed(list(basal.items()))))  # y del orden


def test_el_contrato_rechaza_lo_que_no_sabe_expresar(clean_env):
    """El muestreador cientifico resuelve el dataset ANTES de cargar la GPU, asi
    que una jugada que el contrato oficial no sabe expresar falla por lo que es
    (peticion inexpresable) y no por falta de dependencias. Hoy solo hay un
    camino validado: un knockdown sobre K562."""
    from biolab.cellgemma import ContractUnsupported

    clean_env.setenv("INFERENCE_BACKEND", "cellgemma")
    smp = CellGemmaSampler(load_settings())
    with pytest.raises(ContractUnsupported, match="linaje"):
        smp.sample_delta("HEK293T", [("crispr_ko", "TP53", 1.0)], n_samples=5, rng_seed=1)
    with pytest.raises(ContractUnsupported, match="accion"):
        smp.sample_delta("K562", [("perturbation", "TP53", 1.0)], n_samples=5, rng_seed=1)
    with pytest.raises(ContractUnsupported, match="combo"):
        smp.sample_delta("K562", [("crispr_ko", "TP53", 1.0), ("crispr_ko", "MYC", 1.0)], n_samples=5, rng_seed=1)


def test_una_replica_sin_genes_del_vocabulario_no_pasa_como_sin_efecto():
    """Sustituye al test del parseo casero. En el contrato oficial una replica
    mal formada no da pocos numeros: no nombra ningun gen, y entonces
    `decode_lfc` deja TODO el vector en la linea base del dataset. Eso no es una
    prediccion de "sin efecto", es imputacion silenciosa, y baja la varianza
    entre replicas igual que rellenar con ceros bajaba la del parseo viejo."""
    from biolab import cellgemma as cg

    idx = {"TP53": 0, "MYC": 1, "EGFR": 2}
    up, down = cg.parse_output_sentence("basura sin genes del vocabulario", idx)
    assert up == [] and down == []
    # El corte ruidoso vive en CellGemmaSampler.sample_delta, que levanta
    # InferenceUnavailable cuando decode_lfc devuelve n_genes_used == 0. Aqui se
    # comprueba que ese guardia sigue en el codigo: ejecutarlo pide torch.
    src = inspect.getsource(CellGemmaSampler.sample_delta)
    assert "n_genes_used == 0" in src and "InferenceUnavailable" in src


def test_el_contexto_ppi_degrada_sin_red(clean_env, tmp_path, monkeypatch):
    clean_env.setenv("STRING_CACHE_DIR", str(tmp_path / "ppi"))
    clean_env.setenv("STRING_API_URL", "http://127.0.0.1:1/no-existe")
    (tmp_path / "ppi").mkdir(parents=True)
    from biolab.inference import load_string_context

    ctx = load_string_context(["TP53", "MYC"], load_settings())
    assert ctx["edges"] == [] and ctx["source"] == "unavailable"
    assert "error" in ctx


# --------------------------------------------------- SNR empirico
def test_el_snr_empirico_usa_ddof_1():
    """Con M pequeno, ddof=0 infla el SNR justo donde menos margen hay."""
    r = np.array([[1.0, 5.0], [2.0, 5.0], [3.0, 5.0]])
    esperado = abs(np.mean(r[:, 0])) / np.std(r[:, 0], ddof=1)
    assert replicate_snr(r)[0] == pytest.approx(esperado)


def test_sin_dispersion_el_snr_es_nan_y_no_el_tope_del_estimador():
    """Un gen que el modelo no nombra en ninguna replica recibe el mismo delta en
    todas: sd=0 y media!=0. Acotarlo en 100 le daba el SNR MAXIMO posible a un
    gen del que no hay ninguna medida de dispersion, y en el camino delta_simple
    eso es la mayoria de los genes. Un valor ausente es NaN."""
    assert np.isnan(replicate_snr(np.array([[2.0], [2.0], [2.0]]))[0])


def test_con_dispersion_el_snr_sigue_acotado_en_el_tope():
    r = np.array([[1.0], [1.0 + 1e-12], [1.0]])
    assert replicate_snr(r)[0] == pytest.approx(100.0)


def test_una_sola_replica_no_da_snr():
    assert replicate_snr(np.array([[1.0, 2.0]])).tolist() == [0.0, 0.0]


# ------------------------------------------------- puerta y reject_reason
def _row(**kw):
    base = dict(
        outcome_label="solved",
        verified=True,
        snr_median=5.0,
        residual_top=[{"gene_symbol": "A"}],
        n_samples=8,
        admits_clean=True,
        snr_provenance="empirical",
        opt_modality=None,
        atp_final=None,
    )
    base.update(kw)
    return base


def test_la_primera_regla_es_el_muestreo():
    assert is_clean(_row()) == (True, "ok")
    assert is_clean(_row(admits_clean=False, snr_provenance="synthetic_smoke")) == (False, "synthetic_smoke_test")
    assert is_clean(_row(admits_clean=False, snr_provenance="approximated")) == (False, "muestreo_no_cientifico")


def test_la_puerta_exige_al_menos_cinco_replicas():
    """Regla del proyecto: M >= 5 a T=0.7. El contrato acepta 4, pero esa fila
    nunca es limpia (v2.5.0)."""
    from biolab.dataset import MIN_SAMPLES_CLEAN

    assert MIN_SAMPLES_CLEAN == 5
    assert is_clean(_row(n_samples=4)) == (False, "muestreo_insuficiente")
    assert is_clean(_row(n_samples=5)) == (True, "ok")


def test_el_muestreo_manda_sobre_todo_lo_demas():
    """Una fila perfecta en todo lo demas sigue fuera si el muestreo no es real."""
    perfecta = _row(
        admits_clean=False, snr_provenance="synthetic_smoke", snr_median=99.0, verified=True, outcome_label="solved"
    )
    assert is_clean(perfecta)[0] is False


def test_una_fila_sin_declarar_procedencia_no_entra():
    sin = dict(outcome_label="solved", verified=True, snr_median=5.0, residual_top=[{"gene_symbol": "A"}], n_samples=8)
    assert is_clean(sin)[0] is False


def test_el_veredicto_se_graba_en_la_fila(clean_env, tmp_path):
    """Un parquet que dice por que cada fila entro o no se audita sin volver a
    ejecutar la puerta."""
    clean_env.setenv("SYNTHETIC_SMOKE_TEST", "1")
    clean_env.setenv("BIOLAB_DATASET_DIR", str(tmp_path / "ds"))
    from uuid import uuid4

    from biolab.contracts import CellContext, Perturbation, PerturbMode, PlayerAction
    from game_backend.adapter_v2 import build_sampler, resolve_turn_v2

    a = PlayerAction(
        session_id=uuid4(),
        player_id="p",
        turn=1,
        rng_seed=3,
        client_version="t",
        context=CellContext(cell_type="CL:0000057", baseline_id="HEK293T"),
        perturbations=[
            Perturbation(gene_symbol="TP53", mode=PerturbMode.SILENCE_FULL),
            Perturbation(gene_symbol="MYC", mode=PerturbMode.AMPLIFY, intensity=0.8),
        ],
        horizon_steps=8,
        n_samples=6,
    )
    st, enc = resolve_turn_v2(a, sampler=build_sampler())
    assert st.sampling.admits_clean is False
    assert st.sampling.snr_provenance == "synthetic_smoke"

    row = build_row(a, st, enc, outcome_label="solved", reward=1.0, verified=True)
    assert row["is_clean"] is False
    assert row["reject_reason"] == "synthetic_smoke_test"

    # filtrado: no escribe nada
    assert write_solutions([row], filter_clean=True)["written"] == 0
    # sin filtrar: escribe, pero marcada
    res = write_solutions([row], filter_clean=False)
    assert res["written"] == 1 and res["rejected"] == {"synthetic_smoke_test": 1}
    tabla = pq.ParquetDataset(str(tmp_path / "ds")).read()
    assert tabla.column("is_clean").to_pylist() == [False]
    assert tabla.column("reject_reason").to_pylist() == ["synthetic_smoke_test"]
    assert tabla.column("snr_provenance").to_pylist() == ["synthetic_smoke"]


def test_write_solutions_usa_el_dataset_dir_configurado(clean_env, tmp_path):
    clean_env.setenv("BIOLAB_DATASET_DIR", str(tmp_path / "destino"))
    assert write_solutions([], None)["written"] == 0
    # ninguna ruta absoluta codificada: la raiz la decide el entorno
    assert load_settings().dataset_dir == (tmp_path / "destino").resolve()


def test_las_columnas_de_muestreo_no_son_anulables():
    """Una fila sin saber de donde sale su SNR no se puede auditar."""
    for name in SAMPLING_FIELDS:
        if name in ("inference_backend", "snr_provenance", "admits_clean", "n_replicates"):
            assert not SOLUTION_SCHEMA.field(name).nullable, name


# ------------------------------------------------- ejes hormonales desacoplados
def test_los_tres_ejes_viajan_por_separado():
    for col in (
        "cortisol_axis_mod",
        "insulin_axis_mod",
        "thyroid_axis_mod",
        "receptor_sensitivity",
        "hormone_cost_gain",
    ):
        assert col in SOLUTION_SCHEMA.names


def test_el_eje_del_cortisol_lleva_senal_donde_el_escalar_se_cancela():
    """hormone_modifier marcaba 1.005 mientras el eje movia el ATP de 0.351 a
    0.645: un modelo entrenado sobre ese escalar no veria el cortisol."""
    import json

    from biolab.homeostasis import CellularHomeostasisEngine, HomeostasisState, HormoneDose

    eng = CellularHomeostasisEngine(json.loads(load_settings().basal_profiles.read_text(encoding="utf-8"))["HEK293T"])
    st = HomeostasisState().with_dose(HormoneDose("cortisol", 1.0, applied_turn=1, delay_turns=2))
    h = eng.resolve_hormones(st, 3)
    assert h.scalar == pytest.approx(1.0, abs=0.01)  # se cancela
    assert h.axis_modifiers()["cortisol_axis_mod"] == pytest.approx(1.0)  # no se cancela
    assert h.receptor_sensitivity < 1.0 and h.atp_synth_gain > 1.0


def test_los_ejes_decaen_de_forma_independiente():
    import json

    from biolab.homeostasis import CellularHomeostasisEngine, HomeostasisState, HormoneDose

    eng = CellularHomeostasisEngine(json.loads(load_settings().basal_profiles.read_text(encoding="utf-8"))["HEK293T"])
    st = HomeostasisState().with_dose(HormoneDose("cortisol", 1.0, 1, 2)).with_dose(HormoneDose("t3", 0.6, 1, 4))
    ejes = [eng.resolve_hormones(st, t).axis_modifiers() for t in (3, 5, 9, 15)]
    cort = [e["cortisol_axis_mod"] for e in ejes]
    tir = [e["thyroid_axis_mod"] for e in ejes]
    assert cort == sorted(cort, reverse=True)
    assert tir[0] == 0.0 and tir[1] > 0.0  # el tiroideo entra mas tarde
    assert all(e["insulin_axis_mod"] == 0.0 for e in ejes)


# ------------------------------------------------------------ despliegue
def test_los_ficheros_de_despliegue_existen_y_son_coherentes():
    for f in ("pyproject.toml", "uv.lock", "requirements-gpu.txt", "Dockerfile", ".dockerignore", ".env.example"):
        assert (REPO_ROOT / f).is_file(), f
    lock = (REPO_ROOT / "uv.lock").read_text(encoding="utf-8")
    assert 'name = "torch"' not in lock  # la imagen ligera no lleva GPU
    docker = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "uv sync --frozen" in docker  # la imagen instala lo mismo que CI
    gpu = (REPO_ROOT / "requirements-gpu.txt").read_text(encoding="utf-8")
    assert "bitsandbytes" in gpu


def test_requirements_gpu_soporta_blackwell_sm120():
    """RTX 50xx (sm_120): cu124/cu126 no traen kernels y fallan con 'no kernel
    image'. Primer torch estable con sm_120: 2.7; primer bitsandbytes con la
    biblioteca CUDA 12.8: 0.45.3 (comprobado en la rueda de PyPI)."""
    gpu = (REPO_ROOT / "requirements-gpu.txt").read_text(encoding="utf-8")
    reqs = {ln.split(">=")[0]: ln.split(">=")[1] for ln in gpu.splitlines() if ">=" in ln and not ln.startswith("#")}
    assert reqs["torch"] == "2.7"
    assert reqs["bitsandbytes"] == "0.45.3"
    assert reqs["transformers"] == "4.56"  # inference.py usa from_pretrained(dtype=...)
    assert "--index-url https://download.pytorch.org/whl/cu128" in gpu
    assert "whl/cu124" not in gpu
    assert "uv sync --locked --inexact" in gpu  # sin --inexact uv desinstala torch


def test_dependabot_no_toca_la_pila_gpu():
    """La pila CUDA/PyTorch se gestiona a mano: Dependabot subia torch a
    versiones que no existen en el indice cu128."""
    cfg = (REPO_ROOT / ".github" / "dependabot.yml").read_text(encoding="utf-8")
    assert "requirements-gpu.txt" in cfg  # exclude-paths
    for dep in ("torch", "transformers", "accelerate", "bitsandbytes", "safetensors"):
        assert f'dependency-name: "{dep}"' in cfg


def test_el_dockerfile_no_fija_rutas_del_anfitrion():
    txt = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert not re.search(r"(?<![A-Za-z:])[A-Za-z]:[\\](?!n)", txt)  # letra de unidad
    assert "C:/" not in txt and "C:\\" not in txt
    assert "BIOLAB_DATA_DIR=/app/shared_data" in txt
    assert "USER biolab" in txt  # no corre como root


def test_huggingface_hub_esta_en_las_dependencias_base_y_no_solo_en_la_pila_gpu():
    """`biolab/cellgemma.py` importa huggingface_hub y safetensors directamente,
    y `scripts/normalized_recovery.py` los necesita para bajar y cargar el
    decoder SIN GPU. Declararlos solo en requirements-gpu.txt rompe el analisis
    en una maquina de CPU: medido el 2026-12-12 en Colab, `ModuleNotFoundError:
    No module named 'huggingface_hub'` con el entorno recien sincronizado.
    """
    src = (REPO_ROOT / "biolab" / "cellgemma.py").read_text(encoding="utf-8")
    assert "from huggingface_hub import" in src
    cfg = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    hub = cfg.split("hub = [", 1)[1].split("]", 1)[0]
    assert "huggingface_hub" in hub and "safetensors" in hub
    # Y el grupo tiene que instalarse por defecto, o `uv sync` no lo traeria.
    groups = cfg.split("default-groups = [", 1)[1].split("]", 1)[0]
    assert '"hub"' in groups
    # Sin duplicar: dos declaraciones del mismo paquete acaban divergiendo.
    reqs = (REPO_ROOT / "requirements-gpu.txt").read_text(encoding="utf-8")
    declared = [ln.strip() for ln in reqs.splitlines() if ln.strip() and not ln.startswith("#")]
    assert not [ln for ln in declared if ln.replace("-", "_").startswith(("huggingface_hub", "safetensors"))]


def test_el_prefijo_con_signos_conserva_el_orden_y_corta_donde_la_puerta():
    """El decodificador necesita el signo (primer rasgo del vector, [paper M.1.3]),
    asi que no vale `usable_prefix().genes`, que lo quita."""
    from biolab.degeneration import prefix_text, usable_prefix

    text = "+MYC -TP53 ruido +EGFR"
    assert prefix_text(text) == "+MYC -TP53 +EGFR"
    assert len(prefix_text(text).split()) == usable_prefix(text).n_genes


def test_una_replica_degenerada_entera_no_devuelve_prefijo():
    from biolab.degeneration import prefix_text

    degenerada = " ".join(["+MYC"] * 400)
    assert prefix_text(degenerada) == ""


def test_el_tope_de_ranuras_de_gen_es_el_del_informe():
    """1.000 ranuras de gen [paper Tabla A.3]: el limite dentro del cual existen
    las medidas publicadas. Pedir 8192 tokens es salirse de ahi."""
    from biolab.cellgemma import OFFICIAL_GENE_SLOTS

    assert OFFICIAL_GENE_SLOTS == 1000
