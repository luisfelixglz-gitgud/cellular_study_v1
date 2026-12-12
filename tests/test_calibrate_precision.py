"""Metricas de scripts/calibrate_precision.py, sin GPU ni pesos."""

from __future__ import annotations

import importlib.util
import json

import numpy as np
import pytest

from biolab.config import REPO_ROOT

_spec = importlib.util.spec_from_file_location("calibrate_precision", REPO_ROOT / "scripts" / "calibrate_precision.py")
cal = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cal)


def test_concordancia_de_signo_solo_sobre_genes_compartidos():
    a = {"A": 1, "B": -1, "C": 1}
    b = {"A": 1, "B": 1, "Z": -1}
    agree, n = cal.sign_agreement(a, b)
    assert (agree, n) == (0.5, 2)  # A coincide, B no; C y Z no se comparan


def test_sin_solape_devuelve_none_no_cero():
    """Un 0.0 inventado se leeria como 'discrepan del todo'."""
    assert cal.sign_agreement({"A": 1}, {"B": 1}) == (None, 0)
    assert cal.jaccard([], []) is None


def test_jaccard_del_top_k():
    assert cal.jaccard(["A", "B", "C"], ["B", "C", "D"]) == pytest.approx(2 / 4)
    assert cal.jaccard(["A", "B", "C"], ["A", "Z"], k=1) == pytest.approx(1.0)  # solo el primero


def test_rango_con_signo_el_primero_pesa_mas():
    signs, weights = cal.as_signed(["A", "B"], ["C"])
    assert signs == {"A": 1, "B": 1, "C": -1}
    assert weights["A"] > weights["B"] > 0 > weights["C"]


def test_spearman_identico_es_uno_y_constante_es_none():
    _s, w = cal.as_signed(["A", "B", "C"], ["D"])
    rho, p, n = cal.signed_rank_spearman(w, w)
    assert rho == pytest.approx(1.0) and n == 4 and p is not None
    plano = {"A": 1.0, "B": 1.0, "C": 1.0}
    assert cal.signed_rank_spearman(plano, plano) == (None, None, 3)
    assert cal.signed_rank_spearman({"A": 1.0}, {"A": 1.0}) == (None, None, 1)


def test_spearman_de_vectores_ignora_nan_y_constantes():
    x = np.array([1.0, 2.0, 3.0, np.nan])
    y = np.array([2.0, 4.0, 6.0, 1.0])
    rho, _p = cal.vector_spearman(x, y)
    assert rho == pytest.approx(1.0)
    assert cal.vector_spearman(np.ones(5), np.arange(5.0)) == (None, None)


def test_resumen_hace_wilcoxon_pareado_con_fdr_y_sin_potencia_no_inventa_p():
    def rows(vals):
        return [{"sign_agreement": v, "jaccard_topk": v, "rank_spearman_rho": v} for v in vals]

    per_pert = {f"G{i}": {"intra_bf16": rows([0.9]), "intra_nf4": rows([0.88]), "inter": rows([0.6])} for i in range(6)}
    s = cal.summarize(per_pert)
    assert s["by_kind"]["intra_bf16"]["sign_agreement"]["median"] == pytest.approx(0.9)
    assert s["by_kind"]["inter"]["sign_agreement"]["median"] == pytest.approx(0.6)
    tests = {t["metric"]: t for t in s["tests"]}
    assert tests["sign_agreement"]["n_pairs"] == 6 and tests["sign_agreement"]["p"] is not None
    assert tests["sign_agreement"]["q_fdr"] >= tests["sign_agreement"]["p"]
    # lfc_spearman_rho no se midio (sin decoder): sin p inventado
    assert tests["lfc_spearman_rho"]["p"] is None
    assert s["family_size"] == 3
    assert "no decide" in s["criterion"]


def test_pocas_parejas_no_dan_p():
    per_pert = {"G0": {"intra_bf16": [{"sign_agreement": 0.9}], "intra_nf4": [], "inter": [{"sign_agreement": 0.5}]}}
    s = cal.summarize(per_pert)
    assert all(t["p"] is None for t in s["tests"]) and s["family_size"] == 0


def test_replicas_por_debajo_de_la_puerta_se_rechazan():
    with pytest.raises(SystemExit):
        cal.main(["--replicates", "4", "--dry-run"])


def test_dry_run_reporta_el_plan_sin_cargar_nada(tmp_path):
    out = tmp_path / "p.json"
    assert cal.main(["--genes", "MYC,TP53", "--dry-run", "--out", str(out)]) == 0
    import json

    plan = json.loads(out.read_text())["plan"]
    assert plan["generations"] == 2 * 5 * 2  # 2 genes x 5 replicas x 2 precisiones
    assert plan["max_new_tokens"] == 8192 and plan["truncated_vs_contract"] is False
    assert plan["precisions"] == ["bf16", "nf4"]


def test_cut_at_stop_corta_en_el_primer_eos_y_lo_incluye():
    kept, stopped = cal.cut_at_stop([5, 6, 1, 0, 0], {1})
    assert (kept, stopped) == ([5, 6, 1], True)


def test_sin_eos_la_replica_queda_marcada_como_truncada():
    """Sin token de parada la corto max_new_tokens: no es una lista completa."""
    kept, stopped = cal.cut_at_stop([5, 6, 7], {1})
    assert (kept, stopped) == ([5, 6, 7], False)


def test_batches_reparte_las_semillas_en_orden():
    assert cal.batches([0, 1, 2, 3, 4], 2) == [[0, 1], [2, 3], [4]]
    assert cal.batches([0, 1, 2], 1) == [[0], [1], [2]]
    with pytest.raises(ValueError):
        cal.batches([0], 0)


def test_parse_stats_cuenta_repeticiones_y_genes_fuera_del_vocabulario():
    gene_to_idx = {"A": 0, "B": 1}
    st = cal.parse_stats("+A -B +A +ZZZ ruido", gene_to_idx)
    assert st["signed_words"] == 4
    assert st["unsigned_words"] == 1
    assert st["n_up_in_dataset"] == 2  # +A dos veces
    assert st["n_down_in_dataset"] == 1
    assert st["n_out_of_dataset"] == 1  # +ZZZ
    assert st["n_repeated_mentions"] == 1
    assert st["both_signs_same_gene"] == 0


def test_parse_stats_detecta_el_mismo_gen_en_los_dos_signos():
    assert cal.parse_stats("+A -A", {"A": 0})["both_signs_same_gene"] == 1


def test_compare_descarta_las_replicas_truncadas():
    """Regla cero: una lista cortada no significa 'el resto no cambia'."""

    class Ctrl:
        genes = ("A", "B", "C")

    def row(text, truncated):
        return {"text": text, "truncated": truncated}

    runs = {
        ("bf16", 0): row("+A -B", False),
        ("bf16", 1): row("+A -C", False),
        ("nf4", 0): row("+A -B", False),
        ("nf4", 1): row("+A", True),  # truncada: fuera
    }
    out = cal.compare(runs, Ctrl(), None, [])
    assert len(out["intra_bf16"]) == 1  # (0,1)
    assert out["intra_nf4"] == []  # solo queda una replica usable
    assert [p["pair"] for p in out["inter"]] == [[["nf4", 0], ["bf16", 0]]]


def test_parse_stats_reporta_donde_cae_la_primera_repeticion():
    st = cal.parse_stats("+A -B +C -A", {"A": 0, "B": 1, "C": 2})
    assert st["first_repeat"] == "A"
    assert st["first_repeat_at"] == 4
    assert st["n_repeat_positions"] == 1
    assert st["tail_repeat_fraction"] is None  # lista mas corta que la ventana


def test_parse_stats_sin_repeticiones_no_inventa_posicion():
    st = cal.parse_stats("+A -B", {"A": 0, "B": 1})
    assert st["first_repeat"] is None
    assert st["first_repeat_at"] is None
    assert st["n_repeat_positions"] == 0


# --------------------------------------------- guardado incremental y backend
def test_el_informe_se_guarda_antes_de_resumir(tmp_path):
    """Regresion de un fallo que costo 25 minutos de GPU el 2026-12-12: el script
    escribia el JSON solo al final, asi que un fallo en summarize() perdia las 20
    generaciones. _flush vuelca lo que haya con las generaciones dentro."""
    out = tmp_path / "r.json"
    report = {"plan": {"x": 1}}
    runs = {"MYC": {("nf4", 0): {"text": "+MYC", "n_new_tokens": 10}}}
    cal._flush(report, runs, out)
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["raw"]["MYC"]["nf4/0"]["text"] == "+MYC"
    assert saved["plan"] == {"x": 1}


def test_analytics_fuerza_el_backend_sin_pantalla(monkeypatch):
    """CLAUDE.md §3 pide Agg. MPLBACKEND se VALIDA al importar matplotlib, asi que
    un backend interactivo del entorno (Colab) revienta el import y con el
    cualquier importacion de analytics, aunque solo quiera bh_fdr."""
    import importlib

    monkeypatch.setenv("MPLBACKEND", "module://matplotlib_inline.backend_inline")
    mod = importlib.import_module("biolab.analytics")
    importlib.reload(mod)
    import matplotlib

    assert matplotlib.get_backend().lower() == "agg"


def test_parse_stats_trae_el_prefijo_aprovechable_con_el_criterio_compartido():
    """El informe por replica tiene que llevar el prefijo, porque es lo que se
    cuenta en usable_replicas. El criterio es el de biolab/degeneration.py, no
    una copia local."""
    genes = [f"G{i}" for i in range(400)]
    gene_to_idx = {g: i for i, g in enumerate(genes)}
    limpia = " ".join(f"+{g}" for g in genes)
    st = cal.parse_stats(limpia, gene_to_idx)
    assert st["usable"] is True
    assert st["n_genes_prefix"] == 400
    assert st["degeneration_start"] is None
    assert st["degenerate_throughout"] is False

    # degenerada de principio a fin: un gen repetido cada cuatro posiciones
    sucia = " ".join(f"+{genes[i // 4]}" for i in range(400))
    st2 = cal.parse_stats(sucia, gene_to_idx)
    assert st2["degenerate_throughout"] is True
    assert st2["usable"] is False
    assert st2["n_genes_prefix"] == 0


def test_usable_replicas_cuenta_prefijos_y_no_eos():
    """Medido: una replica puede cerrar con EOS y venir degenerada entera, y una
    truncada puede traer un prefijo limpio largo. Contar EOS dejo MYC/nf4 en 4 y
    TP53/bf16 en 3 el 2026-12-12, por debajo de MIN_SAMPLES_CLEAN, con prefijos
    que si servian."""
    runs = {
        "MYC": {
            ("nf4", 0): {"truncated": False, "stats": {"usable": False, "degenerate_throughout": True}},
            ("nf4", 1): {"truncated": True, "stats": {"usable": True, "degenerate_throughout": False}},
        }
    }
    # la que cerro con EOS no cuenta y la truncada si: justo lo contrario que antes
    assert cal.count_usable(runs["MYC"], ["nf4"]) == {"nf4": 1}
    detail = cal.unusable_detail(runs["MYC"])
    assert list(detail) == ["nf4/0"]
    assert detail["nf4/0"]["degenerate_throughout"] is True


def test_una_replica_sin_stats_no_cuenta_como_aprovechable():
    """Si no se llego a parsear, no se sabe si sirve: suponer que si seria admitir
    una fila a ciegas."""
    runs = {("nf4", 0): {"truncated": False}}
    assert cal.count_usable(runs, ["nf4"]) == {"nf4": 0}
    assert cal.unusable_detail(runs)["nf4/0"]["degenerate_throughout"] is None


def test_el_informe_se_puede_escribir_dos_veces_para_sobrevivir_al_runtime(tmp_path):
    """El volcado incremental no salva nada si el disco entero desaparece: el
    2026-12-12 Colab recicló el runtime y se perdió el JSON de 20 generaciones."""
    out = tmp_path / "a" / "r.json"
    mirror = tmp_path / "unidad" / "r.json"
    cal._flush({"plan": {"targets": ["MYC"]}}, {"MYC": {("nf4", 0): {"text": "+A"}}}, out, mirror)
    assert json.loads(out.read_text(encoding="utf-8")) == json.loads(mirror.read_text(encoding="utf-8"))
    assert json.loads(out.read_text(encoding="utf-8"))["raw"]["MYC"]["nf4/0"]["text"] == "+A"


def test_si_la_copia_falla_la_corrida_sigue(tmp_path, capsys):
    """Perder la copia es menos grave que perder una GPU en vuelo, así que el
    fallo avisa y no levanta."""
    out = tmp_path / "r.json"
    bloqueado = tmp_path / "fichero"
    bloqueado.write_text("no soy un directorio", encoding="utf-8")
    cal._flush({}, {}, out, bloqueado / "sub" / "r.json")
    assert out.exists()
    assert "no se pudo escribir la copia" in capsys.readouterr().out


# ----------------------------------------------- motivo de parada (piloto 2026-12-12)
def test_el_motivo_de_parada_distingue_densidad_de_tope_de_tokens():
    """El 70 % de las replicas del piloto salian marcadas "truncada" con 1500-2900
    tokens de 8192: el cortador de densidad tampoco emite token de parada, asi que
    `not stopped_at_eos` las contaba como mutiladas por el tope. Son cosas
    distintas: el tope corta una lista legitima, el cortador corta la cola que se
    iba a descartar.
    """
    assert cal.stop_reason(True, False, 900, 8192) == "eos"
    assert cal.stop_reason(False, True, 2444, 8192) == "density"
    assert cal.stop_reason(False, False, 8192, 8192) == "max_tokens"
    assert cal.stop_reason(False, False, 300, 8192) == "other"


def test_el_eos_gana_al_cortador_si_ambos_marcan():
    """Si la secuencia trae token de parada, cerro: el cortador pudo marcar su
    fila del grupo sin ser quien la termino."""
    assert cal.stop_reason(True, True, 1000, 8192) == "eos"


def test_el_tope_de_genes_gana_a_la_densidad_pero_no_al_eos():
    """Orden de precedencia: si la secuencia cerro, cerro. Si no, el tope de
    genes es un corte limpio dentro del contrato y la densidad es la red de
    seguridad para lo que degenere antes de llegar al tope."""
    assert cal.stop_reason(True, True, 1000, 8192, True) == "eos"
    assert cal.stop_reason(False, True, 1000, 8192, True) == "gene_cap"
    assert cal.stop_reason(False, True, 1000, 8192, False) == "density"
