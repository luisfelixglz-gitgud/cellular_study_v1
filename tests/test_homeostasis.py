"""Tests de la capa fisiologica: conservacion, acoplamiento, retardo y colapso."""

import json
from pathlib import Path
from uuid import uuid4

import numpy as np
import pyarrow as pa
import pytest

from biolab.contracts import (
    CellContext,
    EndocrineParams,
    OpticalParams,
    Perturbation,
    PerturbMode,
    PlayerAction,
)
from biolab.dataset import PHYSIOLOGY_FIELDS, SOLUTION_SCHEMA, build_row, is_clean
from biolab.homeostasis import (
    ATP_COLLAPSE,
    ATP_POOL_MOLECULES,
    ATTENUATION_FLOOR,
    CDR_THRESHOLD,
    ELEMENTARY_CHARGE,
    HORMONES,
    PHYSIOLOGY_GENES,
    STRAIN_FREE,
    TOXIC_COLLAPSE,
    CellularHomeostasisEngine,
    HomeostasisState,
    HormoneDose,
    ensure_physiology_genes,
)
from game_backend.adapter_v2 import (
    homeostasis_state_after,
    residuals_from_legacy,
    resolve_turn_v2,
)

PROFILE_PATH = Path(__file__).resolve().parents[1] / "shared_data" / "basal_profiles.json"


@pytest.fixture(scope="module")
def profile():
    ensure_physiology_genes(PROFILE_PATH)
    return json.loads(PROFILE_PATH.read_text(encoding="utf-8"))["HEK293T"]


@pytest.fixture(scope="module")
def engine(profile):
    return CellularHomeostasisEngine(profile)


# --------------------------------------------------- panel de genes del Source
def test_el_source_tiene_los_genes_que_la_fisiologia_necesita(profile):
    """El perfil del repo traia 20 genes y ninguno era MT-*, antioxidante ni
    receptor hormonal: inicializar atp_stock desde MT-* no era ejecutable."""
    for g in PHYSIOLOGY_GENES:
        assert g in profile, g


def test_extender_el_panel_es_idempotente():
    antes = json.loads(PROFILE_PATH.read_text(encoding="utf-8"))
    assert ensure_physiology_genes(PROFILE_PATH) == ()  # ya estan
    assert json.loads(PROFILE_PATH.read_text(encoding="utf-8")) == antes


def test_capacidades_ancladas_al_perfil(engine):
    """MT-* son de los transcritos mas abundantes: capacidad mitocondrial > 1."""
    assert engine.mito_capacity > 1.0
    assert 0.0 < engine.antiox_capacity <= 2.0
    assert engine._warnings == []


def test_sin_los_paneles_degrada_con_warning():
    eng = CellularHomeostasisEngine({"TP53": 5.0, "MYC": 6.0})
    assert eng.mito_capacity == 1.0 and eng.antiox_capacity == 1.0
    assert any("mitocondrial" in w for w in eng._warnings)
    assert any("antioxidante" in w for w in eng._warnings)


# ------------------------------------------------------- coste ionico (fisica)
def test_el_coste_ionico_sale_de_la_estequiometria(engine):
    """iones = Q/e, ATP = iones/3, coste = ATP/pool. No hay constante ajustada."""
    q_pc = 100.0
    esperado = (q_pc * 1e-12 / ELEMENTARY_CHARGE) / 3.0 / ATP_POOL_MOLECULES
    assert engine.ionic_atp_cost(q_pc) == pytest.approx(esperado, rel=1e-12)
    assert 0.15 < engine.ionic_atp_cost(100.0) < 0.30  # ~21% del pool


def test_coste_ionico_lineal_y_nulo_sin_carga(engine):
    assert engine.ionic_atp_cost(0.0) == 0.0
    assert engine.ionic_atp_cost(200.0) == pytest.approx(2 * engine.ionic_atp_cost(100.0))


# --------------------------------------------------------- stocks y acotacion
def test_los_stocks_nunca_salen_de_rango(engine):
    st = HomeostasisState()
    rng = np.random.default_rng(0)
    for _ in range(60):
        r = engine.step(
            st,
            residual_magnitude=float(rng.uniform(0, 300)),
            charge_transfer_pc=float(rng.uniform(0, 3000)),
            phototoxicity=float(rng.uniform(0, 1)),
            chemical_burden=float(rng.uniform(0, 3)),
        )
        st = r.state_out
        assert 0.0 <= st.atp_stock <= 1.0
        assert 0.0 <= st.toxic_load <= 1.0
        assert r.transcriptional_attenuation >= ATTENUATION_FLOOR * 0.99


def test_un_pool_lleno_sigue_sintetizando(engine):
    """El bug que mataba todo: multiplicar la capacidad por (1-atp) hacia que una
    celula llena no sintetizara nada, asi que el turno 1 gastaba sin ingreso y
    cualquier jugada colapsaba."""
    r = engine.step(HomeostasisState(atp_stock=1.0), residual_magnitude=100.0, charge_transfer_pc=100.0)
    assert r.atp_synthesized > 0.0
    assert r.state_out.atp_stock > ATP_COLLAPSE


def test_reposo_recarga_hacia_el_maximo_sin_llegar_de_golpe(engine):
    """La reposicion es una fraccion del deficit por turno: con ganancia 1 el pool
    se rellenaria entero cada turno y no habria dinamica que gestionar."""
    st = HomeostasisState(atp_stock=0.3)
    niveles = []
    for _ in range(6):
        st = engine.step(st, residual_magnitude=0.0).state_out
        niveles.append(st.atp_stock)
    assert niveles[0] < 1.0
    assert niveles == sorted(niveles)
    assert niveles[-1] > 0.95


# ------------------------------------------------- acoplamiento ATP <-> detox
def test_sin_atp_no_hay_detoxificacion(engine):
    pobre = engine.step(HomeostasisState(atp_stock=0.02, toxic_load=0.5), residual_magnitude=0.0)
    rico = engine.step(HomeostasisState(atp_stock=1.0, toxic_load=0.5), residual_magnitude=0.0)
    assert pobre.detox_rate < rico.detox_rate
    assert pobre.toxic_drained < rico.toxic_drained


def test_la_detoxificacion_se_paga(engine):
    r = engine.step(HomeostasisState(atp_stock=1.0, toxic_load=0.8), residual_magnitude=0.0)
    assert r.cost.detox > 0.0
    assert r.cost.detox == pytest.approx(0.60 * r.toxic_drained, rel=1e-6)


def test_la_toxicidad_frena_la_sintesis(engine):
    limpio = engine.step(HomeostasisState(atp_stock=0.3), residual_magnitude=10.0)
    sucio = engine.step(HomeostasisState(atp_stock=0.3, toxic_load=0.9), residual_magnitude=10.0)
    assert sucio.synthesis_capacity < limpio.synthesis_capacity


def test_el_desglose_de_coste_suma(engine):
    r = engine.step(HomeostasisState(toxic_load=0.6), residual_magnitude=50.0, charge_transfer_pc=120.0)
    assert r.cost.total == pytest.approx(r.cost.ionic + r.cost.synthesis + r.cost.detox)
    assert r.cost.ionic > 0 and r.cost.synthesis > 0 and r.cost.detox > 0


# --------------------------------------------------------- banderas y colapso
def test_respuesta_de_peligro_en_el_umbral(engine):
    bajo = engine.step(HomeostasisState(toxic_load=0.60), residual_magnitude=0.0, chemical_burden=0.0)
    assert not bajo.state_out.cell_danger_response
    alto = engine.step(HomeostasisState(toxic_load=0.70), residual_magnitude=0.0, chemical_burden=4.0)
    assert alto.state_out.toxic_load > CDR_THRESHOLD
    assert alto.state_out.cell_danger_response
    assert alto.cytokine_gain > 1.0 and alto.survival_penalty > 0.0


def test_colapso_por_atp(engine):
    r = engine.step(HomeostasisState(atp_stock=0.3), residual_magnitude=50.0, charge_transfer_pc=5000.0)
    assert r.state_out.atp_stock < ATP_COLLAPSE
    assert r.state_out.homeostatic_collapse
    assert r.transcriptional_attenuation < 0.3


def test_colapso_por_toxicidad(engine):
    r = engine.step(HomeostasisState(atp_stock=0.05, toxic_load=0.88), residual_magnitude=0.0, chemical_burden=3.0)
    assert r.state_out.toxic_load > TOXIC_COLLAPSE
    assert r.state_out.homeostatic_collapse


def test_la_penalizacion_de_supervivencia_refleja_el_colapso(engine):
    """survival_penalty reportaba 0.00 mientras el umbral del forecast si se
    recortaba: la columna del parquet contradecia a la serie."""
    r = engine.step(HomeostasisState(atp_stock=0.25), residual_magnitude=20.0, charge_transfer_pc=4000.0)
    assert r.state_out.homeostatic_collapse and r.survival_penalty > 0.0


def test_la_atenuacion_nunca_borra_el_vector(engine):
    r = engine.step(
        HomeostasisState(atp_stock=0.01, toxic_load=1.0), residual_magnitude=200.0, charge_transfer_pc=10000.0
    )
    assert r.transcriptional_attenuation >= ATTENUATION_FLOOR * 0.99


# ---------------------------------------------------- tension energetica (flujo)
def test_el_equilibrio_depende_del_gasto(engine):
    """atp* = 1 - coste*(1-g)/g: a mas gasto sostenido, menos margen."""

    def equilibrio(mag, charge):
        st = HomeostasisState()
        for _ in range(25):
            st = engine.step(st, residual_magnitude=mag, charge_transfer_pc=charge).state_out
        return st.atp_stock

    barato, caro = equilibrio(10.0, 0.0), equilibrio(60.0, 200.0)
    assert barato > caro
    assert 0.0 < caro < 1.0


def test_por_debajo_de_la_franquicia_no_hay_penalizacion(engine):
    assert engine.attenuation(1.0, 0.0, 1.0, strain=STRAIN_FREE * 0.5) == pytest.approx(1.0, abs=1e-9)


def test_la_tension_atenua_aunque_el_pool_este_lleno(engine):
    """La carga metabolica es un fenomeno de FLUJO. Mirando solo el stock, la
    atenuacion valia 1.000 en toda jugada no letal y la epistasis fisiologica
    solo aparecia en el acantilado del colapso."""
    sin = engine.attenuation(1.0, 0.0, 1.0, strain=0.4)
    con = engine.attenuation(1.0, 0.0, 1.0, strain=0.9)
    assert sin == pytest.approx(1.0) and con < 0.3


def test_la_tension_es_coste_sobre_capacidad(engine):
    r = engine.step(HomeostasisState(), residual_magnitude=60.0, charge_transfer_pc=150.0)
    assert r.energetic_strain == pytest.approx(r.cost.total / r.synthesis_capacity, rel=1e-6)


# ------------------------------------------------------------ eje endocrino
def test_la_hormona_no_actua_antes_de_su_retardo(engine):
    st = HomeostasisState().with_dose(HormoneDose("cortisol", 1.0, applied_turn=1, delay_turns=3))
    for turn in (1, 2, 3):
        h = engine.resolve_hormones(st, turn)
        assert h.active == () and "cortisol" in h.pending
        assert h.atp_synth_gain == 1.0
    h = engine.resolve_hormones(st, 4)
    assert h.active == ("cortisol",) and h.pending == ()
    assert h.atp_synth_gain > 1.0


def test_el_efecto_decae(engine):
    st = HomeostasisState().with_dose(HormoneDose("insulin", 1.0, 1, 1))
    g = [engine.resolve_hormones(st, t).atp_synth_gain for t in (2, 4, 8, 16)]
    assert g == sorted(g, reverse=True)
    assert g[-1] == pytest.approx(1.0, abs=0.02)


def test_el_nivel_escala_el_efecto(engine):
    full = engine.resolve_hormones(HomeostasisState().with_dose(HormoneDose("insulin", 1.0, 1, 1)), 2)
    half = engine.resolve_hormones(HomeostasisState().with_dose(HormoneDose("insulin", 0.5, 1, 1)), 2)
    assert 1.0 < half.atp_synth_gain < full.atp_synth_gain


def test_t3_sube_sintesis_y_costes(engine):
    """El unico modulador con penalizacion: sube la tasa metabolica, no la
    eficiencia. Usarlo para salir de un deficit puede empeorarlo."""
    spec = HORMONES["t3"]
    assert spec.atp_synth_gain > 1.0 and spec.cost_gain > 1.0
    h = engine.resolve_hormones(HomeostasisState().with_dose(HormoneDose("t3", 1.0, 1, 4)), 5)
    assert h.cost_gain > 1.0


def test_el_cortisol_amortigua_la_respuesta_de_peligro(engine):
    base = HomeostasisState(atp_stock=1.0, toxic_load=0.70)
    control = engine.step(base, residual_magnitude=0.0, chemical_burden=4.0)
    tratado = engine.step(
        base.with_dose(HormoneDose("cortisol", 1.0, applied_turn=0, delay_turns=0)),
        residual_magnitude=0.0,
        chemical_burden=4.0,
    )
    assert control.state_out.cell_danger_response and tratado.state_out.cell_danger_response
    assert tratado.cytokine_gain < control.cytokine_gain
    assert tratado.survival_penalty < control.survival_penalty


def test_hormona_desconocida_se_ignora_sin_romper(engine):
    h = engine.resolve_hormones(HomeostasisState().with_dose(HormoneDose("xxx", 1.0, 1, 0)), 5)
    assert h.active == () and h.scalar == pytest.approx(1.0)


def test_el_retardo_produce_oscilacion(engine):
    """Un eje que corrige con k turnos de desfase sobrepasa el objetivo."""
    st = HomeostasisState()
    traj = []
    for t in range(24):
        doses = [HormoneDose("insulin", 0.9, applied_turn=t + 1, delay_turns=3)] if t % 6 == 0 else []
        st = engine.step(
            st, residual_magnitude=30.0, charge_transfer_pc=250.0, chemical_burden=0.7, new_doses=doses
        ).state_out
        traj.append(st.atp_stock)
    d = np.diff(traj)
    cambios = int(np.sum(np.diff(np.sign(d[np.abs(d) > 1e-4])) != 0))
    assert max(traj) - min(traj) > 0.2  # amplitud real
    assert cambios > 6  # alterna, no es monotono


# ------------------------------------------------- integracion en el adapter
def _act(perts, turn=1, **kw):
    return PlayerAction(
        session_id=uuid4(),
        player_id="p",
        turn=turn,
        rng_seed=5,
        client_version="t",
        context=CellContext(cell_type="CL:0000057", baseline_id="HEK293T"),
        perturbations=perts,
        horizon_steps=8,
        n_samples=8,
        **kw,
    )


def _opto(power=10.0, **kw):
    base = dict(
        opsin="chr2_h134r", wavelength_nm=470.0, power_mw=power, pulse_hz=20.0, duty_cycle=0.25, tissue_depth_mm=0.5
    )
    return Perturbation(gene_symbol="NFKB1", mode=PerturbMode.OPTOGENETIC, optics=OpticalParams(**{**base, **kw}))


def _drug(i=0.6):
    return Perturbation(gene_symbol="MTOR", mode=PerturbMode.LIGAND, chembl_id="CHEMBL1431", intensity=i)


def _ko(g="TP53"):
    return Perturbation(gene_symbol=g, mode=PerturbMode.SILENCE_FULL)


def test_la_atenuacion_por_brazo_genera_epistasis():
    """LA afirmacion central: el combo gasta mas que los simples, se atenua mas,
    y el residual recoge competencia por recurso compartido incluso con un motor
    de expresion aditivo."""
    combo = [_opto(power=50.0, duty_cycle=0.5), _drug()]
    sin, _ = resolve_turn_v2(_act(combo), with_physiology=False)
    con, _ = resolve_turn_v2(_act(combo), with_physiology=True)
    assert con.epistasis_index > 1.3 * sin.epistasis_index


def test_la_carga_ionica_amplifica_la_epistasis_fisiologica():
    """Sin carga ionica ni quimica sigue habiendo competencia -- la sintesis
    proteica ya es un recurso compartido y el combo transcribe mas que cada
    simple -- pero es mucho menor. Mi premisa inicial (que seria exactamente
    cero) era falsa: Sum|delta| difiere entre brazos aunque no haya opsina.
    """
    solo_genes = [_ko("TP53"), Perturbation(gene_symbol="MYC", mode=PerturbMode.AMPLIFY, intensity=0.8)]
    con_luz = [_opto(power=50.0, duty_cycle=0.5), _drug()]

    def ratio(perts):
        sin, _ = resolve_turn_v2(_act(perts), with_physiology=False)
        con, _ = resolve_turn_v2(_act(perts), with_physiology=True)
        return con.epistasis_index / max(sin.epistasis_index, 1e-12)

    assert ratio(con_luz) > ratio(solo_genes)


def test_sin_coste_no_hay_atenuacion(engine):
    """El limite: un turno que no gasta nada no atenua nada."""
    r = engine.step(HomeostasisState(), residual_magnitude=0.0)
    assert r.cost.total == pytest.approx(0.0)
    assert r.transcriptional_attenuation == pytest.approx(1.0, abs=1e-9)


def test_los_brazos_parten_del_mismo_estado():
    """Si cada brazo arrancara del estado que dejo el anterior, el residual
    mediria el orden de evaluacion, no la interaccion."""
    a = _act([_opto(), _drug()])
    rows_a, res_a, _ = residuals_from_legacy(a)
    rows_b, res_b, _ = residuals_from_legacy(_act(list(reversed(a.perturbations))))
    assert res_a.state_in == res_b.state_in
    # El estado de SALIDA si puede diferir: _delta_combo del motor legado compone
    # las intervenciones en secuencia y esa composicion es sensible al orden, asi
    # que Sum|delta| del combo cambia y con el su coste. Es una limitacion del
    # surrogate de un solo target, no del acoplamiento fisiologico.


def test_la_perturbacion_endocrina_no_va_al_motor_de_expresion():
    """Su efecto llega con k turnos de retardo: enviarla al motor como una
    perturbacion del receptor inventaria una respuesta directa que no tiene."""
    from game_backend.adapter_v2 import _legacy_parts

    a = _act(
        [
            _ko(),
            Perturbation(
                gene_symbol="NR3C1", mode=PerturbMode.ENDOCRINE, endocrine=EndocrineParams(hormone="cortisol")
            ),
        ]
    )
    parts, _ = _legacy_parts(a)
    assert [p[1] for p in parts] == ["TP53"]


def test_el_readout_llega_al_estado():
    st, _ = resolve_turn_v2(_act([_opto(), _drug()]))
    f = st.physiology
    assert f is not None
    assert f.atp_initial == 1.0 and 0.0 <= f.atp_final <= 1.0
    assert f.mito_capacity > 1.0 and f.hormone_modifier == pytest.approx(1.0)
    assert f.cost_ionic > 0.0 and f.cost_synthesis > 0.0


def test_el_turno_endocrino_reporta_pendiente_y_activo():
    a = _act(
        [
            _ko(),
            Perturbation(
                gene_symbol="NR3C1", mode=PerturbMode.ENDOCRINE, endocrine=EndocrineParams(hormone="t3", delay_turns=4)
            ),
        ],
        turn=1,
    )
    st, _ = resolve_turn_v2(a)
    assert st.physiology.hormones_pending == ["t3"]
    assert st.physiology.hormones_active == []


def test_la_partida_encadena_el_estado():
    state = HomeostasisState()
    atps = []
    for turn in range(1, 6):
        a = _act([_opto(power=80.0, duty_cycle=0.6), _drug(0.9)], turn=turn)
        st, _ = resolve_turn_v2(a, state=state)
        atps.append(st.physiology.atp_final)
        nuevo = homeostasis_state_after(a, state)
        assert nuevo.turn == state.turn + 1
        state = nuevo
    assert state.toxic_load > 0.0  # la toxicidad acumula entre turnos
    assert len(set(np.round(atps, 6))) > 1  # el estado importa


def test_el_colapso_recorta_el_umbral_de_supervivencia():
    # Antes: 10 s de estimulo metidos en un turno de 1 s (ahora 422). Con la
    # ventana dentro del turno, una celula sana ya no colapsa de un solo golpe
    # (ATP 0.55); el colapso se reproduce desde una celula ya castigada.
    castigada = HomeostasisState(atp_stock=0.3, toxic_load=0.7)
    suave, _ = resolve_turn_v2(_act([_opto(power=5.0), _drug(0.3)]), state=castigada)
    duro, _ = resolve_turn_v2(
        _act([_opto(power=200.0, duty_cycle=1.0, pulse_hz=0.0, duration_s=1.0), _drug(1.0)]), state=castigada
    )
    assert duro.physiology.homeostatic_collapse
    assert duro.physiology.survival_penalty > suave.physiology.survival_penalty


# ------------------------------------------------------------------ parquet
def test_las_columnas_fisiologicas_validan():
    a = _act([_opto(), _drug()])
    st, enc = resolve_turn_v2(a)
    row = build_row(a, st, enc, outcome_label="solved", reward=1.0, verified=True)
    for k in PHYSIOLOGY_FIELDS:
        assert k in row
    tbl = pa.Table.from_pylist([row], schema=SOLUTION_SCHEMA)
    assert tbl.column("atp_final").to_pylist()[0] is not None
    assert tbl.column("hormones_pending").to_pylist() == [[]]


def test_las_hormonas_viajan_como_lista():
    a = _act(
        [
            _ko(),
            Perturbation(
                gene_symbol="NR3C1",
                mode=PerturbMode.ENDOCRINE,
                endocrine=EndocrineParams(hormone="cortisol", delay_turns=2),
            ),
        ]
    )
    st, enc = resolve_turn_v2(a)
    row = build_row(a, st, enc, outcome_label="solved", reward=1.0, verified=True)
    tbl = pa.Table.from_pylist([row], schema=SOLUTION_SCHEMA)
    assert tbl.column("hormones_pending").to_pylist() == [["cortisol"]]


def test_la_puerta_rechaza_el_colapso():
    base = dict(
        outcome_label="solved",
        verified=True,
        snr_median=3.0,
        residual_top=[{"gene_symbol": "A"}],
        n_samples=8,
        opt_modality=None,
        atp_final=0.8,
        homeostatic_collapse=False,
        transcriptional_attenuation=0.9,
        admits_clean=True,
        snr_provenance="empirical",
    )
    assert is_clean(base) == (True, "ok")
    assert is_clean({**base, "homeostatic_collapse": True})[1] == "colapso_homeostatico"
    assert is_clean({**base, "transcriptional_attenuation": 0.1})[1] == "respuesta_demasiado_atenuada"
    # una fila sin fisiologia no pasa por estas reglas
    assert is_clean({**base, "atp_final": None, "homeostatic_collapse": True}) == (True, "ok")
