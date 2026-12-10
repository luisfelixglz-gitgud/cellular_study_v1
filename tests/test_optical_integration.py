"""Integracion: PlayerAction optica -> adapter_v2 -> SOLUTION_SCHEMA."""

from uuid import uuid4

import pyarrow as pa
import pytest

from biolab.contracts import (
    CellContext,
    OpticalParams,
    Perturbation,
    PerturbMode,
    PlayerAction,
)
from biolab.dataset import (
    OPTICS_FIELDS,
    PHYSIOLOGY_FIELDS,
    SOLUTION_SCHEMA,
    build_row,
    is_clean,
)
from game_backend.adapter_v2 import (
    _legacy_parts,
    _solve_optics_cached,
    photo_stress_gain,
    resolve_turn_v2,
    solve_optics,
)

BLUE = dict(opsin="chr2_h134r", wavelength_nm=470.0, power_mw=10.0, pulse_hz=20.0, duty_cycle=0.25, tissue_depth_mm=0.5)


def action(perts, **kw):
    return PlayerAction(
        session_id=uuid4(),
        player_id="p1",
        turn=2,
        rng_seed=11,
        client_version="t",
        context=CellContext(cell_type="CL:0000057", baseline_id="HEK293T"),
        perturbations=perts,
        horizon_steps=8,
        n_samples=8,
        **kw,
    )


def opto(gene="NFKB1", **kw):
    return Perturbation(gene_symbol=gene, mode=PerturbMode.OPTOGENETIC, optics=OpticalParams(**{**BLUE, **kw}))


def drug(gene="MTOR"):
    return Perturbation(gene_symbol=gene, mode=PerturbMode.LIGAND, chembl_id="CHEMBL1431", intensity=0.6)


def ko(gene="TP53"):
    return Perturbation(gene_symbol=gene, mode=PerturbMode.SILENCE_FULL)


# ------------------------------------------------------------- memoizacion
def test_la_fisica_se_memoiza_entre_la_simple_y_el_combo():
    _solve_optics_cached.cache_clear()
    a = action([opto(), drug()])
    resolve_turn_v2(a)
    info = _solve_optics_cached.cache_info()
    assert info.misses == 1 and info.hits >= 1  # una sola resolucion fisica


def test_parametros_cuantizados_comparten_entrada_de_cache():
    _solve_optics_cached.cache_clear()
    solve_optics(opto(power_mw=10.01))
    solve_optics(opto(power_mw=10.03))
    assert _solve_optics_cached.cache_info().misses == 1


# -------------------------------------------------- fisica -> dosis -> motor
def test_la_dosis_optica_la_fija_la_fisica_no_el_jugador():
    somero, _ = _legacy_parts(action([opto(tissue_depth_mm=0.2)]))
    profundo, _ = _legacy_parts(action([opto(tissue_depth_mm=3.0)]))
    assert somero[0][2] > profundo[0][2]  # menos luz al fondo, menos dosis


def test_el_rojo_entrega_mas_dosis_que_el_azul_en_profundidad():
    azul, _ = _legacy_parts(action([opto(tissue_depth_mm=2.0)]))
    rojo, _ = _legacy_parts(action([opto(opsin="chrimson", wavelength_nm=625.0, tissue_depth_mm=2.0)]))
    assert rojo[0][2] > azul[0][2]


def test_la_opsina_inhibitoria_entra_como_estabilizador():
    parts, _ = _legacy_parts(action([opto(opsin="nphr_580", wavelength_nm=580.0, pulse_hz=0.0, duty_cycle=1.0)]))
    assert parts[0][0] == "stabilizer"
    parts_exc, _ = _legacy_parts(action([opto()]))
    assert parts_exc[0][0] == "perturbation"


def test_la_ganancia_fototoxica_es_simetrica():
    """Debe aplicarse igual al aditivo y al combo: si no, el residual mediria el
    artefacto del acoplamiento en vez de biologia."""
    _, ro = _legacy_parts(action([opto(power_mw=200.0, duty_cycle=1.0, pulse_hz=0.0)]))
    assert photo_stress_gain(ro) > 1.0
    assert photo_stress_gain({}) == 1.0


def test_sin_optica_no_hay_readout_ni_ganancia():
    st, _ = resolve_turn_v2(action([ko(), drug()]))
    assert st.optics is None
    _, ro = _legacy_parts(action([ko(), drug()]))
    assert photo_stress_gain(ro) == 1.0


# ------------------------------------------------------------- readout
def test_readout_coherente_con_la_fisica():
    st, _ = resolve_turn_v2(action([opto(), ko()]))
    o = st.optics
    assert o is not None
    assert o.opsin == "chr2_h134r" and o.wavelength_nm == 470.0
    assert o.irradiance_eff_mw_mm2 > 0 and o.spectral_efficiency > 0.9
    assert o.delta_vm_mv > 0 and o.spike_threshold_crossed is not None
    assert 0.0 <= o.phototoxicity <= 1.0
    assert o.bl_irradiance_mw_mm2 is None


def test_el_turno_mecano_bioluminiscente_reporta_su_deficit():
    st, _ = resolve_turn_v2(
        action(
            [
                Perturbation(
                    gene_symbol="NFKB1",
                    mode=PerturbMode.MECHANO_BIOLUMINESCENT,
                    optics=OpticalParams(mechano_shear_stress=40.0, luciferin_conc=500.0),
                ),
                ko(),
            ]
        )
    )
    o = st.optics
    assert o.modality == "mechano_bioluminescent"
    assert o.irradiance_eff_mw_mm2 == 0.0  # sin laser, por definicion
    assert o.bl_activates_opsin is False
    assert o.bl_deficit_log10 > 2.0
    assert any("subumbral" in w for w in st.warnings)


def test_la_fototoxicidad_estrecha_el_umbral_critico():
    suave, _ = resolve_turn_v2(action([opto(power_mw=1.0), ko()]))
    # 10 s de estimulo exigen un turno de al menos 10 s (PR E)
    duro, _ = resolve_turn_v2(
        action([opto(power_mw=200.0, duty_cycle=1.0, pulse_hz=0.0, duration_s=10.0), ko()], turn_duration_s=10.0)
    )
    assert duro.optics.phototoxicity > suave.optics.phototoxicity
    # mismo aditivo-ish, umbral mas bajo cuando el tejido ya esta danado
    assert duro.forecasts[0].critical_threshold / duro.optics.phototoxicity > 0


def test_cluster_estable_entre_procesos():
    """embed_cluster venia de hash(), salado por proceso: el elemento del boss
    cambiaba al reiniciar el servidor."""
    import subprocess
    import sys

    code = "from game_backend.adapter_v2 import _stable_cluster;print(_stable_cluster('TP53'), _stable_cluster('MYC'))"
    outs = {
        subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=".").stdout.strip()
        for _ in range(3)
    }
    assert len(outs) == 1


# ------------------------------------------------------------- parquet
def test_la_fila_optica_valida_contra_el_schema():
    a = action([opto(), drug()])
    st, enc = resolve_turn_v2(a)
    row = build_row(a, st, enc, outcome_label="solved", reward=1.0, verified=True)
    tbl = pa.Table.from_pylist([row], schema=SOLUTION_SCHEMA)
    assert tbl.num_rows == 1 and tbl.num_columns == len(SOLUTION_SCHEMA)
    assert tbl.column("opt_opsin").to_pylist() == ["chr2_h134r"]
    assert tbl.column("perturbations").to_pylist()[0][0]["optics"]["power_mw"] == pytest.approx(10.0)


def test_la_fila_sin_fisiologia_deja_esas_columnas_nulas():
    a = action([ko(), drug()])
    st, enc = resolve_turn_v2(a, with_physiology=False)
    row = build_row(a, st, enc, outcome_label="solved", reward=1.0, verified=True)
    assert all(row[k] is None for k in PHYSIOLOGY_FIELDS)
    pa.Table.from_pylist([row], schema=SOLUTION_SCHEMA)


def test_la_fila_no_optica_deja_las_columnas_fisicas_nulas():
    """El schema no cambia de forma segun el contenido: un parquet con esquema
    variable rompe a quien concatena particiones."""
    a = action([ko(), drug()])
    st, enc = resolve_turn_v2(a)
    row = build_row(a, st, enc, outcome_label="solved", reward=1.0, verified=True)
    assert all(row[k] is None for k in OPTICS_FIELDS)
    assert row["atp_final"] is not None  # la fisiologia si corrio
    tbl = pa.Table.from_pylist([row], schema=SOLUTION_SCHEMA)
    assert tbl.column("opt_phototoxicity").to_pylist() == [None]
    assert tbl.column("perturbations").to_pylist()[0][0]["optics"] is None


def test_la_puerta_de_admision_no_optica_queda_intacta():
    # admits_clean/snr_provenance son obligatorios desde v2.0.0: una fila sin
    # procedencia de muestreo declarada no entra, y eso tiene su propio test
    base = dict(
        outcome_label="solved",
        verified=True,
        snr_median=3.0,
        residual_top=[{"gene_symbol": "A"}],
        n_samples=8,
        opt_modality=None,
        atp_final=None,
        admits_clean=True,
        snr_provenance="empirical",
    )
    assert is_clean(base) == (True, "ok")
    assert is_clean({**base, "verified": False})[1] == "no_replicado"
    assert is_clean({**base, "snr_median": 1.0})[1] == "snr_bajo"
    assert is_clean({**base, "outcome_label": "failed"})[1] == "no_resuelto"


def test_reglas_opticas_solo_afectan_a_filas_opticas():
    base = dict(
        outcome_label="solved",
        verified=True,
        snr_median=3.0,
        residual_top=[{"gene_symbol": "A"}],
        n_samples=8,
        atp_final=None,
        admits_clean=True,
        snr_provenance="empirical",
    )
    opt = {**base, "opt_modality": "optogenetic", "opt_activation_drive": 0.5, "opt_phototoxicity": 0.2}
    assert is_clean(opt) == (True, "ok")
    assert is_clean({**opt, "opt_activation_drive": 0.0})[1] == "estimulo_optico_inefectivo"
    assert is_clean({**opt, "opt_phototoxicity": 0.95})[1] == "fototoxicidad_letal"
    # una fila a oscuras pasaria la puerta si NO fuese optica
    assert is_clean({**base, "opt_modality": None, "opt_activation_drive": 0.0}) == (True, "ok")


def test_el_schema_crece_solo_en_las_columnas_fisicas():
    from biolab.dataset import SAMPLING_FIELDS

    # 40 base + 3 de la accion (turn_kind, turn_duration_s, cell_density; v2.2.0)
    # + client_origin (v2.3.0)
    # + opticas + fisiologia + muestreo + is_clean + reject_reason
    assert len(SOLUTION_SCHEMA) == (40 + 3 + 1 + len(OPTICS_FIELDS) + len(PHYSIOLOGY_FIELDS) + len(SAMPLING_FIELDS) + 2)
    for f in ("dataset_split", "cell_type", "partition_date", "combo_key", "verified"):
        assert f in SOLUTION_SCHEMA.names  # particionado y puerta intactos
