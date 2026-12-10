"""biolab/analytics.py: lee solo ciencia, filtra limpieza y version, no inventa
valores, FDR sobre la familia real y figuras headless."""

from __future__ import annotations

import copy
import logging
from uuid import uuid4

import matplotlib
import numpy as np
import pytest

from biolab import analytics
from biolab.analytics import AnalyticsConfigError, bh_fdr, generate_statistical_report, load_solutions
from biolab.dataset import DATASET_VERSION, build_row, write_solutions


@pytest.fixture
def env(monkeypatch, tmp_path):
    monkeypatch.setenv("SYNTHETIC_SMOKE_TEST", "1")
    monkeypatch.setenv("BIOLAB_PLAYER_SALT", "t")
    monkeypatch.setenv("BIOLAB_DATASET_DIR", str(tmp_path / "data" / "solutions"))
    monkeypatch.setenv("BIOLAB_PLAYTEST_DATASET_DIR", str(tmp_path / "data" / "playtest"))
    return tmp_path


@pytest.fixture(scope="module")
def base_row():
    """Una fila real del pipeline (smoke). Los tests solo varian columnas."""
    mp = pytest.MonkeyPatch()
    mp.setenv("SYNTHETIC_SMOKE_TEST", "1")
    mp.setenv("BIOLAB_PLAYER_SALT", "t")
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
    row = build_row(a, st, enc, outcome_label="solved", reward=1.0, verified=True)
    mp.undo()
    return row


def _rows(base, n, *, clean, cell_type="CL:0000057", backend="cellgemma", snr=None, epi=None, **kw):
    rng = np.random.default_rng(len(cell_type) + n + int(clean))
    out = []
    for i in range(n):
        r = copy.deepcopy(base)
        r.update(
            action_id=str(uuid4()),
            is_clean=clean,
            reject_reason=None if clean else "snr_bajo",
            cell_type=cell_type,
            inference_backend=backend,
            snr_median=float(snr[i] if snr is not None else rng.uniform(2.0, 6.0)),
            epistasis_index=float(epi[i] if epi is not None else rng.uniform(0.0, 0.9)),
            **kw,
        )
        out.append(r)
    return out


# ------------------------------------------------------------------ BH-FDR
def test_bh_fdr_coincide_con_la_referencia():
    p = np.array([0.01, 0.04, 0.03, 0.20])
    # referencia a mano: sorted 0.01,0.03,0.04,0.20 -> 0.04,0.0533,0.0533,0.20
    assert bh_fdr(p) == pytest.approx([0.04, 0.0533333, 0.0533333, 0.20], rel=1e-5)
    assert bh_fdr(np.array([])).size == 0


# --------------------------------------------------------------- aislamiento
def test_lee_solo_ciencia_nunca_playtest(env, base_row):
    write_solutions(_rows(base_row, 3, clean=True), filter_clean=False)
    pt = _rows(base_row, 4, clean=False, client_origin="playtest")
    write_solutions(pt, env / "data" / "playtest", filter_clean=False)
    df = load_solutions()
    assert len(df) == 3
    assert set(df["client_origin"]) == {"science"}


def test_rechaza_un_root_que_contiene_playtest(env):
    with pytest.raises(AnalyticsConfigError):
        load_solutions(env / "data")  # data/ entero incluye data/playtest


def test_filtra_por_la_version_vigente(env, base_row):
    write_solutions(_rows(base_row, 3, clean=True), filter_clean=False)
    write_solutions(_rows(base_row, 5, clean=True, dataset_version="2.1.0"), filter_clean=False)
    rep = generate_statistical_report(output_dir=env / "rep")
    assert rep["dataset_version"] == DATASET_VERSION
    assert rep["n_total_version"] == 3
    assert generate_statistical_report(output_dir=env / "rep", dataset_version="9.9.9")["status"] == (
        "no_matching_dataset_version"
    )


# ------------------------------------------------------------ limpieza
def test_sin_filas_limpias_no_analiza_en_silencio(env, base_row):
    write_solutions(_rows(base_row, 4, clean=False), filter_clean=False)
    rep = generate_statistical_report(output_dir=env / "rep")
    assert rep["status"] == "no_clean_rows"
    assert rep["reject_reasons"] == {"snr_bajo": 4}
    assert rep["figures"] == []


def test_con_include_unclean_avisa_en_resultado_log_y_figura(env, base_row, caplog):
    write_solutions(_rows(base_row, 4, clean=False), filter_clean=False)
    with caplog.at_level(logging.WARNING, logger="biolab.analytics"):
        rep = generate_statistical_report(output_dir=env / "rep", include_unclean=True)
    assert rep["status"] == "ok" and rep["operating_on_unclean"] is True
    assert analytics.UNCLEAN_WARNING in rep["warnings"]
    assert analytics.UNCLEAN_WARNING in caplog.text
    assert rep["figures"], "debe haber figuras"


# ------------------------------------------------------- sin valores inventados
def test_vacio_devuelve_none_no_ceros(env):
    rep = generate_statistical_report(output_dir=env / "rep")
    assert rep["status"] == "empty_dataset"
    assert "snr" not in rep


def test_spearman_con_variable_constante_no_inventa_rho(env, base_row):
    rows = _rows(base_row, 6, clean=True, atp_final=0.5)  # atp constante
    write_solutions(rows, filter_clean=False)
    rep = generate_statistical_report(output_dir=env / "rep")
    assert not [t for t in rep["tests"] if t["variable"] == "atp_final~epistasis_index"]


# --------------------------------------------------- criterio Go/No-Go del piloto
def test_snr_del_piloto_se_mide_antes_de_la_puerta(env, base_row):
    """Entre las limpias la tasa seria 100 % por construccion: se mide sobre
    todas las filas cellgemma, limpias o no."""
    write_solutions(_rows(base_row, 2, clean=True, snr=[3.0, 4.0]), filter_clean=False)
    write_solutions(_rows(base_row, 2, clean=False, snr=[1.0, 1.5]), filter_clean=False)
    write_solutions(_rows(base_row, 3, clean=False, backend="surrogate", snr=[99.0] * 3), filter_clean=False)
    rep = generate_statistical_report(output_dir=env / "rep")
    assert rep["pilot_snr"]["n"] == 4
    assert rep["pilot_snr"]["pass_rate"] == pytest.approx(0.5)
    assert rep["pilot_snr"]["median"] == pytest.approx(2.25)


# -------------------------------------------------------------- FDR familia
def test_fdr_sobre_la_familia_real(env, base_row):
    a = _rows(base_row, 8, clean=True, cell_type="A549", epi=np.linspace(0.0, 0.2, 8))
    b = _rows(base_row, 8, clean=True, cell_type="HeLa", epi=np.linspace(0.6, 0.9, 8))
    c = _rows(base_row, 8, clean=True, cell_type="K562", epi=np.linspace(0.05, 0.25, 8))
    write_solutions(a + b + c, filter_clean=False)
    rep = generate_statistical_report(output_dir=env / "rep")
    mwu = [t for t in rep["tests"] if t["test"] == "mannwhitneyu"]
    assert len(mwu) == 3  # 3 pares de linajes
    fam = rep["tests"][0]["family_size"]
    assert fam == len([t for t in rep["tests"] if t["p"] is not None]) and fam >= 3
    for t in rep["tests"]:
        assert t["q_fdr"] >= t["p"]


# ---------------------------------------------------------------- figuras
def test_figuras_en_modo_agg(env, base_row):
    write_solutions(_rows(base_row, 6, clean=True), filter_clean=False)
    rep = generate_statistical_report(output_dir=env / "rep")
    assert matplotlib.get_backend().lower() == "agg"
    names = {p.rsplit("/", 1)[-1].rsplit("\\", 1)[-1] for p in rep["figures"]}
    assert "snr_distribution.png" in names
    for p in rep["figures"]:
        with open(p, "rb") as fh:
            assert fh.read(8) == b"\x89PNG\r\n\x1a\n"
