"""Consistencia entre replicas (scripts/replicate_consistency.py)."""

from __future__ import annotations

import importlib.util
import json
import sys
import types

import numpy as np
import pytest

from biolab.config import REPO_ROOT

_spec = importlib.util.spec_from_file_location(
    "replicate_consistency", REPO_ROOT / "scripts" / "replicate_consistency.py"
)
rc = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = rc
_spec.loader.exec_module(rc)


def _run(tmp_path, dianas: dict[str, list[str]], usable=True):
    run = tmp_path / "run"
    run.mkdir(parents=True, exist_ok=True)
    for target, textos in dianas.items():
        (run / f"{target}.json").write_text(
            json.dumps(
                {
                    "target": target,
                    "replicates": [{"text": t, "stats": {"usable": usable}} for t in textos],
                }
            ),
            encoding="utf-8",
        )
    return run


def test_solo_entran_replicas_aprovechables_y_con_prefijo(tmp_path):
    run = _run(tmp_path, {"MYC": ["+A -B", "+A +C"]})
    assert rc.read_replicates(run) == {"MYC": ["+A -B", "+A +C"]}
    # Una replica marcada no aprovechable no entra, aunque tenga texto.
    assert rc.read_replicates(_run(tmp_path / "otro", {"MYC": ["+A -B"]}, usable=False)) == {}


def test_una_diana_sin_ninguna_replica_con_prefijo_desaparece(tmp_path):
    run = _run(tmp_path, {"MYC": ["", "   "]})
    assert rc.read_replicates(run) == {}


def test_la_separacion_es_intra_menos_inter_y_none_si_falta_un_lado():
    intra = {m: {"median": 0.8} for m in rc.METRICAS}
    inter = {m: {"median": 0.5} for m in rc.METRICAS}
    sep = rc.separacion(intra, inter)
    assert all(v == pytest.approx(0.3) for v in sep.values())
    inter["jaccard_topk"] = {"median": None}
    assert rc.separacion(intra, inter)["jaccard_topk"] is None


def test_el_resumen_no_inventa_ceros():
    out = rc.resumen([{m: None for m in rc.METRICAS}])
    assert out["n_pares"] == 1
    for m in rc.METRICAS:
        assert out[m] == {"n": 0, "median": None, "iqr": None}


def test_las_metricas_de_una_pareja_identica_son_el_acuerdo_maximo():
    a = {
        "up": ["A", "B"],
        "down": ["C"],
        "signs": {"A": 1, "B": 1, "C": -1},
        "weights": {"A": 2.0, "B": 1.0, "C": -1.0},
        "lfc": np.array([1.0, 2.0, -1.0]),
    }
    fila = rc.pair_metrics(a, a)
    assert fila["sign_agreement"] == 1.0
    assert fila["jaccard_topk"] == 1.0
    assert fila["rank_spearman"] == pytest.approx(1.0)
    assert fila["lfc_spearman"] == pytest.approx(1.0)


def test_sin_decoder_la_metrica_del_lfc_queda_en_none():
    a = {"up": ["A"], "down": [], "signs": {"A": 1}, "weights": {"A": 1.0}, "lfc": None}
    b = {"up": ["A"], "down": [], "signs": {"A": 1}, "weights": {"A": 1.0}, "lfc": None}
    assert rc.pair_metrics(a, b)["lfc_spearman"] is None


def test_main_separa_senal_de_ruido_con_dianas_distintas(tmp_path, monkeypatch):
    """Caso construido: dos dianas, cada una con tres replicas parecidas entre
    si y distintas de la otra. La separacion tiene que salir positiva."""
    from biolab import cellgemma as cg

    monkeypatch.setattr(cg, "load_hub_json", lambda *a, **k: {"k562": {"genes": ["A", "B", "C", "D", "E", "F"]}})
    run = _run(
        tmp_path,
        {
            "MYC": ["+A +B -C", "+A +B -C", "+A -C +B"],
            "TP53": ["-D -E +F", "-D -E +F", "-E -D +F"],
        },
    )
    out = tmp_path / "informe.json"
    assert rc.main(["--run-dir", str(run), "--no-decoder", "--out", str(out)]) == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["con_decoder"] is False
    assert report["intra_diana"]["n_pares"] == 6  # 3 parejas por diana
    assert report["inter_diana"]["n_pares"] == 9
    assert report["separacion_intra_menos_inter"]["jaccard_topk"] > 0
    # Con dianas que no comparten ni un gen, las metricas que se calculan SOBRE
    # los genes compartidos no estan definidas entre ellas: None, no un numero
    # sacado de una interseccion vacia. Jaccard si, porque mide el solape mismo.
    for m in ("sign_agreement", "rank_spearman"):
        assert report["inter_diana"][m]["median"] is None
        assert report["separacion_intra_menos_inter"][m] is None
    assert set(report["por_diana"]) == {"MYC", "TP53"}


def test_main_con_decoder_usa_el_prefijo_y_decodifica(tmp_path, monkeypatch):
    from biolab import cellgemma as cg

    genes = ["A", "B", "C"]
    control = types.SimpleNamespace(dataset="k562", genes=tuple(genes), ctrl_expr=np.zeros(3), baseline=np.zeros(3))
    vistos: list[str] = []

    def decode(texto, ctrl, dec):
        vistos.append(texto)
        return types.SimpleNamespace(lfc=np.array([1.0, 0.0, -1.0]))

    monkeypatch.setattr(cg, "load_hub_json", lambda *a, **k: {"k562": {"genes": genes}})
    monkeypatch.setattr(cg, "load_decoder", lambda *a, **k: (object(), dict.fromkeys(genes, 0.0)))
    monkeypatch.setattr(cg, "load_control_cell", lambda *a, **k: control)
    monkeypatch.setattr(cg, "decode_lfc", decode)

    run = _run(tmp_path, {"MYC": ["+A -C", "+A -C"]})
    out = tmp_path / "informe.json"
    assert rc.main(["--run-dir", str(run), "--out", str(out)]) == 0
    assert vistos == ["+A -C", "+A -C"]
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["con_decoder"] is True
    assert report["intra_diana"]["lfc_spearman"]["median"] == pytest.approx(1.0)


def test_main_sin_replicas_falla_sin_escribir_informe(tmp_path):
    run = _run(tmp_path, {"MYC": [""]})
    out = tmp_path / "informe.json"
    assert rc.main(["--run-dir", str(run), "--out", str(out)]) == rc.EXIT_ENV
    assert not out.exists()


def test_el_muestreo_de_parejas_entre_dianas_es_reproducible(tmp_path, monkeypatch):
    from biolab import cellgemma as cg

    monkeypatch.setattr(cg, "load_hub_json", lambda *a, **k: {"k562": {"genes": list("ABCDEF")}})
    run = _run(tmp_path, {f"G{i}": ["+A -B", "+B -A"] for i in range(5)})
    informes = []
    for i in range(2):
        out = tmp_path / f"i{i}.json"
        assert rc.main(["--run-dir", str(run), "--no-decoder", "--max-inter-pairs", "7", "--out", str(out)]) == 0
        informes.append(json.loads(out.read_text(encoding="utf-8")))
    assert informes[0]["inter_pares_muestreados"] == 7
    assert informes[0]["inter_diana"] == informes[1]["inter_diana"]
