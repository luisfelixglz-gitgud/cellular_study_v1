"""Tests de scripts/confirm_truncation.py.

Lo que se protege: el umbral de la prueba de signos se calcula para la n real,
y el script se niega a medir si los dos lotes no comparten contrato.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from scripts import confirm_truncation as ct

CONTRATO = {
    "model_id": "google/cellgemma-e4b",
    "dataset": "k562",
    "temperature": 0.7,
    "max_new_tokens": 8192,
    "max_genes": 1000,
    "cell_idx": 0,
    "stop_on_density": True,
}


def escribir(run_dir: Path, dianas, *, precision="bf16", contrato=None) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    for t in dianas:
        (run_dir / f"{t}.json").write_text(
            json.dumps({"target": t, "precision": precision, "contract": dict(contrato or CONTRATO), "replicates": []}),
            encoding="utf-8",
        )
    return run_dir


def test_la_combinacion_esta_fijada_y_no_es_un_argumento():
    """Si el tope fuese configurable, se podria mover despues de ver numeros."""
    assert (ct.TOPE, ct.CONVENCION) == (400, "cero_por_lista")
    assert "--tope" not in Path(ct.__file__).read_text(encoding="utf-8")


@pytest.mark.parametrize(("n", "k"), [(61, 39), (57, 37), (36, 25), (25, 18), (12, 10)])
def test_umbral_de_signos_para_cada_n(n, k):
    assert ct.umbral_signos(n) == k


def test_el_umbral_baja_solo_si_caen_dianas():
    """Cuatro dianas sin frase bajaron n de 61 a 57: el umbral tiene que seguirlo."""
    assert ct.umbral_signos(57) < ct.umbral_signos(61)


def test_con_muy_pocas_dianas_no_hay_umbral_posible():
    assert ct.umbral_signos(4) is None


def test_p_de_signos_simetrica_y_exacta():
    n, k, p = ct.p_signos([1.0] * 10 + [-1.0] * 2)
    assert (n, k) == (12, 10)
    assert p == pytest.approx(0.0386, abs=5e-4)
    n2, k2, p2 = ct.p_signos([-1.0] * 10 + [1.0] * 2)
    assert (n2, k2, p2) == (12, 2, p)


def test_los_ceros_no_cuentan_como_aciertos_ni_como_fallos():
    n, k, _ = ct.p_signos([1.0, -1.0, 0.0, 0.0, 1.0])
    assert (n, k) == (3, 2)


def test_un_empate_total_no_rechaza_nada():
    _, _, p = ct.p_signos([1.0, -1.0, 1.0, -1.0])
    assert p == 1.0


def test_se_niega_si_los_contratos_diferen(tmp_path, capsys):
    ref = escribir(tmp_path / "ref", ["PGAM1"])
    nuevo = escribir(tmp_path / "nuevo", ["CYCS"], contrato={**CONTRATO, "cell_idx": 3})
    verdad = tmp_path / "verdad.h5ad"
    verdad.write_bytes(b"no se llega a leer")
    codigo = ct.main(["--run-dir", str(nuevo), "--referencia", str(ref), "--truth-bulk", str(verdad)])
    assert codigo == ct.EXIT_DIFF
    assert "cell_idx" in capsys.readouterr().out


def test_se_niega_si_el_lote_nuevo_mezcla_precisiones(tmp_path):
    ref = escribir(tmp_path / "ref", ["PGAM1"])
    nuevo = escribir(tmp_path / "nuevo", ["CYCS"], precision="bf16")
    escribir(nuevo, ["MED19"], precision="nf4")
    verdad = tmp_path / "verdad.h5ad"
    verdad.write_bytes(b"no se llega a leer")
    assert ct.main(["--run-dir", str(nuevo), "--referencia", str(ref), "--truth-bulk", str(verdad)]) == ct.EXIT_MIXED


def test_falta_la_verdad_y_para_antes_de_cargar_nada(tmp_path):
    ref = escribir(tmp_path / "ref", ["PGAM1"])
    nuevo = escribir(tmp_path / "nuevo", ["CYCS"])
    codigo = ct.main(["--run-dir", str(nuevo), "--referencia", str(ref), "--truth-bulk", str(tmp_path / "no.h5ad")])
    assert codigo == ct.EXIT_ENV


# --- cada replica con el control de SU celula -----------------------------------


class _Bulk:
    delta = {"CYCS": None}

    @staticmethod
    def as_mapping(_target):
        return {"A": {"delta": 1.0}, "B": {"delta": -1.0}, "C": {"delta": 0.5}, "D": {"delta": 2.0}}


class _Ctrl:
    def __init__(self, nombre):
        self.nombre = nombre
        self.genes = ("A", "B", "C", "D")


def test_margenes_re_decodifica_cada_replica_con_su_propia_celula(tmp_path, monkeypatch):
    run_dir = tmp_path / "lote"
    run_dir.mkdir()
    (run_dir / "CYCS.json").write_text(
        json.dumps(
            {
                "target": "CYCS",
                "replicates": [
                    {"stats": {"usable": True}, "text": "+A -B", "cell_idx": 0},
                    {"stats": {"usable": True}, "text": "+A -B", "cell_idx": 2},
                    {"stats": {"usable": False}, "text": "+A -B", "cell_idx": 1},
                ],
            }
        ),
        encoding="utf-8",
    )
    vistos = []
    monkeypatch.setattr(
        ct.ts,
        "delta_con",
        lambda up, down, control, dec, conv: (vistos.append(control.nombre), np.array([0.0, 2.0, 1.0, 3.0]))[1],
    )
    controles = {0: _Ctrl("c0"), 2: _Ctrl("c2")}
    shifts = {0: np.array([0.0, 1.0, 2.0, 0.5]), 2: np.array([0.0, 3.0, 1.0, 2.0])}
    ct.margenes(run_dir, _Bulk(), controles, object(), shifts, {"A": 0, "B": 1, "C": 2, "D": 3})
    assert vistos == ["c0", "c2"]
