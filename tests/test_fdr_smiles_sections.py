"""Blinda los `q_BH` de `RISK §30` y el criterio de familia que los produce."""

from __future__ import annotations

import math

import pytest

from scripts.fdr_smiles_sections import ALPHA, FAMILIAS, YA_CORREGIDOS, corregir


@pytest.fixture(scope="module")
def resultado() -> dict:
    return corregir()


def _q(resultado: dict, familia: str, hipotesis: str) -> float:
    for prueba in resultado[familia]["pruebas"]:
        if prueba["hipotesis"] == hipotesis:
            return prueba["q_bh"]
    raise AssertionError(f"hipotesis ausente: {familia} / {hipotesis}")


def test_familias_separadas_por_precision() -> None:
    """Invariante del proyecto: bf16 y NF4 nunca comparten familia (RISK §5.1)."""
    precisiones = {nombre: bloque[1] for nombre, bloque in FAMILIAS.items()}
    assert precisiones["s28_bf16"] == "bf16"
    assert precisiones["s28_nf4"] == "NF4"
    assert precisiones["s29_bf16"] == "bf16"
    assert precisiones["s29_nf4"] == "NF4"
    # La familia cruzada es de contrastes ENTRE precisiones, no de una precision.
    assert precisiones["s29_cross"] == "NF4-vs-bf16"


def test_tamanos_de_familia(resultado: dict) -> None:
    assert resultado["s28_bf16"]["m"] == 5
    assert resultado["s28_nf4"]["m"] == 5
    assert resultado["s29_bf16"]["m"] == 4
    assert resultado["s29_nf4"]["m"] == 4
    assert resultado["s29_cross"]["m"] == 2


@pytest.mark.parametrize(
    ("familia", "hipotesis", "q_esperado"),
    [
        ("s28_bf16", "3c canonical vs original", 0.0100),
        ("s28_bf16", "3c canonical vs mean-shift", 0.0245),
        ("s28_bf16", "1c canonical vs original", 0.6250),
        ("s28_bf16", "3c randomized vs original", 0.0455),
        ("s28_bf16", "1c randomized vs original", 0.080625),
        ("s28_nf4", "3c canonical vs original", 0.0100),
        ("s28_nf4", "3c canonical vs mean-shift", 0.0228333333),
        ("s28_nf4", "1c canonical vs original", 0.4922),
        ("s28_nf4", "3c randomized vs original", 0.0228333333),
        ("s28_nf4", "1c randomized vs original", 0.24175),
        ("s29_cross", "1c NF4 vs bf16 (exactitud)", 0.0745),
        ("s29_cross", "3c NF4 vs bf16 (exactitud)", 2.84e-6),
    ],
)
def test_q_valores(resultado: dict, familia: str, hipotesis: str, q_esperado: float) -> None:
    assert math.isclose(_q(resultado, familia, hipotesis), q_esperado, rel_tol=1e-6)


def test_ningun_veredicto_cambia_en_s29(resultado: dict) -> None:
    """Las cuatro pruebas de cada precision de §29 siguen significativas tras corregir."""
    for familia in ("s29_bf16", "s29_nf4"):
        for prueba in resultado[familia]["pruebas"]:
            assert prueba["significativa"], (familia, prueba["hipotesis"], prueba["q_bh"])
            assert prueba["q_bh"] < 1e-5


def test_randomized_bf16_queda_dentro_por_poco(resultado: dict) -> None:
    """El unico `q` que roza el umbral: 0.0455 < 0.05 con alpha = 0.05."""
    q = _q(resultado, "s28_bf16", "3c randomized vs original")
    assert q < ALPHA
    assert q > 0.04


def test_jaccard_excluido_del_calculo(resultado: dict) -> None:
    """Los dos jaccard de §29 ya son q: no se vuelven a corregir."""
    assert set(YA_CORREGIDOS) == {
        "§29 jaccard inter vs intra_bf16",
        "§29 jaccard inter vs intra_nf4",
    }
    hipotesis = {p["hipotesis"] for bloque in FAMILIAS.values() for p in [{"hipotesis": h} for h, _ in bloque[2]]}
    assert not any("jaccard" in h for h in hipotesis)
    assert resultado["_excluidas"]["valores"]["§29 jaccard inter vs intra_nf4"] == 0.0659


def test_q_nunca_menor_que_p(resultado: dict) -> None:
    for nombre, bloque in resultado.items():
        if nombre.startswith("_"):
            continue
        for prueba in bloque["pruebas"]:
            assert prueba["q_bh"] >= prueba["p"] - 1e-15, (nombre, prueba)
