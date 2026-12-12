"""R12: sobre que se mide el SNR segun el tipo de jugada.

En una perturbacion SIMPLE el residual r = delta(AB) - [delta(A)+delta(B)] es cero
por construccion, porque no hay combo que restar (`game_backend/adapter_v2.py`
pone `combo_k = add_k`). Medir el SNR sobre ese residual da 0/0 -> 0 para todos
los genes, y la fila se rechaza siempre por "snr_bajo", con el modelo funcionando
bien. La cantidad con dispersion real en ese caso es el propio delta.
"""

from __future__ import annotations

from uuid import uuid4

import numpy as np

from biolab.contracts import (
    CellContext,
    OpticalParams,
    Perturbation,
    PerturbMode,
    PlayerAction,
)
from biolab.inference import SyntheticSmokeSampler
from game_backend.adapter_v2 import _delta_combo, residuals_from_legacy, resolve_turn_v2


def _act(perts, **kw):
    return PlayerAction(
        session_id=uuid4(),
        player_id="p",
        turn=1,
        rng_seed=5,
        client_version="t",
        context=CellContext(cell_type="CL:0000057", baseline_id="HEK293T"),
        perturbations=perts,
        horizon_steps=8,
        n_samples=8,
        **kw,
    )


def _opto(power=10.0):
    return Perturbation(
        gene_symbol="NFKB1",
        mode=PerturbMode.OPTOGENETIC,
        optics=OpticalParams(
            opsin="chr2_h134r",
            wavelength_nm=470.0,
            power_mw=power,
            pulse_hz=20.0,
            duty_cycle=0.25,
            tissue_depth_mm=0.5,
        ),
    )


def _drug(i=0.6):
    return Perturbation(gene_symbol="MTOR", mode=PerturbMode.LIGAND, chembl_id="CHEMBL1431", intensity=i)


def _smoke():
    return SyntheticSmokeSampler(_delta_combo)


def test_la_perturbacion_simple_tiene_residual_cero_y_aun_asi_snr_medible():
    """La regresion de R12. Las dos cosas a la vez, porque una sin la otra no
    distingue el arreglo del fallo: el residual sigue siendo exactamente cero
    (seria un error inventarle uno) y el SNR deja de ser cero."""
    rows, _, _ = residuals_from_legacy(_act([_opto()]), sampler=_smoke())
    assert rows
    assert all(g.residual == 0.0 for g in rows)
    assert all(g.robust_z == 0.0 for g in rows)
    assert float(np.median([g.snr for g in rows])) > 0.0


def test_el_combo_sigue_midiendo_el_snr_sobre_el_residual():
    rows, _, _ = residuals_from_legacy(_act([_opto(), _drug()]), sampler=_smoke())
    assert any(g.residual != 0.0 for g in rows)
    assert float(np.median([g.snr for g in rows])) > 0.0


def test_snr_basis_dice_sobre_que_se_midio():
    """Sin este campo las dos clases de SNR se agregarian juntas en el analisis,
    que es comparar una dispersion de residuales con una de deltas."""
    simple, _ = resolve_turn_v2(_act([_opto()]), sampler=_smoke())
    combo, _ = resolve_turn_v2(_act([_opto(), _drug()]), sampler=_smoke())
    assert simple.sampling.snr_basis == "delta_simple"
    assert combo.sampling.snr_basis == "residual_combo"


def test_el_camino_aproximado_no_cambia(monkeypatch):
    """El surrogate es determinista: no hay dispersion real que medir, asi que su
    SNR sigue derivandose de |z| y no se toca. Con z=0 sale el suelo 1.0, que no
    pasa la puerta de 2.0, y eso es lo correcto.

    Las dos variables se fijan aqui a proposito: la CI corre toda la suite con
    SYNTHETIC_SMOKE_TEST=1, y entonces build_sampler devuelve el camino
    synthetic_smoke, no el aproximado. Un test que dependa del entorno ambiente
    mide una cosa en local y otra en la CI."""
    monkeypatch.setenv("SYNTHETIC_SMOKE_TEST", "0")
    monkeypatch.setenv("INFERENCE_BACKEND", "surrogate")
    sim, _ = resolve_turn_v2(_act([_opto()]))
    assert sim.sampling.snr_provenance == "approximated"
    assert sim.sampling.snr_median == 1.0


# ------------------------------- R15: SNR fabricado para los genes no nombrados
def test_un_gen_sin_dispersion_no_entra_con_el_tope_del_estimador(monkeypatch):
    """El fallo que convertia R12 en algo peor que el rechazo: en `delta_simple`
    el modelo no nombra la mayoria de los genes, esos reciben el MISMO delta en
    todas las replicas (la linea base del dataset), y `replicate_snr` los acotaba
    en 100. Resultado: `snr_median` al tope del estimador con datos sin ninguna
    medida de dispersion, y la fila pasaba la puerta de 2.0 con procedencia real.

    Ahora esos genes tienen SNR indefinido y no forman fila, asi que no entran ni
    en el top-K ni en la mediana.

    El sampler de humo no sirve para reproducirlo: mueve la semilla un epsilon,
    asi que su sd es diminuta pero NO cero y el 100 que da es el tope legitimo
    del estimador. El caso que importa es sd exactamente cero, que se fuerza
    aqui sustituyendo el estimador.
    """
    import game_backend.adapter_v2 as av
    from biolab.inference import replicate_snr as real_snr

    base, _, _ = residuals_from_legacy(_act([_opto()]), sampler=_smoke())

    def half_undefined(matrix):
        out = np.asarray(real_snr(matrix), dtype=float).copy()
        out[::2] = np.nan  # un gen de cada dos, sin dispersion
        return out

    monkeypatch.setattr(av, "replicate_snr", half_undefined)
    rows, _, _ = residuals_from_legacy(_act([_opto()]), sampler=_smoke())
    assert rows
    assert all(np.isfinite(g.snr) for g in rows)
    assert len(rows) < len(base)


def test_en_simple_el_top_k_se_ordena_por_magnitud_del_delta_no_por_z():
    """Con el residual cero por construccion, `robust_z` es cero para todos y
    ordenar por el devolvia los primeros genes del vocabulario en su orden de
    entrada, no los de mayor efecto."""
    rows, _, _ = residuals_from_legacy(_act([_opto()]), sampler=_smoke())
    magnitudes = [abs(g.delta_combo) for g in rows]
    assert magnitudes == sorted(magnitudes, reverse=True)
