"""Tests del motor de fotobiologia. Comprueban ORDENES DE MAGNITUD y
MONOTONIAS, no valores exactos: las constantes son de orden correcto, no un
ajuste, y fijar decimales convertiria cada recalibracion en 40 tests rotos.
"""

from uuid import uuid4

import numpy as np
import pytest

from biolab.contracts import (
    CellContext,
    OpticalParams,
    Perturbation,
    PerturbMode,
    PlayerAction,
)
from biolab.photobiology import (
    DT,
    OPSINS,
    action_spectrum,
    bioluminescent_emission,
    effective_irradiance,
    mu_effective,
    photon_flux,
    simulate_chr2,
    solve_photobiology,
)


# ------------------------------------------------------------- transporte
def test_el_rojo_penetra_mas_que_el_azul():
    assert mu_effective(625) < mu_effective(580) < mu_effective(470)


def test_penetracion_1_e_en_rango_fisiologico():
    """1/mu_eff debe caer en decimas de mm (azul) a ~2 mm (rojo) en corteza."""
    assert 0.4 < 1.0 / mu_effective(470) < 0.9
    assert 1.2 < 1.0 / mu_effective(625) < 3.0


def test_beer_lambert_decae_monotono_y_exponencial():
    zs = np.linspace(0.1, 3.0, 20)
    i = np.array([effective_irradiance(10.0, 470, z) for z in zs])
    assert np.all(np.diff(i) < 0)
    # sin la caida geometrica debe ser exponencial pura: log lineal en z
    i_pure = np.array([effective_irradiance(10.0, 470, z, include_geometric_spread=False) for z in zs])
    slope = np.polyfit(zs, np.log(i_pure), 1)[0]
    assert slope == pytest.approx(-mu_effective(470), rel=1e-6)


def test_la_divergencia_geometrica_reduce_la_irradiancia():
    con = effective_irradiance(10.0, 470, 1.0, include_geometric_spread=True)
    sin = effective_irradiance(10.0, 470, 1.0, include_geometric_spread=False)
    assert con < sin


def test_potencia_cero_da_irradiancia_cero():
    assert effective_irradiance(0.0, 470, 0.5) == 0.0
    assert photon_flux(0.0, 470) == 0.0


def test_flujo_fotonico_orden_correcto():
    """1 mW/mm^2 a 470 nm son ~2.4e15 fotones/(s*mm^2)."""
    assert 1e15 < photon_flux(1.0, 470) < 5e15


# ------------------------------------------------------------ espectro
def test_espectro_de_accion_separa_opsinas():
    chr2, chrim = OPSINS["chr2_h134r"], OPSINS["chrimson"]
    assert action_spectrum(470, chr2) > 0.95
    assert action_spectrum(625, chr2) < 0.05  # azul-opsina es ciega al rojo
    assert action_spectrum(625, chrim) > 0.95
    assert action_spectrum(470, chrim) < 0.05


def test_625_sobre_chr2_apenas_abre_el_canal():
    bien = simulate_chr2(5.0, 470, 0, 1.0, duration_s=0.1)
    mal = simulate_chr2(5.0, 625, 0, 1.0, duration_s=0.1)
    assert mal.peak_open_fraction < 0.05 * bien.peak_open_fraction


# ------------------------------------------------------------ cinetica 3 estados
def test_paso_de_integracion_es_0_1_ms():
    assert DT == pytest.approx(1e-4)
    assert simulate_chr2(1.0, 470, 0, 1.0, duration_s=0.5).n_steps == 5000


def test_conservacion_de_probabilidad():
    r = simulate_chr2(10.0, 470, 50, 0.3, duration_s=0.5)
    assert 0.0 <= r.peak_open_fraction <= 1.0
    assert 0.0 <= r.mean_desensitized_fraction <= 1.0


def test_meseta_entre_el_20_y_el_45_por_ciento_del_pico():
    """Firma del fotocorriente de ChR2. Si esto se rompe, k_desens/k_recover
    se ha desajustado y el empuje sostenido deja de ser realista."""
    r = simulate_chr2(1.0, 470, 0, 1.0, duration_s=1.0)
    ratio = abs(r.steady_current_pa / r.peak_current_pa)
    assert 0.20 < ratio < 0.45


def test_duty_cycle_bajo_protege_de_la_desensibilizacion():
    """La mecanica central del juego: el mismo estimulo troceado desensibiliza
    menos. Si esto deja de cumplirse, pulse_hz y duty_cycle son decorativos."""
    desens = [
        simulate_chr2(1.0, 470, 20, d, duration_s=1.0).mean_desensitized_fraction for d in (0.02, 0.05, 0.25, 0.75, 1.0)
    ]
    assert desens == sorted(desens)
    assert desens[0] < 0.5 * desens[-1]


def test_dosis_respuesta_monotona_y_saturante():
    """La saturacion es la fuente FISICA de epistasis con farmacos: dos efectos
    que se suman en el papel no se suman en la membrana."""
    drives = [
        simulate_chr2(i, 470, 0, 1.0, duration_s=0.1).activation_drive for i in (0.001, 0.01, 0.1, 1.0, 10.0, 100.0)
    ]
    assert drives == sorted(drives)
    assert drives[-1] - drives[-2] < 0.1 * (drives[2] - drives[1])  # satura


def test_el_empuje_no_depende_de_la_duracion():
    """activation_drive es densidad de carga: alargar la ventana no debe inflar
    la dosis (el bug que lo dejaba en 0.998 para todo protocolo)."""
    d = [simulate_chr2(1.0, 470, 20, 0.25, duration_s=t).activation_drive for t in (0.2, 0.5, 1.0, 2.0)]
    assert max(d) - min(d) < 0.08


def test_corriente_cationica_es_entrante_y_despolariza():
    r = simulate_chr2(1.0, 470, 0, 1.0, duration_s=0.1)
    assert r.peak_current_pa < 0  # entrante
    assert r.peak_depolarization_mv > 0
    assert not r.is_hyperpolarizing


def test_opsina_inhibitoria_hiperpolariza():
    r = simulate_chr2(5.0, 580, 0, 1.0, duration_s=0.2, opsin_name="nphr_580")
    assert r.is_hyperpolarizing
    assert r.peak_depolarization_mv < 0
    assert r.peak_current_pa > 0  # saliente


def test_irradiancia_nula_no_abre_nada():
    r = simulate_chr2(0.0, 470, 20, 0.5, duration_s=0.2)
    assert r.peak_open_fraction == pytest.approx(0.0, abs=1e-12)
    assert r.peak_current_pa == pytest.approx(0.0, abs=1e-9)
    assert r.phototoxicity_index == pytest.approx(0.0, abs=1e-9)


def test_duty_cero_no_entrega_luz():
    assert simulate_chr2(10.0, 470, 0, 0.0, duration_s=0.2).peak_open_fraction == pytest.approx(0.0, abs=1e-12)


def test_determinismo_bit_a_bit():
    a = simulate_chr2(1.0, 470, 20, 0.25, duration_s=0.5)
    b = simulate_chr2(1.0, 470, 20, 0.25, duration_s=0.5)
    assert a == b


def test_opsina_desconocida_falla_fuerte():
    with pytest.raises(KeyError):
        simulate_chr2(1.0, 470, 0, 1.0, opsin_name="no_existe")


# ------------------------------------------------------------ fototoxicidad
def test_fototoxicidad_crece_con_dosis_y_con_el_azul():
    baja = simulate_chr2(1.0, 470, 0, 1.0, duration_s=0.1).phototoxicity_index
    alta = simulate_chr2(100.0, 470, 0, 1.0, duration_s=10.0).phototoxicity_index
    assert baja < alta <= 1.0
    azul = simulate_chr2(50.0, 470, 0, 1.0, duration_s=5.0).phototoxicity_index
    rojo = simulate_chr2(50.0, 625, 0, 1.0, duration_s=5.0, opsin_name="chrimson").phototoxicity_index
    assert rojo < azul


def test_carga_termica_positiva_y_pequena_a_potencia_usual():
    r = simulate_chr2(10.0, 470, 0, 1.0, duration_s=1.0)
    assert 0.0 < r.thermal_delta_k < 5.0


# ------------------------------------------------- mecano-bioluminiscencia
def test_sin_estres_no_hay_emision():
    e = bioluminescent_emission(0.0, 500.0)
    assert e.photons_per_cell_s == 0.0 and not e.activates_opsin


def test_sin_luciferina_no_hay_emision():
    assert bioluminescent_emission(50.0, 0.0).photons_per_cell_s == 0.0


def test_compuerta_mecanica_es_sigmoide_creciente():
    fr = [bioluminescent_emission(t, 500.0).mechano_open_fraction for t in (0, 2, 5, 10, 20, 50, 100)]
    assert fr == sorted(fr)
    assert bioluminescent_emission(10.0, 500.0).mechano_open_fraction == pytest.approx(0.5, abs=0.02)


def test_saturacion_por_sustrato_michaelis_menten():
    e25 = bioluminescent_emission(50.0, 25.0)  # [Luc] = Km
    assert e25.substrate_saturation == pytest.approx(0.5, abs=0.01)


def test_la_emision_es_subumbral_con_parametros_realistas():
    """Resultado fisico que el diseno de juego debe asumir: con luciferasa real
    (1e6 fotones/s/celula) y densidad de emisor realista, la irradiancia local
    queda 3-4 ordenes por debajo de la media activacion de ChR2. El mecanismo
    exige amplificar; NO se maquillan las constantes para que funcione."""
    e = bioluminescent_emission(100.0, 1000.0)  # estres y sustrato saturantes
    assert not e.activates_opsin
    assert 2.5 < e.deficit_log10 < 5.0


def test_amplificando_el_emisor_si_activa():
    """Y con la ganancia que haria falta, activa: el modelo no esta roto, el
    mecanismo es el que necesita amplificacion."""
    e = bioluminescent_emission(100.0, 1000.0, vmax_photons_s=1e10, emitter_density_mm3=1e6)
    assert e.activates_opsin and e.deficit_log10 < 0


# ------------------------------------------------------------ fachada
def test_modalidad_mecano_ignora_el_laser():
    ro = solve_photobiology(
        modality="mechano_bioluminescent",
        wavelength_nm=470,
        power_mw=50,
        pulse_hz=0,
        duty_cycle=1.0,
        tissue_depth_mm=5.0,
        mechano_shear_stress=40,
        luciferin_conc=500,
    )
    assert ro.effective_irradiance_mw_mm2 == 0.0
    assert ro.wavelength_nm == 475.0
    assert any("power_mw ignorado" in w for w in ro.warnings)


def test_avisa_de_lambda_fuera_del_espectro():
    ro = solve_photobiology(
        modality="optogenetic",
        wavelength_nm=625,
        power_mw=10,
        pulse_hz=0,
        duty_cycle=1.0,
        tissue_depth_mm=0.2,
        opsin_name="chr2_h134r",
    )
    assert any("espectro de accion" in w for w in ro.warnings)


def test_avisa_de_azul_en_profundidad():
    ro = solve_photobiology(
        modality="optogenetic", wavelength_nm=470, power_mw=10, pulse_hz=0, duty_cycle=1.0, tissue_depth_mm=2.0
    )
    assert any("desplazamiento rojo" in w for w in ro.warnings)


def test_columnas_del_parquet_completas_y_estables():
    from biolab.photobiology import OPTICS_COLUMNS

    ro = solve_photobiology(
        modality="optogenetic", wavelength_nm=470, power_mw=10, pulse_hz=20, duty_cycle=0.25, tissue_depth_mm=0.5
    )
    cols = ro.to_columns()
    assert set(cols) == set(OPTICS_COLUMNS)
    assert cols["bl_photons_per_cell_s"] is None  # sin bioluminiscencia


# ------------------------------------------------- contrato: validacion
def _ctx():
    return CellContext(cell_type="CL:0000057", baseline_id="HEK293T")


def test_modo_optico_exige_optics():
    with pytest.raises(ValueError, match="requiere optics"):
        Perturbation(gene_symbol="FOS", mode=PerturbMode.OPTOGENETIC)


def test_optogenetic_exige_potencia():
    with pytest.raises(ValueError, match="power_mw"):
        Perturbation(gene_symbol="FOS", mode=PerturbMode.OPTOGENETIC, optics=OpticalParams(power_mw=0.0))


def test_mecano_exige_estres_y_luciferina():
    with pytest.raises(ValueError, match="luciferin_conc"):
        Perturbation(
            gene_symbol="FOS", mode=PerturbMode.MECHANO_BIOLUMINESCENT, optics=OpticalParams(luciferin_conc=100.0)
        )


def test_modo_no_optico_rechaza_optics():
    with pytest.raises(ValueError, match="no admite optics"):
        Perturbation(gene_symbol="FOS", mode=PerturbMode.AMPLIFY, optics=OpticalParams(power_mw=1.0))


def test_combo_key_distingue_protocolos_opticos():
    """Dos potencias distintas sobre el mismo gen son experimentos distintos.
    Si colapsaran en la misma clave irian al mismo split y el dataset tendria
    fuga entre train y test."""

    def mk(power):
        return PlayerAction(
            session_id=uuid4(),
            player_id="p",
            turn=1,
            context=_ctx(),
            rng_seed=1,
            client_version="t",
            perturbations=[
                Perturbation(gene_symbol="FOS", mode=PerturbMode.OPTOGENETIC, optics=OpticalParams(power_mw=power))
            ],
        )

    assert mk(5.0).combo_key() != mk(10.0).combo_key()
    assert mk(5.0).combo_key() == mk(5.0).combo_key()


def test_cache_key_cuantiza():
    a = OpticalParams(power_mw=10.01, wavelength_nm=470.1)
    b = OpticalParams(power_mw=10.03, wavelength_nm=471.0)
    assert a.cache_key() == b.cache_key()
    c = OpticalParams(power_mw=10.5, wavelength_nm=470.0)
    assert a.cache_key() != c.cache_key()
