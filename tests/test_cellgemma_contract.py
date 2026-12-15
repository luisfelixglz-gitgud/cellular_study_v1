"""Contrato oficial de CellGemma (biolab/cellgemma.py), sin GPU ni pesos.

Las constantes y el formato son los de la guia oficial leida el 2026-12-10:
https://gemma.ai/models/cellgemma/inference/
"""

from __future__ import annotations

import numpy as np
import pytest

from biolab import cellgemma as cg


@pytest.fixture
def control():
    genes = ("AAA", "BBB", "CCC", "DDD")
    ctrl = np.array([5.0, 3.0, 0.0, 1.0], dtype=np.float32)
    return cg.ControlCell("k562", genes, ctrl, np.maximum(0.0, ctrl + np.array([0.5, -3.0, 2.0, 0.0])))


# --------------------------------------------------------------- prompt
def test_source_ordena_por_expresion_y_descarta_ceros(control):
    assert cg.build_source_sentence(control.ctrl_expr, control.genes) == "AAA BBB DDD"
    assert cg.build_source_sentence(control.ctrl_expr, control.genes, top_k=2) == "AAA BBB"


def test_prompt_lleva_las_secciones_del_contrato_en_orden(control):
    p = cg.build_prompt("Gene knockdown: MYC es un factor", control)
    assert p.startswith(cg.PROMPT_INSTRUCTION)
    # 'Source:' y 'Mean Global prediction:' tambien salen citados en el preambulo:
    # el orden se comprueba sobre las SECCIONES (inicio de linea)
    body = p[len(cg.PROMPT_INSTRUCTION) :]
    assert body.index("Gene knockdown:") < body.index("\nSource: ") < body.index("\nMean Global prediction: ")
    assert body.index("\nMean Global prediction: ") < body.index("\nTarget: ")
    assert p.endswith("Target: ")
    # la linea base es max(0, ctrl + mean_delta): BBB (3-3=0) sale, CCC (0+2) entra
    base = p.split("Mean Global prediction: ")[1].split("\n")[0]
    assert base == "AAA CCC DDD"


def test_el_preambulo_no_se_reescribe():
    """La guia advierte que reescribirlo degrada las predicciones."""
    assert cg.PROMPT_INSTRUCTION.startswith("Examine how the single-cell sample, captured in 'Source:'")
    assert "residual" in cg.PROMPT_INSTRUCTION
    assert cg.SOURCE_TOP_K == 1000
    assert cg.OFFICIAL_MAX_NEW_TOKENS == 8192  # 50 es el quickstart y trunca la lista
    assert cg.MEAN_GLOBAL_TASK_ONE_HOT == (0.0,) * 7 + (1.0,)


def test_turnos_de_gemma4_sin_duplicar_bos():
    w = cg.wrap_turns("X")
    assert w == "<bos><|turn>user\nX<turn|>\n<|turn>model\n"
    assert w.count("<bos>") == 1


def test_knockdown_exige_la_frase_del_grafo():
    assert cg.knockdown_text("MYC", {"MYC": " MYC regula... "}) == "Gene knockdown: MYC regula..."
    with pytest.raises(cg.ContractUnsupported):
        cg.knockdown_text("TP53", {"MYC": "x"})


# --------------------------------------------------------------- parseo
def test_parseo_conserva_rango_y_descarta_desconocidos():
    idx = {"AAA": 0, "BBB": 1, "CCC": 2}
    up, down = cg.parse_output_sentence("+BBB +ZZZ -CCC +AAA -QQQ ruido", idx)
    assert up == ["BBB", "AAA"]  # orden de aparicion = rango
    assert down == ["CCC"]


def test_rasgos_del_decoder_llevan_direccion_rango_y_longitudes():
    idx = {"A": 0, "B": 1, "C": 2}
    feats, indices, _stats = cg.decoder_features(["A", "B"], ["C"], idx)
    assert indices == [0, 1, 2]
    assert feats[0][:4] == [1.0, 0.0, 2.0, 1.0]  # up, rango 0, len(up)=2, len(down)=1
    assert feats[1][:4] == [1.0, 1.0, 2.0, 1.0]
    assert feats[2][:4] == [0.0, 0.0, 2.0, 1.0]  # down
    assert all(len(f) == 4 + 8 for f in feats)
    feats, indices, stats = cg.decoder_features([], [], idx)
    assert (feats, indices) == ([], [])
    assert stats["n_dropped_duplicates"] == 0


# ------------------------------------------------- eleccion de dataset
def test_solo_knockdown_simple_en_k562():
    assert cg.resolve_dataset("K562", [("crispr_ko", "MYC", 10.0)]) == ("k562", "MYC")
    with pytest.raises(cg.ContractUnsupported, match="decoder `norman`"):
        cg.resolve_dataset("K562", [("crispr_ko", "MYC", 1.0), ("perturbation", "TP53", 1.0)])
    with pytest.raises(cg.ContractUnsupported, match="sin decoder"):
        cg.resolve_dataset("HEK293T", [("crispr_ko", "MYC", 1.0)])
    with pytest.raises(cg.ContractUnsupported, match="sin decoder validado"):
        cg.resolve_dataset("K562", [("compound", "MYC", 1.0)])


def test_control_cell_rechaza_dataset_desconocido():
    with pytest.raises(cg.ContractUnsupported):
        cg.load_control_cell("tahoe", 0, {"k562": {}}, {})


def test_control_cell_calcula_la_linea_base():
    data = {"k562": {"genes": ["aaa", "bbb"], "cells": [{"expression": [2.0, 1.0]}]}}
    c = cg.load_control_cell("k562", 0, data, {"AAA": 1.0, "BBB": -5.0})
    assert c.genes == ("AAA", "BBB")
    assert c.baseline.tolist() == [3.0, 0.0]  # nunca negativa


# --------------------------------------------------------------- decoder
def test_decoder_reconstruye_lfc_y_no_baja_de_cero(control):
    torch = pytest.importorskip("torch")
    dec = cg.build_decoder(12, [8])
    dec.eval()
    with torch.no_grad():  # pesos aleatorios: solo se comprueba la forma y el clamp
        out = cg.decode_lfc("+AAA -BBB", control, dec)
    assert out.predicted.shape == out.lfc.shape == control.ctrl_expr.shape
    assert (out.predicted >= 0).all()
    np.testing.assert_allclose(out.lfc, out.predicted - control.ctrl_expr, rtol=1e-5)
    assert out.n_genes_used == 2
    assert out.n_duplicates == 0


def test_sin_genes_conocidos_el_residual_es_cero(control):
    pytest.importorskip("torch")
    out = cg.decode_lfc("+ZZZ -QQQ", control, decoder=None)
    np.testing.assert_allclose(out.predicted, control.baseline)  # prediccion = linea base
    np.testing.assert_allclose(out.lfc, control.baseline - control.ctrl_expr)
    assert out.n_genes_used == 0


def test_repeat_tracker_corta_en_el_primer_gen_repetido():
    """La secuencia residual del contrato lista genes DISTINTOS [paper Ec. M.8]."""
    t = cg.RepeatTracker()
    assert t.push("+MYC") is False
    assert t.push("-TP53") is False
    assert t.push("+GATA1") is False
    assert t.push("-MYC") is True  # el mismo gen con el otro signo tambien repite
    assert t.repeated == "MYC"


def test_repeat_tracker_ignora_signos_y_espacios_sueltos():
    """El tokenizador puede emitir el signo aparte del simbolo del gen."""
    t = cg.RepeatTracker()
    for piece in ("+", "MYC", " ", "-", "TP53", "+", " "):
        assert t.push(piece) is False
    assert t.push("MYC") is True


def test_repeat_tracker_no_distingue_mayusculas():
    t = cg.RepeatTracker()
    t.push("+myc")
    assert t.push("-MYC") is True


def test_repeat_tracker_sigue_contando_tras_la_primera_repeticion():
    """Para distinguir un desliz aislado de un bucle hay que ver toda la cola."""
    t = cg.track_repeats("+A -B +A -C +D -B")
    assert t.repeated == "A"
    assert t.repeat_positions == [3, 6]
    assert t.n_genes == 6


def test_tail_repeat_fraction_none_si_la_lista_es_mas_corta_que_la_ventana():
    """Sin ventana completa no se inventa un valor."""
    assert cg.track_repeats("+A -B").tail_repeat_fraction(last=50) is None


def test_tail_repeat_fraction_distingue_bucle_de_desliz():
    bucle = cg.track_repeats(" ".join(["+A", "-B"] + ["+A"] * 8))
    desliz = cg.track_repeats(" ".join([f"+G{i}" for i in range(9)] + ["+G0"]))
    assert bucle.tail_repeat_fraction(last=10) == pytest.approx(0.8)
    assert desliz.tail_repeat_fraction(last=10) == pytest.approx(0.1)


def test_dedupe_conserva_la_primera_aparicion_porque_la_posicion_es_el_rango():
    up, down, stats = cg.dedupe_keep_first(["A", "B", "A", "C"], ["D", "B"])
    assert up == ["A", "B", "C"]
    assert down == ["D"]  # B ya habia aparecido como subido
    assert stats["n_dropped_duplicates"] == 2
    assert stats["dropped"] == ["A", "B"]


def test_dedupe_senala_el_gen_con_los_dos_signos_como_contradiccion():
    _up, _down, stats = cg.dedupe_keep_first(["A"], ["A"])
    assert stats["both_signs"] == ["A"]
    assert stats["n_both_signs"] == 1


def test_decoder_features_rankea_sobre_la_lista_deduplicada():
    """Con duplicados, el rango y len(up) sin deduplicar falsean los rasgos."""
    features, indices, _stats = cg.decoder_features(["A", "B", "A"], [], {"A": 0, "B": 1})
    assert indices == [0, 1]  # un indice por gen, sin repetir
    assert [f[1] for f in features] == [0.0, 1.0]  # rangos consecutivos
    assert {f[2] for f in features} == {2.0}  # len(up) cuenta 2, no 3


def test_el_decoder_nunca_recibe_el_mismo_gen_dos_veces(monkeypatch):
    """Regresion blindada: si alguien quita o invierte la deduplicacion, esto falla.

    Sin el seguro, el residual del gen repetido se escribiria dos veces y la
    segunda taparia a la primera en silencio.
    """
    monkeypatch.setattr(cg, "dedupe_keep_first", lambda up, down: (list(up), list(down), {}))
    with pytest.raises(cg.DecoderContractViolation, match="indices repetidos"):
        cg.decoder_features(["A", "B", "A"], [], {"A": 0, "B": 1})


def test_la_deduplicacion_conserva_la_primera_y_no_la_ultima():
    """Si alguien la invirtiera a 'ultima aparicion', el rango dejaria de ser el
    de la primera mencion, que es la mejor rankeada."""
    up, _down, stats = cg.dedupe_keep_first(["ALTO", "MEDIO", "ALTO"], [])
    assert up == ["ALTO", "MEDIO"]
    assert stats["dropped_positions"] == [3]  # la que se cae es la tercera, no la primera


def test_decode_lfc_registra_los_duplicados_para_poder_revisar_la_regla(control):
    torch = pytest.importorskip("torch")
    out = cg.decode_lfc("+AAA -BBB +AAA", control, decoder=lambda feats, _base: torch.zeros(len(feats)))
    assert out.n_duplicates == 1
    assert out.duplicates == ("AAA",)
    assert out.duplicate_positions == (2,)


# -------------------------------------------- cortador por densidad (sin torch)
def _push(tracker, genes):
    for g in genes:
        tracker.push(f"+{g}")
    return tracker


def test_el_cortador_de_densidad_no_corta_una_lista_limpia():
    """Lo medido: 8 repetidos en 649 genes (~1 %) es una lista legitima que cerro
    con EOS. Cortarla seria repetir el error de la primera version del criterio."""
    genes = [f"G{i}" for i in range(400)]
    genes[150] = "G10"  # tres deslices aislados
    genes[300] = "G20"
    genes[380] = "G30"
    tr = _push(cg.RepeatTracker(), genes)
    assert cg.density_step_reached(tr, 100, 0.05, 100) is False


def test_el_cortador_de_densidad_corta_cuando_hay_escalon():
    """Se comprueba gen a gen, como en la generacion: el escalon se ve mientras la
    parte sucia cabe en la ventana. Si solo se mirara al final, con la cola sucia
    ya mas larga que la ventana el prefijo tambien saldria sucio y no habria
    escalon que ver; de ahi que el cortador tenga que evaluarse en cada token."""
    limpio = [f"G{i}" for i in range(300)]
    sucio = [f"G{i // 4}" for i in range(200)]  # cada uno ya aparecio en `limpio`
    tr = cg.RepeatTracker()
    fired_at = None
    for pos, gene in enumerate(limpio + sucio, start=1):
        tr.push(f"+{gene}")
        if fired_at is None and cg.density_step_reached(tr, 100, 0.05, 100):
            fired_at = pos
    assert fired_at is not None
    # corta dentro de la parte sucia, no antes: el prefijo limpio se conserva
    assert 300 < fired_at <= 400, fired_at


def test_sin_escalon_no_corta_aunque_la_ventana_este_sucia():
    """Una lista sucia de principio a fin no tiene escalon. Cortarla por densidad
    daria un prefijo igual de sucio: de esa replica no se salva nada, y eso lo
    decide el criterio posterior (degenerate_throughout), no el cortador."""
    sucio = [f"G{i // 4}" for i in range(500)]
    tr = _push(cg.RepeatTracker(), sucio)
    assert cg.density_step_reached(tr, 100, 0.05, 100) is False


def test_no_corta_antes_de_tener_prefijo_y_ventana():
    """Sin `window + min_prefix` genes no hay dos tasas que comparar, y no se
    inventa un 0.0 para el prefijo que haria pasar cualquier cosa por escalon."""
    tr = _push(cg.RepeatTracker(), [f"G{i // 4}" for i in range(120)])
    assert tr.prefix_repeat_fraction(100) is not None
    assert cg.density_step_reached(tr, 100, 0.05, 100) is False


def test_la_fraccion_del_prefijo_es_none_cuando_no_hay_prefijo():
    tr = _push(cg.RepeatTracker(), [f"G{i}" for i in range(50)])
    assert tr.prefix_repeat_fraction(50) is None
    assert tr.prefix_repeat_fraction(100) is None


# -- alias HGNC (RISK 8.6): la verdad de Replogle usa nomenclatura antigua y
# kg_sentences.json la aprobada. Sin mapa se caen 21 de 838 dianas, y no al azar.


def test_sin_alias_el_simbolo_se_devuelve_tal_cual():
    assert cg.resolve_symbol("MYC", {"MYC": "x"}) == ("MYC", None)


def test_el_alias_solo_se_aplica_si_el_simbolo_exacto_no_esta():
    """Si el nombre antiguo tiene frase propia, se usa esa y no se mapea nada."""
    kg = {"VARS": "frase vieja", "VARS1": "frase nueva"}
    assert cg.resolve_symbol("VARS", kg) == ("VARS", None)


def test_el_alias_auditado_encuentra_la_frase():
    simbolo, alias = cg.resolve_symbol("VARS", {"VARS1": "frase"})
    assert (simbolo, alias) == ("VARS1", "VARS1")
    assert cg.knockdown_text("VARS", {"VARS1": " frase "}) == "Gene knockdown: frase"


def test_un_gen_que_no_esta_ni_por_alias_sigue_fallando_ruidoso():
    with pytest.raises(cg.ContractUnsupported):
        cg.knockdown_text("GENQUENOEXISTE", {"MYC": "x"})


def test_el_mapa_sale_del_fichero_auditado_y_no_del_codigo():
    mapa = cg.load_alias_map()
    assert mapa["VARS"] == "VARS1"
    assert mapa["FGFR1OP"] == "CEP43"
    assert mapa["WDR61"] == "SKIC8"
    assert mapa["CD3EAP"] == "POLR1G"
    assert len(mapa) == 21


def test_un_mapa_inyectado_gana_al_del_fichero():
    """Para los tests y para otra linea celular: el mapa es un argumento."""
    assert cg.resolve_symbol("ALGO", {"OTRO": "x"}, {"ALGO": "OTRO"}) == ("OTRO", "OTRO")


# ------------------------------------------------------ la frase `Source:`
def test_source_sentence_usa_la_frase_oficial_cuando_existe():
    ctrl = np.array([1.0, 3.0, 2.0, 0.0])
    oficial = "FRASE DEL CONTRATO"
    cel = cg.ControlCell("k562", ("A", "B", "C", "D"), ctrl, ctrl, oficial)
    assert cg.source_sentence(cel) == oficial
    assert f"Source: {oficial}" in cg.build_prompt("x", cel)


def test_source_sentence_reconstruye_solo_si_el_fichero_no_la_trae():
    ctrl = np.array([1.0, 3.0, 2.0, 0.0])
    cel = cg.ControlCell("k562", ("A", "B", "C", "D"), ctrl, ctrl)
    assert cg.source_sentence(cel) == "B C A"


def test_build_source_sentence_desempata_de_forma_estable():
    # tres genes empatados: el orden tiene que ser reproducible, no el que salga
    expr = np.array([5.0, 5.0, 5.0, 1.0])
    frase = cg.build_source_sentence(expr, ("A", "B", "C", "D"))
    assert frase == cg.build_source_sentence(expr, ("A", "B", "C", "D"))
    assert frase.split()[-1] == "D"
    assert sorted(frase.split()[:3]) == ["A", "B", "C"]


def test_build_source_sentence_deja_fuera_los_ceros():
    expr = np.array([2.0, 0.0, 1.0])
    assert cg.build_source_sentence(expr, ("A", "B", "C")) == "A C"
