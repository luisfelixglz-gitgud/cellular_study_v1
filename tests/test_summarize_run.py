"""Resumen del lote retenido (scripts/summarize_holdout_run.py).

Sin GPU: todo son funciones puras sobre los JSON que deja el lote.
"""

from __future__ import annotations

import importlib.util
import json
import sys

from biolab.config import REPO_ROOT

_spec = importlib.util.spec_from_file_location(
    "summarize_holdout_run", REPO_ROOT / "scripts" / "summarize_holdout_run.py"
)
shr = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = shr
_spec.loader.exec_module(shr)


def test_el_motivo_de_parada_se_reconstruye_en_ficheros_viejos():
    """Antes de RISK 4n no habia stop_reason y `truncated` marcaba igual el tope
    de tokens y el corte por densidad: hay que poder releer esos ficheros."""
    assert shr.infer_stop_reason({"stop_reason": "density"}) == "density"
    assert shr.infer_stop_reason({"stopped_at_eos": True, "truncated": False}) == "eos"
    assert shr.infer_stop_reason({"stopped_at_eos": False, "stopped_by_density": True}) == "density"
    assert (
        shr.infer_stop_reason({"stopped_at_eos": False, "n_new_tokens": 8192, "max_new_tokens": 8192}) == "max_tokens"
    )
    assert shr.infer_stop_reason({"stopped_at_eos": False, "n_new_tokens": 300, "max_new_tokens": 8192}) == "other"


def test_sin_datos_la_mediana_es_none_y_no_un_cero_inventado():
    assert shr.quartiles([])["median"] is None


def test_la_cobertura_cuenta_genes_sobre_el_prefijo_y_no_sobre_la_cola():
    a = "+MYC -TP53 +EGFR"
    b = "+MYC +KRAS"
    cov = shr.gene_coverage([a, b])
    assert cov["n_replicates"] == 2
    assert cov["n_genes_union"] == 4
    assert cov["in_all"] == 1  # solo MYC
    assert cov["in_one"] == 3


def test_un_gen_repetido_en_una_replica_cuenta_una_vez():
    cov = shr.gene_coverage(["+MYC -MYC +TP53"])
    assert cov["n_genes_union"] == 2 and cov["in_all"] == 2


def test_la_cobertura_vacia_no_inventa_fraccion():
    assert shr.gene_coverage([])["mean_fraction"] is None


def test_el_resumen_por_diana_separa_aprovechables_de_generadas():
    data = {
        "target": "MYC",
        "precision": "bf16",
        "complete": False,
        "replicates": [
            {
                "text": "+MYC -TP53",
                "stop_reason": "eos",
                "stats": {"usable": True, "n_genes_prefix": 2, "degeneration_start": None},
            },
            {
                "text": "",
                "stop_reason": "max_tokens",
                "stats": {"usable": False, "n_genes_prefix": 0, "degeneration_start": 150},
            },
        ],
    }
    s = shr.summarize_target(data)
    assert s.n_replicates == 2 and s.n_usable == 1 and s.complete is False
    assert s.stop_reasons == {"eos": 1, "max_tokens": 1}
    assert s.degeneration_start["median"] == 150.0
    assert s.coverage["n_replicates"] == 1


def test_un_json_ilegible_se_informa_en_vez_de_romper_el_resumen(tmp_path):
    (tmp_path / "ROTO.json").write_text("{", encoding="utf-8")
    (tmp_path / "MYC.json").write_text(json.dumps({"target": "MYC", "replicates": []}), encoding="utf-8")
    runs = shr.read_run(tmp_path)
    assert {r.get("target") for r in runs} == {"ROTO", "MYC"}
    assert [r for r in runs if r.get("error")][0]["target"] == "ROTO"


# ------------------------------------------- ¿amputa el cortador de densidad?
def _rep(reason: str, n: int) -> dict:
    return {
        "text": "+MYC",
        "stop_reason": reason,
        "stats": {"usable": True, "n_genes_prefix": n, "degeneration_start": None},
    }


def test_el_prefijo_se_separa_por_quien_corto_la_replica():
    """La prueba de amputacion: si el cortador amputa, sus prefijos salen mas
    cortos que las listas que el modelo cerro solo. Mezclados no se ve."""
    data = {"target": "MYC", "replicates": [_rep("eos", 900), _rep("density", 500), _rep("density", 700)]}
    s = shr.summarize_target(data)
    assert s.prefix_by_stop_reason["eos"]["median"] == 900.0
    assert s.prefix_by_stop_reason["density"]["median"] == 600.0
    assert s.prefix_genes["median"] == 700.0


def test_una_diana_con_un_solo_motivo_no_inventa_el_otro():
    s = shr.summarize_target({"target": "MYC", "replicates": [_rep("eos", 900)]})
    assert "density" not in s.prefix_by_stop_reason
