"""El unico trozo con logica del script: leer el split oficial.

El formato publicado no esta garantizado por ningun contrato, asi que la funcion
acepta varias formas y FALLA RUIDOSO con las que no reconoce, en vez de devolver
un conjunto vacio que se leeria como "ninguna diana en el split".
"""

from __future__ import annotations

import json

import pytest

from scripts.official_split_coverage import SPLIT_KEY, main, targets_from_split


def test_lista_plana():
    assert targets_from_split(["myc", "TP53"]) == {"MYC", "TP53"}


def test_dict_con_la_clave_del_dataset():
    assert targets_from_split({SPLIT_KEY: ["MYC"], "otro.linea": ["TP53"]}) == {"MYC"}


def test_dict_con_test():
    assert targets_from_split({"test": ["MYC"], "train": ["TP53"]}) == {"MYC"}


def test_dict_de_un_solo_valor_se_desciende():
    assert targets_from_split({"lo_que_sea": {"anidado": ["MYC"]}}) == {"MYC"}


def test_quita_el_sufijo_de_promotor():
    """Los indices de Replogle vienen como `GEN_P1P2`: la diana es el simbolo."""
    assert targets_from_split(["PGAM1_P1P2", "COASY_P1"]) == {"PGAM1", "COASY"}


def test_descarta_vacios():
    assert targets_from_split(["MYC", "", "   "]) == {"MYC"}


def test_dict_sin_clave_conocida_falla_ruidoso():
    with pytest.raises(ValueError, match="ninguna es la esperada"):
        targets_from_split({"a": [1], "b": [2], "c": [3]})


def test_tipo_inesperado_falla_ruidoso():
    with pytest.raises(ValueError, match="no es lista ni dict"):
        targets_from_split("MYC")


def test_sin_fuente_del_split_no_inventa_nada(tmp_path, capsys, monkeypatch):
    """Sin huggingface_hub y sin copia local, el script para con codigo != 0."""
    import builtins

    real = builtins.__import__

    def sin_hub(name, *a, **k):
        if name == "huggingface_hub":
            raise ImportError("no esta")
        return real(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", sin_hub)
    code = main(["--out", str(tmp_path / "x.json")])
    assert code != 0
    assert "FALLO" in capsys.readouterr().out


def test_split_local_ilegible_falla_con_su_codigo(tmp_path, capsys):
    from scripts.official_split_coverage import EXIT_SPLIT

    malo = tmp_path / "split.json"
    malo.write_text(json.dumps({"a": [1], "b": [2], "c": [3]}), encoding="utf-8")
    code = main(["--split-json", str(malo), "--out", str(tmp_path / "x.json")])
    assert code == EXIT_SPLIT
    assert "FALLO" in capsys.readouterr().out
