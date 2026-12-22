"""Pruebas de `scripts/build_preprint_pdf.py`, sin necesidad de Chrome.

La prueba que importa es la del anidamiento de §3.11: el manuscrito dice
"confirms three findings at full scale" y lleva TRES elementos numerados, con
sub-vinetas colgando del tercero. Con 3 espacios de sangria el renderizador las
promueve a hermanas y el PDF publicado numera CINCO hallazgos bajo una frase que
promete tres (medido en el PDF v1.3 del 2026-12-20). Es un fallo que no se ve en
el markdown ni en ningun test de texto, solo en el HTML compilado, asi que se
fija aqui.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

bp = pytest.importorskip("scripts.build_preprint_pdf", reason="necesita el grupo `docs` (markdown)")

DRAFT = REPO_ROOT / "docs" / "preprint" / "PREPRINT_DRAFT.md"


def _render(tmp_path: Path, body: str, provenance: str = "") -> str:
    md = tmp_path / "doc.md"
    md.write_text(body, encoding="utf-8")
    return bp.render_html(md, REPO_ROOT, "T", provenance)


def _top_level_items(html: str, marker: str) -> int:
    """Cuenta los <li> del PRIMER <ol> que sigue a `marker`, sin contar los anidados."""
    start = html.index(marker)
    ol = html.index("<ol>", start)
    depth, i, count = 0, ol, 0
    while i < len(html):
        if html.startswith("<ol>", i) or html.startswith("<ul>", i):
            depth += 1
            i += 4
            continue
        if html.startswith("</ol>", i) or html.startswith("</ul>", i):
            depth -= 1
            i += 5
            if depth == 0:
                break
            continue
        if html.startswith("<li>", i) and depth == 1:
            count += 1
        i += 1
    return count


def test_tres_hallazgos_de_la_311_siguen_siendo_tres() -> None:
    """§3.11 promete tres hallazgos: el HTML compilado tiene que listar tres, no cinco."""
    html = bp.render_html(DRAFT, REPO_ROOT, "T")
    assert "confirms three findings at full scale" in html
    assert _top_level_items(html, "confirms three findings at full scale") == 3


def test_subvinetas_con_tres_espacios_se_promueven(tmp_path: Path) -> None:
    """El fallo que se esta vigilando existe de verdad: con 3 espacios salen 5 hermanas."""
    tres = "1. uno\n2. dos\n3. tres\n   - sub a\n   - sub b\n"
    cuatro = "1. uno\n2. dos\n3. tres\n    - sub a\n    - sub b\n"
    assert _top_level_items(_render(tmp_path, tres), "<ol>") == 5
    assert _top_level_items(_render(tmp_path, cuatro), "<ol>") == 3


def _nested_items(html: str, marker: str) -> int:
    """Cuenta los <li> de la lista que cuelga DENTRO del <li> que contiene `marker`.

    Devuelve 0 cuando esa vinieta se cierra sin lista propia, que es justo el
    sintoma de que sus sub-vinietas se promovieron a hermanas suyas.
    """
    start = html.index(marker)
    ul = html.find("<ul>", start)
    closes = html.find("</li>", start)
    if ul == -1 or (closes != -1 and closes < ul):
        return 0
    depth, i, count = 0, ul, 0
    while i < len(html):
        if html.startswith("<ol>", i) or html.startswith("<ul>", i):
            depth += 1
            i += 4
            continue
        if html.startswith("</ol>", i) or html.startswith("</ul>", i):
            depth -= 1
            i += 5
            if depth == 0:
                break
            continue
        if html.startswith("<li>", i) and depth == 1:
            count += 1
        i += 1
    return count


# El segundo nivel necesita 8 espacios, no 6: la prueba de los tres hallazgos de
# arriba solo mira el <ol>, asi que pasa en verde mientras las sub-sub-vinietas
# del §3.11 y del §3.10 se aplanan. Medido en el head del PR #127 del 2026-12-21:
# los tres resultados del barrido salian como hermanos de "Initial n = 10
# control" y la vinieta "Full-scale" quedaba como encabezado vacio.
NESTED_BULLETS = (
    ("Full-scale <code>n = 95</code> canonical sweep", 3),  # §3.11: bf16, NF4, autoconsistencia
    ("Three facts bound how much weight", 3),  # §3.10: marginales, 57/94, cobertura
    ("Paired <code>mean-shift</code> benchmark", 2),  # §3.10: 3x2 y 1x6
)


@pytest.mark.parametrize(("marker", "expected"), NESTED_BULLETS)
def test_las_subvinetas_anidadas_no_se_aplanan(marker: str, expected: int) -> None:
    """Cada vinieta que termina en dos puntos tiene que conservar su propia lista."""
    html = bp.render_html(DRAFT, REPO_ROOT, "T")
    assert marker in html, f"cambio el texto de la vinieta: {marker}"
    assert _nested_items(html, marker) == expected


def test_el_segundo_nivel_con_seis_espacios_se_aplana(tmp_path: Path) -> None:
    """El fallo del segundo nivel existe de verdad: con 6 espacios la sub-lista desaparece."""
    base = "1. uno\n2. dos\n3. tres\n    - sub a\n    - sub b:\n{}- hoja 1\n{}- hoja 2\n"
    seis = base.format(" " * 6, " " * 6)
    ocho = base.format(" " * 8, " " * 8)
    assert _nested_items(_render(tmp_path, seis), "sub b:") == 0
    assert _nested_items(_render(tmp_path, ocho), "sub b:") == 2
    # Y el nivel de arriba sigue intacto en ambos casos: el fallo es solo del segundo.
    assert _top_level_items(_render(tmp_path, ocho), "<ol>") == 3


def test_las_figuras_se_incrustan_en_base64(tmp_path: Path) -> None:
    """Un PDF que enlaza las PNG en vez de incrustarlas sale sin figuras fuera del repo."""
    html = bp.render_html(DRAFT, REPO_ROOT, "T")
    assert "data:image/png;base64," in html
    assert html.count("<figure>") == 3  # las 3 figuras de docs/preprint/figures/
    assert not re.search(r'<img[^>]+src="(?!data:)', html), "queda una imagen sin incrustar"


def test_una_figura_que_falta_no_se_inventa(tmp_path: Path) -> None:
    """Si el PNG no existe, se deja el markdown tal cual en vez de emitir un <img> roto."""
    html = _render(tmp_path, "![cap](no_existe.png)\n")
    assert "<figure>" not in html
    assert "no_existe.png" in html


def test_la_procedencia_va_al_final_y_se_puede_quitar(tmp_path: Path) -> None:
    con = _render(tmp_path, "# T\n\ntexto\n", provenance="Compiled from commit <code>abc</code>.")
    assert 'class="provenance"' in con
    # `.provenance` aparece antes en el CSS, asi que se compara el parrafo, no la palabra.
    assert con.index('<p class="provenance">') > con.index("<p>texto</p>")
    assert 'class="provenance"' not in _render(tmp_path, "# T\n\ntexto\n")


def test_la_procedencia_nombra_commit_y_versiones() -> None:
    linea = bp.build_provenance(REPO_ROOT, None)
    assert "Compiled from commit" in linea
    assert "scripts/build_preprint_pdf.py" in linea
    assert bp.markdown.__version__ in linea


def test_sin_chrome_falla_ruidosamente(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regla de la casa: fallo ruidoso, nunca un PDF a medias."""
    monkeypatch.setattr(bp.shutil, "which", lambda _: None)
    with pytest.raises(FileNotFoundError):
        bp.find_chrome()
