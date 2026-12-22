"""Architectural and mathematical invariant tests.

Encodes core scientific and contract rules as executable checks so regressions
fail loudly in CI rather than relying on prose documentation alone.
"""

from __future__ import annotations

import ast
import math
from pathlib import Path

import pytest

from biolab.recovery import mann_whitney_u, wilcoxon_signed_rank

REPO_ROOT = Path(__file__).resolve().parent.parent
# La lista blanca de tres ficheros que habia aqui daba una garantia FALSA: dejaba fuera los seis scripts
# que SI tenian 'k562' cableado (hallazgo A5 de la auditoria del PR #126). Ahora se vigila `scripts/`
# entero, asi que un script nuevo queda cubierto sin tocar este test.
MULTI_DATASET_SCRIPTS = tuple(sorted((REPO_ROOT / "scripts").glob("*.py")))


def _find_hardcoded_k562_calls(path: Path) -> list[tuple[int, str]]:
    """Return (lineno, func_name) for any load_decoder('k562', ...) or load_control_cell('k562', ...)."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    hits: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func_name = ""
        if isinstance(node.func, ast.Attribute):
            func_name = node.func.attr
        elif isinstance(node.func, ast.Name):
            func_name = node.func.id
        if func_name not in {"load_decoder", "load_control_cell"}:
            continue
        if node.args and isinstance(node.args[0], ast.Constant) and node.args[0].value == "k562":
            hits.append((node.lineno, func_name))
    return hits


def test_multidataset_scripts_cover_every_script() -> None:
    """La vigilancia es `scripts/` entero, no una lista blanca que caduca al anadir un script."""
    en_disco = {p.name for p in (REPO_ROOT / "scripts").glob("*.py")}
    vigilados = {p.name for p in MULTI_DATASET_SCRIPTS}
    assert en_disco == vigilados
    assert len(vigilados) >= 25, f"solo {len(vigilados)} scripts vigilados: la lista se ha quedado corta"


def test_no_hardcoded_k562_in_biolab_or_multidataset_scripts() -> None:
    """Multi-dataset code must never hardcode 'k562' in decoder or control-cell loaders."""
    targets = list((REPO_ROOT / "biolab").rglob("*.py")) + list(MULTI_DATASET_SCRIPTS)
    violations: list[str] = []
    for path in targets:
        if not path.exists():
            continue
        for lineno, func_name in _find_hardcoded_k562_calls(path):
            rel = path.relative_to(REPO_ROOT)
            violations.append(f"{rel}:{lineno}: hardcoded 'k562' in {func_name}() — pass dataset explicitly")
    assert not violations, "Hardcoded dataset violations:\n" + "\n".join(violations)


def test_recovery_module_has_no_scipy_import() -> None:
    """biolab/recovery.py must remain self-contained without scipy."""
    path = REPO_ROOT / "biolab" / "recovery.py"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    scipy_imports: list[int] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "scipy" or alias.name.startswith("scipy."):
                    scipy_imports.append(node.lineno)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod == "scipy" or mod.startswith("scipy."):
                scipy_imports.append(node.lineno)
    assert not scipy_imports, f"biolab/recovery.py must not import scipy (found on lines {scipy_imports})"


@pytest.mark.parametrize(
    "diffs",
    [
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        [-3.5, 1.2, 4.8, 0.5, 2.1, -0.4, 6.0, 3.3, 1.9, 2.7],
        [0.0, 0.0, 1.5, 2.5, 3.5, -0.5, 4.5, 5.5, 6.5],
    ],
)
def test_wilcoxon_symmetry_and_scale_invariance(diffs: list[float]) -> None:
    """Wilcoxon signed-rank p-value must be symmetric in sign and invariant to positive scaling."""
    p_pos = wilcoxon_signed_rank(diffs)["p"]
    p_neg = wilcoxon_signed_rank([-x for x in diffs])["p"]
    p_scaled = wilcoxon_signed_rank([7.5 * x for x in diffs])["p"]

    assert p_pos is not None and p_neg is not None and p_scaled is not None
    assert math.isclose(p_pos, p_neg, rel_tol=1e-9, abs_tol=1e-12)
    assert math.isclose(p_pos, p_scaled, rel_tol=1e-9, abs_tol=1e-12)
    assert 0.0 <= p_pos <= 1.0


@pytest.mark.parametrize(
    ("xs", "ys"),
    [
        ([1.0, 2.0, 3.0, 4.0, 5.0], [6.0, 7.0, 8.0, 9.0, 10.0]),
        ([0.1, 0.5, 0.2, 0.9, 0.3], [0.4, 0.8, 0.6, 0.7, 1.2]),
    ],
)
def test_mann_whitney_symmetry_and_shift_invariance(xs: list[float], ys: list[float]) -> None:
    """Mann-Whitney U p-value must be symmetric in (x, y) and invariant to constant shifts."""
    p_xy = mann_whitney_u(xs, ys)["p"]
    p_yx = mann_whitney_u(ys, xs)["p"]
    p_shifted = mann_whitney_u([x + 100.0 for x in xs], [y + 100.0 for y in ys])["p"]

    assert p_xy is not None and p_yx is not None and p_shifted is not None
    assert math.isclose(p_xy, p_yx, rel_tol=1e-9, abs_tol=1e-12)
    assert math.isclose(p_xy, p_shifted, rel_tol=1e-9, abs_tol=1e-12)
    assert 0.0 <= p_xy <= 1.0
