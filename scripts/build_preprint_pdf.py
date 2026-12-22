"""Build the CellGemma audit preprint PDF from docs/preprint/PREPRINT_DRAFT.md.

Uses Python-Markdown (tables, fenced_code) with base64-embedded PNG figures
and headless Chromium/Google Chrome for printing to A4 PDF.

Example:
    python3 scripts/build_preprint_pdf.py \\
        --input docs/preprint/PREPRINT_DRAFT.md \\
        --output CellGemma_MultiTissue_Audit_v1.3.pdf
"""

from __future__ import annotations

import argparse
import base64
import html
import mimetypes
import pathlib
import re
import shutil
import subprocess
import tempfile

import markdown

CSS = """\
@page { size: A4; margin: 18mm 16mm; }
body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
       font-size: 9.5pt; line-height: 1.45; color: #1a1a1a; max-width: 100%; }
h1 { font-size: 16pt; border-bottom: 2px solid #222; padding-bottom: 4px; margin-top: 0; }
h2 { font-size: 12.5pt; border-bottom: 1px solid #bbb; padding-bottom: 2px; margin-top: 18px; page-break-after: avoid; }
h3 { font-size: 10.5pt; margin-top: 14px; page-break-after: avoid; }
p, li { text-align: left; }
table { border-collapse: collapse; width: 100%; margin: 10px 0; font-size: 8.5pt; page-break-inside: avoid; }
th, td { border: 1px solid #ccc; padding: 4px 6px; vertical-align: top; }
th { background: #f3f4f6; font-weight: 600; text-align: left; }
code { font-family: "SFMono-Regular", Consolas, "Liberation Mono", Menlo, monospace;
       font-size: 8.2pt; background: #f4f4f5; padding: 1px 3px; border-radius: 3px; }
pre { background: #f4f4f5; padding: 8px 10px; border-radius: 4px;
      overflow-x: auto; font-size: 8pt; page-break-inside: avoid; }
pre code { background: none; padding: 0; }
figure { margin: 12px 0; text-align: center; page-break-inside: avoid; }
figure img { max-width: 96%; height: auto; border: 1px solid #e5e7eb; }
figcaption { font-size: 8.2pt; color: #555; margin-top: 4px; }
hr { border: none; border-top: 1px solid #ddd; margin: 14px 0; }
blockquote { border-left: 3px solid #cbd5e1; margin: 8px 0; padding: 2px 10px; color: #374151; }
.provenance { font-size: 7.5pt; color: #6b7280; }
"""


def build_provenance(repo_root: pathlib.Path, chrome: str | None) -> str:
    """Una linea que ata el PDF a un commit y a las versiones que lo compilaron.

    Sin esto el PDF publicado en Zenodo no se puede mapear a ningun commit del
    repositorio, que es justo lo que la auditoria del PR #127 encontro: el
    fichero distribuido decia cosas que el markdown de `main` no decia. Si el
    arbol esta sucio se marca `+dirty`, porque entonces el PDF NO corresponde a
    ningun commit y el lector tiene que saberlo.
    """
    sha = "unknown"
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()[:12]
        dirty = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        if dirty:
            sha += "+dirty"
    except (OSError, subprocess.CalledProcessError):  # pragma: no cover - sin git
        pass

    chrome_version = "unknown"
    if chrome is not None:
        try:
            chrome_version = subprocess.run(
                [chrome, "--version"], capture_output=True, text=True, check=True
            ).stdout.strip()
        except (OSError, subprocess.CalledProcessError):  # pragma: no cover
            pass

    return (
        f"Compiled from commit <code>{sha}</code> with "
        f"<code>scripts/build_preprint_pdf.py</code>, Python-Markdown "
        f"{markdown.__version__} and {chrome_version}."
    )


def render_html(md_path: pathlib.Path, repo_root: pathlib.Path, title: str, provenance: str = "") -> str:
    text = md_path.read_text(encoding="utf-8")

    def embed_img(match: re.Match[str]) -> str:
        alt, rel = match.group(1), match.group(2)
        img_path = (md_path.parent / rel).resolve()
        if not img_path.exists():
            img_path = (repo_root / rel).resolve()
        if not img_path.exists():
            return match.group(0)
        mime = mimetypes.guess_type(str(img_path))[0] or "image/png"
        b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
        # Un pie con comillas, & o < romperia el atributo alt y, con el, la figura.
        safe_alt = html.escape(alt, quote=True)
        return (
            f'<figure><img src="data:{mime};base64,{b64}" alt="{safe_alt}" />'
            f"<figcaption>{safe_alt}</figcaption></figure>"
        )

    text = re.sub(r"!\[([^\]]*)\]\(([^)]+\.png)\)", embed_img, text)
    body = markdown.markdown(text, extensions=["tables", "fenced_code"])
    if provenance:
        body += f'\n<hr />\n<p class="provenance">{provenance}</p>'
    return (
        f'<!DOCTYPE html>\n<html lang="en">\n<head>\n<meta charset="utf-8" />\n'
        f"<title>{title}</title>\n<style>\n{CSS}</style>\n</head>\n<body>\n{body}\n</body>\n</html>"
    )


def find_chrome() -> str:
    for candidate in ("google-chrome", "chromium", "chromium-browser"):
        found = shutil.which(candidate)
        if found:
            return found
    raise FileNotFoundError("Could not find google-chrome or chromium on PATH.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Compile PREPRINT_DRAFT.md into a self-contained A4 PDF.")
    parser.add_argument("--input", type=pathlib.Path, default=pathlib.Path("docs/preprint/PREPRINT_DRAFT.md"))
    parser.add_argument("--output", type=pathlib.Path, required=True)
    parser.add_argument("--title", default="CellGemma Multi-Tissue Audit v1.3")
    parser.add_argument("--html-out", type=pathlib.Path, default=None, help="Optional path to keep intermediate HTML.")
    parser.add_argument(
        "--no-provenance",
        action="store_true",
        help="Omite la linea de procedencia (commit y versiones) al final del PDF.",
    )
    args = parser.parse_args()

    repo_root = pathlib.Path(__file__).resolve().parent.parent
    md_path = args.input.resolve()
    out_pdf = args.output.resolve()
    out_pdf.parent.mkdir(parents=True, exist_ok=True)

    # El binario se resuelve ANTES de renderizar: si no esta, el fallo llega sin
    # haber escrito nada, y ademas su version entra en la procedencia.
    chrome = find_chrome()
    provenance = "" if args.no_provenance else build_provenance(repo_root, chrome)
    # `html` es el modulo importado arriba: el documento va en otra variable.
    document = render_html(md_path, repo_root, args.title, provenance)

    def print_pdf(html_path: pathlib.Path) -> None:
        """Un solo sitio para el comando de Chrome: los dos caminos solo cambian donde vive el HTML."""
        html_path.write_text(document, encoding="utf-8")
        subprocess.run(
            [
                chrome,
                "--headless=new",
                "--disable-gpu",
                "--no-sandbox",
                f"--print-to-pdf={out_pdf}",
                "--no-pdf-header-footer",
                html_path.as_uri(),
            ],
            check=True,
        )

    if args.html_out is not None:
        html_path = args.html_out.resolve()
        html_path.parent.mkdir(parents=True, exist_ok=True)
        print_pdf(html_path)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            print_pdf(pathlib.Path(tmp) / "preprint.html")

    # Chromium puede salir con codigo 0 sin escribir el PDF (perfil bloqueado,
    # sandbox, disco lleno). Sin esto el fallo sale como un FileNotFoundError de
    # .stat() y no dice que fue Chromium: regla de la casa, fallo ruidoso.
    if not out_pdf.exists():
        raise SystemExit(f"{chrome} salio sin error pero no escribio {out_pdf}.")

    print(f"Wrote {out_pdf} ({out_pdf.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
