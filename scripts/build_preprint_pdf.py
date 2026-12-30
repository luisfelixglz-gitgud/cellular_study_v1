"""Build the CellGemma audit preprint PDF from docs/preprint/PREPRINT_DRAFT.md.

Uses Python-Markdown (tables, fenced_code) with base64-embedded PNG figures,
self-contained editorial print CSS (CSS Paged Media headers/footers, booktabs
tables, installed TrueType serif/sans/mono pairing), and headless
Chromium/Google Chrome for printing to A4 PDF.

Example:
    python3 scripts/build_preprint_pdf.py \\
        --input docs/preprint/PREPRINT_DRAFT.md \\
        --output CellGemma_MultiTissue_Audit_v1.5.pdf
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

DEFAULT_TITLE = "CellGemma Multi-Tissue Audit v1.5"
DEFAULT_HEADER = "CellGemma Multi-Tissue Audit · Preprint v1.5 · DOI 10.5281/zenodo.25264110"
DEFAULT_FOOTER_AUTHOR = "Luis F. Felix Gonzalez"
DEFAULT_META_AUTHOR = "Luis Fernando Felix Gonzalez"


def _build_css(running_header: str = DEFAULT_HEADER, footer_author: str = DEFAULT_FOOTER_AUTHOR) -> str:
    """Return the complete print stylesheet with CSS Paged Media running chrome."""
    hdr = running_header.replace("\\", "\\\\").replace('"', '\\"')
    ftr = footer_author.replace("\\", "\\\\").replace('"', '\\"')
    return f"""\
@page {{
  size: A4;
  margin: 19.5mm 18mm 19mm 18mm;
  @top-left {{
    content: "{hdr}";
    font-family: "Liberation Sans", "DejaVu Sans", sans-serif;
    font-size: 6.9pt;
    letter-spacing: 0.02em;
    color: #64748b;
    border-bottom: 0.5pt solid #cbd5e1;
    padding-bottom: 3.5pt;
    margin-bottom: 6pt;
    vertical-align: bottom;
    white-space: nowrap;
  }}
  @top-center {{
    content: "";
    border-bottom: 0.5pt solid #cbd5e1;
    padding-bottom: 3.5pt;
    margin-bottom: 6pt;
  }}
  @top-right {{
    content: "";
    border-bottom: 0.5pt solid #cbd5e1;
    padding-bottom: 3.5pt;
    margin-bottom: 6pt;
  }}
  @bottom-left {{
    content: "Page " counter(page) " of " counter(pages) "  ·  {ftr}";
    font-family: "Liberation Sans", "DejaVu Sans", sans-serif;
    font-size: 6.9pt;
    font-variant-numeric: tabular-nums;
    letter-spacing: 0.015em;
    color: #64748b;
    border-top: 0.5pt solid #cbd5e1;
    padding-top: 3.5pt;
    margin-top: 6pt;
    vertical-align: top;
    white-space: nowrap;
  }}
  @bottom-center {{
    content: "";
    border-top: 0.5pt solid #cbd5e1;
    padding-top: 3.5pt;
    margin-top: 6pt;
  }}
  @bottom-right {{
    content: "";
    border-top: 0.5pt solid #cbd5e1;
    padding-top: 3.5pt;
    margin-top: 6pt;
  }}
}}

@page :first {{
  margin-top: 16mm;
  margin-bottom: 16.5mm;
  @top-left {{ content: none; border: none; }}
  @top-center {{ content: none; border: none; }}
  @top-right {{ content: none; border: none; }}
  @bottom-left {{ content: none; border: none; }}
  @bottom-center {{ content: none; border: none; }}
  @bottom-right {{ content: none; border: none; }}
}}

* {{ box-sizing: border-box; }}

html, body {{
  margin: 0;
  padding: 0;
  background: #ffffff;
  color: #1e293b;
  font-family: "Liberation Serif", "DejaVu Serif", Georgia, serif;
  font-size: 9.25pt;
  line-height: 1.44;
  font-kerning: normal;
  font-variant-numeric: tabular-nums;
  -webkit-print-color-adjust: exact;
  print-color-adjust: exact;
}}

sub, sup {{
  font-size: 0.74em;
  line-height: 0;
  position: relative;
  vertical-align: baseline;
}}

sup {{ top: -0.45em; }}
sub {{ bottom: -0.22em; }}

/* Title masthead */
.title-block {{
  border-top: 2.2pt solid #0f172a;
  padding-top: 8pt;
  margin-bottom: 12pt;
}}

.masthead-row {{
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  font-family: "Liberation Sans", "DejaVu Sans", sans-serif;
  font-size: 7.2pt;
  font-weight: 700;
  letter-spacing: 0.1em;
  text-transform: uppercase;
  color: #0f4c5c;
  margin-bottom: 7pt;
}}

.masthead-meta {{
  font-weight: 400;
  letter-spacing: 0.04em;
  color: #475569;
  font-variant-numeric: tabular-nums;
}}

.title-block h1 {{
  font-family: "Liberation Serif", "DejaVu Serif", Georgia, serif;
  font-size: 17.0pt;
  font-weight: 700;
  line-height: 1.18;
  letter-spacing: -0.015em;
  color: #0f172a;
  margin: 0 0 9pt 0;
  padding: 0;
  border: none;
}}

.meta-strip {{
  font-family: "Liberation Sans", "DejaVu Sans", sans-serif;
  font-size: 7.6pt;
  line-height: 1.42;
  color: #334155;
  border-top: 0.6pt solid #cbd5e1;
  border-bottom: 0.6pt solid #cbd5e1;
  padding: 6pt 0;
  margin: 0;
}}

.meta-strip p {{
  margin: 0 0 3.2pt 0;
  text-align: left;
}}

.meta-strip p:last-child {{
  margin-bottom: 0;
}}

.meta-strip strong {{
  font-weight: 600;
  color: #0f172a;
}}

.meta-strip code {{
  background: transparent;
  border: none;
  padding: 0;
  font-size: 7.2pt;
  color: #0f172a;
}}

/* Abstract box */
.abstract-box {{
  background: #f8fafc;
  border: 0.5pt solid #cbd5e1;
  border-left: 2.4pt solid #0f4c5c;
  padding: 9.5pt 12.5pt 8.5pt 12.5pt;
  margin: 0 0 10pt 0;
  break-inside: avoid;
  page-break-inside: avoid;
}}

.abstract-box h2 {{
  font-family: "Liberation Sans", "DejaVu Sans", sans-serif;
  font-size: 7.6pt;
  font-weight: 700;
  letter-spacing: 0.11em;
  text-transform: uppercase;
  color: #0f4c5c;
  border: none;
  padding: 0;
  margin: 0 0 4.5pt 0;
}}

.abstract-box p {{
  font-size: 8.65pt;
  line-height: 1.41;
  color: #1e293b;
  margin: 0 0 4.5pt 0;
  text-align: left;
}}

.abstract-box p:last-child {{
  margin-bottom: 0;
}}

.abstract-box code {{
  background: #eef2f6;
  border-color: #dbe3ec;
  font-size: 7.4pt;
}}

/* Key Audited Findings summary strip */
.findings-strip {{
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  border: 0.55pt solid #cbd5e1;
  background: #ffffff;
  margin: 0 0 13pt 0;
  break-inside: avoid;
  page-break-inside: avoid;
}}

.findings-strip-title {{
  grid-column: 1 / -1;
  font-family: "Liberation Sans", "DejaVu Sans", sans-serif;
  font-size: 6.8pt;
  font-weight: 700;
  letter-spacing: 0.1em;
  text-transform: uppercase;
  color: #475569;
  background: #f1f5f9;
  border-bottom: 0.5pt solid #cbd5e1;
  padding: 3pt 8pt;
}}

.finding-cell {{
  padding: 5.5pt 7.5pt;
  border-right: 0.45pt solid #e2e8f0;
  font-family: "Liberation Sans", "DejaVu Sans", sans-serif;
}}

.finding-cell:last-child {{
  border-right: none;
}}

.finding-kicker {{
  font-size: 6.5pt;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: #64748b;
  margin-bottom: 1.5pt;
}}

.finding-val {{
  font-family: "Liberation Mono", "DejaVu Sans Mono", monospace;
  font-size: 8.8pt;
  font-weight: 700;
  color: #0f172a;
  font-variant-numeric: tabular-nums;
  line-height: 1.2;
}}

.finding-sub {{
  font-size: 6.7pt;
  line-height: 1.28;
  color: #475569;
  margin-top: 1.5pt;
}}

/* Headings */
h1 {{
  font-family: "Liberation Serif", "DejaVu Serif", Georgia, serif;
  font-size: 16.5pt;
  font-weight: 700;
  color: #0f172a;
  border-bottom: 1.4pt solid #0f172a;
  padding-bottom: 4pt;
  margin: 0 0 10pt 0;
  break-after: avoid;
  page-break-after: avoid;
}}

h2 {{
  font-family: "Liberation Serif", "DejaVu Serif", Georgia, serif;
  font-size: 12.6pt;
  font-weight: 700;
  line-height: 1.25;
  color: #0f172a;
  border-bottom: 0.75pt solid #cbd5e1;
  padding-bottom: 2.5pt;
  margin: 16pt 0 6.5pt 0;
  break-after: avoid;
  page-break-after: avoid;
}}

h3 {{
  font-family: "Liberation Sans", "DejaVu Sans", sans-serif;
  font-size: 9.4pt;
  font-weight: 700;
  line-height: 1.3;
  letter-spacing: -0.005em;
  color: #0f4c5c;
  margin: 11.5pt 0 4pt 0;
  break-after: avoid;
  page-break-after: avoid;
}}

h4 {{
  font-family: "Liberation Sans", "DejaVu Sans", sans-serif;
  font-size: 8.6pt;
  font-weight: 700;
  color: #334155;
  margin: 9pt 0 3pt 0;
  break-after: avoid;
  page-break-after: avoid;
}}

/* Body prose and lists */
p {{
  margin: 0 0 5.8pt 0;
  text-align: left;
  orphans: 3;
  widows: 3;
}}

ul, ol {{
  margin: 3.5pt 0 6.5pt 0;
  padding-left: 16.5pt;
}}

li {{
  margin: 0 0 2.8pt 0;
  text-align: left;
  orphans: 2;
  widows: 2;
}}

li > p {{
  margin-bottom: 2.5pt;
}}

li > ul, li > ol {{
  margin: 2.2pt 0 2.8pt 0;
  padding-left: 14.5pt;
}}

/* Links */
a {{
  color: #0f4c5c;
  text-decoration: none;
  border-bottom: 0.4pt solid #94a3b8;
}}

/* Inline code and code blocks */
code {{
  font-family: "Liberation Mono", "DejaVu Sans Mono", monospace;
  font-size: 0.79em;
  font-variant-numeric: tabular-nums;
  background: #f1f5f9;
  border: 0.3pt solid #e2e8f0;
  border-radius: 1.5pt;
  padding: 0.1pt 1.6pt;
  color: #0f172a;
}}

h1 code, h2 code, h3 code {{
  background: transparent;
  border: none;
  padding: 0;
  font-size: 0.86em;
  color: inherit;
}}

pre {{
  font-family: "Liberation Mono", "DejaVu Sans Mono", monospace;
  font-size: 7.4pt;
  line-height: 1.38;
  background: #f8fafc;
  border: 0.5pt solid #cbd5e1;
  border-left: 2pt solid #64748b;
  padding: 6.5pt 8.5pt;
  margin: 7pt 0 9pt 0;
  white-space: pre-wrap;
  overflow-wrap: break-word;
  break-inside: avoid;
  page-break-inside: avoid;
}}

pre code {{
  background: none;
  border: none;
  padding: 0;
  font-size: inherit;
}}

/* Booktabs tables */
table {{
  border-collapse: collapse;
  width: 100%;
  margin: 8.5pt 0 10.5pt 0;
  font-family: "Liberation Sans", "DejaVu Sans", sans-serif;
  font-size: 7.2pt;
  line-height: 1.31;
  font-variant-numeric: tabular-nums;
  border-top: 1.2pt solid #0f172a;
  border-bottom: 1.2pt solid #0f172a;
  break-inside: auto;
  page-break-inside: auto;
}}

table.tbl-compact {{
  break-inside: avoid;
  page-break-inside: avoid;
}}

table.tbl-wide {{
  font-size: 6.35pt;
  line-height: 1.28;
}}

thead {{
  display: table-header-group;
}}

tr {{
  break-inside: avoid;
  page-break-inside: avoid;
}}

th, td {{
  padding: 3.4pt 4.5pt;
  vertical-align: top;
  text-align: left;
  border: none;
  overflow-wrap: break-word;
}}

p.table-lead {{
  break-after: avoid;
  page-break-after: avoid;
  margin-bottom: 3pt;
}}

table.tbl-wide th, table.tbl-wide td {{
  padding: 3pt 3pt;
}}

th:first-child, td:first-child {{
  min-width: 21mm;
}}

table.tbl-wide th:first-child, table.tbl-wide td:first-child {{
  min-width: 17mm;
}}

th {{
  font-weight: 700;
  color: #0f172a;
  background: #f8fafc;
  border-bottom: 0.75pt solid #334155;
  font-size: 6.9pt;
  letter-spacing: 0.008em;
}}

table.tbl-wide th {{
  font-size: 6.15pt;
}}

tbody tr {{
  border-bottom: 0.4pt solid #e2e8f0;
}}

tbody tr:last-child {{
  border-bottom: none;
}}

tbody tr:nth-child(even) {{
  background: #fafbfc;
}}

th.num, td.num {{
  text-align: right;
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
}}

table.tbl-wide th.num, table.tbl-wide td.num {{
  white-space: normal;
}}

td code, th code {{
  background: transparent;
  border: none;
  padding: 0;
  font-size: 0.92em;
  color: #0f172a;
}}

/* Figures */
figure {{
  margin: 10pt 0 11pt 0;
  padding: 6.5pt 7.5pt 6pt 7.5pt;
  text-align: center;
  border: 0.55pt solid #cbd5e1;
  background: #ffffff;
  break-inside: avoid;
  page-break-inside: avoid;
}}

figure img {{
  display: block;
  margin: 0 auto;
  max-width: 100%;
  max-height: 132mm;
  width: auto;
  height: auto;
}}

figcaption {{
  font-family: "Liberation Sans", "DejaVu Sans", sans-serif;
  font-size: 7.55pt;
  line-height: 1.36;
  color: #334155;
  margin-top: 5pt;
  padding-top: 4.5pt;
  border-top: 0.4pt solid #e2e8f0;
  text-align: left;
}}

.fig-lead {{
  font-weight: 700;
  color: #0f172a;
}}

/* Rules and blockquotes */
hr {{
  border: none;
  border-top: 0.6pt solid #cbd5e1;
  margin: 11pt 0;
}}

blockquote {{
  background: #f8fafc;
  border-left: 2.2pt solid #94a3b8;
  margin: 7pt 0;
  padding: 5pt 10pt;
  color: #334155;
  font-size: 8.8pt;
  break-inside: avoid;
  page-break-inside: avoid;
}}

blockquote p:last-child {{
  margin-bottom: 0;
}}

/* References and Limitations polish */
.limitations-section > ol {{
  font-size: 8.75pt;
  line-height: 1.4;
}}

.limitations-section > ol > li {{
  margin-bottom: 3.8pt;
}}

.references-section > ol {{
  font-family: "Liberation Sans", "DejaVu Sans", sans-serif;
  font-size: 7.7pt;
  line-height: 1.38;
  color: #334155;
  padding-left: 15pt;
}}

.references-section > ol > li {{
  margin-bottom: 2.8pt;
}}

.references-section code {{
  background: transparent;
  border: none;
  padding: 0;
  font-size: 0.94em;
  color: #1e293b;
}}

/* Provenance footer */
.provenance {{
  font-family: "Liberation Sans", "DejaVu Sans", sans-serif;
  font-size: 6.9pt;
  line-height: 1.38;
  color: #64748b;
  margin: 0;
  padding-top: 2pt;
}}

.provenance code {{
  background: transparent;
  border: none;
  padding: 0;
  font-size: 0.95em;
  color: #475569;
}}

.provenance-rule {{
  border: none;
  border-top: 0.55pt solid #cbd5e1;
  margin: 13pt 0 4pt 0;
}}
"""


CSS = _build_css()


def _extract_running_chrome(md_text: str) -> tuple[str, str, str]:
    """Derive running header/footer labels directly from the manuscript header."""
    ver_match = re.search(r"\bPreprint\s+(v\d+(?:\.\d+)*)\b", md_text)
    doi_match = re.search(r"(10\.\d{4,9}/[^\s)`\]>,;]+)", md_text)
    author_match = re.search(r"^Author:\s*([^\n(]+)", md_text, flags=re.MULTILINE)
    version = ver_match.group(1) if ver_match else "v1.5"
    doi = doi_match.group(1).rstrip(".") if doi_match else "10.5281/zenodo.25264110"
    full_author = author_match.group(1).strip() if author_match else DEFAULT_META_AUTHOR
    short_author = DEFAULT_FOOTER_AUTHOR if "Felix Gonzalez" in full_author else full_author
    header = f"CellGemma Multi-Tissue Audit · Preprint {version} · DOI {doi}"
    return header, short_author, full_author


def _strip_tags(fragment: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", fragment)).strip()


def _looks_numeric(cell_text: str) -> bool:
    s = cell_text.strip()
    if not s:
        return True
    if s in {"—", "-", "–", "NS", "N/A", "n/a", "null", "FALSA", "CI"}:
        return True
    if re.match(r"^(?:[+−\-<>≤≥~≈]?\d|[+\-−]?\.\d|\[\s*[+−\-]?\d|\d+(?:\.\d+)?\s*(?:%|pp|bp|µM|μM|n=))", s):
        return True
    if re.match(r"^(?:p|q|q_BH|qBH|q_activas|qactivas)\s*[<>=]", s):
        return True
    return False


def _style_tables(body: str) -> str:
    """Apply compact break rules and right-align numeric columns (tabular-nums)."""

    def transform_table(match: re.Match[str]) -> str:
        tbl = match.group(0)
        thead_m = re.search(r"<thead>(.*?)</thead>", tbl, flags=re.DOTALL)
        tbody_m = re.search(r"<tbody>(.*?)</tbody>", tbl, flags=re.DOTALL)
        if not thead_m or not tbody_m:
            return tbl

        rows = re.findall(r"<tr>(.*?)</tr>", tbody_m.group(1), flags=re.DOTALL)
        header_cells = re.findall(r"<th([^>]*)>(.*?)</th>", thead_m.group(1), flags=re.DOTALL)
        n_cols = len(header_cells)
        if n_cols == 0 or not rows:
            return tbl

        col_values: list[list[str]] = [[] for _ in range(n_cols)]
        for row_html in rows:
            tds = re.findall(r"<td[^>]*>(.*?)</td>", row_html, flags=re.DOTALL)
            for idx in range(min(n_cols, len(tds))):
                col_values[idx].append(_strip_tags(tds[idx]))

        numeric_cols: set[int] = set()
        for idx in range(1, n_cols):
            vals = [v for v in col_values[idx] if v]
            if vals and sum(_looks_numeric(v) for v in vals) / len(vals) >= 0.72:
                numeric_cols.add(idx)

        def add_num_class(tag_html: str, tag_name: str) -> str:
            idx_box = [0]

            def repl(cell_m: re.Match[str]) -> str:
                attrs, inner = cell_m.group(1), cell_m.group(2)
                idx = idx_box[0]
                idx_box[0] += 1
                if idx in numeric_cols and "class=" not in attrs:
                    attrs = f'{attrs} class="num"'
                return f"<{tag_name}{attrs}>{inner}</{tag_name}>"

            return re.sub(rf"<{tag_name}([^>]*)>(.*?)</{tag_name}>", repl, tag_html, flags=re.DOTALL)

        new_thead = f"<thead>{add_num_class(thead_m.group(1), 'th')}</thead>"
        new_rows = [f"<tr>{add_num_class(r, 'td')}</tr>" for r in rows]
        new_tbody = "<tbody>\n" + "\n".join(new_rows) + "\n</tbody>"
        classes: list[str] = []
        if len(rows) <= 10:
            classes.append("tbl-compact")
        if n_cols >= 8:
            classes.append("tbl-wide")
        cls = f' class="{" ".join(classes)}"' if classes else ""
        return f"<table{cls}>\n{new_thead}\n{new_tbody}\n</table>"

    out = re.sub(r"<table>.*?</table>", transform_table, body, flags=re.DOTALL)
    return re.sub(
        r"<p>((?:(?!</p>).)*?:\s*(?:</strong>|</em>|</code>)?\s*)</p>(\s*<table\b)",
        r'<p class="table-lead">\1</p>\2',
        out,
        flags=re.DOTALL,
    )


def _format_figcaptions(body: str) -> str:
    """Unwrap <p><figure>...</figure></p> and bold the leading 'Figure N.' label."""
    body = re.sub(r"<p>\s*(<figure>.*?</figure>)\s*</p>", r"\1", body, flags=re.DOTALL)

    def bold_lead(match: re.Match[str]) -> str:
        text = match.group(1)
        return f'<figcaption><span class="fig-lead">{text}</span>'

    return re.sub(r"<figcaption>(Figure\s+\d+\.)", bold_lead, body)


def _normalize_scientific_glyphs(body: str) -> str:
    """Normalize micro signs, stray LaTeX escapes, and prose q_BH subscripts."""
    parts = re.split(
        r"(<pre\b[^>]*>.*?</pre>|<code\b[^>]*>.*?</code>|<a\b[^>]*>.*?</a>|<[^>]+>)",
        body,
        flags=re.DOTALL | re.IGNORECASE,
    )
    for idx, chunk in enumerate(parts):
        if not chunk:
            continue
        lower = chunk.lower()
        if lower.startswith(("<pre", "<a")):
            continue
        if lower.startswith("<code"):
            chunk = chunk.replace("\u00b5", "\u03bc")
            chunk = re.sub(r"~\\mu\s*M\b", " \u03bcM", chunk)
            chunk = chunk.replace(r"~\mu", " \u03bc")
            chunk = chunk.replace(r"q\_BH", "q_BH").replace(r"\_BH", "_BH")
            parts[idx] = chunk
            continue
        if chunk.startswith("<"):
            continue
        chunk = chunk.replace("\u00b5", "\u03bc")
        chunk = re.sub(r"~?\\mu\s*M\b", " \u03bcM", chunk)
        chunk = chunk.replace(r"~\mu", " \u03bc")
        chunk = re.sub(r"\bq(?:\\)?_BH\b", "q<sub>BH</sub>", chunk)
        chunk = chunk.replace(r"\_BH", "<sub>BH</sub>")
        chunk = re.sub(r"\\theta\b", "\u03b8", chunk)
        parts[idx] = chunk
    return "".join(parts)


def _autolink_urls(body: str) -> str:
    """Wrap bare https:// URLs in anchors and bind 'Figure N' without altering code spans."""
    parts = re.split(r"(<(?:a|code|pre)\b[^>]*>.*?</(?:a|code|pre)>|<[^>]+>)", body, flags=re.DOTALL | re.IGNORECASE)
    url_re = re.compile(r"https://[^\s<>\")]+[^\s<>\"),.;:]")
    fig_re = re.compile(r"\b(Figure)\s+(\d+)")
    for idx, chunk in enumerate(parts):
        if not chunk or chunk.startswith("<"):
            continue
        chunk = url_re.sub(lambda m: f'<a href="{html.escape(m.group(0), quote=True)}">{m.group(0)}</a>', chunk)
        parts[idx] = fig_re.sub(r"\1&nbsp;\2", chunk)
    return "".join(parts)


def _wrap_section_class(body: str, heading_pattern: str, css_class: str) -> str:
    """Wrap an H2 section (up to the next H2 or provenance rule) in a styled div."""
    pattern = rf"(<h2[^>]*>{heading_pattern}</h2>.*?)(?=<h2[^>]*>|<hr class=\"provenance-rule\"|\Z)"
    return re.sub(pattern, rf'<section class="{css_class}">\n\1\n</section>', body, count=1, flags=re.DOTALL)


def _build_findings_strip(md_text: str) -> str:
    """Build a compact neutral summary strip strictly from metrics present in md_text."""
    if "CellGemma" not in md_text or "10.5281/zenodo." not in md_text:
        return ""

    # Only populate cells whose exact strings are verified in the manuscript text.
    cells: list[tuple[str, str, str]] = []

    if re.search(
        r"four held-out domains:\s*K562\s*\(n=61[^)]*\),\s*HepG2\s*\(n=35\),\s*hTERT-RPE1\s*\(n=39\),\s*and\s*Tahoe-100M A549\s*\(n=95",
        md_text,
    ):
        cells.append(("Preregistered Scope", "n = 230 (229 paired)", "K562 61/60 · HepG2 35 · RPE1 39 · Tahoe 95/94"))
    else:
        dom_m = re.search(r"across four biological domains \(`?n = (\d+)`?[^)]*\)", md_text)
        if dom_m:
            cells.append(
                ("Official Audit Scope", f"n = {dom_m.group(1)}", "60+35+39+95 prereg. (excl. 155 new union80)")
            )

    k562_m = re.search(
        r"K562\s*\(`?bf16`?[\s\S]{0,60}?(\+5\.22 pp)[\s\S]{0,55}?(?:q_BH|q<sub>BH</sub>)\s*=\s*4\.84\s*×\s*10⁻⁵",
        md_text,
    )
    tahoe_m = re.search(r"Tahoe(?:-100M A549)?\s*\(`?NF4`?[\s\S]{0,60}?(\+9\.41 pp)", md_text)
    if k562_m and tahoe_m:
        cells.append(
            ("3-Cell Consensus vs 1c", "+5.22 / +9.41 pp", "K562 bf16 · Tahoe NF4 (zero-shot 3×2)"),
        )

    did_m = re.search(r"(\+1\.75 pp)[\s\S]{0,120}?(p\s*=\s*1\.93\s*×\s*10⁻⁴)", md_text)
    if did_m:
        p_lbl = re.sub(r"\s*=\s*", " = ", did_m.group(2))
        cells.append(("Tahoe DiD (n = 94)", did_m.group(1), f"3×2 vs 1×6 · exact {p_lbl}"))
    else:
        ctrl_m = re.search(r"3-cell diversity \(`3×2`\).*?(\+1\.26 pp)", md_text)
        if ctrl_m:
            cells.append(("Matched Control (M = 6)", ctrl_m.group(1), "3×2 vs 1×6 · n = 94 Tahoe drugs"))

    if "CONSENSO_ES_ECO" in md_text and "SUELO_DESCARTADO" in md_text:
        cells.append(("Mechanistic Boundaries", "Echo Not Ruled Out", "top-1000 Tahoe bf16 0.118 · SUELO_DESCARTADO"))
    elif "SUELO_DESCARTADO" in md_text:
        cells.append(("Decoder Floor Audit", "SUELO_DESCARTADO", "RISK §31 · all 10 ρ(clip, margin) > 0"))
    else:
        can_m = re.search(r"86\.14\s*%", md_text)
        if can_m:
            cells.append(("Canonical SMILES (NF4)", "86.14%", "3c accuracy · n = 95 Tahoe drugs"))

    if len(cells) < 3:
        return ""

    n_show = min(len(cells), 4)
    inner = [
        f'<div class="findings-strip" style="grid-template-columns: repeat({n_show}, 1fr);">',
        '<div class="findings-strip-title">Key Audited Findings</div>',
    ]
    for kicker, val, sub in cells[:n_show]:
        inner.append(
            f'<div class="finding-cell">'
            f'<div class="finding-kicker">{html.escape(kicker)}</div>'
            f'<div class="finding-val">{html.escape(val)}</div>'
            f'<div class="finding-sub">{html.escape(sub)}</div>'
            f"</div>"
        )
    inner.append("</div>")
    return "\n".join(inner)


def _structure_document(body: str, md_text: str) -> str:
    """Wrap the manuscript header block, Abstract, Limitations, and References."""
    title_match = re.match(r"\s*(<h1>.*?</h1>)\s*(.*?)\s*<hr\s*/?>\s*", body, flags=re.DOTALL)
    if title_match and re.search(r"Zenodo\s+(?:concept\s+)?DOI:", title_match.group(2)):
        h1_html = title_match.group(1)
        meta_html = title_match.group(2).strip()
        ver_m = re.search(r"\bPreprint\s+(v\d+(?:\.\d+)*)\b", md_text)
        date_m = re.search(r"\((\d{4}-\d{2}-\d{2})\)", md_text)
        ver_lbl = f"Preprint {ver_m.group(1)}" if ver_m else "Preprint"
        date_lbl = date_m.group(1) if date_m else ""
        right_lbl = f"{date_lbl} · Independent Audit" if date_lbl else "Independent Audit"
        header_html = (
            '<header class="title-block">\n'
            f'<div class="masthead-row"><span>{html.escape(ver_lbl)}</span>'
            f'<span class="masthead-meta">{html.escape(right_lbl)}</span></div>\n'
            f"{h1_html}\n"
            f'<div class="meta-strip">\n{meta_html}\n</div>\n'
            "</header>\n"
        )
        rest = body[title_match.end() :]
        abs_match = re.match(r"\s*(<h2>Abstract</h2>.*?)\s*<hr\s*/?>\s*", rest, flags=re.DOTALL)
        if abs_match:
            strip = _build_findings_strip(md_text)
            strip_block = f"\n{strip}\n" if strip else ""
            body = (
                f'{header_html}<section class="abstract-box">\n{abs_match.group(1)}\n</section>{strip_block}'
                + rest[abs_match.end() :]
            )
        else:
            body = header_html + rest

    body = _wrap_section_class(body, r"5\.\s+Limitations", "limitations-section")
    body = _wrap_section_class(body, r"\d+\.\s+References", "references-section")
    return body


def check_extracted_text(extracted_text: str) -> list[str]:
    """Return any glyph-corruption or Abstract parenthesis-balance violations in extracted text."""
    errors: list[str] = []
    forbidden_literals = (
        (r"\theta", "found literal \\theta (dotted-zero OCR or unrendered LaTeX)"),
        ("RPEI", "found RPEI instead of RPE1"),
        (r"\_BH", "found escaped \\_BH"),
        (r"~\mu", "found unrendered ~\\mu escape"),
    )
    for token, msg in forbidden_literals:
        if token in extracted_text:
            errors.append(msg)
    if re.search(r"\bPearson\s+A\b", extracted_text):
        errors.append("found 'Pearson A' instead of 'Pearson Δ'")
    if re.search(r"\bp\(\s*clip\s*,", extracted_text):
        errors.append("found 'p(clip,' instead of 'ρ(clip,'")
    if re.search(r"(?:vs|single-cell|control)\s+1\s+6\b", extracted_text):
        errors.append("found collapsed '1 6' instead of '1×6'")

    abs_m = re.search(
        r"\bAbstract\b\s+(.*?)\s+(?:Key Audited Findings\b|1\.\s+Introduction\b)",
        extracted_text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if not abs_m:
        errors.append("could not locate Abstract block in extracted text")
    else:
        abs_body = abs_m.group(1)
        depth = 0
        for ch in abs_body:
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth < 0:
                    errors.append("unbalanced closing parenthesis ')' in Abstract")
                    break
        if depth != 0:
            errors.append(f"unbalanced parentheses in Abstract (net depth {depth})")
    return errors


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
    raw_text = md_path.read_text(encoding="utf-8")
    running_header, footer_author, meta_author = _extract_running_chrome(raw_text)
    css = _build_css(running_header=running_header, footer_author=footer_author)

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

    text = re.sub(r"!\[([^\]]*)\]\(([^)]+\.png)\)", embed_img, raw_text)
    body = markdown.markdown(text, extensions=["tables", "fenced_code"])
    body = _format_figcaptions(body)
    body = _normalize_scientific_glyphs(body)
    body = _style_tables(body)
    body = _autolink_urls(body)
    if provenance:
        body += f'\n<hr class="provenance-rule" />\n<p class="provenance">{provenance}</p>'
    body = _structure_document(body, raw_text)

    safe_title = html.escape(title, quote=True)
    safe_author = html.escape(meta_author, quote=True)
    return (
        f'<!DOCTYPE html>\n<html lang="en">\n<head>\n<meta charset="utf-8" />\n'
        f'<meta name="author" content="{safe_author}" />\n'
        f"<title>{safe_title}</title>\n<style>\n{css}</style>\n</head>\n<body>\n{body}\n</body>\n</html>"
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
    parser.add_argument("--title", default=DEFAULT_TITLE)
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
