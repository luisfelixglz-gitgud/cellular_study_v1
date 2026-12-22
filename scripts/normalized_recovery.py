"""Normalized Recovery del lote retenido frente a la verdad de Nadig & Replogle.

Que calcula, con las metricas del informe para NUESTRA casilla, "Unseen Gene:
K562" [paper M.2.3]:

- **Pearson Delta** sobre todos los genes compartidos, primaria [paper M.3.3.2].
- **DE Spearman LFC** sobre los DEG significativos de la verdad (FDR < 0.05),
  descriptiva y, a diferencia de Pearson, invariante a las unidades.
- El **mean-shift** [paper Ec. M.12] calculado por nosotros sobre los MISMOS
  genes, que es el competidor a batir. El Go/No-Go es `NR(modelo) > NR(mean-shift)`,
  no `NR > 0`.
- **Normalized Recovery** [paper Ec. M.13] con techo y suelo PRESTADOS de las
  tablas publicadas (Pearson Delta: techo .902, control -.001). Prestados y
  declarados como tales: el techo propio necesita las celulas, que estan en un
  bucket de pago.

Unidades, que es la trampa de todo esto. Nuestro delta sale de `log1p` natural
sobre pseudobulk normalizado, igual que el informe [paper M.2.2]; la verdad de
Arc viene en `log2_fold_change`. Pearson es invariante a un factor constante de
unidades, asi que el `ln 2` no molesta, pero el desplazamiento de `log1p` frente
a un cociente de medias NO es un reescalado lineal: la comparacion con el .453
publicado es APROXIMADA y el informe de salida lo dice. Spearman no tiene ese
problema.

Uso:
    uv run python scripts/normalized_recovery.py \
        --run-dir data/holdout_runs/k562 \
        --truth de_K562.parquet \
        --out data/reports/normalized_recovery.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from biolab import degeneration as dg  # noqa: E402
from biolab import recovery as rec  # noqa: E402
from biolab import run_dir as rd  # noqa: E402

EXIT_ENV, EXIT_LOAD, EXIT_TRUTH = 2, 4, 5
# Mezclar precisiones o contratos en un directorio contamina la mediana en silencio.
EXIT_MIXED = 7
# Minimo de dianas para que una mediana y su IQR digan algo. Provisional y
# declarado como tal: no sale del informe, sale de que con menos de diez dianas
# el IQR es ruido. Por debajo de este numero el informe sale marcado y el script
# lo grita, en vez de publicar una mediana de tres.
MIN_TARGETS_FOR_MEDIAN = 10
# Tamano del conjunto por magnitud que sustituye a los DEG significativos cuando
# la verdad no trae p ajustado. 100 es el mayor K que publica el informe para las
# metricas restringidas a DEG [paper M.3.3.1], no una eleccion nuestra.
TOP_K_MAGNITUD = 100
FDR = 0.05


def align(pred: Mapping[str, float], truth: Mapping[str, float]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Vectores alineados por simbolo, solo con los genes que estan en los dos.

    Alinear por posicion seria el error clasico: el vocabulario del decoder y el
    de la verdad no tienen ni el mismo tamano ni el mismo orden.
    """
    shared = sorted(set(pred) & set(truth))
    a = np.array([pred[g] for g in shared], dtype=float)
    b = np.array([truth[g] for g in shared], dtype=float)
    return a, b, shared


def read_truth(
    path: Path,
    wanted: Iterable[str] | None = None,
    target_col: str = "target",
    gene_col: str = "feature",
) -> dict[str, dict[str, dict]]:
    """La verdad de Arc, agrupada por diana: `{diana: {gen: {lfc, p_adj}}}`.

    Se queda con el log2FC y el p ajustado: lo primero es el delta observado y lo
    segundo define el conjunto de DEG significativos que pide la metrica.

    Se lee por lotes y solo con las cuatro columnas que hacen falta, y si se pasa
    `wanted` se descarta cada lote antes de convertirlo a objetos de Python. El
    parquet de K562 pesa 295 MB comprimidos y lleva una fila por (diana, gen) de
    toda la libreria esencial: materializarlo entero en diccionarios se come mas
    memoria que la que tiene una maquina de Colab, y el piloto solo necesita 20
    dianas de las ~2.000 del archivo.
    """
    import pyarrow.parquet as pq

    keep = {str(t).upper() for t in wanted} if wanted is not None else None
    pf = pq.ParquetFile(path)
    cols = set(pf.schema_arrow.names)
    missing = {target_col, gene_col, "log2_fold_change"} - cols
    if missing:
        raise ValueError(f"{path}: faltan columnas {sorted(missing)}; hay {sorted(cols)}")
    has_padj = "p_adj" in cols
    # Las medias absolutas son el camino bueno: con ellas el delta de la verdad
    # sale en la escala del informe y con SU control, sin convertir el log2FC.
    has_means = {"target_mean", "ref_mean"} <= cols
    columns = [target_col, gene_col, "log2_fold_change"]
    if has_padj:
        columns.append("p_adj")
    if has_means:
        columns += ["target_mean", "ref_mean"]
    out: dict[str, dict[str, dict]] = {}
    for batch in pf.iter_batches(batch_size=200_000, columns=columns):
        data = batch.to_pydict()
        for i, tgt in enumerate(data[target_col]):
            target = str(tgt).upper()
            if keep is not None and target not in keep:
                continue
            entry = {
                "lfc": float(data["log2_fold_change"][i]),
                "p_adj": float(data["p_adj"][i]) if has_padj else None,
            }
            if has_means:
                entry["target_mean"] = float(data["target_mean"][i])
                entry["ref_mean"] = float(data["ref_mean"][i])
            out.setdefault(target, {})[str(data[gene_col][i]).upper()] = entry
    return out


def run_targets(paths: Iterable[Path]) -> list[str]:
    """Dianas que hay en el lote, para no leer de la verdad las ~2.000 restantes."""
    out: list[str] = []
    for path in paths:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            print(f"[aviso] JSON ilegible omitido: {path} ({exc})", file=sys.stderr)
            continue
        out.append(str(data.get("target", path.stem)).upper())
    return out


def predicted_delta(texts: Sequence[str], control, decoder) -> tuple[dict[str, float], int]:
    """Delta predicho por diana: media del LFC decodificado sobre las replicas.

    Se decodifica el PREFIJO aprovechable de cada replica, no el texto entero
    (misma puerta que el lote). Devuelve tambien cuantas replicas entraron: una
    replica sin prefijo no cuenta y hay que poder verlo.
    """
    from biolab import cellgemma as cg

    stack: list[np.ndarray] = []
    for text in texts:
        prefix = dg.prefix_text(text)
        if not prefix:
            continue
        stack.append(cg.decode_lfc(prefix, control, decoder).lfc)
    if not stack:
        return {}, 0
    mean = np.mean(np.vstack(stack), axis=0)
    return dict(zip(control.genes, (float(x) for x in mean), strict=True)), len(stack)


def score_target(
    pred: Mapping[str, float],
    truth_genes: Mapping[str, dict],
    ms_delta: Mapping[str, float],
    ctrl: Mapping[str, float] | None = None,
    mean_scale: float = 1.0,
) -> dict:
    """Metricas de una diana para el modelo y para el mean-shift, sobre los
    mismos genes compartidos.

    `ctrl` es la expresion del control por gen. Con ella el log2FC de la verdad se
    lleva a la escala del informe (diferencia de log1p, `rec.truth_delta`), que es
    la unica en la que la correlacion con nuestra prediccion significa algo. Sin
    ella se correlaciona contra el log2FC crudo, que es lo que se midio el
    2026-12-12 y dio ~0 incluso para el mean-shift.
    """
    # Los tres vectores se alinean sobre los MISMOS genes. Alinear el mean-shift
    # por separado parecia equivalente porque cubre las 18.238 entradas del
    # decoder, pero con un control o un prior incompletos daba vectores de
    # longitudes distintas y reventaba al correlacionar.
    clave = "lfc" if any("lfc" in v for v in truth_genes.values()) else "delta"
    lfc = {g: v[clave] for g, v in truth_genes.items() if g in ms_delta}
    model, obs_lfc, shared = align(pred, lfc)
    shift = np.array([ms_delta[g] for g in shared], dtype=float)
    con_delta = bool(shared) and all("delta" in truth_genes[g] for g in shared)
    con_medias = bool(shared) and all("ref_mean" in truth_genes[g] for g in shared)
    if con_delta:
        obs = np.array([truth_genes[g]["delta"] for g in shared], dtype=float)
        scale = "delta_log1p_pseudobulk"
    elif con_medias:
        obs = rec.delta_from_means(
            np.array([truth_genes[g]["target_mean"] for g in shared], dtype=float),
            np.array([truth_genes[g]["ref_mean"] for g in shared], dtype=float),
            mean_scale,
        )
        scale = "delta_log1p_medias_de_la_verdad"
    elif ctrl is not None and shared:
        obs = rec.truth_delta(obs_lfc, np.array([ctrl[g] for g in shared], dtype=float))
        scale = "delta_log1p_control_propio"
    else:
        obs = obs_lfc
        scale = "log2fc_crudo"
    # Una verdad sin p ajustado (un pseudobulk) no tiene DEG significativos: la
    # ausencia es None, nunca un significativo inventado.
    sig = np.array([(truth_genes[g].get("p_adj") or 1.0) < FDR for g in shared], dtype=bool)
    out = {
        "n_genes_shared": len(shared),
        "n_significant": int(sig.sum()),
        "truth_scale": scale,
        "pearson_delta": {
            "model": rec.pearson(model, obs).value,
            "mean_shift": rec.pearson(shift, obs).value,
        },
        "pearson_delta_log2fc_crudo": {
            "model": rec.pearson(model, obs_lfc).value,
            "mean_shift": rec.pearson(shift, obs_lfc).value,
        },
        "de_spearman_lfc": {
            "model": rec.spearman(model[sig], obs[sig]).value if sig.sum() >= 3 else None,
            "mean_shift": rec.spearman(shift[sig], obs[sig]).value if sig.sum() >= 3 else None,
        },
    }
    # Un pseudobulk no trae p ajustado, asi que el conjunto de DEG del informe
    # (FDR < 0.05, Wilcoxon) no se puede reproducir. El de mayor magnitud si, y
    # entonces la metrica se llama otra cosa y no se compara con la publicada.
    if sig.sum() < 3 and len(shared) >= TOP_K_MAGNITUD:
        top = np.argsort(-np.abs(obs))[:TOP_K_MAGNITUD]
        out[f"spearman_top{TOP_K_MAGNITUD}_magnitud"] = {
            "model": rec.spearman(model[top], obs[top]).value,
            "mean_shift": rec.spearman(shift[top], obs[top]).value,
        }
    for metric, pub in (
        ("pearson_delta", "pearson_delta"),
        ("pearson_delta_log2fc_crudo", "pearson_delta"),
        ("de_spearman_lfc", "de_spearman_lfc"),
    ):
        ref = rec.PUBLISHED_K562[pub]
        out[metric]["nr_model"] = rec.normalized_recovery(out[metric]["model"], ref["control"], ref["upper"])
        out[metric]["nr_mean_shift"] = rec.normalized_recovery(out[metric]["mean_shift"], ref["control"], ref["upper"])
    return out


def caveats(pseudobulk: bool) -> list[str]:
    """Avisos que corresponden a la verdad que se esta usando, no a las dos.

    El aviso del log2FC solo aplica a la tabla de DE; dejarlo en el camino del
    pseudobulk es decirle al lector que hay una aproximacion que ya no existe.
    """
    comunes = [
        "Techo y suelo PRESTADOS de las tablas publicadas para 'Unseen Gene: K562' "
        "[paper Tablas A.9 y A.16]: no es nuestro split-half, que necesita las celulas.",
        "El delta se promedia sobre las replicas, y las replicas del piloto comparten celula "
        "control, asi que su dispersion mide ruido de muestreo y no variacion de estado celular.",
        "La diferencia de las medianas NO es la mediana de las diferencias: el Go/No-Go se lee "
        "en el bloque `margen`, que compara diana por diana.",
    ]
    if pseudobulk:
        return comunes + [
            "La verdad es el pseudobulk de Replogle 2022 normalizado a 12.142 + log1p, la misma "
            "escala que la prediccion: no hay conversion de unidades. Pero NO es el archivo del "
            "benchmark, que filtra por Score >= 3.7 [paper Tabla A.3], asi que el .453 publicado "
            "es una referencia aproximada y lo comparable es el margen contra el mean-shift.",
            "Ese archivo no trae p ajustado: DE Spearman LFC no se puede reproducir y en su lugar "
            "va spearman_top100_magnitud, que es otra metrica.",
        ]
    return comunes + [
        "La verdad de Arc viene en log2_fold_change y nuestra prediccion en log1p natural. "
        "Si el archivo trae target_mean y ref_mean el delta se calcula con ellas y no hay "
        "conversion; si no, se convierte con nuestra celula control y la comparacion con el "
        ".453 publicado es aproximada.",
    ]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-dir", type=Path, required=True, help="JSON por diana de generate_holdout_batch.py")
    ap.add_argument("--truth", type=Path, help="de/K562.parquet de arcinstitute/PIE_...")
    ap.add_argument(
        "--truth-bulk",
        type=Path,
        help="K562_gwps_raw_bulk_01.h5ad de Replogle 2022 (figshare 20029387). Cubre las dianas "
        "retenidas, que la tabla de DE de la libreria esencial no cubre (RISK 4q)",
    )
    ap.add_argument(
        "--effect-p",
        type=float,
        default=0.05,
        help="umbral del p del test de energia de la VERDAD (nunca del modelo) para el "
        "subconjunto 'con efecto detectado'; no filtra el calculo principal",
    )
    ap.add_argument(
        "--core-control",
        action="store_true",
        help="usar solo las filas non-targeting marcadas core_control como control",
    )
    ap.add_argument("--dataset", default="k562")
    ap.add_argument("--model-id", default="google/cellgemma-e4b")
    ap.add_argument("--cell-idx", type=int, default=0, help="celula control del contrato, la del lote")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "data" / "reports" / "normalized_recovery.json")
    a = ap.parse_args(argv)

    if not a.run_dir.is_dir():
        print(f"FALLO: no existe el directorio {a.run_dir}")
        return EXIT_ENV
    if (a.truth is None) == (a.truth_bulk is None):
        print("FALLO: hace falta --truth (tabla de DE) o --truth-bulk (pseudobulk), y solo una")
        return EXIT_ENV
    verdad = a.truth if a.truth is not None else a.truth_bulk
    if not verdad.exists():
        print(f"FALLO: no existe la verdad {verdad}")
        return EXIT_ENV

    from biolab import cellgemma as cg

    runs = sorted(a.run_dir.glob("*.json"))
    if not runs:
        print(f"FALLO: {a.run_dir} no tiene ningun JSON de lote")
        return EXIT_ENV

    try:
        homog = rd.assert_homogeneous(runs, lambda p: json.loads(p.read_text(encoding="utf-8")))
    except rd.MixedRunDirError as exc:
        print(f"FALLO: {exc}")
        return EXIT_MIXED
    print(f"directorio homogeneo: precision {homog['precision']}, {homog['n_ficheros']} ficheros")

    bulk = None
    try:
        if a.truth_bulk is not None:
            from biolab import truth_bulk as tb

            bulk = tb.read_bulk_truth(a.truth_bulk, wanted=set(run_targets(runs)), core_control_only=a.core_control)
            truth = {t: bulk.as_mapping(t) for t in bulk.delta}
        else:
            truth = read_truth(a.truth, wanted=run_targets(runs))
    except Exception as exc:
        print(f"FALLO leyendo la verdad {verdad}: {type(exc).__name__}: {exc}")
        return EXIT_TRUTH
    efecto_p = dict(bulk.effect_p) if bulk is not None else {}
    if bulk is not None:
        print(
            f"pseudobulk: {len(bulk.genes)} genes, control = media de {bulk.n_control_rows} filas "
            f"non-targeting{' (core_control)' if bulk.core_control_only else ''}, "
            f"profundidad {bulk.depth:g}; filas por diana {sorted(set(bulk.n_rows.values()))}"
        )
    primera = next(iter(truth.values()), {})
    total = sum(v.get("ref_mean", 0.0) or 0.0 for v in primera.values())
    mean_scale, escala_medias = rec.infer_mean_scale(total) if total else (1.0, "sin_medias")
    print(
        f"escala de las medias de la verdad: {escala_medias} (suma de ref_mean {total:.4g}) -> factor {mean_scale:.4g}"
    )

    faltan = sorted(set(run_targets(runs)) - set(truth))
    cobertura = {
        "n_targets_lote": len(runs),
        "n_targets_en_la_verdad": len(truth),
        "ausentes_de_la_verdad": faltan,
        "minimo_para_mediana": MIN_TARGETS_FOR_MEDIAN,
        "suficiente_para_mediana": len(truth) >= MIN_TARGETS_FOR_MEDIAN,
    }
    print(f"verdad: {len(truth)} de {len(runs)} dianas del lote estan en {verdad.name}")
    if faltan:
        print(f"  ausentes ({len(faltan)}): {', '.join(faltan)}")
    if not cobertura["suficiente_para_mediana"]:
        print(
            f"\n  AVISO DE COBERTURA: solo {len(truth)} dianas evaluables, menos de "
            f"{MIN_TARGETS_FOR_MEDIAN}. La mediana y el IQR de abajo NO sirven para "
            f"decidir el Go/No-Go: la verdad no cubre el lote.\n"
        )

    try:
        controls = cg.load_hub_json("controls_sample.json", a.model_id)
        decoder, mean_deltas = cg.load_decoder(a.dataset, a.model_id)
        control = cg.load_control_cell(a.dataset, a.cell_idx, controls, mean_deltas)
    except Exception as exc:
        print(f"FALLO cargando el decoder/control de {a.dataset}: {type(exc).__name__}: {exc}")
        return EXIT_LOAD

    md = np.array([float(mean_deltas[g]) for g in control.genes], dtype=float)
    ms_vec = rec.mean_shift_delta(md, control.ctrl_expr)
    ms_delta = dict(zip(control.genes, (float(x) for x in ms_vec), strict=True))
    ctrl_map = dict(zip(control.genes, (float(x) for x in control.ctrl_expr), strict=True))

    report: dict = {
        "dataset": a.dataset,
        "model_id": a.model_id,
        "cell_idx": a.cell_idx,
        "fdr": FDR,
        "verdad": str(verdad),
        "verdad_tipo": "pseudobulk_gwps" if bulk is not None else "tabla_de",
        "published_reference": rec.PUBLISHED_K562,
        "caveats": caveats(bulk is not None),
        "escala_medias_verdad": escala_medias,
        "cobertura": cobertura,
        "by_target": {},
    }

    for path in runs:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            print(f"[aviso] JSON ilegible omitido: {path} ({exc})", file=sys.stderr)
            report["by_target"][path.stem.upper()] = {"skipped": f"ilegible: {exc}"}
            continue
        target = str(data.get("target", path.stem)).upper()
        if target not in truth:
            report["by_target"][target] = {"skipped": "la diana no esta en la verdad"}
            continue
        texts = [r.get("text", "") for r in data.get("replicates", []) if (r.get("stats") or {}).get("usable")]
        pred, n_used = predicted_delta(texts, control, decoder)
        if not pred:
            report["by_target"][target] = {"skipped": "ninguna replica con prefijo aprovechable"}
            continue
        row = score_target(pred, truth[target], ms_delta, ctrl=ctrl_map, mean_scale=mean_scale)
        row["n_replicates_used"] = n_used
        report["by_target"][target] = row
        p = row["pearson_delta"]
        print(
            f"  {target:<12} genes {row['n_genes_shared']:>6}  sig {row['n_significant']:>5}  "
            f"PearsonD modelo {p['model']:.3f}  mean-shift {p['mean_shift']:.3f}  "
            f"NR {p['nr_model']:.3f} vs {p['nr_mean_shift']:.3f}"
            if p["model"] is not None and p["mean_shift"] is not None
            else f"  {target:<12} sin metrica"
        )

    scored = [v for v in report["by_target"].values() if "pearson_delta" in v]
    for metric in ("pearson_delta", "pearson_delta_log2fc_crudo", "de_spearman_lfc"):
        for who in ("model", "mean_shift", "nr_model", "nr_mean_shift"):
            vals = [v[metric][who] for v in scored if v[metric][who] is not None]
            report.setdefault("summary", {}).setdefault(metric, {})[who] = (
                {
                    "n": len(vals),
                    "median": float(np.median(vals)),
                    "iqr": float(np.percentile(vals, 75) - np.percentile(vals, 25)),
                }
                if vals
                else {"n": 0, "median": None, "iqr": None}
            )
    # El Go/No-Go es pareado: el mismo par de predicciones sobre la misma verdad.
    nombres = [t for t, v in report["by_target"].items() if "pearson_delta" in v]
    for metric in ("pearson_delta", "de_spearman_lfc"):
        filas = [report["by_target"][t][metric] for t in nombres]
        mod = [f["model"] if f["model"] is not None else np.nan for f in filas]
        ms = [f["mean_shift"] if f["mean_shift"] is not None else np.nan for f in filas]
        bloque = {"todas": rec.paired_margin(mod, ms)}
        if efecto_p:
            con = [i for i, t in enumerate(nombres) if efecto_p.get(t, 1.0) < a.effect_p]
            bloque["con_efecto_detectado"] = {
                **rec.paired_margin([mod[i] for i in con], [ms[i] for i in con]),
                "umbral_p": a.effect_p,
                "dianas": [nombres[i] for i in con],
            }
        report.setdefault("margen", {})[metric] = bloque

    if scored:
        m = report["margen"]["pearson_delta"]["todas"]
        print(
            f"\nMARGEN Pearson Delta (modelo - mean-shift, diana por diana, n={m['n']}): "
            f"mediana {m['median']:+.4f}  IQR {m['iqr']:.4f}  "
            f"gana {m['wins']}/pierde {m['losses']}/empata {m['ties']}  "
            f"p de signos {m['sign_test_p']:.3f}"
        )
        sub = report["margen"]["pearson_delta"].get("con_efecto_detectado")
        if sub and sub["n"]:
            print(
                f"  solo dianas con efecto (p<{sub['umbral_p']}, n={sub['n']}): "
                f"mediana {sub['median']:+.4f}  gana {sub['wins']}/pierde {sub['losses']}  "
                f"p de signos {sub['sign_test_p']:.3f}"
            )
        s = report["summary"]["pearson_delta"]
        print(
            f"\nPearson Delta (mediana de {len(scored)} dianas): modelo {s['model']['median']}  mean-shift {s['mean_shift']['median']}"
        )
        print(f"NR (techo prestado .902): modelo {s['nr_model']['median']}  mean-shift {s['nr_mean_shift']['median']}")
        print("Publicado para esta casilla: NR modelo 0.503, mean-shift 0.374 [paper Tabla A.9]")
        if not cobertura["suficiente_para_mediana"]:
            print(
                f"  NO DECIDIBLE: {len(scored)} dianas con metrica, menos de "
                f"{MIN_TARGETS_FOR_MEDIAN}. Cifras descriptivas, no Go/No-Go."
            )
    for c in report["caveats"]:
        print(f"  AVISO: {c}")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"\nInforme: {a.out}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
