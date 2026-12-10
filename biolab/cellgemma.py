"""Contrato oficial de CellGemma: prompt, parseo y ExpressionDecoder.

Adaptado de la guia oficial "Predict cellular perturbations with CellGemma"
(https://gemma.ai/models/cellgemma/inference/, leida el 2026-12-10). El preambulo
y la arquitectura se copian tal cual: la guia advierte que reescribir el
preambulo, anadir un system prompt o un token <|think|> degrada las predicciones.

Dos etapas:
  1. CellGemma recibe el control (`Source:`, top-1000 genes por expresion) y la
     linea base del dataset (`Mean Global prediction:`) y devuelve una lista
     ordenada de genes residuales `+GEN` / `-GEN`.
  2. Un ExpressionDecoder del dataset (`decoders/<dataset>/`) convierte signo y
     rango en el residual continuo por gen. LFC = baseline + residual - control.

Este modulo no importa torch al cargarse: el prompt y el parseo se prueban en CI
sin GPU. Lo que necesita torch lo importa dentro de la funcion.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

# --- constantes de la guia oficial (el modelo se entreno con ellas)
PROMPT_INSTRUCTION = (
    "Examine how the single-cell sample, captured in 'Source:', responds"
    " transcriptionally to the perturbation under the stated experimental"
    " conditions. You are given the dataset-wide average prediction in 'Mean"
    " Global prediction:' and you need to predict the residual from that mean"
    " to the true final expression."
)
SOURCE_TOP_K = 1000
MEAN_GLOBAL_TASK_ONE_HOT: tuple[float, ...] = (0.0,) * 7 + (1.0,)
# 8192: limite de la guia para que el modelo termine la lista completa, el que
# usan los benchmarks de la model card. Su quickstart usa 50, que la trunca.
OFFICIAL_MAX_NEW_TOKENS = 8192

# Solo lo que la guia documenta: knockdown CRISPR en K562 -> controles y decoder
# "k562". Cualquier otra combinacion no tiene decoder validado y falla ruidosa.
KNOCKDOWN_DATASETS: Mapping[str, str] = {"K562": "k562"}
KNOCKDOWN_ACTIONS = frozenset({"crispr_ko"})


class ContractUnsupported(ValueError):
    """La jugada no se puede expresar en el contrato oficial."""


@dataclass(frozen=True)
class ControlCell:
    """Celula control de `controls_sample.json` con su linea base del dataset."""

    dataset: str
    genes: tuple[str, ...]
    ctrl_expr: np.ndarray
    baseline: np.ndarray  # max(0, ctrl_expr + mean_delta_global)


# ------------------------------------------------------------------- prompt
def build_source_sentence(expr: np.ndarray, gene_names: Sequence[str], top_k: int = SOURCE_TOP_K) -> str:
    """Vector de expresion -> top-K genes con expresion > 0, de mayor a menor."""
    ranked = [gene_names[i] for i in np.argsort(expr)[::-1] if expr[i] > 0]
    return " ".join(ranked[:top_k])


def build_prompt(perturbation_text: str, control: ControlCell) -> str:
    """Plantilla fija del contrato. El orden de las secciones es parte de el."""
    return (
        f"{PROMPT_INSTRUCTION}\n\n"
        f"{perturbation_text}\n\n"
        f"Source: {build_source_sentence(control.ctrl_expr, control.genes)}\n\n"
        f"Mean Global prediction: {build_source_sentence(control.baseline, control.genes)}\n"
        "Target: "
    )


def knockdown_text(target_gene: str, kg_sentences: Mapping[str, str]) -> str:
    """Un knockdown se describe con la frase del grafo de conocimiento, NO con el
    simbolo del gen: asi se entreno el modelo."""
    try:
        sentence = kg_sentences[target_gene]
    except KeyError as exc:
        raise ContractUnsupported(
            f"{target_gene} no esta en kg_sentences.json: el contrato oficial no admite el simbolo a secas"
        ) from exc
    return f"Gene knockdown: {sentence.strip()}"


def drug_text(drug_name: str, smiles: str, concentration_um: float) -> str:
    return f"Drug name: {drug_name}\nDrug SMILES: {smiles}\nConcentration: {concentration_um} uM"


def wrap_turns(prompt: str) -> str:
    """Turnos de Gemma 4. Se tokeniza con add_special_tokens=False para no
    duplicar <bos>."""
    return f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n"


# ------------------------------------------------------------------- parseo
def parse_output_sentence(sentence: str, gene_to_idx: Mapping[str, int]) -> tuple[list[str], list[str]]:
    """Separa la salida en genes subidos y bajados, en orden de rango.

    Descarta los que no estan en el vocabulario del dataset. NO rellena ni
    reordena: el rango es la senal (los primeros tienen el residual mayor).
    """
    tokens = sentence.split()
    up = [t[1:].upper() for t in tokens if t.startswith("+")]
    down = [t[1:].upper() for t in tokens if t.startswith("-")]
    return [g for g in up if g in gene_to_idx], [g for g in down if g in gene_to_idx]


def decoder_features(up: Sequence[str], down: Sequence[str], gene_to_idx: Mapping[str, int]) -> tuple[list, list]:
    """Rasgos del decoder: [direccion, rango, len(up), len(down)] + one-hot de la
    tarea, mas el indice de cada gen. Sin genes conocidos, listas vacias."""
    features, indices = [], []
    for is_up, genes in ((1.0, up), (0.0, down)):
        for rank, gene in enumerate(genes):
            features.append([is_up, float(rank), float(len(up)), float(len(down)), *MEAN_GLOBAL_TASK_ONE_HOT])
            indices.append(gene_to_idx[gene])
    return features, indices


# ------------------------------------------------- etapa 2: ExpressionDecoder
def build_decoder(input_dim: int, hidden_dims: Sequence[int], max_exp_arg: float = 88.0):
    """ExpressionDecoder de la guia oficial: MLP que reconstruye el delta a partir
    de los rasgos de rango y la expresion basal.

    Concatena `control_expression` al vector de rasgos (input_dim + 1), aplica
    BatchNorm1d y acota los deltas negativos con una exponencial suave, de modo que
    baseline + delta nunca baje de cero. La arquitectura y el clamp vienen de la
    guia: cambiarlos invalida los pesos publicados.
    """
    import torch
    from torch import nn

    class ExpressionDecoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.input_dim = input_dim
            self.max_exp_arg = max_exp_arg
            self.bn0 = nn.BatchNorm1d(input_dim + 1)
            layers: list = [self.bn0]
            d = input_dim + 1
            for h in hidden_dims:
                layers += [nn.Linear(d, h), nn.ReLU()]
                d = h
            self.mlp = nn.Sequential(*layers, nn.Linear(d, 1))

        def forward(self, features, control_expression):
            eps = 1e-6
            ctrl = control_expression.view(-1, 1)
            x = self.mlp(torch.cat([features, ctrl], dim=1))
            ctrl_safe = ctrl - torch.where(x >= 0, eps, -eps)
            exp_term = (x / ctrl_safe).clamp(max=self.max_exp_arg)
            neg_delta = ctrl_safe * (torch.exp(exp_term) - 1.0)
            return torch.where(x > 0, x, neg_delta) + eps

    return ExpressionDecoder()


def decode_lfc(response_text: str, control: ControlCell, decoder) -> tuple[np.ndarray, np.ndarray]:
    """Lista `+GEN`/`-GEN` -> (expresion predicha, LFC predicho) por gen.

    Los genes que el modelo no menciona quedan con residual 0: su prediccion es la
    linea base del dataset, que es exactamente lo que significa "residual".
    """
    import torch

    gene_to_idx = {g: i for i, g in enumerate(control.genes)}
    up, down = parse_output_sentence(response_text, gene_to_idx)
    residual = np.zeros_like(control.baseline)
    features, indices = decoder_features(up, down, gene_to_idx)
    if features:
        with torch.no_grad():
            deltas = decoder(
                torch.tensor(features, dtype=torch.float32),
                torch.tensor([control.baseline[i] for i in indices], dtype=torch.float32),
            )
        residual[indices] = deltas.cpu().numpy().flatten()
    predicted = control.baseline + residual
    return predicted, predicted - control.ctrl_expr


# ------------------------------------------------------- ficheros del repo HF
def load_hub_json(filename: str, model_id: str) -> dict:
    """JSON auxiliar del repo del modelo. local_files_only=False: la primera vez
    hay que descargarlo; despues sale de HF_HOME."""
    import json

    from huggingface_hub import hf_hub_download

    with open(hf_hub_download(model_id, filename), encoding="utf-8") as fh:
        return json.load(fh)


def load_control_cell(dataset: str, cell_idx: int, controls_data: Mapping, mean_deltas: Mapping[str, float]):
    """Celula control del dataset + linea base max(0, ctrl + mean_delta_global)."""
    try:
        controls = controls_data[dataset]
    except KeyError as exc:
        raise ContractUnsupported(
            f"controls_sample.json no trae el dataset {dataset!r}; disponibles: {sorted(controls_data)}"
        ) from exc
    genes = tuple(g.upper() for g in controls["genes"])
    ctrl_expr = np.array(controls["cells"][cell_idx]["expression"], dtype=np.float32)
    md = {k.upper(): float(v) for k, v in mean_deltas.items()}
    mean_vec = np.array([md[g] for g in genes], dtype=np.float32)
    return ControlCell(dataset, genes, ctrl_expr, np.maximum(0.0, ctrl_expr + mean_vec))


def load_decoder(dataset: str, model_id: str):
    """(decoder, mean_delta_global) del dataset, desde el repo del modelo."""
    import safetensors.torch
    from huggingface_hub import hf_hub_download

    cfg = load_hub_json(f"decoders/{dataset}/config.json", model_id)
    decoder = build_decoder(cfg["input_dim"], cfg["hidden_dims"])
    weights = hf_hub_download(model_id, f"decoders/{dataset}/model.safetensors")
    decoder.load_state_dict(safetensors.torch.load_file(weights))
    return decoder.eval(), load_hub_json(f"decoders/{dataset}/mean_delta_global.json", model_id)


def resolve_dataset(cell_line: str, parts: Sequence[tuple[str, str, float]]) -> tuple[str, str]:
    """(dataset, gen diana) para una jugada, o ContractUnsupported.

    Hoy solo el camino validado por decision del propietario (2026-12-10): UN
    knockdown CRISPRi sobre K562, decoder `k562`.

    El combo SI esta en el contrato (la model card: cada perturbacion escrita
    entera, una tras otra), pero pide otro prior en el prompt
    (`Mean Additive prediction:`, ecuacion M.7 del informe tecnico) y otro
    decoder (`norman`, que es CRISPRa y no knockdown). Habilitarlo es un PR
    aparte con su propia decision cientifica. Ver TODO.md.
    """
    if len(parts) != 1:
        raise ContractUnsupported(
            f"la jugada trae {len(parts)} perturbaciones: el combo necesita el decoder `norman` (CRISPRa), "
            "no el de knockdown. Ver TODO.md, 'Epistasis con el contrato oficial'"
        )
    action, target, _dose = parts[0]
    if action not in KNOCKDOWN_ACTIONS:
        raise ContractUnsupported(f"accion {action!r} sin decoder validado: hoy solo {sorted(KNOCKDOWN_ACTIONS)}")
    dataset = KNOCKDOWN_DATASETS.get(cell_line.upper())
    if dataset is None:
        raise ContractUnsupported(
            f"linaje {cell_line!r} sin decoder de knockdown; hoy solo {sorted(KNOCKDOWN_DATASETS)}"
        )
    return dataset, target
