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

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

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
# Ranuras de gen a las que el informe evalua el modelo: "both autoregressive
# models are evaluated at 1,000 generated gene slots" [paper A.3.1, Tabla A.3].
# No es un parametro de inferencia declarado, pero SI es el limite dentro del
# cual existen las medidas publicadas. Pedir 8192 tokens son entre 8 y 10 veces
# mas lista de la que se evaluo nunca, y ahi es donde aparece la cola degenerada:
# medido el 2026-12-12 en el piloto de 20 dianas, la degeneracion empieza en el
# gen 926 (mediana), justo donde se acaba el territorio evaluado.
OFFICIAL_GENE_SLOTS = 1000

# Solo lo que la guia documenta: knockdown CRISPR en K562 -> controles y decoder
# "k562". Cualquier otra combinacion no tiene decoder validado y falla ruidosa.
KNOCKDOWN_DATASETS: Mapping[str, str] = {"K562": "k562"}
KNOCKDOWN_ACTIONS = frozenset({"crispr_ko"})


class ContractUnsupported(ValueError):
    """La jugada no se puede expresar en el contrato oficial."""


class DecoderContractViolation(ValueError):
    """El decoder iba a recibir una lista que no cumple el contrato.

    Es un seguro, no un camino esperado: si salta, alguien quito o invirtio la
    deduplicacion, o cambio los rasgos sin cambiar los indices."""


@dataclass(frozen=True)
class ControlCell:
    """Celula control de `controls_sample.json` con su linea base del dataset."""

    dataset: str
    genes: tuple[str, ...]
    ctrl_expr: np.ndarray
    baseline: np.ndarray  # max(0, ctrl_expr + mean_delta_global)
    #: La frase `Source:` TAL CUAL viene en `controls_sample.json`. Es dato del
    #: contrato, no una reconstruccion nuestra, y se usa siempre que exista.
    source_sentence: str | None = None


# ------------------------------------------------------------------- prompt
def build_source_sentence(expr: np.ndarray, gene_names: Sequence[str], top_k: int = SOURCE_TOP_K) -> str:
    """Vector de expresion -> top-K genes con expresion > 0, de mayor a menor.

    `kind="stable"` no es cosmetico. El `argsort` por defecto es quicksort, que
    NO es estable, asi que el orden de los genes empatados era el que saliera:
    no reproducible y distinto entre versiones de numpy. Medido el 2026-12-14
    sobre `controls_sample.json`: en la celula 0 hay un empate a 3,878202 entre
    MT-ND2, RPL18A y RPL11, y el corte en los 1.000 primeros cae dentro de una
    zona de empates, asi que el desempate decide QUE 16 genes de 1.000 entran.

    Esta funcion NO reproduce la frase oficial: el orden de los empates del
    fichero del contrato no se deduce de los valores que publica (ver
    RISK 12). Para la linea `Source:` se usa `ControlCell.source_sentence`,
    que es el dato. Esta se queda para la linea `Mean Global prediction:`,
    que se calcula y no viene en ningun fichero.
    """
    ranked = [gene_names[i] for i in np.argsort(expr, kind="stable")[::-1] if expr[i] > 0]
    return " ".join(ranked[:top_k])


def source_sentence(control: ControlCell) -> str:
    """La frase `Source:` del contrato, o la reconstruida si el fichero no la trae."""
    if control.source_sentence:
        return control.source_sentence
    return build_source_sentence(control.ctrl_expr, control.genes)


def build_prompt(perturbation_text: str, control: ControlCell) -> str:
    """Plantilla fija del contrato. El orden de las secciones es parte de el."""
    return (
        f"{PROMPT_INSTRUCTION}\n\n"
        f"{perturbation_text}\n\n"
        f"Source: {source_sentence(control)}\n\n"
        f"Mean Global prediction: {build_source_sentence(control.baseline, control.genes)}\n"
        "Target: "
    )


#: Mapa auditado de simbolo antiguo a simbolo aprobado por HGNC, con el que
#: `kg_sentences.json` nombra al mismo gen. Lo produjo `agy/deg-r2-and-kg-audit`
#: comparando las 838 dianas del split oficial de K562 contra el fichero del
#: modelo: 817 coinciden exacto, 21 faltan y las 21 son alias antiguos cuyo
#: simbolo actual SI esta (cero ausencias reales).
ALIAS_AUDIT_PATH = (
    Path(__file__).resolve().parents[1] / "shared_data" / "gene_sets" / "kg_sentences_k562_alias_audit.json"
)


@lru_cache(maxsize=1)
def load_alias_map(path: str | None = None) -> dict[str, str]:
    """El mapa de alias auditado, o vacio si el fichero no esta.

    Se lee de un fichero versionado y no se escribe a mano en el codigo: un
    diccionario de alias improvisado no se puede defender despues, y este viene
    de la API de HGNC con la auditoria completa al lado.
    """
    p = Path(path) if path else ALIAS_AUDIT_PATH
    if not p.exists():
        return {}
    data = json.loads(p.read_text(encoding="utf-8"))
    return {str(k).upper(): str(v).upper() for k, v in (data.get("alias_map") or {}).items()}


def resolve_symbol(
    target_gene: str, kg_sentences: Mapping[str, str], alias_map: Mapping[str, str] | None = None
) -> tuple[str, str | None]:
    """Simbolo con el que buscar la frase, y el alias aplicado si hubo que aplicarlo.

    La verdad de Replogle 2022 usa nomenclatura antigua (VARS, FGFR1OP) y
    `kg_sentences.json` la aprobada (VARS1, CEP43). Sin esto se caen 21 de las
    838 dianas del split oficial, y no al azar: 11 son tRNA sintetasas y 2 son
    subunidades de Pol I, o sea de lo mas esencial, que es justo donde el modelo
    va peor (RISK 4y, Spearman -0,484). Perderlas le pone las cosas faciles.
    """
    if target_gene in kg_sentences:
        return target_gene, None
    mapa = load_alias_map() if alias_map is None else alias_map
    alias = mapa.get(target_gene.upper())
    if alias and alias in kg_sentences:
        return alias, alias
    return target_gene, None


def knockdown_text(
    target_gene: str, kg_sentences: Mapping[str, str], alias_map: Mapping[str, str] | None = None
) -> str:
    """Un knockdown se describe con la frase del grafo de conocimiento, NO con el
    simbolo del gen: asi se entreno el modelo."""
    simbolo, _ = resolve_symbol(target_gene, kg_sentences, alias_map)
    try:
        sentence = kg_sentences[simbolo]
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


def dedupe_keep_first(up: Sequence[str], down: Sequence[str]) -> tuple[list[str], list[str], dict]:
    """Quita los genes repetidos conservando la PRIMERA aparicion.

    Medido el 2026-12-11: una replica de ~500 genes trae 5 a 7 repetidos (~1 %).
    El contrato no dice que hacer con ellos porque las secuencias de entrenamiento
    no los tienen `[paper Ec. M.8]`, y el codigo de la guia tampoco deduplica
    `[docs]`: al escribir el residual, la ultima aparicion sobreescribe a la
    primera sin avisar. Se conserva la primera porque la posicion ES el rango y la
    primera es la mejor rankeada; la segunda mencion es el artefacto.

    Devuelve tambien el recuento, que va al informe: un numero alto deja de ser un
    desliz y pasa a ser degeneracion.
    """
    seen: set[str] = set()
    kept: dict[str, list[str]] = {"up": [], "down": []}
    dropped: list[str] = []
    positions: list[int] = []  # 1-based sobre la lista concatenada up + down
    position = 0
    for key, genes in (("up", up), ("down", down)):
        for gene in genes:
            position += 1
            if gene in seen:
                dropped.append(gene)
                positions.append(position)
                continue
            seen.add(gene)
            kept[key].append(gene)
    both = sorted(set(up) & set(down))
    stats = {
        "n_dropped_duplicates": len(dropped),
        "dropped": dropped,
        "dropped_positions": positions,
        # el mismo gen con los dos signos es una contradiccion, no un duplicado
        "both_signs": both,
        "n_both_signs": len(both),
    }
    return kept["up"], kept["down"], stats


def decoder_features(up: Sequence[str], down: Sequence[str], gene_to_idx: Mapping[str, int]) -> tuple[list, list, dict]:
    """Rasgos del decoder: [direccion, rango, len(up), len(down)] + one-hot de la
    tarea, mas el indice de cada gen. Sin genes conocidos, listas vacias.

    Los rangos y los tamanos se calculan sobre la lista YA deduplicada, porque el
    contrato describe una lista de genes distintos."""
    up, down, stats = dedupe_keep_first(up, down)
    features, indices = [], []
    for is_up, genes in ((1.0, up), (0.0, down)):
        for rank, gene in enumerate(genes):
            features.append([is_up, float(rank), float(len(up)), float(len(down)), *MEAN_GLOBAL_TASK_ONE_HOT])
            indices.append(gene_to_idx[gene])
    # Seguro, no camino esperado: si alguien quita o invierte la deduplicacion,
    # el decoder recibiria el mismo gen dos veces y la segunda escritura taparia a
    # la primera en silencio, que es justo lo que esta regla evita.
    if len(set(indices)) != len(indices):
        raise DecoderContractViolation(
            f"{len(indices) - len(set(indices))} indices repetidos llegaron al decoder: "
            "la deduplicacion por primera aparicion no se aplico"
        )
    if len(features) != len(indices):
        raise DecoderContractViolation(f"{len(features)} filas de rasgos para {len(indices)} indices")
    return features, indices, stats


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


@dataclass(frozen=True)
class DecodedResidual:
    """Salida del camino unico de decodificacion, con su trazabilidad.

    Nada de indexar por posicion: los campos van con nombre para que anadir
    trazabilidad no rompa a quien llama.
    """

    predicted: np.ndarray
    lfc: np.ndarray
    n_genes_used: int
    n_duplicates: int
    duplicates: tuple[str, ...]
    duplicate_positions: tuple[int, ...]
    both_signs: tuple[str, ...]


def decode_lfc(response_text: str, control: ControlCell, decoder) -> DecodedResidual:
    """Lista `+GEN`/`-GEN` -> expresion y LFC predichos por gen.

    Camino UNICO de decodificacion: aqui se deduplica (primera aparicion) y de
    aqui sale la trazabilidad. Nadie mas debe deduplicar por su cuenta.

    Los genes que el modelo no menciona quedan con residual 0: su prediccion es la
    linea base del dataset, que es exactamente lo que significa "residual".
    """
    import torch

    gene_to_idx = {g: i for i, g in enumerate(control.genes)}
    up, down = parse_output_sentence(response_text, gene_to_idx)
    residual = np.zeros_like(control.baseline)
    features, indices, stats = decoder_features(up, down, gene_to_idx)
    if features:
        with torch.no_grad():
            deltas = decoder(
                torch.tensor(features, dtype=torch.float32),
                torch.tensor([control.baseline[i] for i in indices], dtype=torch.float32),
            )
        residual[indices] = deltas.cpu().numpy().flatten()
    predicted = control.baseline + residual
    return DecodedResidual(
        predicted=predicted,
        lfc=predicted - control.ctrl_expr,
        n_genes_used=len(indices),
        n_duplicates=stats["n_dropped_duplicates"],
        duplicates=tuple(stats["dropped"]),
        duplicate_positions=tuple(stats["dropped_positions"]),
        both_signs=tuple(stats["both_signs"]),
    )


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
    celda = controls["cells"][cell_idx]
    ctrl_expr = np.array(celda["expression"], dtype=np.float32)
    md = {k.upper(): float(v) for k, v in mean_deltas.items()}
    mean_vec = np.array([md[g] for g in genes], dtype=np.float32)
    frase = celda.get("prompt_sentence")
    return ControlCell(dataset, genes, ctrl_expr, np.maximum(0.0, ctrl_expr + mean_vec), frase or None)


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


# ------------------------------------- parada por salida fuera de contrato
# La secuencia residual del contrato es una lista RANKEADA de genes DISTINTOS,
# alternando subidos y bajados por |residual| [paper Ec. M.8, Tabla M.3]. Un gen
# repetido no es una lista mas larga: es una salida que ya salio del contrato.
# Cortar ahi no sesga la longitud (las listas legitimas siguen hasta su EOS) y
# evita que una generacion degenerada llene la cache KV hasta el tope de tokens.
SIGN_ONLY = frozenset({"+", "-", ""})


class RepeatTracker:
    """Detecta el primer gen repetido en una salida que llega token a token.

    No conoce el vocabulario de genes: ignora los fragmentos que solo son el
    signo o espacio en blanco y considera gen cualquier otro texto. Asi vale
    tanto si el tokenizador emite `+MYC` de una pieza como si separa el signo.
    """

    def __init__(self) -> None:
        self.seen: set[str] = set()
        self.repeated: str | None = None
        self.n_genes = 0  # genes nombrados, repeticiones incluidas
        self.repeat_positions: list[int] = []  # posiciones (1-based) de cada repeticion

    def push(self, piece: str) -> bool:
        """Registra un fragmento. Devuelve True la primera vez que un gen se repite.

        Sigue contando despues de la primera repeticion: `repeat_positions` dice si
        la lista se degrada en bucle o si fue un desliz aislado del muestreo.
        """
        name = piece.strip().lstrip("+-").strip().upper()
        if name in SIGN_ONLY or not name:
            return False
        self.n_genes += 1
        if name in self.seen:
            self.repeat_positions.append(self.n_genes)
            if self.repeated is None:
                self.repeated = name
                return True
            return False
        self.seen.add(name)
        return False

    def prefix_repeat_fraction(self, last: int) -> float | None:
        """Fraccion de repeticiones ANTES de los ultimos `last` genes.

        Con `tail_repeat_fraction` forma el escalon: cola sucia y prefijo limpio.
        None si no hay prefijo que medir, para no inventar un 0.0 que haria pasar
        por escalon una lista sucia desde el primer gen.
        """
        head = self.n_genes - last
        if head <= 0:
            return None
        return sum(1 for pos in self.repeat_positions if pos <= head) / head

    def tail_repeat_fraction(self, last: int = 50) -> float | None:
        """Fraccion de repeticiones entre los ultimos `last` genes nombrados.

        Cerca de 1 es un bucle degenerado; cerca de 0, deslices aislados. None si
        la lista es mas corta que la ventana: no se inventa un valor."""
        if self.n_genes < last:
            return None
        start = self.n_genes - last
        return sum(1 for pos in self.repeat_positions if pos > start) / last


def track_repeats(text: str) -> RepeatTracker:
    """Pasa una salida ya generada por el tracker, para analizarla sin cortarla."""
    tracker = RepeatTracker()
    for piece in text.split():
        tracker.push(piece)
    return tracker


def density_step_reached(tracker: RepeatTracker, window: int, threshold: float, min_prefix: int) -> bool:
    """Decision del cortador de densidad, sin torch para poder probarla.

    True cuando la ventana movil de los ultimos `window` genes esta sucia Y el
    prefijo anterior esta limpio: el ESCALON del criterio de `biolab.degeneration`.
    El umbral de la ventana es el DOBLE, porque `window` genes son una muestra
    pequena y su tasa es mas ruidosa que la del sufijo completo; las colas
    degeneradas medidas (0.109 a 0.74) lo superan de sobra.
    """
    if tracker.n_genes < window + min_prefix:
        return False
    tail = tracker.tail_repeat_fraction(window)
    head = tracker.prefix_repeat_fraction(window)
    if tail is None or head is None:
        return False
    return tail >= 2.0 * threshold and head < threshold


def density_stopper(tokenizer, window: int, threshold: float, min_prefix: int):
    """`StoppingCriteria` que corta cuando empieza la cola degenerada.

    Por que hace falta: medido el 2026-12-12 en una L4, la mitad de las replicas
    degeneran a T=0.7 (tambien en bf16 nativo) y siguen generando basura hasta el
    tope de 8192 tokens. A 10 tok/s eso son ~14 minutos de GPU por replica que
    luego `biolab.degeneration` descarta de todos modos.

    Por que es seguro: corta exigiendo el mismo ESCALON que el criterio posterior
    (ventana sucia con prefijo limpio), asi que lo que se deja de generar es justo
    lo que se iba a tirar. Lo que NO se puede hacer es cortar por densidad sin
    escalon: una lista legitima con deslices aislados (medido: 8 repetidos en 649
    genes) puede juntar varios por azar en una ventana, y eso fue exactamente el
    error de la primera version del criterio.

    `threshold` se aplica al DOBLE en la ventana movil, porque una ventana de
    `window` genes es una muestra pequena y su tasa es mas ruidosa que la del
    sufijo completo. Las colas degeneradas medidas van de 0.109 a 0.74, asi que el
    doble del 5 % las sigue cogiendo.

    Una instancia por generacion: guarda estado.
    """
    import torch
    from transformers import StoppingCriteria

    class DensityStopping(StoppingCriteria):
        def __init__(self) -> None:
            self.trackers: list[RepeatTracker] = []
            self.cache: dict[int, str] = {}
            self.hit: list[bool] = []

        def _text(self, token_id: int) -> str:
            if token_id not in self.cache:
                self.cache[token_id] = tokenizer.decode([token_id], skip_special_tokens=True)
            return self.cache[token_id]

        def __call__(self, input_ids, scores, **kwargs):
            n = input_ids.shape[0]
            while len(self.trackers) < n:
                self.trackers.append(RepeatTracker())
                self.hit.append(False)
            for row in range(n):
                if not self.hit[row]:
                    self.trackers[row].push(self._text(int(input_ids[row, -1])))
                    self.hit[row] = density_step_reached(self.trackers[row], window, threshold, min_prefix)
            return torch.tensor(self.hit[:n], dtype=torch.bool, device=input_ids.device)

    return DensityStopping()


def gene_count_stopper(tokenizer, max_genes: int):
    """`StoppingCriteria` que corta al nombrar `max_genes` genes.

    El tope natural del contrato no son tokens, son genes: la secuencia objetivo
    es una lista de genes distintos de longitud variable [paper Ec. M.8] y el
    informe evalua a 1.000 ranuras de gen [paper Tabla A.3]. Un tope en tokens
    corta a mitad de gen y depende de como tokenice cada simbolo.

    No sustituye al cortador de densidad, que sigue como red de seguridad para
    una replica que degenere antes de llegar al tope.

    Una instancia por generacion: guarda estado.
    """
    import torch
    from transformers import StoppingCriteria

    if max_genes < 1:
        raise ValueError(f"max_genes debe ser >= 1, no {max_genes}")

    class GeneCountStopping(StoppingCriteria):
        def __init__(self) -> None:
            self.trackers: list[RepeatTracker] = []
            self.cache: dict[int, str] = {}
            self.hit: list[bool] = []

        def _text(self, token_id: int) -> str:
            if token_id not in self.cache:
                self.cache[token_id] = tokenizer.decode([token_id], skip_special_tokens=True)
            return self.cache[token_id]

        def __call__(self, input_ids, scores, **kwargs):
            n = input_ids.shape[0]
            while len(self.trackers) < n:
                self.trackers.append(RepeatTracker())
                self.hit.append(False)
            for row in range(n):
                if not self.hit[row]:
                    self.trackers[row].push(self._text(int(input_ids[row, -1])))
                    self.hit[row] = self.trackers[row].n_genes >= max_genes
            return torch.tensor(self.hit[:n], dtype=torch.bool, device=input_ids.device)

    return GeneCountStopping()


def repeated_gene_stopper(tokenizer, n_prompt_tokens: int):
    """`StoppingCriteria` que corta en el primer gen repetido.

    Una instancia por generacion: guarda estado. Con varias secuencias devuelve
    un booleano por secuencia, que es lo que espera `generate`.
    """
    import torch
    from transformers import StoppingCriteria

    class RepeatedGeneStopping(StoppingCriteria):
        def __init__(self) -> None:
            self.trackers: list[RepeatTracker] = []
            self.cache: dict[int, str] = {}
            self.hit: list[bool] = []

        def _text(self, token_id: int) -> str:
            if token_id not in self.cache:
                self.cache[token_id] = tokenizer.decode([token_id], skip_special_tokens=True)
            return self.cache[token_id]

        def __call__(self, input_ids, scores, **kwargs):
            n = input_ids.shape[0]
            while len(self.trackers) < n:
                self.trackers.append(RepeatTracker())
                self.hit.append(False)
            for row in range(n):
                if not self.hit[row]:
                    piece = self._text(int(input_ids[row, -1]))
                    self.hit[row] = self.trackers[row].push(piece)
            return torch.tensor(self.hit[:n], dtype=torch.bool, device=input_ids.device)

    _ = n_prompt_tokens  # la parada solo mira el ultimo token generado
    return RepeatedGeneStopping()
