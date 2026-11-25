"""Architecture diagram of a MaskFormer, drawn from its config (torch-free).

    python -m maskformer.scripts.draw_model_diagram -c configs/<experiment>/<config>.yaml [--outdir diagrams]

The config is read as plain YAML (nothing is instantiated): the input nets, the encoder, the query initialisation
(learned queries, or hepattn's dynamic queries seeded by the `query_init` encoder task), the decoder layer and the
tasks of `hepattn.models.MaskFormer` (or a subclass) become the blocks of one 16:9 diagram, written as

- `<outdir>/<config stem>.png`   the picture;
- `<outdir>/<config stem>.pptx`  a single slide with the same diagram as native shapes (boxes with text, connectors),
  so text, formatting and shapes stay editable after importing the slide into a presentation (needs python-pptx).

Defaults the config leaves out are hepattn's (8 heads, feed-forward width 2 x dim, bidirectional cross-attention, ...).
What a config cannot say is given on the command line: `--object-name vertex` names the reconstructed object and
`--class-names B,BtoC,C,Other` the classes of the classification task.

The diagram is built once as a list of boxes, labels and arrows (`build_scene`) in inches on a 16 x 9 canvas and then
rendered by matplotlib (`render_png`) and by python-pptx (`render_pptx`).
"""

from __future__ import annotations

import argparse
import textwrap
from dataclasses import dataclass, field
from pathlib import Path

import yaml

WIDTH, HEIGHT = 16.0, 9.0  # canvas, inches (y up)
BODY = 11.5  # body font size, points
LINE = 0.25  # height of a body line, inches
STYLES = {  # fill, edge
    "input": ("#DCEBFA", "#2F6DB5"),  # acts on / updates the input constituents
    "query": ("#FDE6CF", "#D9731A"),  # acts on / updates the queries
    "head": ("#DFF1E3", "#2E8B57"),  # output heads
    "group": ("#F5F6F8", "#8A9099"),  # containers
}
INK, MUTED = "#1F2933", "#5B6470"
LOSS_NAMES = {"ce": "CE", "bce": "BCE", "dice": "Dice", "focal": "Focal", "l1": "L1", "smooth_l1": "smooth L1", "mse": "MSE"}


# ------------------------------------------------------------------------------------------------ scene


@dataclass
class Row:
    text: str
    size: float = BODY
    bold: bool = False
    muted: bool = False
    prio: int = 0  # rows with the highest value are dropped first when the box is too small


@dataclass
class Box:
    x0: float
    y0: float
    x1: float
    y1: float
    style: str
    rows: list[Row] = field(default_factory=list)


@dataclass
class Label:
    x: float
    y: float
    text: str
    size: float = 10.5
    bold: bool = False
    muted: bool = True
    ha: str = "center"


@dataclass
class Arrow:
    points: list[tuple[float, float]]


def _row_height(row: Row) -> float:
    return LINE * row.size / BODY


def _wrap(text: str, width: float, size: float, max_lines: int) -> list[str]:
    """`text` in at most `max_lines` lines that fit `width` inches at font `size` (the rest is cut with an ellipsis)."""
    chars = max(8, int(width / (0.56 * size / 72)))
    return textwrap.wrap(text, width=chars, max_lines=max_lines, placeholder=" …")


class Scene:
    def __init__(self):
        self.items: list[Box | Label | Arrow] = []

    def box(self, x0, y0, x1, y1, style, title=None, rows=(), size=BODY, title_size=13.0):
        """A box with a bold title and body rows: `str`, `"~ text"` for muted text, or `Row`. Rows that do not fit
        the height are dropped, lowest priority first."""
        out = [Row(title, title_size, bold=True, prio=-1)] if title else []
        for row in rows:
            if isinstance(row, str):
                row = Row(row[2:], size, muted=True) if row.startswith("~ ") else Row(row, size)
            out.append(row)
        while len(out) > 1 and sum(map(_row_height, out)) > (y1 - y0) - 0.12:
            out.remove(max(reversed(out), key=lambda r: r.prio))
        self.items.append(Box(x0, y0, x1, y1, style, out))

    def group(self, x0, y0, x1, y1, title, title_x=None, title_y=None):
        self.items.append(Box(x0, y0, x1, y1, "group"))
        self.label((x0 + x1) / 2 if title_x is None else title_x, y1 - 0.3 if title_y is None else title_y, title, 14, bold=True, muted=False)

    def label(self, x, y, text, size=10.5, bold=False, muted=True, ha="center"):
        self.items.append(Label(x, y, text, size, bold, muted, ha))

    def arrow(self, *points):
        self.items.append(Arrow(list(points)))


# ------------------------------------------------------------------------------------------- the config


def _args(node) -> dict:
    """The constructor arguments of a config node, with or without the `class_path` / `init_args` wrapper."""
    if not isinstance(node, dict):
        return {}
    return node.get("init_args") or {} if "class_path" in node else node


def _class(node, default: str = "") -> str:
    return (node.get("class_path", default) if isinstance(node, dict) else default).rsplit(".", 1)[-1]


def _modules(node) -> list[dict]:
    """The entries of a `torch.nn.ModuleList` node (or of a plain list)."""
    if isinstance(node, list):
        return node
    return _args(node).get("modules") or []


def _find_model(node):
    """The arguments of the MaskFormer: the first node, depth first, that has `input_nets` and `tasks`."""
    if isinstance(node, dict):
        if "input_nets" in node and "tasks" in node:
            return node
        for value in node.values():
            found = _find_model(value)
            if found is not None:
                return found
    return None


def _mlp(net, dim_in: int | None = None) -> str:
    """`18→256→256` for a hepattn Dense node (`net` may be its arguments, or None for `Dense(dim_in)`)."""
    if isinstance(net, dict) and "class_path" in net and _class(net) != "Dense":
        return _class(net)
    args = _args(net)
    n_in = args.get("input_size", dim_in)
    hidden = args.get("hidden_layers")
    scale = args.get("hidden_dim_scale", 2)
    if hidden is None:
        hidden = [n_in * scale]
    elif isinstance(hidden, int):
        hidden = [n_in * scale] * hidden
    return "→".join(str(n) for n in [n_in, *hidden, args.get("output_size") or n_in])


def _losses(losses: dict) -> str:
    def name(key: str) -> str:
        for prefix in ("object_", "mask_"):
            key = key[len(prefix):] if key.startswith(prefix) else key
        return LOSS_NAMES.get(key, key)

    return "loss: " + " + ".join(f"{weight:g} · {name(key)}" for key, weight in losses.items())


def _plural(noun: str) -> str:
    if noun.endswith(("ex", "ix")):
        return noun[:-2] + "ices"  # vertex -> vertices
    return noun + ("es" if noun.endswith(("s", "x", "ch", "sh")) else "s")


def _num(value) -> str:
    return f"{value:g}" if isinstance(value, (int, float)) else str(value)


# ------------------------------------------------------------------------------------------- the diagram


def _head_rows(task: dict, obj: str, n_queries: str, class_names: list[str], width: float) -> tuple[str, list]:
    """Title and rows of the box of a decoder task."""
    cls, args = _class(task), _args(task)
    loss = Row(_losses(args["losses"]), muted=True, prio=1) if args.get("losses") else None

    if "ObjectClassification" in cls:
        n = args.get("num_classes", 1)
        if n == 1:
            rows = [f"MLP(query) → P({obj})"]
        else:
            rows = [f"MLP(query) → {n + 1} classes"]
            if class_names:
                rows += [Row(t, prio=2) for t in _wrap(", ".join([*class_names, f"no\u00a0{obj}"]), width, BODY, 2)]
            else:
                rows += [Row(f"{n} classes + no {obj}", prio=2)]
        return "Classification", [*rows, loss]

    if "HitMask" in cls:
        c = args.get("input_constituent", "hit")
        rows = [
            f"MLP(query) · {c} emb.",
            Row(f"{n_queries} × N probabilities,", prio=3),
            Row(f"{c} assigned if P ≥ {_num(args.get('pred_threshold', 0.5))}", prio=2),
        ]
        return f"{c.capitalize()}-to-{obj} masks", [*rows, loss]

    if "Regression" in cls and args.get("fields"):
        fields = args["fields"]
        rows = [f"MLP(query) → {len(fields)} values" if "ObjectRegression" in cls else Row(cls, muted=True)]
        rows += [Row(t, prio=2) for t in _wrap(", ".join(fields), width, BODY, 2)]
        if loss is None and "loss_weight" in args:
            loss = Row(_losses({args.get("loss", "smooth_l1"): args["loss_weight"]}), muted=True, prio=1)
        return "Regression", [*rows, loss]

    rows = [Row(cls, muted=True)]
    if args.get("fields"):
        rows += [Row(t, prio=2) for t in _wrap(", ".join(args["fields"]), width, BODY, 2)]
    return str(args.get("name", cls)).replace("_", " ").capitalize(), [*rows, loss]


def build_scene(config: dict, config_name: str = "", title: str | None = None, object_name: str = "object",
                class_names: list[str] | None = None) -> Scene:
    """The diagram of the MaskFormer of a parsed config."""
    model = _find_model(config)
    if model is None:
        raise ValueError("no MaskFormer found in the config (a node with `input_nets` and `tasks`)")
    dim = model.get("dim")
    inputs = [_args(net) for net in _modules(model["input_nets"])]
    names = [net["input_name"] for net in inputs]
    cons = f"{names[0]}s" if len(names) == 1 else "inputs"
    encoder = _args(model.get("encoder"))
    decoder = _args(model.get("decoder"))
    layer = decoder.get("decoder_layer_config") or {}
    tasks = _modules(model["tasks"])
    encoder_tasks = _modules(model.get("encoder_tasks"))
    dynamic = bool(decoder.get("dynamic_queries", False))
    n_queries = decoder.get("num_queries")
    obj = object_name

    s = Scene()
    variant = "dynamic queries" if dynamic else "learned queries"
    s.label(0.3, 8.55, title or f"MaskFormer: {variant}", 22, bold=True, muted=False, ha="left")
    s.label(15.8, 8.55, "  ·  ".join(t for t in (config_name, f"embedding dim {dim}") if t), 11, ha="right")

    # ---- inputs and their embeddings: one row per input net ---------------------------------------------------------
    top, bottom = (6.9, 4.9) if len(inputs) == 1 else (7.75, 4.2)
    gap = 0.2
    height = (top - bottom - gap * (len(inputs) - 1)) / len(inputs)
    data_inputs = (config.get("data") or {}).get("inputs") or {}
    for i, net in enumerate(inputs):
        y1 = top - i * (height + gap)
        y0, yc = y1 - height, y1 - height / 2
        name, dense = net["input_name"], _args(net.get("net"))
        features = net.get("fields") or []
        listed = data_inputs.get(name) if isinstance(data_inputs, dict) else None
        if isinstance(listed, list) and len(listed) == dense.get("input_size", len(listed)) and len(listed) > len(features):
            features = listed  # the fields name a pre-assembled feature vector: the data section lists its entries
        n_features = dense.get("input_size", len(features))
        rows = [Row(f"N {name}s per event", prio=3), f"{n_features} features:"]
        rows += [Row(t, muted=True, prio=2) for t in _wrap(", ".join(map(str, features)), 1.55, BODY, 3)]
        s.box(0.3, y0, 2.0, y1, "input", f"{name.capitalize()}s", rows)

        rows = [f"MLP {_mlp(net.get('net'))}"]
        if net.get("posenc"):
            kind = "Fourier encoding" if "Fourier" in _class(net["posenc"]) else "positional encoding"
            rows += [Row(f"+ {kind}", prio=2), Row(f"of ({', '.join(_args(net['posenc']).get('fields', []))})", prio=2)]
        s.box(2.6, y0, 4.7, y1, "input", f"{name.capitalize()} embedding", rows)
        s.arrow((2.0, yc), (2.6, yc))
        s.arrow((4.7, yc), (5.3, yc))

    # ---- encoder ---------------------------------------------------------------------------------------------------
    enc_heads = (encoder.get("attn_kwargs") or {}).get("num_heads", 8)
    window = f", window {encoder['window_size']}" if encoder.get("window_size") else ""
    s.group(5.3, 4.2, 8.0, 7.75, f"Encoder  × {encoder.get('num_layers', '?')} layers")
    s.box(5.5, 6.05, 7.8, 7.1, "input", "Self-attention", [f"{cons} ↔ {cons}", f"~ {enc_heads} heads{window}"])
    s.box(5.5, 5.05, 7.8, 5.8, "input", "Feed-forward", [f"~ {_mlp(encoder.get('dense_kwargs'), dim)}"])
    s.arrow((6.65, 6.05), (6.65, 5.8))
    if encoder.get("num_register_tokens"):
        s.label(6.65, 4.62, f"+ {encoder['num_register_tokens']} learned register tokens\n(dropped at the output)")
    s.arrow((8.0, 5.9), (9.2, 5.9))
    s.label(8.6, 6.35, f"{cons[:-1]} emb.\nN × {dim}")

    # ---- query initialisation --------------------------------------------------------------------------------------
    seed_task = next((_args(t) for t in encoder_tasks if _args(t).get("name") == "query_init"), {})
    if dynamic:
        src = model.get("dynamic_query_source") or decoder.get("dynamic_query_source") or "hit"
        threshold = _num(seed_task.get("threshold", 0.1))
        s.group(1.2, 0.9, 8.0, 3.45, f"Query initialization: seeded by {src}s", title_x=4.6, title_y=3.17)
        s.box(1.35, 1.1, 3.35, 2.85, "query", "Seed head", [f"MLP {_mlp(None, dim).rsplit('→', 1)[0]}→1", f"P(seed) for every {src}"], size=11)
        s.box(3.6, 1.1, 5.6, 2.85, "query", "Seed selection", [f"{src}s with P ≥ {threshold},", f"at most the {n_queries}", "most probable"], size=11)
        s.box(5.85, 1.1, 7.85, 2.85, "query", "Queries", ["= embeddings of the", f"seed {src}s,", f"~ zero-padded to {n_queries}", "~ + validity mask"], size=11)
        s.arrow((3.35, 1.975), (3.6, 1.975))
        s.arrow((5.6, 1.975), (5.85, 1.975))
        s.arrow((6.85, 4.2), (6.85, 2.85))  # encoder output -> query embeddings
        s.arrow((6.85, 3.85), (2.35, 3.85), (2.35, 2.85))  # encoder output -> seed head
        s.label(4.6, 4.05, f"encoder {src} embeddings (N × {dim})")
        s.arrow((7.85, 1.975), (9.2, 1.975))
        s.label(8.6, 2.45, f"≤ {n_queries} queries\n× {dim}")
    else:
        s.group(4.4, 0.9, 8.0, 3.45, "Query initialization", title_y=3.1)
        s.box(4.6, 1.1, 7.8, 2.75, "query", f"{n_queries} learned queries",
              [f"trainable vectors ({n_queries} × {dim}),", "the same for every event", f"~ independent of the {cons}"])
        s.arrow((7.8, 1.925), (9.2, 1.925))
        s.label(8.55, 2.4, f"{n_queries} queries\n× {dim}")

    # ---- decoder layer: the order of MaskFormerDecoderLayer.forward ------------------------------------------------
    dec_heads = (layer.get("attn_kwargs") or {}).get("num_heads", 8)
    mask_task = next((_args(t) for t in tasks if "HitMask" in _class(t) and _args(t).get("mask_attn", True)), None)
    if layer.get("cross_attn_mode") == "kmeans":
        first = ("k-means cross-attention", [f"queries ← {cons}"])
    elif decoder.get("mask_attention", True) and mask_task is not None:
        threshold = mask_task.get("mask_attention_threshold")
        threshold = mask_task.get("pred_threshold", 0.5) if threshold is None else threshold
        first = ("Masked cross-attention", [f"queries ← {cons}", f"~ only {cons} with mask P ≥ {_num(threshold)}"])
    elif decoder.get("local_strided_attn", False):
        first = ("Windowed cross-attention", [f"queries ← {cons}", f"~ window of {decoder.get('window_size', 512)} {cons} per query"])
    else:
        first = ("Cross-attention", [f"queries ← {cons}"])
    blocks = [
        (1.15, *first, "query"),
        (0.6, "Feed-forward", [], "query"),
        (0.9, "Self-attention", ["queries ↔ queries"], "query"),
    ]
    if layer.get("bidirectional_ca", True):
        # the same attention mask, transposed, restricts the update of the constituents (MaskFormerDecoderLayer.forward)
        masked = first[0] in {"Masked cross-attention", "Windowed cross-attention"}
        back = (first[0], [f"{cons} ← queries", "~ same mask, transposed"]) if masked else ("Cross-attention", [f"{cons} ← queries"])
        blocks += [(0.9, *back, "input"), (0.6, "Feed-forward", [], "input")]
    s.group(9.2, 0.9, 12.4, 7.75, f"Decoder  × {decoder.get('num_decoder_layers', '?')} layers")
    gap = min(0.5, (5.35 - sum(b[0] for b in blocks)) / (len(blocks) - 1))
    y = 7.15
    for i, (h, block_title, rows, style) in enumerate(blocks):
        s.box(9.4, y - h, 12.2, y, style, block_title, rows, size=10.5)
        if i < len(blocks) - 1:
            s.arrow((10.8, y - h), (10.8, y - h - gap))
        y -= h + gap
    legend = [("query", "updates queries")] + ([("input", f"updates {cons}")] if layer.get("bidirectional_ca", True) else [])
    for x, (style, text) in zip((9.5, 10.95), legend):
        s.items.append(Box(x, 1.2, x + 0.2, 1.4, style))
        s.label(x + 0.28, 1.3, text, 9.5, ha="left")
    s.label(10.8, 1.62, f"{dec_heads} heads" + (", query/key positional encoding" if decoder.get("posenc") else ""), 9.5)

    # ---- output heads: one box per task ----------------------------------------------------------------------------
    n_q = f"≤ {n_queries}" if dynamic else str(n_queries)
    gap = 0.575 if len(tasks) <= 3 else 0.25
    height = (6.85 - gap * (len(tasks) - 1)) / max(len(tasks), 1)
    for i, task in enumerate(tasks):
        y1 = 7.75 - i * (height + gap)
        head_title, rows = _head_rows(task, obj, n_q, class_names or [], 2.45)
        s.box(13.2, y1 - height, 15.8, y1, "head", head_title, [r for r in rows if r is not None])
        s.arrow((12.4, y1 - height / 2), (13.2, y1 - height / 2))
    s.label(14.5, 8.0, "Output heads (per query)", 12, bold=True, muted=False)

    # ---- footnote --------------------------------------------------------------------------------------------------
    first_line = []
    if any(_args(t).get("has_intermediate_loss", True) for t in tasks):
        first_line.append("The heads also run before the decoder layers, and every layer's predictions enter the loss (auxiliary losses).")
        if first[0] == "Masked cross-attention":
            first_line.append("The mask prediction gives the attention mask of the layer.")
    second_line = []
    if model.get("matcher"):
        second_line.append(f"Training: Hungarian matching of queries to true {_plural(obj)}.")
    if dynamic:
        weight = f" (× {_num(seed_task['loss_weight'])})" if "loss_weight" in seed_task else ""
        target = f", target = {seed_task.get('input_object', src)}_{seed_task['target_field']}" if "target_field" in seed_task else ""
        second_line.append(f"Seed head: {str(seed_task.get('loss_fn', 'bce')).upper()} loss{weight}{target}.  Batch size 1.")
    others = [f"{_args(t).get('name')} ({_class(t)})" for t in encoder_tasks if _args(t).get("name") != "query_init"]
    if others:
        second_line.append("Tasks on the encoder output: " + ", ".join(others) + ".")
    note = "\n".join(line for line in ("  ".join(first_line), "  ".join(second_line)) if line)
    if note:
        s.label(0.3, 0.4, note, ha="left")
    return s


# ------------------------------------------------------------------------------------------- renderers


def render_png(scene: Scene, path: Path, dpi: int = 200) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    fig, ax = plt.subplots(figsize=(WIDTH, HEIGHT), dpi=dpi)
    ax.set_xlim(0, WIDTH)
    ax.set_ylim(0, HEIGHT)
    ax.axis("off")
    for item in scene.items:
        if isinstance(item, Box):
            fc, ec = STYLES[item.style]
            w, h = item.x1 - item.x0, item.y1 - item.y0
            radius = min(0.12, 0.25 * min(w, h))
            ax.add_patch(FancyBboxPatch((item.x0, item.y0), w, h, boxstyle=f"round,pad=0,rounding_size={radius}", fc=fc, ec=ec, lw=1.5))
            y = (item.y0 + item.y1) / 2 + sum(map(_row_height, item.rows)) / 2
            for row in item.rows:
                ax.text((item.x0 + item.x1) / 2, y - _row_height(row) / 2, row.text.replace("$", r"\$"), ha="center", va="center", fontsize=row.size,
                        fontweight="bold" if row.bold else "normal", color=MUTED if row.muted else INK)
                y -= _row_height(row)
        elif isinstance(item, Label):
            ax.text(item.x, item.y, item.text.replace("$", r"\$"), ha=item.ha, va="center", fontsize=item.size, linespacing=1.3,
                    fontweight="bold" if item.bold else "normal", color=MUTED if item.muted else INK)
        else:
            xs, ys = zip(*item.points)
            ax.plot(xs[:-1], ys[:-1], color=INK, lw=1.8, solid_capstyle="round", zorder=3)
            ax.annotate("", xy=item.points[-1], xytext=item.points[-2], zorder=3,
                        arrowprops={"arrowstyle": "-|>", "color": INK, "lw": 1.8, "mutation_scale": 16})
    fig.subplots_adjust(0, 0, 1, 1)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def render_pptx(scene: Scene, path: Path, font: str = "Arial") -> None:
    """One 16:9 slide (13.333 x 7.5 in) with the scene as native, editable shapes."""
    try:
        from pptx import Presentation
        from pptx.dml.color import RGBColor
        from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
        from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
        from pptx.oxml import parse_xml
        from pptx.oxml.ns import qn
        from pptx.util import Inches, Pt
    except ImportError as exc:
        raise ImportError("the .pptx output needs python-pptx: pip install python-pptx") from exc

    k = 13.333 / WIDTH  # canvas inches -> slide inches (and font sizes)
    align = {"left": PP_ALIGN.LEFT, "center": PP_ALIGN.CENTER, "right": PP_ALIGN.RIGHT}

    def X(x):
        return Inches(x * k)

    def Y(y):
        return Inches((HEIGHT - y) * k)

    def plain(shape):
        """Drop the theme style of a shape (its shadow in particular): fill, line and text are set explicitly."""
        style = shape._element.find(qn("p:style"))
        if style is not None:
            shape._element.remove(style)
        return shape

    def color(code):
        return RGBColor.from_string(code.lstrip("#"))

    def write(frame, rows, ha, wrap=False):
        """`rows`: (text, size, bold, color) per paragraph."""
        frame.word_wrap = wrap
        frame.vertical_anchor = MSO_ANCHOR.MIDDLE
        frame.margin_left = frame.margin_right = frame.margin_top = frame.margin_bottom = 0
        for i, (text, size, bold, rgb) in enumerate(rows):
            paragraph = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
            paragraph.alignment = align[ha]
            run = paragraph.add_run()
            run.text = text
            run.font.name, run.font.size, run.font.bold = font, Pt(size * k), bold
            run.font.color.rgb = color(rgb)

    presentation = Presentation()
    presentation.slide_width, presentation.slide_height = Inches(13.333), Inches(HEIGHT * k)
    slide = presentation.slides.add_slide(presentation.slide_layouts[6])  # blank layout
    for item in scene.items:
        if isinstance(item, Box):
            fc, ec = STYLES[item.style]
            w, h = item.x1 - item.x0, item.y1 - item.y0
            shape = plain(slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, X(item.x0), Y(item.y1), Inches(w * k), Inches(h * k)))
            shape.adjustments[0] = min(0.12, 0.25 * min(w, h)) / min(w, h)
            shape.fill.solid()
            shape.fill.fore_color.rgb = color(fc)
            shape.line.color.rgb = color(ec)
            shape.line.width = Pt(1.25)
            write(shape.text_frame, [(r.text, r.size, r.bold, MUTED if r.muted else INK) for r in item.rows], "center")
        elif isinstance(item, Label):
            lines = item.text.split("\n")
            w = max(map(len, lines)) * 0.6 * item.size / 72 + 0.3
            h = len(lines) * LINE * item.size / BODY * 1.15
            x0 = {"left": item.x, "center": item.x - w / 2, "right": item.x - w}[item.ha]
            shape = slide.shapes.add_textbox(X(x0), Y(item.y + h / 2), Inches(w * k), Inches(h * k))
            write(shape.text_frame, [(line, item.size, item.bold, MUTED if item.muted else INK) for line in lines], item.ha,
                  wrap=True)  # the box is wider than the text: wrapping only makes the alignment hold in every application
        else:
            segments = list(zip(item.points[:-1], item.points[1:]))
            for i, ((xa, ya), (xb, yb)) in enumerate(segments):
                line = plain(slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, X(xa), Y(ya), X(xb), Y(yb)))
                line.line.color.rgb = color(INK)
                line.line.width = Pt(1.5)
                if i == len(segments) - 1:  # arrow head at the end point
                    line.line._get_or_add_ln().append(parse_xml(
                        '<a:tailEnd xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" type="triangle" w="med" len="med"/>'
                    ))
    presentation.save(str(path))


# ------------------------------------------------------------------------------------------------- main


def draw(config_path: str | Path, outdir: str | Path = "diagrams", formats: tuple[str, ...] = ("png", "pptx"), title: str | None = None,
         object_name: str = "object", class_names: list[str] | None = None) -> list[Path]:
    """Draw the diagram of the model of `config_path` into `<outdir>/<config stem>.<format>`; returns the files."""
    config_path = Path(config_path)
    with open(config_path) as f:
        config = yaml.safe_load(f)
    scene = build_scene(config, config_path.name, title, object_name, class_names)
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    written = []
    for fmt in formats:
        path = outdir / f"{config_path.stem}.{fmt}"
        {"png": render_png, "pptx": render_pptx}[fmt](scene, path)
        written.append(path)
    return written


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Draw the architecture diagram of the MaskFormer of a config (PNG and editable PPTX slide).")
    parser.add_argument("-c", "--config", action="append", required=True, help="Model config (YAML); repeat for several diagrams.")
    parser.add_argument("--outdir", default="diagrams", help="Output directory (default: diagrams).")
    parser.add_argument("--format", dest="formats", action="append", choices=["png", "pptx"], help="Output format; repeatable (default: both).")
    parser.add_argument("--title", default=None, help="Title of the diagram (default: 'MaskFormer: learned|dynamic queries').")
    parser.add_argument("--object-name", default="object", help="Name of the reconstructed object, e.g. vertex or particle (default: object).")
    parser.add_argument("--class-names", default=None, help="Comma-separated names of the classes of the classification task (without the null class).")
    args = parser.parse_args(argv)
    class_names = [c.strip() for c in args.class_names.split(",")] if args.class_names else None
    for config in args.config:
        for path in draw(config, args.outdir, tuple(args.formats or ("png", "pptx")), args.title, args.object_name, class_names):
            print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
