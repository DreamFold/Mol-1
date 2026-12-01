"""Generate an Excalidraw diagram of Mol-1 with the mol1_gen additions.

The base architecture is copied from the Mol-1 technical report
(``assets/report.pdf``, Figure 16a "Overall architecture" and 16b "Trunk
block"), so the boxes and their order match the published figure rather than
my reading of the code. Two things are then layered on top, in different
colours:

  * the **sequence head** (``mol/design/sequence_head.py``) -- green
  * **LoRA** adapter sites (``mol/model/lora.py``) -- amber

A generator rather than a hand-drawn file so it can be regenerated when the
additions change, and so the provenance of every box is checkable.

    python scripts/make_mol1_gen_excalidraw.py -o docs/mol1_gen_architecture.excalidraw
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

# --------------------------------------------------------------------------
# palette: Mol-1 as published / what we added / what must NOT be adapted
# --------------------------------------------------------------------------
BASE = ("#1971c2", "#e7f5ff")       # report's own modules
TRUNK = ("#5f3dc4", "#f3f0ff")      # trunk internals
NEW = ("#2f9e44", "#ebfbee")        # sequence head
LORA = ("#e8590c", "#fff4e6")       # adapter sites
DANGER = ("#c92a2a", "#fff5f5")     # unsafe to adapt
PLAIN = ("#343a40", "transparent")

_seed = [1]


def _base(kind: str, x, y, w, h, stroke, bg, **kw):
    _seed[0] += 1
    el = {
        "id": f"el{_seed[0]}", "type": kind, "x": x, "y": y,
        "width": w, "height": h, "angle": 0,
        "strokeColor": stroke, "backgroundColor": bg,
        "fillStyle": "solid", "strokeWidth": 2, "strokeStyle": "solid",
        "roughness": 0, "opacity": 100, "groupIds": [],
        "frameId": None, "roundness": {"type": 3},
        "seed": _seed[0] * 7919, "version": 1, "versionNonce": _seed[0] * 104729,
        "isDeleted": False, "boundElements": [], "updated": 1, "link": None,
        "locked": False,
    }
    el.update(kw)
    return el


def _text_el(label, x, y, size=16, colour=PLAIN[0], align="center", w=None):
    lines = label.split("\n")
    w = w if w is not None else max(len(l) for l in lines) * size * 0.58
    h = len(lines) * size * 1.25
    return _base("text", x, y, w, h, colour, "transparent",
                 roundness=None, text=label, fontSize=size, fontFamily=2,
                 textAlign=align, verticalAlign="top", containerId=None,
                 originalText=label, lineHeight=1.25, autoResize=True)


def text(label, x, y, size=16, colour=PLAIN[0], align="center", w=None):
    # Returns a LIST, like box() and arrow(). Every builder returning the same
    # shape is what stops `extend` on a bare dict splicing in its keys.
    return [_text_el(label, x, y, size=size, colour=colour, align=align, w=w)]


def box(label, x, y, w, h, colours=BASE, size=15, dashed=False):
    stroke, bg = colours
    rect = _base("rectangle", x, y, w, h, stroke, bg,
                 strokeStyle="dashed" if dashed else "solid")
    lines = label.split("\n")
    th = len(lines) * size * 1.25
    return [rect, _text_el(label, x + w / 2 - (max(len(l) for l in lines) * size * 0.58) / 2,
                       y + h / 2 - th / 2, size=size, colour=stroke)]


def arrow(x1, y1, x2, y2, colour=PLAIN[0], dashed=False, label=None):
    el = _base("arrow", x1, y1, x2 - x1, y2 - y1, colour, "transparent",
               roundness={"type": 2}, strokeStyle="dashed" if dashed else "solid",
               points=[[0, 0], [x2 - x1, y2 - y1]],
               startBinding=None, endBinding=None,
               startArrowhead=None, endArrowhead="arrow")
    out = [el]
    if label:
        out.append(_text_el(label, (x1 + x2) / 2 + 8, (y1 + y2) / 2 - 10, size=12,
                        colour=colour))
    return out


def build() -> list:
    els: list = []
    E = els.extend

    E(text("Mol-1 architecture  (technical report, Fig. 16a)", 40, 20, size=22))
    E(text("plus the mol1_gen additions:  sequence head (green)  |  LoRA adapter sites (amber)",
           40, 52, size=14, colour="#868e96"))

    # ---------------- trunk column ----------------
    X, W = 80, 240
    y = 110
    E(box("Input\n(sequence, MSA, templates)", X, y, W, 58)); y += 58
    E(arrow(X + W / 2, y, X + W / 2, y + 26)); y += 26
    E(box("Input Feature Embedder", X, y, W, 46, LORA)); y += 46
    E(arrow(X + W / 2, y, X + W / 2, y + 26)); y += 26
    E(box("Single representation\n+  Pair representation", X, y, W, 56)); y += 56
    E(arrow(X + W / 2, y, X + W / 2, y + 26)); y += 26
    E(box("MSA / Template Embedding", X, y, W, 46, LORA)); y += 46
    E(arrow(X + W / 2, y, X + W / 2, y + 26)); y += 26

    trunk_top = y
    E(box("Pairmixer   (8 blocks)", X, y, W, 44, TRUNK)); y += 44
    E(arrow(X + W / 2, y, X + W / 2, y + 20)); y += 20
    E(box("Down Projection", X, y, W, 36, TRUNK)); y += 36
    E(arrow(X + W / 2, y, X + W / 2, y + 20)); y += 20
    E(box("Pairformer   (40 blocks)", X, y, W, 44, TRUNK)); y += 44
    E(arrow(X + W / 2, y, X + W / 2, y + 20)); y += 20
    E(box("Up Projection", X, y, W, 36, TRUNK)); y += 36
    trunk_bot = y

    # recycling loop
    E(arrow(X - 18, trunk_bot - 10, X - 18, trunk_top + 6, colour="#868e96",
            dashed=True))
    E(text("recycling\n× N cycles", X - 112, (trunk_top + trunk_bot) / 2 - 20,
           size=12, colour="#868e96"))

    y = trunk_bot + 26
    E(arrow(X + W / 2, trunk_bot, X + W / 2, y))
    E(box("Output embeddings\nsingle  s   |   pair  z", X, y, W, 56)); y += 56
    s_out_y = y

    # ---------------- heads, right column ----------------
    RX, RW = 440, 260
    hy = 300
    E(arrow(X + W, s_out_y - 28, RX, hy + 30))
    E(box("Diffusion Transformer\nDenoising × N steps", RX, hy, RW, 58, LORA))
    E(arrow(RX + RW / 2, hy + 58, RX + RW / 2, hy + 92))
    E(box("All-atom coordinates", RX, hy + 92, RW, 42))

    cy = hy + 170
    E(arrow(X + W, s_out_y - 18, RX, cy + 24))
    E(box("Confidence Head", RX, cy, RW, 42, LORA))
    E(arrow(RX + RW / 2, cy + 42, RX + RW / 2, cy + 76))
    E(box("pTM   ipTM   pLDDT   PAE   PDE", RX, cy + 76, RW, 42, size=13))

    # ---------------- the addition ----------------
    ny = cy + 170
    E(arrow(X + W, s_out_y - 8, RX, ny + 30, colour=NEW[0]))
    E(text("single representation  s", X + W + 16, s_out_y + 2, size=11,
           colour=NEW[0]))
    E(box("Sequence Head          NEW\nLayerNorm + Linear(384 -> 20)\n8,468 params, zero-init",
          RX, ny, RW, 72, NEW, size=13))
    E(arrow(RX + RW / 2, ny + 72, RX + RW / 2, ny + 106, colour=NEW[0]))
    E(box("Residue type per designed position\ncross-entropy, designed tokens only",
          RX, ny + 106, RW, 50, NEW, size=12))

    # ---------------- legend ----------------
    LX, LY = 780, 110
    E(text("LoRA  (mol/model/lora.py)", LX, LY, size=17, colour=LORA[0]))
    E(box("Adapted:  *.attention.linear_q / _k / _v / _o\n"
          "W + (alpha/r) · B @ A,   B zero-init\n"
          "rank 16, alpha 32  ->  ~0.2% of 577M params\n"
          "optional: *_transition.linear_no_bias*",
          LX, LY + 30, 420, 92, LORA, size=12))

    E(box("NOT adapted -- a forward hook never fires:\n"
          "  *.tri_mul_in.*    *.tri_mul_out.*    *.linear_nobias_z\n"
          "their weights are read as raw tensors by a fused\n"
          "kernel. Two also have a non-fused fallback that DOES\n"
          "call the module, so an adapter there would behave\n"
          "differently depending on --triangle_multiplicative.",
          LX, LY + 140, 420, 120, DANGER, size=12))

    E(text("Trunk block  (Fig. 16b)", LX, LY + 288, size=17, colour=TRUNK[0]))
    E(box("Triangle multiplication  (outgoing, incoming)\n"
          "Triangle attention  (starting, ending)   Pairformer only\n"
          "PairMixer bypass\n"
          "Pair transition        Attention with pair bias\n"
          "Pair bias              Single transition",
          LX, LY + 318, 420, 110, TRUNK, size=12))

    E(box("Frozen during LoRA fine-tuning.\n"
          "mark_only_lora_trainable() keeps adapters AND\n"
          "design_sequence_head trainable -- a frozen head\n"
          "emits uniform logits and the loss sits at log(20)\n"
          "= 2.9957 forever, with nothing raising.",
          LX, LY + 448, 420, 100, NEW, size=12))

    return els


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("-o", "--out", default="docs/mol1_gen_architecture.excalidraw")
    args = ap.parse_args()
    doc = {
        "type": "excalidraw", "version": 2,
        "source": "scripts/make_mol1_gen_excalidraw.py",
        "elements": build(),
        "appState": {"gridSize": None, "viewBackgroundColor": "#ffffff"},
        "files": {},
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=1))
    print(f"wrote {out}  ({len(doc['elements'])} elements)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
