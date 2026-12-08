"""
A classifier that names the designed residues.

WHAT THIS IS FOR
----------------
A blanked position keeps only ``N CA C O CB`` and is renamed ``UNK``, so
nothing about it says which amino acid it was: the CB position varies by
0.018 A between residue types, below the noise within a single type, and the
atom count is identical across types by construction. That is deliberate --
it is what stops the identity leaking through geometry -- but it means
something has to supply the identity.

This is the cheapest something: a layer norm and one linear map from Mol-1's
own per-token representation to 20 logits. The model says which residue it
wants, instead of the identity being hidden in geometry and read back by
counting atoms.

WHY NOT HIDE IT IN THE GEOMETRY
-------------------------------
That was tried (branch ``rilango/sft_bk``) and measured. In a controlled A/B
-- xid 294 with the geometric code, xid 295 identical without -- hiding
identity in atom placement cost 28% of sequence recovery and made the
designed backbone 5x worse (6.24 A against 1.21 A RMSD). Sequence and
structure became the same prediction, so the model could satisfy the identity
objective with a loop sitting 6 A from where it belonged. A classifier keeps
them separate: cross-entropy grades the letter, the coordinate loss grades the
place, and neither can be paid with the other's currency.

OFF BY DEFAULT
--------------
``configs.design_sequence_head.enable`` is False, so this adds no parameters,
no loss term and no behaviour change until it is switched on. It has to be
opt-in: the released Mol-1 checkpoint has no weights for it, so enabling it
necessarily makes the checkpoint load non-strict (see
:func:`check_missing_keys`).
"""

from __future__ import annotations

from typing import Mapping, Optional, Sequence

import torch
from torch import nn
from torch.nn import functional as F

from mol.data.constants import STD_RESIDUES

__all__ = [
    "CLASSES",
    "N_CLASSES",
    "LOGITS_KEY",
    "IGNORE_INDEX",
    "SequenceHead",
    "sequence_loss",
    "restype_targets",
    "decode_logits",
    "check_missing_keys",
]

#: Output classes, in a fixed order. Index is the class label everywhere --
#: the loss, the logits and :func:`decode_logits` all agree because they all
#: read this one tuple.
#:
#: Derived from Mol-1's own vocabulary rather than written out, because the
#: blanker emits ``restype_clone`` as a ``STD_RESIDUES`` index. Copying the
#: twenty names into a literal would make the two agree only by coincidence,
#: and a silent reordering upstream would show up as a model that trains to a
#: plausible-looking loss while naming the wrong residues.
CLASSES: tuple[str, ...] = tuple(
    name for name, idx in sorted(STD_RESIDUES.items(), key=lambda kv: kv[1])
    if idx < 20
)
N_CLASSES: int = len(CLASSES)

assert N_CLASSES == 20, CLASSES
assert all(STD_RESIDUES[name] == i for i, name in enumerate(CLASSES))

#: Key under which logits are published in ``pred_dict``.
LOGITS_KEY = "design_restype_logits"

#: torch's ``cross_entropy`` default; matches ``mol.design.blank.IGNORE_INDEX``.
IGNORE_INDEX = -100


class SequenceHead(nn.Module):
    """``[..., N_token, c_s]`` (+ optional geometry) -> ``[..., N_token, 20]``.

    WITH OR WITHOUT COORDINATES
    ---------------------------
    ``c_geom = 0`` reads only the trunk representation ``s``. ``s`` is computed
    before diffusion runs, so the answer depends on the design problem but not
    on which structure was sampled from it: ten different backbones from one
    input give ten identical sequences.

    ``c_geom > 0`` additionally reads invariant features of the generated
    backbone, making the prediction per-sample -- which is what a design
    campaign wants, since diversity comes from sampling many scaffolds and
    each one's sequence should fit its own backbone. The feature extractor for
    that is NOT yet ported; ``configs.design_sequence_head.use_coordinates``
    is refused by :func:`mol.design.check_config` until it is.

    Any such geometry must come from ``coordinate_mini``, which Mol-1 has
    already detached (``mol/model/mol.py:864``). That is deliberate and
    load-bearing: the sequence loss can shape the trunk through ``s``, but has
    NO gradient path into the diffusion module through the coordinates. The
    head can learn to read geometry; it cannot deform geometry to make its own
    job easier. That is precisely the failure measured in xid 294.

    Deliberately shallow. The trunk representation is already the product of
    the whole network; the job here is to read a residue identity out of it,
    not to do more reasoning. A deeper head would also be more parameters to
    train from scratch on top of a LoRA-adapted backbone, which is the
    opposite of what a small design dataset wants.

    The final linear is zero-initialised, so at step 0 every residue gets a
    uniform distribution and the loss is exactly ``ln(20) = 2.9957``. That
    makes the first logged value a known constant -- a loss that does not
    start at 2.9957 means something is wired wrong, and one that never leaves
    it means the head is frozen. Both are worth seeing at a glance.
    """

    def __init__(self, c_s: int, n_classes: int = N_CLASSES,
                 dropout: float = 0.0, c_geom: int = 0) -> None:
        super().__init__()
        self.n_classes = n_classes
        self.c_geom = c_geom
        self.norm = nn.LayerNorm(c_s)
        self.dropout = nn.Dropout(dropout) if dropout else nn.Identity()
        if c_geom:
            # Geometry features are raw numbers on quite different scales
            # (reciprocal distances, unit-vector components, neighbour
            # counts), so they get their own norm before meeting `s` rather
            # than being concatenated raw into a LayerNorm sized for `s`.
            self.geom_norm = nn.LayerNorm(c_geom)
        else:
            self.geom_norm = None
        self.linear = nn.Linear(c_s + c_geom, n_classes)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, s: torch.Tensor,
                geom: Optional[torch.Tensor] = None) -> torch.Tensor:
        """``geom`` is ``[..., N_token, c_geom]``; required iff ``c_geom > 0``.

        ``s`` may carry fewer leading dims than ``geom`` -- one trunk state
        against several sampled structures -- and is broadcast to match, so
        the caller does not have to expand it.
        """
        if self.c_geom:
            if geom is None:
                raise ValueError(
                    "this head was built with c_geom="
                    f"{self.c_geom} and needs geometry features; pass them, "
                    "or build it with c_geom=0 to read the trunk alone")
            x = self.dropout(self.norm(s))
            g = self.geom_norm(geom.to(x.dtype))
            # Compare SHAPES, not ranks: one trunk state against N sampled
            # structures is [..., 1, T, c_s] vs [..., N, T, c_geom] -- same
            # rank, different size, which a rank test misses.
            if x.shape[:-1] != g.shape[:-1]:
                x = x.expand(*g.shape[:-1], x.shape[-1])
            x = torch.cat([x, g], dim=-1)
        else:
            if geom is not None:
                raise ValueError(
                    "this head was built with c_geom=0 and ignores geometry; "
                    "passing it silently would make the flag a lie")
            x = self.dropout(self.norm(s))
        return self.linear(x)


def restype_targets(
    res_names: Sequence[str],
    classes: Sequence[str] = CLASSES,
) -> torch.Tensor:
    """Three-letter codes -> class indices, with ``-100`` for anything else.

    The training path does not need this -- the blanker already emits
    ``restype_clone`` as integer indices -- but tests and the inference path
    start from residue names.
    """
    lookup = {name: i for i, name in enumerate(classes)}
    return torch.tensor([lookup.get(str(r), IGNORE_INDEX) for r in res_names],
                        dtype=torch.long)


def sequence_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    design_mask: torch.Tensor,
    label_smoothing: float = 0.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Cross-entropy over the designed positions only.

    Framework positions are excluded, not down-weighted. Their identity is an
    input, so scoring the model for reproducing it would reward copying and
    dilute the gradient on the positions that are actually being designed --
    on a typical CDR task the framework outnumbers the designed region by an
    order of magnitude.

    THE EMPTY BATCH IS THE COMMON CASE, AND THE ZERO MUST STAY CONNECTED
    -------------------------------------------------------------------
    ``full_fold`` and ``loop_fold`` blank nothing, so with the shipped
    schedule roughly two batches in five design no residue at all. On those,
    this returns ``logits.sum() * 0.0``: numerically zero, but still attached
    to the graph.

    It is NOT detached, and must not be. Mol-1 trains with
    ``find_unused_parameters: False`` (``mol/config/base.py:157``) and this
    head's parameters have no other consumer -- unlike the diffusion module,
    which ``mse_loss`` and ``smooth_lddt_loss`` always cover. A fresh
    ``torch.tensor(0.0)`` would leave them with no gradient and DDP would
    raise at the end of the backward, on multi-GPU only. The same reasoning is
    why ``aggregate_losses`` gates the confidence terms with ``0.0 * loss``
    rather than dropping them (``mol/model/loss.py:1607``).

    Returning early also avoids a second trap: ``cross_entropy`` over an empty
    selection, or over one where every target is ignored, returns NaN -- and
    ``aggregate_losses`` logs ``"loss is NaN. Skipping..."`` at
    ``mol/model/loss.py:1591`` and then adds it to ``cum_loss`` anyway.
    """
    mask = design_mask.reshape(-1).bool()
    if not bool(mask.any()):
        return logits.sum() * 0.0, {}

    # The coordinate-reading head emits one prediction per sampled structure,
    # so logits are [..., N_sample, N_token, C] while the mask and targets are
    # per-token. Broadcast them across the leading axes rather than requiring
    # the caller to know whether a sample axis is present -- every sample is
    # an independent prediction of the same residue and should be graded.
    lead = logits.shape[:-2]
    n_token = logits.shape[-2]
    n_classes = logits.shape[-1]
    mask = mask.to(logits.device).expand(*lead, n_token).reshape(-1)
    flat_logits = logits.reshape(-1, n_classes)[mask]
    flat_targets = (targets.reshape(-1).to(logits.device)
                    .expand(*lead, n_token).reshape(-1)[mask])

    # `restype_clone` holds STD_RESIDUES indices, whose first 20 entries are
    # these classes -- but the vocabulary continues past them: 20 is UNK and
    # 21+ are nucleotides. A CDR residue deposited as UNK is rare but real
    # (8 were sampled from the prepared set), and handing cross_entropy a
    # target of 20 against 20 classes raises "Target out of bounds". Fold
    # everything outside the twenty into the ignore index, which is what it
    # means: a position whose true identity we cannot grade.
    flat_targets = torch.where(
        (flat_targets >= 0) & (flat_targets < n_classes),
        flat_targets,
        torch.full_like(flat_targets, IGNORE_INDEX),
    )
    valid = flat_targets != IGNORE_INDEX
    if not bool(valid.any()):
        return logits.sum() * 0.0, {}

    loss = F.cross_entropy(
        flat_logits.float(), flat_targets, ignore_index=IGNORE_INDEX,
        label_smoothing=label_smoothing)

    with torch.no_grad():
        pred = flat_logits[valid].argmax(dim=-1)
        correct = (pred == flat_targets[valid]).float()
        metrics = {
            "n_residues": torch.as_tensor(float(int(valid.sum())),
                                          device=loss.device),
            # The number to watch. Cross-entropy falling is necessary but not
            # sufficient -- a model can lower it by getting confident about
            # the common residues alone.
            "recovery": correct.mean(),
            "perplexity": loss.detach().exp(),
        }
    return loss, metrics


def decode_logits(
    logits: torch.Tensor,
    classes: Sequence[str] = CLASSES,
) -> list[str]:
    """Most likely residue per token, as three-letter codes."""
    idx = logits.argmax(dim=-1).reshape(-1).tolist()
    return [classes[i] for i in idx]


def check_missing_keys(
    missing: Sequence[str],
    unexpected: Sequence[str],
    prefix: str | Sequence[str] = "design_sequence_head",
) -> None:
    """Assert a non-strict load only missed the new modules' own weights.

    Enabling the head forces ``load_strict: false``, because the released
    checkpoint has no weights for it. That flag is blunt -- it would equally
    hide a genuine architecture mismatch, which is the kind of error that
    surfaces as a model training badly for a day rather than as an exception.
    Call this straight after ``load_state_dict`` to narrow it back down.

    ``prefix`` takes a sequence so Task 6 can add ``"lora_"`` without
    changing the signature or the call site.
    """
    prefixes = (prefix,) if isinstance(prefix, str) else tuple(prefix)
    stray_missing = [k for k in missing
                     if not any(p in k for p in prefixes)]
    if stray_missing or unexpected:
        raise ValueError(
            f"checkpoint does not match the model beyond the sequence head. "
            f"missing: {stray_missing[:5]}{'...' if len(stray_missing) > 5 else ''}; "
            f"unexpected: {list(unexpected)[:5]}"
            f"{'...' if len(unexpected) > 5 else ''}"
        )
