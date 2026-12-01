"""A classifier that names the designed residues.

WHAT THIS IS FOR
----------------
A designed position carries five atoms -- ``N CA C O CB`` -- and none of them
say which amino acid it is: measured over 12,983 real residues, the CB
position varies by 0.018 A between residue types, which is below the noise
within a single type. That is deliberate (see ``docs/mol1_gen_plan.md``), but
it means something has to supply the identity.

This is the cheapest something: a layer norm and one linear map from Mol-1's
own per-token representation to 20 logits. The model says which residue it
wants, instead of the identity being hidden in geometry and read back by
counting atoms.

WHY NOT HIDE IT IN THE GEOMETRY
-------------------------------
That was tried (branch ``rilango/sft``) and measured. In a controlled A/B --
xid 294 with the geometric code, xid 295 identical without -- hiding identity
in atom placement cost 28% of sequence recovery and made the designed
backbone 5x worse (6.24 A against 1.21 A RMSD). Sequence and structure became
the same prediction, so the model could satisfy the identity objective with a
loop sitting 6 A from where it belonged. A classifier keeps them separate:
cross-entropy grades the letter, coordinate loss grades the place, and
neither can be paid with the other's currency.

OFF BY DEFAULT
--------------
``configs.model.design_sequence_head.enable`` is False, so this adds no
parameters, no loss term and no behaviour change until it is switched on. It
has to be opt-in: the released Mol-1 checkpoint has no weights for it, so
enabling it necessarily makes the checkpoint load non-strict (see
:func:`check_missing_keys`).
"""

from __future__ import annotations

from typing import Mapping, Optional, Sequence

import torch
from torch import nn

from .residue import STANDARD_AA

#: Output classes, in a fixed order. Index is the class label everywhere --
#: the loss, the logits, and :func:`decode_logits` all agree because they all
#: read this one tuple.
CLASSES: tuple[str, ...] = STANDARD_AA

#: Key under which logits are published in ``pred_dict``.
LOGITS_KEY = "design_restype_logits"


class SequenceHead(nn.Module):
    """``[..., N_token, c_s]`` (+ optional geometry) -> ``[..., N_token, 20]``.

    WITH OR WITHOUT COORDINATES
    ---------------------------
    ``c_geom = 0`` reads only the trunk representation ``s``. ``s`` is computed
    before diffusion runs, so the answer depends on the design problem but not
    on which structure was sampled from it: ten different backbones from one
    input give ten identical sequences.

    ``c_geom > 0`` additionally reads invariant features of the generated
    backbone (:mod:`mol.design.geometry`), making the prediction per-sample --
    which is what a design campaign wants, since diversity comes from sampling
    many scaffolds and each one's sequence should fit its own backbone.

    The geometry is taken from ``coordinate_mini``, which Mol-1 has already
    detached. That is deliberate and load-bearing: the sequence loss can shape
    the trunk through ``s``, but has NO gradient path into the diffusion
    module through the coordinates. The head can learn to read geometry; it
    cannot deform geometry to make its own job easier. That is precisely the
    failure measured in xid 294, where an identity objective was satisfied by
    a loop sitting 6 A from where it belonged.

    Deliberately shallow. The trunk representation is already the product of
    the whole network; the job here is to read a residue identity out of it,
    not to do more reasoning. A deeper head would also be more parameters to
    train from scratch on top of a frozen or LoRA-adapted backbone, which is
    the opposite of what a small design dataset wants.

    The final linear is zero-initialised, so at step 0 every residue gets a
    uniform distribution and the loss is exactly ``log(20)``. That makes the
    first logged value a known constant -- a loss that does not start at
    2.996 means something is wired wrong, which is worth being able to see at
    a glance.
    """

    def __init__(self, c_s: int, n_classes: int = len(CLASSES),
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
    """Three-letter codes -> class indices, with ``-100`` for anything unknown.

    ``-100`` is torch's ``ignore_index`` default, so a residue outside the
    standard twenty drops out of the loss instead of being forced into a
    class it does not belong to.
    """
    lookup = {name: i for i, name in enumerate(classes)}
    return torch.tensor([lookup.get(str(r), -100) for r in res_names],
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

    Returns ``(loss, metrics)``; the loss is a detached zero when the batch
    designs nothing, so a folding batch costs nothing and contributes nothing.
    """
    mask = design_mask.reshape(-1).bool()
    if not bool(mask.any()):
        zero = logits.sum() * 0.0
        return zero, {}

    # The coordinate-reading head emits one prediction per sampled structure,
    # so logits are [..., N_sample, N_token, C] while the mask and targets are
    # per-token. Broadcast them across the leading axes rather than requiring
    # the caller to know whether a sample axis is present -- every sample is
    # an independent prediction of the same residue and should be graded.
    lead = logits.shape[:-2]
    n_token = logits.shape[-2]
    mask = mask.to(logits.device).expand(*lead, n_token).reshape(-1)
    flat_logits = logits.reshape(-1, logits.shape[-1])[mask]
    flat_targets = (targets.reshape(-1).to(logits.device)
                    .expand(*lead, n_token).reshape(-1)[mask])
    valid = flat_targets != -100
    if not bool(valid.any()):
        zero = logits.sum() * 0.0
        return zero, {}

    loss = nn.functional.cross_entropy(
        flat_logits.float(), flat_targets, ignore_index=-100,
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
    prefix: str = "design_sequence_head",
) -> None:
    """Assert a non-strict load only missed the head's own weights.

    Enabling the head forces ``load_strict: false``, because the released
    checkpoint has no weights for it. That flag is blunt -- it would equally
    hide a genuine architecture mismatch, which is the kind of error that
    surfaces as a model training badly for a day rather than as an exception.
    Call this straight after ``load_state_dict`` to narrow it back down.
    """
    stray_missing = [k for k in missing if prefix not in k]
    if stray_missing or unexpected:
        raise ValueError(
            f"checkpoint does not match the model beyond the sequence head. "
            f"missing: {stray_missing[:5]}{'...' if len(stray_missing) > 5 else ''}; "
            f"unexpected: {list(unexpected)[:5]}"
            f"{'...' if len(unexpected) > 5 else ''}"
        )
