"""
The one way a conditioning channel is attached to Mol-1.

Every design channel -- the design mask (Task 8a), the epitope mark (Task 8),
and the structure group when it lands (Task 9) -- is the same object: a small
per-token integer turned into a vector and ADDED to ``s_inputs``. They differ
only in how many classes they have and where the integer comes from, so the
module itself is written once here and subclassed for naming.

Three properties, each of which is a decision rather than a detail:

**Added, never concatenated.** Widening ``c_s_inputs`` past 449 ripples into
four downstream Linears through ``GlobalConfigValue`` and breaks a strict
load of the released checkpoint. Boltz-1 concatenates its equivalent pocket
feature and can afford to, having trained from scratch; RFD4 likewise
concatenates an atom37 hotspot feature (``rfproteina/nn/feature_factory.py``
``HotspotSeqFeat``). We are retrofitting onto released weights, so neither is
available to us.

**Zero-initialised.** Construction is an exact no-op, so an enabled but
untrained channel leaves every output bit-identical to a run without it. That
is what makes "channel off" and "channel on, step 0" the same number, and it
is why a disabled-vs-enabled A/B at step 0 is a wiring test rather than a
quality comparison.

**Injected on ``s_inputs``, not ``s_init``.** ``DiffusionConditioning`` takes
both and concatenates them (``LinearNoBias(in_features=c_s + c_s_inputs)``,
``mol/model/modules/diffusion.py:75-77``), so a term added to ``s_inputs``
reaches the diffusion module **raw** as well as through the trunk, while
``s_init = LinearNoBias(s_inputs)`` keeps the trunk route. One injection,
both paths.

This is not our invention, which is worth recording because the plan spent a
while treating it as an untested adaptation. BoltzGen does exactly this, for
exactly these two features, in upstream code
(``boltzgen/model/modules/trunk.py:173-180``)::

    if add_binding_specification:
        self.binding_specification_conditioning_init = nn.Embedding(
            len(const.binding_types), token_s)
        self.binding_specification_conditioning_init.weight.data.fill_(0)
    if add_design_mask_flag:
        self.design_mask_conditioning_init = nn.Embedding(2, token_s)
        self.design_mask_conditioning_init.weight.data.fill_(0)

    ...
    s = s + self.design_mask_conditioning_init(feats["design_mask"].int())
    s = s + self.binding_specification_conditioning_init(feats["binding_type"])
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import torch
from torch import nn

__all__ = ["TokenChannelEmbedder", "classes_from_features"]

logger = logging.getLogger(__name__)


def classes_from_features(
    input_feature_dict: dict[str, Any],
    key: str,
    n_token: int,
    device: torch.device,
) -> torch.Tensor:
    """
    ``[..., N_token]`` long tensor of class ids, zeros when the key is absent.

    A missing key is **not** an error, and the zero it falls back to is not
    arbitrary: class 0 is the "nothing specified" state of every channel, so
    an absent feature and an unconditioned one are the same thing.

    That matters in two places. A stock folding run has no blanker and
    therefore no ``design_mask`` key, and must stay bit-identical to a run
    built before the channel existed. And at inference the caller may simply
    not know the epitope -- which is the case the dropout schedule trains
    for, so it has to be reachable rather than raise.
    """
    value = input_feature_dict.get(key)
    if value is None:
        return torch.zeros(n_token, dtype=torch.long, device=device)
    return value.to(device=device).long()


class TokenChannelEmbedder(nn.Module):
    """A per-token class id -> an additive, zero-init term on ``s_inputs``."""

    #: Subclasses name themselves for the error messages, so a mismatch says
    #: which channel is wrong rather than "a channel".
    feature_key: str = "channel"

    def __init__(self, c_s_inputs: int, n_classes: int) -> None:
        super().__init__()
        if n_classes < 2:
            raise ValueError(f"n_classes must be at least 2, got {n_classes}")
        self.n_classes = n_classes
        self.embedding = nn.Embedding(n_classes, c_s_inputs)
        nn.init.zeros_(self.embedding.weight)

    def forward(self, s_inputs: torch.Tensor, classes: torch.Tensor) -> torch.Tensor:
        """``s_inputs [..., N_token, c_s_inputs]`` + the class embedding."""
        if classes.shape[-1] != s_inputs.shape[-2]:
            raise ValueError(
                f"{self.feature_key} has {classes.shape[-1]} tokens but "
                f"s_inputs has {s_inputs.shape[-2]}. They are built from the "
                f"same cropped token array, so a mismatch means the crop and "
                f"the featuriser disagreed."
            )
        out_of_range = (classes >= self.n_classes) | (classes < 0)
        if bool(out_of_range.any()):
            raise ValueError(
                f"{self.feature_key} holds a class outside "
                f"[0, {self.n_classes}). Raise n_classes, or fix the writer."
            )
        return s_inputs + self.embedding(classes)

    def extra_repr(self) -> str:
        return (f"feature={self.feature_key}, n_classes={self.n_classes}, "
                f"c_s_inputs={self.embedding.embedding_dim}")
