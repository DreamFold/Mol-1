"""
Telling the model which residues it is being asked to design.

Without this the only cue is ``restype == UNK`` -- and UNK already means
"unresolved in the crystal", "the parser could not type this residue", and
"this is a ligand atom, one token per atom". The model cannot tell those
apart from "invent something here", so it cannot be aimed.

``design_mask`` has existed in the feature dict since the blanker was built
(``mol/data/core/featurizer.py:357``), but only the cropper and the loss read
it; no layer did. This module is what makes the network see it.

The mechanics -- additive, zero-init, on ``s_inputs`` -- and the reasons for
each live in :mod:`mol.design.channels`, which this shares with the epitope
channel so the two cannot drift apart.
"""

from __future__ import annotations

import logging
from typing import Any

import torch

from mol.design.channels import TokenChannelEmbedder, classes_from_features

__all__ = ["DesignMaskEmbedder", "N_MASK_CLASSES", "MASK_FEATURE", "mask_from_features"]

logger = logging.getLogger(__name__)

#: 0 = not designed, 1 = designed. Three classes are reserved for a later
#: "designed, length not yet fixed" state that variable-length design needs;
#: widening this changes the embedding's shape, so it is a config value
#: rather than a constant baked into a checkpoint.
N_MASK_CLASSES: int = 2

MASK_FEATURE = "design_mask"


def mask_from_features(
    input_feature_dict: dict[str, Any],
    n_token: int,
    device: torch.device,
) -> torch.Tensor:
    """
    ``[..., N_token]`` long tensor of mask classes, zeros when absent.

    A run with ``data.design.enable`` false has no ``design_mask`` key at all,
    and a stock folding run must behave exactly as before -- so a missing key
    is "nothing is designed", not an error.
    """
    return classes_from_features(input_feature_dict, MASK_FEATURE, n_token, device)


class DesignMaskEmbedder(TokenChannelEmbedder):
    """Per-token design mask -> an additive term on ``s_inputs``."""

    feature_key = MASK_FEATURE

    def __init__(self, c_s_inputs: int, n_classes: int = N_MASK_CLASSES) -> None:
        super().__init__(c_s_inputs=c_s_inputs, n_classes=n_classes)
