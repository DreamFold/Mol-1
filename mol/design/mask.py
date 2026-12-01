"""Which tokens are being designed.

A designed position is the ``UNK`` residue type, which Mol-1 already encodes
as restype 20. That is exact under this representation -- a designed position
*is* an UNK residue -- so no new feature has to cross the model boundary.

One trap, and it is the reason this is a function rather than a one-liner at
each call site: ``restype == UNK`` alone is wrong. Mol-1's featurizer encodes
every ligand as "unknown amino acid", and a ligand is atomised one token per
atom, so a bare restype test flags every ligand atom as a designed residue.
The token must be protein as well.
"""

from __future__ import annotations

from typing import Mapping, Optional

import torch

#: Mol-1's class index for an unknown amino acid.
UNK_RESTYPE = 20


def infer_design_mask(
    feature_dict: Mapping[str, torch.Tensor],
) -> Optional[torch.Tensor]:
    """Boolean ``[N_token]``, or ``None`` when nothing is being designed.

    ``None`` rather than an all-False tensor, so a caller can take the
    upstream code path exactly on a folding batch instead of a numerically
    equivalent one.
    """
    if "design_mask" in feature_dict:
        return feature_dict["design_mask"].bool()

    restype = feature_dict.get("restype")
    if restype is None:
        return None
    if restype.dim() >= 2 and restype.shape[-1] > 1:
        is_unk = restype.argmax(dim=-1) == UNK_RESTYPE
    else:
        is_unk = restype == UNK_RESTYPE

    protein = _token_is_protein(feature_dict, n_token=is_unk.shape[-1])
    if protein is not None:
        is_unk = is_unk & protein

    return is_unk if bool(is_unk.any()) else None


def _token_is_protein(
    feature_dict: Mapping[str, torch.Tensor], n_token: int
) -> Optional[torch.Tensor]:
    """Token-level "this is a protein residue", reduced from the atom-level flag.

    ``is_protein`` is per ATOM -- 3810 entries against 502 tokens in a real
    batch -- so it cannot be used against a token mask directly. Every atom of
    a token shares its molecule type, so scattering any one of them onto the
    token index is exact, not an approximation.

    Returns ``None`` when the features needed are absent, leaving the caller
    with the bare ``restype == UNK`` test.
    """
    protein = feature_dict.get("is_protein")
    atom_to_token = feature_dict.get("atom_to_token_idx")
    if protein is None or atom_to_token is None:
        return None
    flat = protein.reshape(-1)
    idx = atom_to_token.reshape(-1).long()
    if flat.shape[0] != idx.shape[0]:
        # Already token-level (some callers build features by hand).
        return flat.bool() if flat.shape[0] == n_token else None
    out = torch.zeros(n_token, dtype=torch.bool, device=flat.device)
    out[idx] = flat.bool()
    return out
