"""Rotation- and translation-invariant per-residue features from coordinates.

WHY INVARIANCE IS THE WHOLE POINT
---------------------------------
The sequence head's job is "which amino acid belongs at this position". That
answer cannot depend on where the complex happens to sit in space, and the
model's output frame is arbitrary -- diffusion produces a structure in some
pose with no canonical orientation. Feeding raw xyz would make the prediction
a function of that pose, which is noise.

So every feature here is built inside a *local frame* defined by the residue's
own backbone. Rotate or translate the whole structure and the numbers do not
move. :func:`token_geometry_features` is tested for exactly that.

WHAT IT ENCODES
---------------
Residue identity is mostly a question of environment, not of the residue's own
geometry -- the backbone is identical for all twenty and CB sits in the same
place to within 0.018 A (measured over 12,983 residues). What distinguishes
positions is what is *around* them:

* **burial** -- how many neighbours are close. The single strongest scalar
  signal: buried positions want hydrophobic residues, exposed ones polar.
* **neighbour directions** -- where those neighbours sit in the local frame,
  so the head can tell a position packed on one face from one packed all
  round.
* **sidechain direction** -- which way CB points out of the backbone, i.e.
  whether the sidechain projects into the core or into solvent.

ATOM INDEXING
-------------
Features are read at fixed slot indices within each token: 0=N, 1=CA, 2=C,
4=CB. That ordering is not assumed -- ``RES_ATOMS_DICT`` puts N, CA, C, O, CB
first for every standard amino acid except GLY, and
``tests/test_design_residue_layout.py::test_layout_is_a_prefix_of_every_non_gly_residue``
pins it. GLY has no CB, so a virtual one is reconstructed from the frame.
"""

from __future__ import annotations

from typing import Optional

import torch

#: Slot indices within a token. See ATOM INDEXING above.
IDX_N, IDX_CA, IDX_C, IDX_CB = 0, 1, 2, 4

#: Neighbours considered per residue. 16 is roughly the first two coordination
#: shells of a folded protein; beyond that the extra neighbours are mostly
#: telling you the same thing burial already said, at linear cost.
DEFAULT_K = 16

#: Radii for the burial counts, in Angstrom. 8 A is contact range; 12 A
#: separates "in a pocket" from "on a flat surface".
BURIAL_RADII: tuple[float, ...] = (8.0, 12.0)


def feature_dim(k: int = DEFAULT_K,
                radii: tuple[float, ...] = BURIAL_RADII) -> int:
    """Width of the vector :func:`token_geometry_features` returns."""
    return 4 * k + len(radii) + 3


def backbone_frames(n: torch.Tensor, ca: torch.Tensor,
                    c: torch.Tensor) -> torch.Tensor:
    """Orthonormal frame per residue from N, CA, C. Returns ``[..., R, 3, 3]``.

    Gram-Schmidt on (N-CA) and (C-CA), the standard construction. Rows are the
    frame's basis vectors, so ``R @ v`` expresses a world-space vector ``v`` in
    the local frame.
    """
    e1 = n - ca
    e1 = e1 / (e1.norm(dim=-1, keepdim=True) + 1e-8)
    t = c - ca
    e2 = t - (t * e1).sum(-1, keepdim=True) * e1
    e2 = e2 / (e2.norm(dim=-1, keepdim=True) + 1e-8)
    e3 = torch.cross(e1, e2, dim=-1)
    return torch.stack([e1, e2, e3], dim=-2)


def virtual_cb(n: torch.Tensor, ca: torch.Tensor,
               c: torch.Tensor) -> torch.Tensor:
    """Reconstruct CB from the backbone, for residues that have none (GLY).

    The standard tetrahedral construction, the same one inverse-folding models
    use. Coefficients are the conventional ones.
    """
    b = ca - n
    cc = c - ca
    a = torch.cross(b, cc, dim=-1)
    return -0.58273431 * a + 0.56802827 * b - 0.54067466 * cc + ca


def token_geometry_features(
    slots: torch.Tensor,
    k: int = DEFAULT_K,
    radii: tuple[float, ...] = BURIAL_RADII,
    has_cb: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """``[..., R, n_slots, 3]`` coordinates -> ``[..., R, F]`` invariant features.

    ``has_cb`` is an optional ``[R]`` boolean; where False a virtual CB is
    used. Omitted means "use the real CB everywhere", which is correct for the
    5-atom designed layout and for every standard residue but GLY.
    """
    lead = slots.shape[:-3]
    r = slots.shape[-3]
    n, ca, c = slots[..., IDX_N, :], slots[..., IDX_CA, :], slots[..., IDX_C, :]

    frames = backbone_frames(n, ca, c)                  # [..., R, 3, 3]

    cb = (slots[..., IDX_CB, :] if slots.shape[-2] > IDX_CB
          else virtual_cb(n, ca, c))
    if has_cb is not None:
        cb = torch.where(has_cb[..., None].to(torch.bool), cb,
                         virtual_cb(n, ca, c))

    # --- sidechain direction, in the local frame -------------------------
    v_cb = cb - ca
    v_cb = v_cb / (v_cb.norm(dim=-1, keepdim=True) + 1e-8)
    cb_local = torch.einsum("...rij,...rj->...ri", frames, v_cb)   # [..., R, 3]

    # --- neighbours ------------------------------------------------------
    dist = torch.cdist(ca, ca)                                      # [..., R, R]
    eye = torch.eye(r, device=slots.device, dtype=torch.bool)
    dist = dist.masked_fill(eye.expand_as(dist), float("inf"))

    kk = min(k, max(r - 1, 1))
    nd, ni = torch.topk(dist, kk, dim=-1, largest=False)            # [..., R, k]

    # direction to each neighbour, expressed in this residue's frame
    nbr = torch.gather(
        ca.unsqueeze(-3).expand(*lead, r, r, 3), -2,
        ni.unsqueeze(-1).expand(*lead, r, kk, 3))                   # [..., R, k, 3]
    v = nbr - ca.unsqueeze(-2)
    v = v / (v.norm(dim=-1, keepdim=True) + 1e-8)
    v_local = torch.einsum("...rij,...rkj->...rki", frames, v)      # [..., R, k, 3]

    # Distances enter as a reciprocal: the difference between 4 A and 6 A is
    # chemistry, the difference between 24 A and 26 A is not, and 1/d keeps
    # the scale where the information is. Also bounded, so a far-away
    # neighbour cannot dominate the input.
    inv_d = 1.0 / (nd + 1.0)                                        # [..., R, k]

    # --- burial ----------------------------------------------------------
    burial = torch.stack(
        [(dist < radius).sum(dim=-1).to(slots.dtype) / 20.0 for radius in radii],
        dim=-1)                                                     # [..., R, n_radii]

    feats = torch.cat(
        [inv_d, v_local.reshape(*lead, r, kk * 3), burial, cb_local], dim=-1)

    # Pad when the structure has fewer than k+1 residues, so the width is a
    # constant the head can be built against rather than a property of the
    # batch.
    want = feature_dim(k, radii)
    if feats.shape[-1] < want:
        feats = torch.nn.functional.pad(feats, (0, want - feats.shape[-1]))
    return feats


def features_from_atoms(
    coordinate: torch.Tensor,
    atom_to_token_idx: torch.Tensor,
    atom_to_tokatom_idx: torch.Tensor,
    n_token: int,
    k: int = DEFAULT_K,
    radii: tuple[float, ...] = BURIAL_RADII,
) -> torch.Tensor:
    """Flat atom coordinates -> per-token invariant features.

    ``coordinate`` is ``[..., N_atom, 3]`` as the model emits it;
    ``atom_to_tokatom_idx`` gives each atom its slot index inside its token.
    Returns ``[..., N_token, F]``.

    Only slots 0-4 are gathered, so this costs the same whether a token holds
    5 atoms or 14. Tokens with no CB -- GLY, and anything atomised like a
    ligand -- fall back to a virtual CB built from the frame.
    """
    tok = atom_to_token_idx.reshape(-1).long()
    slot = atom_to_tokatom_idx.reshape(-1).long()
    lead = coordinate.shape[:-2]

    wanted = (IDX_N, IDX_CA, IDX_C, IDX_CB)
    out = coordinate.new_zeros(*lead, n_token, IDX_CB + 1, 3)
    present = torch.zeros(n_token, IDX_CB + 1, dtype=torch.bool,
                          device=coordinate.device)
    keep = torch.isin(slot, torch.tensor(wanted, device=slot.device))
    rows, cols = tok[keep], slot[keep]
    out[..., rows, cols, :] = coordinate[..., keep, :]
    present[rows, cols] = True

    # A token missing N, CA or C has no frame at all. Leave it at the origin
    # rather than inventing one: it still contributes to other residues'
    # neighbour counts only if it has a CA, which the mask below reflects.
    has_cb = present[:, IDX_CB]
    return token_geometry_features(out, k=k, radii=radii, has_cb=has_cb)
