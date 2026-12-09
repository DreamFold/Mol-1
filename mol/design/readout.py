"""Sequence recovery for the geometric codebook, inside the training loop.

The sequence head gets its recovery for free: it emits logits, and
`sequence_loss` reports `argmax == target` alongside the cross-entropy. The
codebook emits no logits. Its prediction is *where the atoms went*, so the
only way to ask "did it name the right residue" is to decode the predicted
coordinates and compare.

WHY THIS IS NOT OPTIONAL FOR A CODEBOOK RUN
-------------------------------------------
A codebook run has **no sequence loss at all** -- identity rides the
existing diffusion objective -- so it has no `ln(20) = 2.9957` canary and
nothing in its loss curve separates "designing well" from "designing
nothing". `design/recovery` is the only number that does, and without it the
two mechanisms cannot be compared on anything.

WHAT IT READS, AND WHY THAT ONE
-------------------------------
The mini-rollout (`pred_dict["coordinate_mini"]`), not the training
denoiser output. `coordinate_mini` is a real reverse-diffusion rollout,
already detached, and already what the confidence head is graded against --
so recovery is measured on the same prediction the rest of the model's
diagnostics describe. `pred_dict["coordinate"]` is a single denoising step
from a random noise level, which would make recovery a function of the
noise draw rather than of the model.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional

import torch

from mol.design import codebook

__all__ = ["RECOVERY_PREFIX", "codebook_recovery"]

#: Namespace for every key this module emits. `mol.runner.train` maps it to
#: the `design/` W&B section, the same one the sequence head's recovery
#: lands in, so one chart answers the question for either mechanism.
RECOVERY_PREFIX: str = "design_readout/"


def codebook_recovery(
    coords: torch.Tensor,
    atom_to_token_idx: torch.Tensor,
    design_mask: torch.Tensor,
    restype_clone: torch.Tensor,
    threshold: float = codebook.DECODE_THRESHOLD,
    ignore_index: int = -100,
) -> dict[str, torch.Tensor]:
    """Decode designed tokens from coordinates and score against the truth.

    Args:
        coords: predicted atom coordinates, ``[..., N_atom, 3]``. A leading
            sample dimension is averaged over -- each sample is an
            independent prediction of the same residue and each should count.
        atom_to_token_idx: ``[N_atom]`` token index per atom.
        design_mask: ``[N_token]``, true where the token was designed.
        restype_clone: ``[N_token]`` of ``STD_RESIDUES`` indices, with
            ``ignore_index`` where the token was not designed.

    Returns ``recovery``, ``n_residues`` and ``undecodable`` -- the last
    being the share of designed residues whose slot counts match no
    codeword, which is the codebook's own failure mode and is invisible in
    recovery alone (an undecodable residue and a confidently wrong one both
    just score zero).

    ``undecodable`` is NOT monotonic in coordinate error -- see the ``(0,
    0)`` comment in the body. Read it beside ``decoded_trp`` /
    ``target_trp``, which expose the collapse it hides.

    Also returns the slot bookkeeping that moves before recovery does:
    ``parked_on_{n,ca,c,o}`` (mean surplus slots parked on each backbone
    atom), ``target_on_{n,o}`` (what the codeword asked for),
    ``misparked`` (share of surplus slots on CA or C, which the convention
    forbids outright) and ``parked_frac``.

    Returns an empty dict when nothing was designed, so an inert batch adds
    no keys rather than a misleading zero.
    """
    design_mask = design_mask.reshape(-1).bool()
    restype_clone = restype_clone.reshape(-1).long()
    if not bool(design_mask.any()):
        return {}

    atom_to_token_idx = atom_to_token_idx.reshape(-1).long()
    coords = coords.reshape(-1, coords.shape[-2], 3)        # [S, N_atom, 3]

    # Atoms of designed tokens, in array order -- which under the codebook
    # IS slot order, because `build_gather` emits the slots in order and
    # `_rebuild_tokens_from_gather` preserves it.
    atom_is_design = design_mask[atom_to_token_idx]
    n_design_atoms = int(atom_is_design.sum())
    n_tokens = int(design_mask.sum())
    if n_design_atoms != n_tokens * codebook.N_SLOTS:
        # Not the codebook's layout. Refusing to guess: a reshape that
        # happens to fit would silently score a misaligned decode, which
        # reads as a model that cannot learn rather than as a broken metric.
        return {}

    slots = coords[:, atom_is_design, :].reshape(
        coords.shape[0], n_tokens, codebook.N_SLOTS, 3)

    backbone = slots[..., :4, :]                            # [S, T, 4, 3]
    surplus = slots[..., 4:, :]                             # [S, T, 10, 3]
    dist = torch.cdist(surplus, backbone)                   # [S, T, 10, 4]
    nearest = dist.argmin(dim=-1)
    parked = dist.min(dim=-1).values <= threshold
    counts = torch.stack(
        [((nearest == slot) & parked).sum(dim=-1) for slot in range(4)],
        dim=-1)                                             # [S, T, 4]

    table = torch.as_tensor(codebook.codeword_index_table(), device=slots.device)
    on_n, on_ca, on_c, on_o = counts.unbind(dim=-1)
    decoded = table[on_n.clamp(max=codebook.N_SLOTS),
                    on_o.clamp(max=codebook.N_SLOTS)]
    # A slot parked on CA or C is not a codeword at all. Without this the
    # (n_N, n_O) pair of such a residue would alias onto a real residue and
    # score as a hit.
    decoded = torch.where((on_ca == 0) & (on_c == 0), decoded,
                          torch.full_like(decoded, -1))
    # The (0, 0) trap. TRP's codeword IS "nothing parked" -- it has 14 real
    # atoms -- so a prediction that simply fails to park anything decodes as
    # TRP rather than as undecodable. That makes `undecodable` NON-MONOTONIC
    # in coordinate error: jittering the label by Gaussian noise drives it
    # 0.00 -> 0.50 (sigma 0.3 A) -> 0.07 (sigma 1.5 A), because at large
    # error every residue reads (0, 0). A FALLING `undecodable` is therefore
    # not evidence of progress, and the residual recovery it leaves behind
    # is just TRP's base rate in the batch.
    #
    # It cannot be decoded away: (0, 0) is a legitimate codeword and
    # rejecting it here would make this disagree with
    # `codebook.decode_residue`. So it is EXPOSED instead -- compare
    # `decoded_trp` against `target_trp` below, and read the pair rather
    # than `undecodable` alone.
    trp_index = int(table[0, 0])

    target = restype_clone[design_mask]                     # [T]
    gradable = target != ignore_index
    if not bool(gradable.any()):
        return {}
    target = target.expand(slots.shape[0], -1)

    correct = (decoded == target) & gradable
    # `gradable` is [T], one flag per designed token -- NOT [S, T]. Indexing
    # it as `gradable[0]` yields a 0-dim bool, which torch then treats as a
    # mask over zero dimensions: the selection silently covers every token
    # when it is True and produces nan when it is False. It read correctly
    # only because every designed token normally has a target.
    keep = gradable
    n_surplus = codebook.N_SLOTS - 4

    # Where the slots actually went, beside where they were asked to go.
    # Recovery is all-or-nothing and stays at zero through the whole period
    # when the model is in fact learning; these move continuously and say
    # WHICH way it is wrong. On xid 389 at step 43 they read
    # (0.3, 2.0, 0.7, 4.5) against a target of (2.6, 0, 0, 3.7) -- the model
    # had learned to collapse surplus slots onto the backbone but was piling
    # them on CA, which is the residue centroid and therefore where a
    # denoiser puts an atom it knows nothing about.
    counts_f = counts.float()[:, keep]                      # [S, T_graded, 4]
    stats = {
        f"{RECOVERY_PREFIX}parked_on_{name}": counts_f[..., i].mean()
        for i, name in enumerate(("n", "ca", "c", "o"))
    }
    # The single number that must reach zero: the convention parks on N and
    # O only, so ANY slot on CA or C makes the residue undecodable. It is
    # the leading indicator for `undecodable`, and unlike it, it is graded.
    stats[f"{RECOVERY_PREFIX}misparked"] = (
        (counts_f[..., 1] + counts_f[..., 2]).mean() / n_surplus)
    stats[f"{RECOVERY_PREFIX}parked_frac"] = counts_f.sum(-1).mean() / n_surplus

    # The target counts come from `restype_clone` through the codeword, not
    # from the label coordinates -- so this works on the eval path too,
    # where no label is in scope.
    want = torch.as_tensor(codebook.codeword_counts_table(), device=slots.device)
    want = want[target[0][keep].clamp(min=0)]               # [T_graded, 2]
    stats[f"{RECOVERY_PREFIX}target_on_n"] = want[:, 0].float().mean()
    stats[f"{RECOVERY_PREFIX}target_on_o"] = want[:, 1].float().mean()

    # The degeneracy gauge described at the `(0, 0)` comment above. When
    # `decoded_trp` runs far above `target_trp` the decode has collapsed and
    # every other number in this dict should be read with that in mind.
    stats[f"{RECOVERY_PREFIX}decoded_trp"] = (
        decoded == trp_index).float()[:, keep].mean()
    stats[f"{RECOVERY_PREFIX}target_trp"] = (
        target == trp_index).float()[:, keep].float().mean()

    stats.update({
        f"{RECOVERY_PREFIX}recovery": correct.float()[:, keep].mean(),
        f"{RECOVERY_PREFIX}undecodable": (decoded == -1).float()[:, keep].mean(),
        f"{RECOVERY_PREFIX}n_residues": torch.as_tensor(
            float(int(gradable.sum())), device=slots.device),
    })
    return stats


def maybe_codebook_recovery(
    mechanism: Any,
    pred_dict: Mapping[str, Any],
    input_feature_dict: Mapping[str, Any],
) -> dict[str, torch.Tensor]:
    """`codebook_recovery` when the mechanism reads identity from coordinates.

    One call site in `Mol.main_train_loop` and one in the eval path, both
    asking the mechanism rather than testing a config string -- so adding a
    third mechanism needs no edit here.
    """
    if not getattr(mechanism, "reads_identity_from_coords", False):
        return {}
    # Training has a mini-rollout; the inference/eval loop does not, and
    # there `coordinate` IS a full reverse-diffusion sample, so it is the
    # right source. The order matters: on the TRAINING path `coordinate` is
    # a single denoising step from a random noise level, which would make
    # recovery a function of the noise draw.
    coords: Optional[torch.Tensor] = pred_dict.get("coordinate_mini")
    if coords is None:
        coords = pred_dict.get("coordinate")
    if coords is None:
        return {}
    for key in ("design_mask", "restype_clone", "atom_to_token_idx"):
        if key not in input_feature_dict:
            return {}
    with torch.no_grad():
        return codebook_recovery(
            coords=coords,
            atom_to_token_idx=input_feature_dict["atom_to_token_idx"],
            design_mask=input_feature_dict["design_mask"],
            restype_clone=input_feature_dict["restype_clone"],
        )
