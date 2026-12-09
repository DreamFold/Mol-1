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
from mol.metrics.rmsd import partially_aligned_rmsd

__all__ = [
    "RECOVERY_PREFIX",
    "codebook_recovery",
    "design_rmsd",
    "maybe_design_rmsd",
]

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

    And the decomposition of the remaining miss, which ``misparked`` cannot
    see because it counts only the forbidden placements:

    ``count_error`` / ``count_exact``
        error in the TOTAL parked count, which fixes the residue's atom
        count and so its group. ``count_exact`` is the ceiling on
        ``recovery`` -- read recovery against it, not against 1.0.
    ``split_error`` / ``split_exact``
        error in the N-vs-O division, among residues whose total is already
        right. Conditioned deliberately, so that
        ``count_exact * split_exact`` ~= ``recovery``.

    A slot that parks nowhere at all is counted by neither ``misparked``
    nor the split, only by the count -- which is the failure mode that was
    invisible before these existed.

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

    # Decompose the miss. `misparked` only catches slots on CA or C, which
    # the code forbids outright; once the model learns that rule it goes to
    # zero and stops being informative, while recovery can still sit far
    # below 1. The two errors it never saw are these.
    #
    # The invariant is `n_real + on_N + on_O == 14`, so the TOTAL parked
    # count alone fixes the residue's atom count -- i.e. which group of
    # residues it can be -- and the N/O split only chooses within that
    # group. The two failures are therefore not interchangeable:
    #
    #   count wrong  -> wrong group entirely (14 real atoms is TRP, 8 is
    #                   LEU/ASP/MET/...), and no split can recover it
    #   split wrong  -> right group, wrong member: LEU is 8+4+2, ASP 8+2+4
    #                   and MET 8+6+0, identical totals, different splits
    #
    # Each is reported twice, graded and exact, the same pairing
    # `misparked`/`undecodable` already uses: the graded one moves while
    # the exact one is still pinned, so it says which way the model is
    # heading before recovery does.
    pred_n = counts_f[..., 0]                               # [S, T_graded]
    pred_o = counts_f[..., 3]
    tgt_n = want[:, 0].to(pred_n.dtype)                     # [T_graded]
    tgt_o = want[:, 1].to(pred_n.dtype)

    count_err = ((pred_n + pred_o) - (tgt_n + tgt_o)).abs()
    count_ok = count_err == 0
    stats[f"{RECOVERY_PREFIX}count_error"] = count_err.mean()
    # The CEILING on recovery: a residue whose total is wrong cannot decode
    # correctly whatever its split does. Read recovery against this, not
    # against 1.0.
    stats[f"{RECOVERY_PREFIX}count_exact"] = count_ok.to(pred_n.dtype).mean()

    # Conditioned on the total being right, because that is what makes it a
    # decomposition rather than a second view of the same error -- and it
    # is the only way `count_exact * split_exact ~= recovery` holds, which
    # is the identity that makes the pair self-checking.
    split_err = (pred_n - tgt_n).abs()
    if bool(count_ok.any()):
        graded = split_err[count_ok]
        stats[f"{RECOVERY_PREFIX}split_error"] = graded.mean()
        stats[f"{RECOVERY_PREFIX}split_exact"] = (
            graded == 0).to(pred_n.dtype).mean()
    # else: omitted rather than reported as 0 or nan. "No residue had the
    # right atom count" is not a split accuracy of zero, and a nan would
    # poison the running mean for the whole run.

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


def design_rmsd(
    pred_coords: torch.Tensor,
    true_coords: torch.Tensor,
    coordinate_mask: torch.Tensor,
    atom_to_token_idx: torch.Tensor,
    design_mask: torch.Tensor,
    rep_atom_mask: Optional[torch.Tensor] = None,
    fake_atom_mask: Optional[torch.Tensor] = None,
    asym_id: Optional[torch.Tensor] = None,
) -> dict[str, torch.Tensor]:
    """Designed-region RMSD over REAL atoms, measured in the framework's frame.

    THE ALIGNMENT IS THE WHOLE POINT
    --------------------------------
    A diffusion sample comes out in an arbitrary global frame, so a raw
    coordinate difference is meaningless. Aligning on *everything* is also
    wrong: the designed loops would then pull the superposition toward
    themselves and a badly placed loop would partly hide its own error by
    dragging the framework off. So the superposition is fitted on the
    NON-designed resolved atoms only -- framework, antigen, context -- and
    the designed atoms are then scored in that frame, untouched by the fit.

    That makes the number answer the question a reader actually has: *given
    that the scaffold is where it belongs, how far off are the invented
    loops?* It is the same split `partially_aligned_rmsd` already exists
    for, so one call yields both halves and the two cannot disagree about
    which transform they used.

    WHAT EACH KEY MEANS
    -------------------
    ``rmsd_designed``
        All-atom RMSD over the designed residues' REAL atoms. Parked slots
        are excluded via ``fake_atom_mask`` -- see below, this is the one
        subtlety in the whole metric.
    ``rmsd_designed_ca``
        The headline, and the one Stage 1a's criterion is written against.
        `distogram_rep_atom_mask` selects one atom per token, and for a
        designed token that atom is slot DS01 = CA -- always a real atom,
        so the fake-atom exclusion is a no-op here and this number was
        never at risk.
    ``rmsd_context``
        RMSD of the atoms the fit was made on -- the designed chains'
        framework. A sanity rail, not a result: if this is large the
        superposition failed and the two numbers above describe nothing.
    ``n_context_chains``
        How many chains the fit spanned. Exists so the fallback below is
        visible: a silent switch between a one-chain and an all-chain fit
        would change what every other number means with nothing to say so.
    ``n_designed_atoms``
        How many REAL atoms the designed numbers were averaged over.
        Without it an RMSD computed over three atoms is indistinguishable
        from one computed over three hundred -- and under the codebook it
        also says how much of the 14-slot layout was genuine.

    WHY THE FIT IS SCOPED TO THE DESIGNED CHAINS
    --------------------------------------------
    Fitting one rigid superposition across every non-designed atom in a
    complex makes the number dominated by INTER-chain docking error, not
    by the local geometry it is supposed to describe. Measured on xid 415,
    the all-chain fit swung 3.5 -> 17.1 -> 5.4 A between adjacent steps
    while the underlying structure changed hardly at all: the antigen's
    pose relative to the Fv was moving, and it swamped everything.

    So the fit uses only the chains that actually carry designed residues
    -- the Fv, normally heavy and light together, which is one rigid body
    and the frame the loops are built in. Antigen and context chains are
    dropped from the superposition AND from the scored set, because a
    chain cannot be scored in a frame that was not fitted to it.

    What this gives up, stated plainly: nothing here measures whether the
    antibody docks onto the antigen correctly. That is a real question and
    it needs its own metric; this one answers "given the scaffold, are the
    loops right", which is the Stage 1a criterion.

    Without `asym_id` the fit falls back to all non-designed atoms, the
    behaviour before this existed. ``n_context_chains`` reports which
    happened.

    WHY PARKED SLOTS ARE EXCLUDED
    -----------------------------
    Under the codebook every designed residue is padded to ``N_SLOTS`` 14,
    and up to 10 of those slots are duplicates whose ground-truth
    coordinate IS the host N or O atom. Scoring them would make this
    number part structure accuracy and part "did the surplus slots land on
    their hosts" -- the codebook's own objective. A run that designed
    nothing but parked perfectly would then post a falling RMSD, which is
    precisely the failure xid 405/406/409 exhibit and precisely what this
    metric exists to detect.

    The parking behaviour is not lost: `codebook_recovery` already reports
    it directly and in graded form as ``parked_frac`` and ``misparked``.
    Keeping the two apart is what lets them be read against each other.

    This also matches the reference implementation. BoltzGen excludes fake
    atoms from its design metrics with ``~fake_atom_mask.bool()`` on both
    native and sample (``model/validation/design.py``), while touching them
    in exactly one loss term (the MSE). Mol-1 now does the same.

    Args:
        pred_coords: ``[..., N_atom, 3]`` predicted coordinates. A leading
            sample dimension is averaged over.
        true_coords: ``[..., N_atom, 3]`` ground truth, already permuted to
            match ``pred_coords`` -- see the call-site note in
            `maybe_design_rmsd`.
        coordinate_mask: ``[..., N_atom]``, true where the atom was
            actually deposited. Unresolved atoms carry arbitrary values and
            would otherwise dominate the mean.
        atom_to_token_idx: ``[N_atom]`` token index per atom.
        design_mask: ``[N_token]``, true where the token was designed.
        rep_atom_mask: ``[N_atom]`` one representative atom per token.
            Optional; without it ``rmsd_designed_ca`` is simply not
            emitted rather than silently falling back to all atoms.
        fake_atom_mask: ``[N_atom]``, true on the codebook's parked slots.
            Absent on a sequence-head run, where every atom is real and
            this is correctly a no-op.
        asym_id: ``[N_token]`` chain index per token. Scopes the fit to the
            designed chains; see above. Optional, and its absence is
            reported rather than hidden.

    Returns an empty dict when nothing was designed, when nothing survives
    the resolved mask, or when fewer than three atoms are left to fit on --
    an inert batch adds no keys rather than a misleading zero or a nan.
    """
    design_mask = design_mask.reshape(-1).bool()
    if not bool(design_mask.any()):
        return {}

    atom_to_token_idx = atom_to_token_idx.reshape(-1).long()
    n_atom = atom_to_token_idx.shape[0]

    # float32, ALWAYS. The Kabsch fit inside `partially_aligned_rmsd` runs
    # an SVD, and `linalg_svd` has no bf16 or fp16 kernel on either CPU or
    # CUDA -- under `--dtype bf16` this raised
    # `"svd_cuda_gesvdjBatched" not implemented for 'BFloat16'` and took
    # the whole run down on the first step (xid 412). `mol/model/loss.py`
    # :1145 carries the same workaround for the same SVD, with the same
    # comment. Free here: this is a no-grad metric over a few thousand
    # atoms, and a Kabsch wants the precision anyway.
    pred = pred_coords.reshape(-1, n_atom, 3).to(torch.float32)
    true = true_coords.reshape(-1, n_atom, 3).to(torch.float32)
    # The label is one structure; the rollout may be several samples of it.
    # Expanding rather than requiring equal leading dims keeps this working
    # on both the training path (N_sample_mini_rollout) and the eval path
    # (a single sample), without the caller having to know which it is.
    if true.shape[0] != pred.shape[0]:
        if true.shape[0] != 1:
            return {}
        true = true.expand_as(pred)

    resolved = coordinate_mask.reshape(-1, n_atom).to(torch.bool)
    if resolved.shape[0] != pred.shape[0]:
        resolved = resolved[:1].expand(pred.shape[0], -1)

    # Parked slots are duplicates of their host atom, so scoring them
    # would measure the codebook's objective rather than the structure.
    # Folding the exclusion into `resolved` does the whole job in one
    # place: `partially_aligned_rmsd` derives its unaligned set as
    # `atom_mask * (1 - align_mask)`, so a fake atom dropped here is
    # dropped from the designed number, from the atom count and from the
    # fit, with no way for the three to disagree about which atoms they
    # used. The fit is unaffected in practice -- a fake atom only ever
    # sits on a designed residue, which is already outside the fit.
    if fake_atom_mask is not None:
        resolved = resolved & ~fake_atom_mask.reshape(-1).to(torch.bool)

    atom_is_design = design_mask[atom_to_token_idx]            # [N_atom]

    # Scope to the chains that carry designed residues. Folded into
    # `resolved` for the same reason the fake-atom mask is: it then governs
    # the fit, the scored set and the atom count together, with no way for
    # the three to disagree about which atoms they used.
    if asym_id is not None:
        aid = asym_id.reshape(-1).long()                      # [N_token]
        designed_chains = torch.unique(aid[design_mask])
        n_chains = int(designed_chains.numel())
        resolved = resolved & torch.isin(aid, designed_chains)[atom_to_token_idx]
    else:
        # The pre-scoping behaviour. Reported, not hidden -- see the
        # `n_context_chains` note in the docstring.
        n_chains = 0

    designed = resolved & atom_is_design
    context = resolved & ~atom_is_design

    # Kabsch needs three non-collinear points, and a per-sample count is
    # what matters -- a batch-wide `any()` would let one empty sample emit
    # a nan that then poisons the mean.
    if int(designed.sum(-1).min()) == 0 or int(context.sum(-1).min()) < 3:
        return {}

    # reduce=False keeps the per-sample vector so the mean below is over
    # samples, matching how every other readout metric is reduced.
    # Autocast would re-cast the operands back to bf16 inside the SVD and
    # undo the conversion above, so disabling it is part of the same fix
    # rather than belt-and-braces. A no-op when autocast is not active.
    #
    # Keyed on the tensor's own device, where `loss.py:1146` hardcodes
    # "cuda". `torch.amp.autocast` is per-device-type, so the hardcoded
    # form is inert under a CPU autocast -- and this metric is reachable
    # on CPU from the eval path and from every test in this file. The
    # deviation is deliberate; `test_it_runs_under_an_active_autocast`
    # fails without it.
    with torch.amp.autocast(pred.device.type, enabled=False):
        rmsd_context, rmsd_designed, transformed, _, _ = partially_aligned_rmsd(
            pred_pose=pred,
            true_pose=true,
            align_mask=context.to(pred.dtype),
            atom_mask=resolved.to(pred.dtype),
            reduce=False,
        )

    stats = {
        f"{RECOVERY_PREFIX}rmsd_designed": rmsd_designed.mean(),
        f"{RECOVERY_PREFIX}rmsd_context": rmsd_context.mean(),
        f"{RECOVERY_PREFIX}n_designed_atoms": torch.as_tensor(
            float(int(designed.sum(-1).to(torch.float).mean())),
            device=pred.device,
        ),
        f"{RECOVERY_PREFIX}n_context_chains": torch.as_tensor(
            float(n_chains), device=pred.device),
    }

    if rep_atom_mask is not None:
        # Same transform, narrower selection -- NOT a second alignment.
        # Re-fitting on the CA subset would answer a different question and
        # the two numbers could then disagree about the frame.
        rep = rep_atom_mask.reshape(-1).to(torch.bool)
        ca = designed & rep
        if int(ca.sum(-1).min()) > 0:
            err = torch.square(transformed - true).sum(dim=-1)  # [S, N_atom]
            ca_f = ca.to(err.dtype)
            stats[f"{RECOVERY_PREFIX}rmsd_designed_ca"] = (
                ((err * ca_f).sum(-1) / ca_f.sum(-1)).sqrt().mean()
            )

    return stats


def maybe_design_rmsd(
    pred_dict: Mapping[str, Any],
    input_feature_dict: Mapping[str, Any],
    label_dict: Optional[Mapping[str, Any]],
) -> dict[str, torch.Tensor]:
    """`design_rmsd` when a design mask and a ground truth are both in scope.

    Deliberately NOT gated on the design mechanism, unlike
    `maybe_codebook_recovery`. Recovery has to be decoded from coordinates
    and so is codebook-only; designed-region RMSD is the Stage 1a criterion
    for *either* mechanism, and gating it would mean the sequence-head and
    codebook arms could not be compared on the one chart that matters.

    CALL IT AFTER THE PERMUTATION, NOT BEFORE
    -----------------------------------------
    Symmetric permutation reorders chains and atoms so the label matches
    the prediction. Called before it, this would score a correct structure
    against a mislabelled one and report a large RMSD for a model that is
    right -- the failure would look like a model that cannot fold.
    `maybe_codebook_recovery` sits before the permutation only because it
    reads `restype_clone`, which permutation does not touch.
    """
    if label_dict is None:
        return {}
    for key in ("design_mask", "atom_to_token_idx"):
        if key not in input_feature_dict:
            return {}
    if "coordinate" not in label_dict or "coordinate_mask" not in label_dict:
        return {}

    # Same source as recovery, and for the same reason: the mini-rollout is
    # a real reverse-diffusion sample, whereas `coordinate` on the training
    # path is one denoising step from a random noise level and would make
    # this a function of the noise draw rather than of the model.
    coords: Optional[torch.Tensor] = pred_dict.get("coordinate_mini")
    if coords is None:
        coords = pred_dict.get("coordinate")
    if coords is None:
        return {}

    with torch.no_grad():
        return design_rmsd(
            pred_coords=coords,
            true_coords=label_dict["coordinate"],
            coordinate_mask=label_dict["coordinate_mask"],
            atom_to_token_idx=input_feature_dict["atom_to_token_idx"],
            design_mask=input_feature_dict["design_mask"],
            rep_atom_mask=input_feature_dict.get("distogram_rep_atom_mask"),
            # `.get`, not `[...]`: present on codebook runs only. A
            # sequence-head run has no parked slots and passes None.
            fake_atom_mask=input_feature_dict.get("fake_atom_mask"),
            # Scopes the superposition to the designed chains. `.get`, so a
            # feature dict without it falls back rather than raising -- the
            # fallback is reported as `n_context_chains == 0`.
            asym_id=input_feature_dict.get("asym_id"),
        )
