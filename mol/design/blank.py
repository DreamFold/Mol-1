"""
Turn one loaded structure into one antibody design task, at load time.

Five stages, in order. Only the third is "blanking"; the rest decide what
the sample even consists of:

1. **Pick the instance.** A crystal often holds several Fabs on one antigen
   (7WI0 has three). One sample is ONE design task, so one instance is
   chosen -- preferring the one the sampled ``indices.csv`` row names, so
   the cluster-weighted sampler decides rather than a second dice roll.
2. **Keep the design system, drop the ballast.** Everything outside
   ``antibody | antigen | context`` goes. ``context`` is resolved once at
   prep time (``mol/design/cdr.py``) as the chains within 8 A of the loops
   and the epitope they face. Measured: the ballast was 83% of glycan
   tokens and took 17.9% of a 256-token crop.
3. **Trim the antibody to its variable region** (``crop_to_fv``). The
   constant domain carries no design signal and is about half a Fab;
   dropping it hands that budget to the antigen. Boundary from the
   numbering, so an scFv keeps both domains and the linker.
4. **Erase part of the chosen loops.** The window says WHICH loops (a
   contiguous, wrap-around run), ``masked_subset`` says HOW MUCH of them.
   The loop never changes length -- an unmasked CDR residue keeps its name,
   side chain and coordinates and becomes context.
5. **Hand the cropper two masks.** ``keep_mask`` is everything the crop must
   keep whatever the budget (the whole Fv, not just the blanked loops);
   ``centre_mask`` is what it should centre ON (the CDRs). They are separate
   because the Fv's own centre of mass sits between the two domains rather
   than at the paratope. Without this the cropper discarded 61% of the
   residues just erased, and the sequence loss trained on nothing.

WHY FOUR ATOMS AND NOT FIVE
---------------------------
Every blanked residue must end up with the SAME atom count, because the count
is itself an identity leak -- 14 atoms can only be tryptophan. ``N CA C O`` is
the shared prefix of all twenty standard residues. ``CB`` is tempting as a
fifth, and 19 of 20 do have it fifth, but **GLY does not**: its fifth entry in
``RES_ATOMS_DICT`` is ``OXT``, a terminal oxygen that only exists at a chain
end. Taking "the first five" would therefore hand GLY a different atom from
everyone else, and GLY is 10.9% of CDR residues -- far too common to skip.

Dropping CB costs one thing: the distogram representative atom is CB for
standard residues, so it has to move to CA for blanked ones. That is not a
new code path -- CA is already the convention for GLY.

SAFE TO MUTATE
--------------
``DataPipeline.get_data_bioassembly`` unpickles on every call with no cache,
so editing the arrays in place cannot leak between samples. **If a cache is
ever added there, this becomes a corruption bug.**
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from mol.data.constants import STD_RESIDUES
from mol.data.tokenizer import Token, TokenArray
from mol.design.cdr import (CONTEXT_CUTOFF, GROUP_ANNOTATION, INSTANCES_KEY,
                            as_int, context_chains_for, fv_ranges_for)

__all__ = [
    "BACKBONE_ATOMS",
    "BLANK_RESNAME",
    "CLONE_ANNOTATION",
    "DESIGN_ANNOTATION",
    "BlankResult",
    "IGNORE_INDEX",
    "blank_sample",
]

#: Written as per-ATOM annotations, not returned as per-token arrays, because
#: the blanker runs BEFORE cropping. Cropping selects a subset of tokens, so a
#: returned mask would silently refer to the wrong ones; an annotation rides
#: through the crop's fancy-index with every other annotation and the
#: featuriser reads it back off `centre_atoms`, exactly as it does `restype`.
DESIGN_ANNOTATION = "design_mask"
CLONE_ANNOTATION = "restype_clone"

#: The shared prefix of all twenty standard residues. See the module docstring
#: for why this is four atoms and not five.
BACKBONE_ATOMS: tuple[str, ...] = ("N", "CA", "C", "O")

#: Mol-1 already encodes this as restype 20.
BLANK_RESNAME = "UNK"

#: torch's cross-entropy default, so unblanked positions drop out of the loss.
IGNORE_INDEX = -100


@dataclass
class BlankResult:
    """What the blanker did, and the two arrays the loss needs."""

    mode: str
    instance: int
    window: tuple[int, ...] = ()
    design_mask: Optional[np.ndarray] = None      # [n_token] bool
    restype_clone: Optional[np.ndarray] = None    # [n_token] int64, -100 elsewhere
    blanked_residues: int = 0
    # (blanked, in the window) -- the window fixes which loops, this fixes
    # how much of them. The second number is the CDR length, which never
    # changes; only the first varies.
    blanked_of_window: tuple[int, int] = (0, 0)
    dropped_chains: tuple[str, ...] = ()
    #: [n_token] bool -- everything the crop must keep whatever the budget:
    #: the whole variable region, not merely the blanked loops. Banking the
    #: Fv is what stops a loop being evicted AND leaves the rest of the
    #: budget for the antigen.
    keep_mask: Optional[np.ndarray] = None
    #: [n_token] bool -- the tokens the crop should centre ON: the CDRs of
    #: the chosen instance. Separate from `keep_mask` because the Fv's own
    #: centre of mass sits between the two domains rather than at the loops.
    centre_mask: Optional[np.ndarray] = None
    #: residues removed as constant domain, for the log.
    trimmed_residues: int = 0
    notes: list = field(default_factory=list)

    def __str__(self) -> str:
        bits = [f"mode={self.mode}", f"instance={self.instance}",
                f"window={list(self.window)}",
                f"blanked={self.blanked_residues}"]
        if self.trimmed_residues:
            bits.append(f"trimmed {self.trimmed_residues} constant-domain res")
        if self.blanked_of_window[1]:
            bits.append("of %d in window" % self.blanked_of_window[1])
        if self.dropped_chains:
            bits.append(f"dropped {list(self.dropped_chains)}")
        if self.notes:
            bits.append("; ".join(self.notes))
        return " ".join(bits)


def _restype_of(names: Sequence[str]) -> np.ndarray:
    """Residue names -> Mol-1 restype index, IGNORE_INDEX for anything unknown."""
    return np.array([STD_RESIDUES.get(str(n), IGNORE_INDEX) for n in names],
                    dtype=np.int64)


def _rebuild_tokens(token_array, keep: np.ndarray, atom_names: np.ndarray):
    """New TokenArray over the surviving atoms, with indices rebased.

    The sibling of ``CropData.select_by_token_indices``
    (``mol/utils/cropping.py:547``): same rebasing of ``atom_indices`` and
    ``centre_atom_index``, but trimming atoms *within* a token rather than
    dropping whole tokens. Re-tokenising instead would be slower and would
    rebuild annotations we want to keep exactly as they are.

    Returns ``(new_token_array, surviving_token_indices)``.
    """
    new_index = np.cumsum(keep) - 1
    tokens, survivors = [], []
    for position, token in enumerate(token_array):
        kept = [i for i in token.atom_indices if keep[i]]
        if not kept:
            continue
        centre = int(token.centre_atom_index)
        if not keep[centre]:
            # Cannot happen while BACKBONE_ATOMS contains CA, which is the
            # centre atom of every protein residue -- but a token with no
            # centre would break the featuriser far downstream, so say so here.
            raise AssertionError(
                f"token {position} lost its centre atom; BACKBONE_ATOMS="
                f"{BACKBONE_ATOMS} must keep the centre atom of every token"
            )
        fresh = Token(token.value, **dict(token._annot))
        fresh.atom_indices = [int(new_index[i]) for i in kept]
        fresh.atom_names = [str(atom_names[i]) for i in kept]
        fresh.centre_atom_index = int(new_index[centre])
        tokens.append(fresh)
        survivors.append(position)
    return TokenArray(tokens), np.asarray(survivors, dtype=int)



_UNK_REFERENCE: dict | None = None


def _unk_reference() -> dict:
    """``{atom_name: xyz}`` of UNK's reference conformer, loaded once.

    `ref_pos` is the CCD ideal conformer of the residue, and it is a
    PERFECT codebook for the identity we are trying to hide. Measured over
    the blanked residues of the demo set, the N-O distance alone has:

        within-type std   0.0000 A      (one conformer per residue type)
        between-type span 1.3079 A      (ARG 2.3263 ... THR 3.6342)
        all 19 observed types distinct, every adjacent pair > 3 sigma

    and it survives the featuriser's per-`ref_space_uid` random rigid
    transform, because a rotation preserves distances. Trimming to four
    atoms and renaming to UNK hides the identity from the atom COUNT and
    the residue NAME while leaving it legible in the reference geometry.

    `ref_element`, `ref_charge` and `ref_mask` carry no such signal --
    measured identical across all 19 types -- so only `ref_pos` is replaced.
    """
    global _UNK_REFERENCE
    if _UNK_REFERENCE is None:
        from mol.data.core.ccd import get_ccd_ref_info

        info = get_ccd_ref_info(BLANK_RESNAME)
        coord = np.asarray(info["coord"], dtype=np.float32)
        _UNK_REFERENCE = {name: coord[i] for name, i in info["atom_map"].items()
                          if name in BACKBONE_ATOMS}
    return _UNK_REFERENCE


def blank_sample(
    bioassembly: dict,
    rng: Any,
    schedule: Any,
    loop_design_rate: float = 0.5,
    mask_full_prob: float = 0.5,
    mask_ratio_min: float = 0.15,
    crop_to_fv: bool = True,
    context_cutoff: float = CONTEXT_CUTOFF,
    fv_spans: Optional[Mapping[str, Any]] = None,
    sequences: Optional[Mapping[str, str]] = None,
    instance: Optional[int] = None,
    prefer_chains: Sequence[str] = (),
) -> BlankResult:
    """Pick a task, erase the chosen CDR loops, and report what was erased.

    Mutates ``bioassembly["atom_array"]`` and ``["token_array"]`` in place.

    `rng` should already be seeded from the sample's identity (see
    :func:`dfutils.sampling.derive`), so the same sample gets the same task
    whichever dataloader worker draws it. `schedule` is a
    :class:`dfutils.sampling.TaskSchedule` over ``full_fold`` / ``loop_fold``
    / ``loop_design``.

    The CDR's LENGTH never changes -- only how many of its residues are
    blanked. `mask_full_prob` is the chance of blanking the whole window,
    which is the inference condition; otherwise a ratio in
    ``[mask_ratio_min, 1]`` of the window's residues is blanked, chosen at
    random. Training only at 100% throws away a curriculum and the ability
    to decode iteratively; training only at a fixed small fraction would
    teach the model to lean on flanking residues that are absent when it
    matters. See :func:`dfutils.sampling.masked_subset`.

    `prefer_chains` are chains the caller must keep -- in training, the
    ``chain_1_id`` / ``chain_2_id`` the sampled ``indices.csv`` row names,
    which cropping then looks up. Without it the blanker and the sampler
    choose independently, and dropping the row's chain makes the crop fail
    with ``chain_1_id:A not in atom_array``. They are used twice: to prefer
    the antibody instance that owns them, and as a hard backstop so no
    preferred chain is ever dropped even if that means keeping an extra Fab.

    Returns the masks for the loss: ``design_mask`` over the surviving tokens
    and ``restype_clone``, the identity of each blanked residue.
    """
    from dfutils.sampling import contiguous_window, masked_subset

    atom_array = bioassembly["atom_array"]
    token_array = bioassembly["token_array"]
    instances = bioassembly.get(INSTANCES_KEY) or []
    n_atoms = len(atom_array)

    if not instances:
        # Not an antibody, or it was never annotated. Folding, untouched.
        return BlankResult(mode="full_fold", instance=-1,
                           design_mask=np.zeros(len(token_array), dtype=bool),
                           restype_clone=np.full(len(token_array), IGNORE_INDEX,
                                                 dtype=np.int64),
                           notes=["no antibody instances"])

    preferred = {str(c) for c in prefer_chains if c and str(c) != "nan"}
    # chain_id, matching the instance table and indices.csv. A
    # label_asym_id is shared by every symmetry copy, so a label-keyed
    # mask would blank all of them at once -- 5.3% of design_train.
    chains = np.asarray(atom_array.chain_id).astype(str)

    if instance is not None:
        chosen = instance
    else:
        # Prefer the instance the sampled row already points at, so the
        # cluster-weighted sampler decides which Fab is designed rather than
        # a second, independent dice roll.
        owners = [i for i, inst in enumerate(instances)
                  if preferred & set(inst["antibody"])]
        chosen = owners[0] if len(owners) == 1 else int(rng.integers(len(instances)))
    mode = schedule.draw(rng)
    mine = set(instances[chosen]["antibody"]) | set(instances[chosen]["antigen"])

    # --- keep the design system, drop the ballast ----------------------------
    # One training sample is ONE design task: this Fab, its antigen, and the
    # chains near enough to matter. `context` is resolved once at prep time
    # (mol/design/cdr.py), so nothing is computed per sample and no randomness
    # is consumed here -- an extra draw would shift every seeded decision
    # below it. It already excludes the other Fabs (a second antibody holds
    # surface that will be free at inference) and crystallographic copies of
    # this scaffold. Measured: the ballast was 83% of glycan tokens and took
    # 17.9% of a 256-token crop.
    #
    # Computed here rather than read off the record: a KD-tree query of
    # 5-19 ms against ~1-2 s a sample, and keeping it out of the data means
    # changing the rule no longer forces a dataset rebuild.
    context = context_chains_for(atom_array, instances[chosen], instances,
                                 context_cutoff)
    keep_chains = mine | set(context)
    # Backstop: never drop a chain the caller needs, even at the cost of
    # keeping ballast. A failed crop costs the whole sample.
    dropped = set(chains.tolist()) - keep_chains
    rescued = dropped & preferred
    dropped -= preferred
    keep = ~np.isin(chains, sorted(dropped)) if dropped else np.ones(n_atoms, bool)

    # --- trim the antibody to its variable region ----------------------------
    # The constant domain carries no design signal and is about half a Fab.
    # Dropping it hands that budget to the antigen, which is the part the
    # model has to learn to bind. The span comes from the numbering (see
    # mol/design/cdr.py), so it is exact and an scFv stays in one piece.
    # A chain with no span is left whole: a wasteful crop beats a silently
    # truncated antibody.
    fv = (fv_ranges_for(atom_array, instances[chosen], sequences, fv_spans)
          if crop_to_fv else {})
    seq_ids = as_int(atom_array.label_seq_id)
    trimmed = 0
    if fv:
        outside = np.zeros(n_atoms, dtype=bool)
        for chain_id, span in fv.items():
            first, last = int(span[0]), int(span[1])
            on_chain = chains == str(chain_id)
            outside |= on_chain & ((seq_ids < first) | (seq_ids > last))
        if outside.any():
            trimmed = len({(c, int(s_)) for c, s_ in
                           zip(chains[outside], seq_ids[outside])})
            keep &= ~outside

    # --- choose the window ---------------------------------------------------
    groups = atom_array.get_annotation(GROUP_ANNOTATION)
    in_antibody = np.isin(chains, list(instances[chosen]["antibody"]))
    present = sorted({int(g) for g in groups[in_antibody] if g > 0})
    window: tuple[int, ...] = ()
    if present and mode in ("loop_fold", "loop_design"):
        picked = contiguous_window(rng, len(present), loop_design_rate)
        window = tuple(present[i] for i in picked)

    result = BlankResult(mode=mode, instance=chosen, window=window,
                         dropped_chains=tuple(sorted(dropped)),
                         trimmed_residues=trimmed)
    if rescued:
        result.notes.append(f"kept {sorted(rescued)} (named by the sampled row)")
    if not present:
        result.notes.append("no CDR groups on this instance")

    # --- erase ---------------------------------------------------------------
    # Only loop_design removes anything. loop_fold keeps the sequence and
    # withholds structure conditioning instead, which needs the structure-group
    # channel (Stage 1b); until then it behaves as full_fold.
    original = _restype_of(atom_array.get_annotation("cano_seq_resname"))
    blanked_atoms = np.zeros(n_atoms, dtype=bool)
    if mode == "loop_design" and window:
        in_window = in_antibody & np.isin(groups, list(window))
        names = np.asarray(atom_array.atom_name).astype(str)

        # Which residues OF the window to blank. The window fixes the loops;
        # this fixes how much of them goes. Residue keys are built in order
        # of appearance so the choice is reproducible.
        seq_text = np.asarray(atom_array.label_seq_id).astype(str)
        keys = np.array([f"{c}:{s_}" for c, s_ in zip(chains, seq_text)], dtype=object)
        ordered: dict[str, int] = {}
        for key in keys[in_window]:
            ordered.setdefault(key, len(ordered))
        residues = list(ordered)
        selected = masked_subset(rng, len(residues), mask_full_prob, mask_ratio_min)
        blanked_keys = {residues[i] for i in selected}
        result.blanked_of_window = (len(blanked_keys), len(residues))
        result.notes.append(
            f"blanked {len(blanked_keys)}/{len(residues)} residues of the window")
        blanked_atoms = in_window & np.isin(keys, list(blanked_keys))
        in_window = blanked_atoms
        keep &= ~(in_window & ~np.isin(names, BACKBONE_ATOMS))
        # The identity has to go from BOTH names: the featuriser reads
        # `cano_seq_resname` for restype, and `res_name` at three further
        # places (featurizer.py:282, 300, 494). "UNK" is in STD_RESIDUES, so
        # those checks still pass.
        for field_name in ("cano_seq_resname", "res_name"):
            values = np.asarray(atom_array.get_annotation(field_name)).astype(object)
            values[in_window] = BLANK_RESNAME
            atom_array.set_annotation(field_name, values.astype("<U5"))
        # The distogram representative is CB for a standard residue and CB is
        # gone; move it to CA, which is already the convention for GLY.
        # Replace the reference conformer too. Without this the hidden
        # identity is still readable straight off `ref_pos` -- see
        # `_unk_reference` for the measurement. Every blanked residue now
        # carries UNK's geometry, so the four atoms are identical whatever
        # they used to be.
        if "ref_pos" in atom_array.get_annotation_categories():
            reference = np.asarray(atom_array.ref_pos).copy()
            for atom_name, xyz in _unk_reference().items():
                reference[in_window & (names == atom_name)] = xyz
            atom_array.set_annotation("ref_pos", reference)

        rep = np.asarray(atom_array.distogram_rep_atom_mask).copy()
        rep[in_window] = 0
        rep[in_window & (np.asarray(atom_array.atom_name).astype(str) == "CA")] = 1
        atom_array.set_annotation("distogram_rep_atom_mask", rep)

    # --- apply ---------------------------------------------------------------
    new_tokens, survivors = _rebuild_tokens(
        token_array, keep, np.asarray(atom_array.atom_name).astype(str))
    bioassembly["atom_array"] = atom_array[keep]
    bioassembly["token_array"] = new_tokens

    centres = np.array([int(t.centre_atom_index) for t in token_array],
                       dtype=int)[survivors]
    design = blanked_atoms[centres]
    clone = np.where(design, original[centres], IGNORE_INDEX).astype(np.int64)

    # Spread the per-token answer back over that token's atoms. Only the
    # centre atom is ever read (the featuriser indexes `centre_atoms`), but
    # filling the whole token keeps the annotation meaningful if anything
    # looks at it per atom.
    new_array = bioassembly["atom_array"]
    design_atoms = np.zeros(len(new_array), dtype=bool)
    clone_atoms = np.full(len(new_array), IGNORE_INDEX, dtype=np.int64)
    for token, is_design, value in zip(new_tokens, design, clone):
        if is_design:
            design_atoms[token.atom_indices] = True
            clone_atoms[token.atom_indices] = value
    new_array.set_annotation(DESIGN_ANNOTATION, design_atoms)
    new_array.set_annotation(CLONE_ANNOTATION, clone_atoms)

    # What the cropper needs, in the surviving token index space.
    #   keep   -- the whole (already Fv-trimmed) antibody. Banking it is what
    #             stops a loop being evicted by the budget, and it leaves the
    #             remainder for the antigen.
    #   centre -- every CDR of the instance, not just the designed window, so
    #             the crop grows outward from the paratope and the antigen it
    #             admits is the part facing the loops.
    antibody_chains = list(instances[chosen]["antibody"])
    in_ab = np.isin(chains[centres], antibody_chains)
    result.keep_mask = in_ab
    centre = in_ab & (np.asarray(groups)[centres] > 0)
    result.centre_mask = centre if centre.any() else None

    result.design_mask = design
    result.restype_clone = clone
    result.blanked_residues = int(design.sum())
    return result


def blank_for_sample(
    bioassembly: dict,
    sample_indice,
    design_configs: Mapping[str, Any],
    schedule,
    *,
    fv_spans: Optional[Mapping[str, Any]] = None,
    seed: int,
    epoch: int,
    name: str,
    idx: int,
) -> BlankResult:
    """Blank one sample the way the training pipeline does. THE call site.

    Exists so there is exactly one place that knows how a sample's identity
    becomes a blanking decision: the seed derivation and which config knobs
    reach :func:`blank_sample`. The dataset calls it, and so does anything
    that needs to re-derive what the dataset did -- a notebook, an audit, a
    debugging script.

    Without it, every such caller hand-copies this body, and each new knob
    silently desynchronises them: the copy keeps running with the old
    defaults and reports a decision that is *not* the one in the batch
    beside it. That has already happened twice here, once for
    ``mask_full_prob`` and once for ``mask_ratio_min``.

    The seed comes from ``(seed, epoch, name, idx)`` and never from worker
    RNG state, so a sample gets the same task whichever dataloader worker
    draws it and whatever ``num_workers`` is set to.
    """
    import numpy as _np

    from dfutils.sampling import derive

    return blank_sample(
        bioassembly,
        _np.random.default_rng(derive(seed, epoch, name, idx)),
        schedule,
        loop_design_rate=float(design_configs["loop_design_rate"]),
        mask_full_prob=float(design_configs["mask_full_prob"]),
        mask_ratio_min=float(design_configs["mask_ratio_min"]),
        crop_to_fv=bool(design_configs.get("crop_to_fv", True)),
        context_cutoff=float(design_configs.get("context_cutoff",
                                                CONTEXT_CUTOFF)),
        fv_spans=fv_spans,
        sequences=bioassembly.get("sequences"),
        prefer_chains=(sample_indice.get("chain_1_id"),
                       sample_indice.get("chain_2_id")),
    )
