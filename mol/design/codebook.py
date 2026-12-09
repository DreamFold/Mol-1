"""Geometric codebook: residue identity carried by where surplus atoms sit.

The alternative to :mod:`mol.design.sequence_head`. Instead of a classifier
reading the trunk, every designed residue is given a fixed
:data:`N_SLOTS`-atom layout: its own real atoms first, then surplus slots
parked exactly on that residue's backbone ``N`` or ``O``. The pair
``(count on N, count on O)`` is the codeword, and the diffusion module
designs sequence by placing atoms. Decoding counts slots inside
:data:`DECODE_THRESHOLD` of a backbone atom.

WHY THE SURPLUS COUNT IS NOT THE WHOLE SIGNAL
---------------------------------------------
Because ``n_real + n_N + n_O == N_SLOTS``, the slots a decoder finds *far*
from the backbone are exactly the residue's real side-chain atoms. Identity
therefore decomposes as **side-chain size first, N/O split only as a tiebreak
within a size class** -- and four of the ten size classes (GLY, HIS, TYR, TRP)
are unique outright, needing no parking decision at all.

That is the property that makes this worth trying on a folding checkpoint:
the primary signal is real side-chain placement, which the pretrained model is
already good at, and the parking is a small residual decision.

**This is the half of the scheme the earlier `rilango/sft_bk` port dropped.**
It replaced the native side chain with ``UNK``'s six generic atoms, which
leaves the N/O parking carrying the entire identity burden with no chemical
grounding. The measured result was mode collapse onto ``O`` -- 77.6% of
should-be-N slots inside O's capture zone and 0.0% the other way -- and a
5x worse backbone. Keeping the native side chain in the TARGET is therefore
not a detail; it is the mechanism.

WHAT THE MODEL MAY NOT SEE
--------------------------
The target keeps the native side chain, so the *input* must not. Every slot
of a designed residue is renamed positionally (:func:`slot_names`) and given
one uniform reference geometry, so the inputs are identical across residue
types while the slots stay distinguishable from each other. Identical inputs
would make the 14 slots permutation-symmetric and the target assignment
arbitrary; distinguishable-but-type-independent is the property wanted, and
it mirrors BoltzGen's ``masked_ref_atom_name_chars``, which names every slot
``MASK<i>`` by position alone.
"""

from __future__ import annotations

from typing import Iterable, Optional, Sequence

import numpy as np

__all__ = [
    "N_SLOTS", "DECODE_THRESHOLD", "CODEWORD", "BACKBONE_4", "INVALID",
    "placements", "slot_names", "gather_indices", "decode_counts",
    "decode_residue", "validate_against_ccd", "codeword_table", "codeword_index_table", "codeword_counts_table",
    "EXCLUDED_ATOMS", "GatherPlan", "build_gather", "apply_gather", "rebuild_res_perm", "mask_reference",
    "FAKE_ATOM_ANNOTATION",
]

#: Atoms per designed residue. TRP has exactly 14 heavy atoms once ``OXT`` is
#: excluded, so 14 is the smallest count that never truncates a side chain.
N_SLOTS: int = 14

#: Per-atom annotation marking the parked surplus slots -- the atoms whose
#: coordinate is a duplicate of a backbone atom rather than a real position.
#: Written by :func:`apply_gather`, read by the featuriser, and used by
#: ``MSELoss`` to weight the parked slots separately from real atoms. Mirrors
#: BoltzGen's ``fake_atom_mask`` (`featurizer.py:996`).
FAKE_ATOM_ANNOTATION: str = "fake_atom_mask"

#: Angstrom. A surplus slot within this distance of a backbone atom counts as
#: parked on it. Matches BoltzGen (`featurizer.py:1707`). Safe because the
#: shortest real bond (CA-CB, ~1.53 A) is three times larger, so a real
#: side-chain atom can never be mistaken for a parked one.
DECODE_THRESHOLD: float = 0.5

#: The four backbone atoms, in slot order. Load-bearing: the decoder slices
#: ``slots[:4]`` as the backbone and reads index 0 as N and index 3 as O.
BACKBONE_4: tuple[str, ...] = ("N", "CA", "C", "O")

#: Returned when a decoded count matches no codeword.
INVALID: str = "UNK"

#: ``residue -> (count parked on N, count parked on O)``.
#:
#: Taken from BoltzGen's `fake_atom_placements` (`data/const.py:491`) rather
#: than invented, so a model trained here and one trained there speak the same
#: code. :func:`validate_against_ccd` checks the implied real-atom counts
#: against Mol-1's own CCD -- all 20 standard residues agree exactly.
#:
#: ``UNK`` is deliberately absent. BoltzGen gives it ``(9, 0)``, which assumes
#: a 5-atom UNK; Mol-1's UNK has six heavy atoms (``N CA C O CB CG``), so that
#: codeword would be inconsistent here. UNK is the decoder's failure value,
#: never a design target, so it needs no codeword of its own.
CODEWORD: dict[str, tuple[int, int]] = {
    "GLY": (0, 10),
    "ALA": (0, 9),
    "CYS": (0, 8),  "SER": (8, 0),
    "PRO": (0, 7),  "THR": (3, 4),  "VAL": (7, 0),
    "ILE": (0, 6),  "ASN": (1, 5),  "ASP": (2, 4),
    "LEU": (4, 2),  "MET": (6, 0),
    "GLN": (0, 5),  "GLU": (2, 3),  "LYS": (5, 0),
    "HIS": (0, 4),
    "PHE": (0, 3),  "ARG": (3, 0),
    "TYR": (0, 2),
    "TRP": (0, 0),
}

#: ``(count on N, count on O) -> residue``. Built once; unique by construction
#: and asserted so below.
_BY_COUNT: dict[tuple[int, int], str] = {v: k for k, v in CODEWORD.items()}
assert len(_BY_COUNT) == len(CODEWORD), "codewords must be unique"


def n_real(res_name: str) -> int:
    """Heavy atoms the residue contributes before any surplus slot."""
    on_n, on_o = CODEWORD[res_name]
    return N_SLOTS - on_n - on_o


def placements(res_name: str) -> tuple[str, ...]:
    """Per-slot role: ``"."`` for a real atom, else ``"N"`` or ``"O"``.

    Equivalent to BoltzGen's `fake_atom_placements` row, derived from the
    codeword rather than stored twice.
    """
    on_n, on_o = CODEWORD[res_name]
    return ("." ,) * n_real(res_name) + ("N",) * on_n + ("O",) * on_o


def slot_names(prefix: str = "DS") -> tuple[str, ...]:
    """Positional names for the slots of ANY designed residue.

    Position only, never atom identity: ``DS00 .. DS13`` whatever the residue
    is. That keeps the slots distinguishable from one another -- so the target
    assignment is well posed -- while revealing nothing about which residue is
    being designed. BoltzGen does the same with ``MASK<i>``.

    Four characters so it fits Mol-1's ``ref_atom_name_chars`` encoding, which
    takes up to four.
    """
    return tuple(f"{prefix}{i:02d}" for i in range(N_SLOTS))


def codeword_table() -> list[tuple[str, int, int, int]]:
    """``(residue, real atoms, on N, on O)``, ordered by side-chain size."""
    rows = [(r, n_real(r), *CODEWORD[r]) for r in CODEWORD]
    return sorted(rows, key=lambda row: (row[1], -row[2]))


def codeword_index_table(invalid: int = -1) -> np.ndarray:
    """``[N_SLOTS+1, N_SLOTS+1]`` of ``STD_RESIDUES`` indices by codeword.

    ``table[on_n, on_o]`` is the residue's class index, or ``invalid`` where
    no codeword exists. Exists so a decoder can be a single lookup on a
    tensor of counts rather than a Python loop over residues -- which is what
    makes per-step recovery affordable inside the training loop.

    Indexed by ``STD_RESIDUES`` rather than by a local ordering, because that
    is what ``restype_clone`` holds; a second ordering here is exactly how a
    readout ends up measuring a permutation of itself.
    """
    from mol.data.constants import STD_RESIDUES

    table = np.full((N_SLOTS + 1, N_SLOTS + 1), invalid, dtype=np.int64)
    for res_name, (on_n, on_o) in CODEWORD.items():
        table[on_n, on_o] = STD_RESIDUES[res_name]
    return table


def codeword_counts_table(invalid: int = -1) -> np.ndarray:
    """``[n_restypes, 2]`` of ``(on_N, on_O)`` indexed by ``STD_RESIDUES``.

    The inverse of :func:`codeword_index_table`: given the residue a token is
    supposed to be, how many surplus slots should be parked on ``N`` and how
    many on ``O``. Exists so a readout can plot what the model DID against
    what it was asked for, on the same axes.

    That comparison is the one worth having early. Recovery is all-or-nothing
    -- one misplaced slot of ten changes the codeword -- so it sits at zero
    long after the model has started to learn, and says nothing about which
    way it is wrong. The counts say it directly.
    """
    from mol.data.constants import STD_RESIDUES

    table = np.full((max(STD_RESIDUES.values()) + 1, 2), invalid, dtype=np.int64)
    for res_name, (on_n, on_o) in CODEWORD.items():
        table[STD_RESIDUES[res_name]] = (on_n, on_o)
    return table


def gather_indices(
    atom_indices: Sequence[int],
    atom_names: Sequence[str],
    res_name: str,
) -> np.ndarray:
    """Indices that expand one designed residue to :data:`N_SLOTS` atoms.

    ``atom_indices`` are this residue's atom positions in the parent array and
    ``atom_names`` the matching names, both in CCD order. Returns an index
    array of length :data:`N_SLOTS`: the real atoms, then the residue's own
    ``N`` or ``O`` index repeated per the codeword.

    Repeating an index is how the surplus slots are built -- fancy-indexing an
    ``AtomArray`` with it duplicates whole rows, so every annotation comes
    along and the parked slot's coordinate IS the backbone atom's coordinate,
    with no arithmetic to get wrong.

    Raises if the residue has no codeword, if its atom count disagrees with
    the codeword, or if the backbone is not the first four atoms -- each of
    which would silently produce an undecodable residue.
    """
    if res_name not in CODEWORD:
        raise KeyError(f"{res_name!r} has no codeword; designable residues are "
                       f"the 20 standard amino acids")
    names = [str(n) for n in atom_names]
    if tuple(names[:4]) != BACKBONE_4:
        raise ValueError(
            f"{res_name}: first four atoms must be {BACKBONE_4}, got "
            f"{tuple(names[:4])}. The decoder slices slots[:4] as the backbone.")
    expected = n_real(res_name)
    if len(atom_indices) != expected:
        raise ValueError(
            f"{res_name}: codeword implies {expected} real atoms, got "
            f"{len(atom_indices)} ({names}). A residue with unresolved or "
            f"extra atoms cannot be encoded and must not be designated.")

    on_n, on_o = CODEWORD[res_name]
    idx = list(atom_indices)
    return np.array(idx + [idx[0]] * on_n + [idx[3]] * on_o, dtype=int)


def decode_counts(coords: np.ndarray,
                  threshold: float = DECODE_THRESHOLD) -> np.ndarray:
    """Per-residue ``(on N, on CA, on C, on O)`` counts over the surplus slots.

    ``coords`` is ``[n_residues, N_SLOTS, 3]``. For each slot past the
    backbone, find the nearest backbone atom; slots further than ``threshold``
    are real side-chain atoms and are counted nowhere.
    """
    coords = np.asarray(coords, dtype=float)
    if coords.ndim != 3 or coords.shape[1] != N_SLOTS or coords.shape[2] != 3:
        raise ValueError(f"expected [n, {N_SLOTS}, 3], got {coords.shape}")
    backbone = coords[:, :4, :]                       # [n, 4, 3]
    surplus = coords[:, 4:, :]                        # [n, N_SLOTS-4, 3]
    # [n, surplus, 4]
    dist = np.linalg.norm(surplus[:, :, None, :] - backbone[:, None, :, :], axis=-1)
    nearest = dist.argmin(axis=-1)
    parked = dist.min(axis=-1) <= threshold
    counts = np.zeros((len(coords), 4), dtype=int)
    for slot in range(4):
        counts[:, slot] = ((nearest == slot) & parked).sum(axis=1)
    return counts


def decode_residue(coords: np.ndarray,
                   threshold: float = DECODE_THRESHOLD,
                   invalid: str = INVALID) -> list[str]:
    """Residue names decoded from ``[n_residues, N_SLOTS, 3]`` coordinates.

    A count tuple matching no codeword yields ``invalid`` rather than raising:
    a design the model placed badly is a bad design, not a broken run, and it
    must keep its row so per-position recovery stays aligned.
    """
    counts = decode_counts(coords, threshold)
    return [_BY_COUNT.get((int(c[0]), int(c[3])), invalid)
            if c[1] == 0 and c[2] == 0 else invalid
            for c in counts]


def validate_against_ccd(get_component: Optional[object] = None) -> list[str]:
    """Check every codeword's implied atom count against Mol-1's own CCD.

    Returns a list of complaints, empty when the table is consistent. Called
    from :func:`mol.design.check_config` so a drift between this table and the
    chemical component dictionary is caught at startup rather than as an
    undecodable residue thousands of steps in.
    """
    if get_component is None:
        from mol.data.core.ccd import get_component_atom_array as get_component

    problems: list[str] = []
    for res_name in CODEWORD:
        try:
            comp = get_component(res_name)
        except Exception as exc:                       # noqa: BLE001
            problems.append(f"{res_name}: CCD lookup failed ({exc!r})")
            continue
        names = [str(n) for n in comp.atom_name]
        elements = [str(e) for e in comp.element]
        heavy = [n for n, e in zip(names, elements) if e != "H" and n != "OXT"]
        if len(heavy) != n_real(res_name):
            problems.append(
                f"{res_name}: codeword implies {n_real(res_name)} heavy atoms, "
                f"CCD has {len(heavy)} ({heavy})")
        elif tuple(heavy[:4]) != BACKBONE_4:
            problems.append(
                f"{res_name}: CCD backbone order is {tuple(heavy[:4])}, "
                f"expected {BACKBONE_4}")
    return problems


# ---------------------------------------------------------------------------
# Data layer: turning a blanked atom array into 14-slot designed residues.
# ---------------------------------------------------------------------------

#: Excluded from every slot layout. ``OXT`` appears only on a C-terminal
#: residue, and including it would make TRP 15 atoms there and 14 everywhere
#: else -- a designed residue whose size depends on its position in the chain
#: is undecodable. BoltzGen excludes it from `fake_atom_placements` for the
#: same reason. Measured on 8 prepared bioassemblies: OXT accounts for every
#: "+1" atom-count mismatch.
EXCLUDED_ATOMS: tuple[str, ...] = ("OXT",)


class GatherPlan:
    """How a blanked atom array becomes one with 14-slot designed residues.

    ``gather``
        Indices into the ORIGINAL atom array, in output order. Fancy-indexing
        with it both drops atoms (context pruning, ``OXT``) and duplicates
        them (the parked surplus slots), so one array expresses the whole
        transformation.
    ``designed``
        Per OUTPUT atom: part of a designed residue.
    ``slot``
        Per OUTPUT atom: ``0..N_SLOTS-1`` inside its designed residue, else
        ``-1``. This is what the positional renaming keys on.
    ``undesignable``
        Residue starts that could not be encoded and were therefore left
        intact rather than designed.
    """

    __slots__ = ("gather", "designed", "slot", "undesignable")

    def __init__(self, gather, designed, slot, undesignable):
        self.gather = gather
        self.designed = designed
        self.slot = slot
        self.undesignable = undesignable


def build_gather(atom_array, keep: np.ndarray,
                 blanked_atoms: np.ndarray,
                 res_names: Optional[np.ndarray] = None) -> GatherPlan:
    """Plan the expansion of every blanked residue to :data:`N_SLOTS` atoms.

    ``keep`` is the mask the blanker has already built for context pruning;
    designed residues must still have their side chains in it, because the
    real side-chain atom count is the codebook's primary identity signal.

    ``res_names`` is the NATIVE residue name per atom. It must be passed
    explicitly whenever the caller has already renamed designed residues to
    ``UNK`` for the input -- which the blanker does, because the restype
    feature would otherwise hand the model the answer. Reading the renamed
    annotation instead would make every designed residue undecodable and, far
    worse, silently leave it intact: a run that looks like it is designing and
    is not. Defaults to the array's own ``cano_seq_resname``.

    A residue whose atom count disagrees with its codeword is **left intact
    and not designed** rather than encoded wrongly -- measured at 2 of 6,833
    designable residues (0.03%) on prepared data, against 99.97% that match
    exactly once ``OXT`` is excluded. Encoding one of those would silently
    produce a different amino acid, which is worse than designing one residue
    fewer.
    """
    from biotite.structure import get_residue_starts

    names = np.asarray(atom_array.atom_name).astype(str)
    if res_names is None:
        res_names = atom_array.cano_seq_resname
    res_names = np.asarray(res_names).astype(str)
    starts = get_residue_starts(atom_array, add_exclusive_stop=True)

    gather: list[int] = []
    designed: list[bool] = []
    slot: list[int] = []
    undesignable: list[int] = []

    for begin, end in zip(starts[:-1], starts[1:]):
        local = [i for i in range(int(begin), int(end)) if keep[i]]
        if not local:
            continue
        is_design = bool(blanked_atoms[int(begin)])
        if not is_design:
            gather.extend(local)
            designed.extend([False] * len(local))
            slot.extend([-1] * len(local))
            continue

        real = [i for i in local if names[i] not in EXCLUDED_ATOMS]
        res_name = str(res_names[int(begin)])
        try:
            expanded = gather_indices(atom_indices=real,
                                      atom_names=[names[i] for i in real],
                                      res_name=res_name)
        except (KeyError, ValueError):
            # Cannot be encoded -- keep it as ordinary context.
            undesignable.append(int(begin))
            gather.extend(local)
            designed.extend([False] * len(local))
            slot.extend([-1] * len(local))
            continue

        gather.extend(int(i) for i in expanded)
        designed.extend([True] * N_SLOTS)
        slot.extend(range(N_SLOTS))

    return GatherPlan(np.asarray(gather, dtype=int),
                      np.asarray(designed, dtype=bool),
                      np.asarray(slot, dtype=int),
                      undesignable)


def _designed_reference(slot: np.ndarray,
                        unk_reference: Optional[dict]) -> np.ndarray:
    """``[n, 3]`` reference positions for designed slots, by slot index.

    Two arms, and the default is BoltzGen's.

    ``unk_reference is None`` -- every designed slot gets the **origin**.
    This is what BoltzGen does (`masker.py:222-255`), and its comment says
    why it goes as far as the backbone: *"the backbone positions might be
    leaking information about the residue identity. They might not always be
    the same across all residues. So we always mask them independent of
    mask_backbone."* One rule, nothing to look up, nothing to fall out of.

    A dict of ``{atom_name: xyz}`` -- slots 0..3 take ``N CA C O`` from it
    and every slot beyond takes the origin. Slots 0..3 are the backbone by
    construction (:func:`gather_indices` refuses a residue whose first four
    atoms are not :data:`BACKBONE_4`), so this arm keeps four physically
    plausible reference atoms, which is closer to what the folding
    checkpoint was pretrained on than an all-zero conformer. That is the
    only reason it exists: Mol-1 post-trains a checkpoint in tens of steps
    where BoltzGen trains from scratch, so the out-of-distribution cost of
    the origin is a real risk here and not there. Keep it as the A/B arm;
    it is not the default because it privileges four slots for no reason the
    codebook itself supplies.

    The surplus slots take the origin in BOTH arms, deliberately. The
    alternative a previous version reached by accident -- ``dict.get("CB",
    fallback)`` on a dict with no ``CB``, which silently returned ``N`` --
    parks ten slots exactly on top of a real atom, so the encoder's
    reference-pair geometry claims every surplus slot IS the nitrogen.
    """
    out = np.zeros((len(slot), 3), dtype=np.float32)
    if not unk_reference:
        return out
    missing = [n for n in BACKBONE_4 if n not in unk_reference]
    if missing:
        raise KeyError(
            f"unk_reference is missing {missing}; slots 0..3 are "
            f"{BACKBONE_4} by construction and a default here would park "
            f"them on whichever atom happened to come first")
    for index, name in enumerate(BACKBONE_4):
        out[slot == index] = unk_reference[name]
    return out


def mask_reference(atom_array, designed: np.ndarray, slot: np.ndarray,
                   unk_reference: Optional[dict] = None) -> None:
    """Make every designed residue's INPUT identical across residue types.

    The target keeps the native side chain, so the input must not reveal it.
    Four things are overwritten in place on the already-gathered array:

    * ``atom_name`` becomes :func:`slot_names` -- positional, so the slots
      stay distinguishable from each other (otherwise the 14 are permutation-
      symmetric and the target assignment is arbitrary) while revealing
      nothing about which residue is being designed. Mol-1 derives
      ``ref_atom_name_chars`` from this string, so renaming is enough.
    * ``ref_pos`` becomes the SAME value for every designed slot, in every
      designed residue. It has to be the same across *slots* and not merely
      across residues: slot 5 is a real ``CG`` in LEU and a parked fake in
      GLY, so any per-slot reference geometry would encode ``n_real``, and
      ``n_real`` is the identity. See :func:`_designed_reference` for what
      that value is and why.
    * ``element`` becomes carbon everywhere, so the element one-hot cannot
      count a residue's oxygens and nitrogens.
    * ``ref_charge`` becomes 0 everywhere. The CCD gives a formal ``+1`` to
      LYS ``NZ``, ARG ``NH2`` and HIS ``ND1``, and those sit at slots 8, 10
      and 6 -- so an unmasked charge does not merely hint at the residue,
      it NAMES it, for 3 of the 20. Measured on 6cde/7e8f/7m30/7mxd: 4-6
      designed atoms per structure carried a ``+1``. This arrived late
      because the sequence path trims to ``N CA C O CB``, which is neutral
      for every residue type; the codebook keeps the whole side chain, and
      the charge lives on the side chain.

    This is the Mol-1 equivalent of BoltzGen's ``BoltzMasker``, and it is the
    step `rilango/sft_bk` avoided by substituting UNK for the whole residue --
    which is also what removed the side chain its codebook needed.
    """
    if not designed.any():
        return
    categories = atom_array.get_annotation_categories()

    names = np.asarray(atom_array.atom_name).astype(object)
    layout = slot_names()
    names[designed] = [layout[s] for s in slot[designed]]
    atom_array.set_annotation("atom_name", names.astype("<U6"))

    if "element" in categories:
        elements = np.asarray(atom_array.element).astype(object)
        elements[designed] = "C"
        atom_array.set_annotation("element", elements.astype("<U2"))

    if "ref_charge" in categories:
        charge = np.asarray(atom_array.ref_charge).copy()
        charge[designed] = 0
        atom_array.set_annotation("ref_charge", charge)

    if "ref_pos" in categories:
        reference = np.asarray(atom_array.ref_pos).copy()
        reference[designed] = _designed_reference(slot[designed],
                                                  unk_reference)
        atom_array.set_annotation("ref_pos", reference)


def rebuild_res_perm(out, duplicated: np.ndarray) -> None:
    """Repair ``res_perm`` on the parked slots, in place.

    ``res_perm`` is a **residue-local index map**: ``res_perm[a][k]`` is the
    position atom ``a`` moves to under the residue's k-th symmetry permutation
    (`parser.py:3341`), and column 0 is the identity. Fancy-indexing copies it
    verbatim, so a slot parked on ``N`` inherits ``N``'s row and claims to
    permute onto position 0 -- a position the real ``N`` already occupies.

    That is not a cosmetic inconsistency. ``featurizer.py:765`` reads the
    annotation straight back out and ``atom_permutation.py:177`` asserts
    ``perm.max() == N_res_atom - 1``; a SER expanded to 14 slots has a maximum
    of 5, so the assert fires. The exception is caught and dumped, and
    ``atom_permutation.run`` then returns ``{}`` -- which means the label is
    left UNPERMUTED for the **entire crop**, not just the designed residue. So
    one stale annotation on 26 residues silently disables symmetry correction
    for every ring flip and carboxylate in the sample. Measured on xid 389: 46
    dumps in 43 steps, i.e. every design-bearing batch.

    A parked slot is symmetry-equivalent to nothing -- it is a placeholder, not
    a chemically interchangeable atom -- so the repair is to make it the
    identity under every permutation. ``perm.max()`` then reaches the last slot
    and the assert passes by construction.
    """
    from biotite.structure import get_residue_starts

    if "res_perm" not in out.get_annotation_categories():
        return
    perms = [str(v) for v in out.res_perm]
    starts = get_residue_starts(out, add_exclusive_stop=True)
    for start, stop in zip(starts[:-1], starts[1:]):
        if not duplicated[start:stop].any():
            continue
        # The real atoms keep their rows: `gather_indices` emits them first and
        # in order, so their residue-local indices are unchanged and their
        # symmetry targets stay valid. Only the surplus slots are rewritten.
        #
        # That is a real dependency on the slot layout, so it is checked
        # rather than trusted. If `gather_indices` ever stopped emitting the
        # real atoms as a leading run, the kept rows would point at the wrong
        # positions and the permutation would scramble a designed residue's
        # label silently -- the same class of bug this function exists to
        # fix. Keeping the symmetry is worth the check: measured on xid 389,
        # 37.5% of designed residues have a non-trivial symmetry group and
        # 15.5% are actually permuted, the same rate as the rest of the crop.
        local_dup = np.flatnonzero(duplicated[start:stop])
        if local_dup[0] != stop - start - len(local_dup):
            raise ValueError(
                f"residue at atom {start}: the parked slots are not a "
                f"trailing run (duplicates at {local_dup.tolist()} of "
                f"{stop - start} atoms). `rebuild_res_perm` keeps the real "
                f"atoms' symmetry rows, which is only valid while "
                f"`gather_indices` emits them first and in order.")
        n_perm = len(perms[start].split("_"))
        for local, position in enumerate(range(start, stop)):
            if duplicated[position]:
                perms[position] = "_".join([str(local)] * n_perm)
    # Rebuilt as one array rather than assigned in place: the annotation is a
    # fixed-width numpy string, and writing "13" into a column sized for "5"
    # truncates it to "1" without complaint.
    out.set_annotation("res_perm", np.array(perms))


def apply_gather(atom_array, gather: np.ndarray):
    """Fancy-index an ``AtomArray`` with an index array that REPEATS indices.

    Biotite refuses this outright -- ``BondList.__getitem__`` raises
    ``NotImplementedError: Duplicate indices are not supported`` -- because a
    duplicated atom makes a bond ambiguous. So the bonds are rebuilt here
    rather than carried: each bond is remapped to the FIRST output position of
    each of its two atoms.

    That is exactly the wanted semantics. A residue's real atoms always come
    first in :func:`gather_indices`, so a bond lands on the real atom and the
    parked surplus slots end up bonded to nothing -- which is what they are.
    Bonds cannot simply be dropped: the featuriser reads
    ``cropped_atom_array.bonds`` for the token-bond feature
    (`featurizer.py:507`), so an array with no bonds would featurise wrongly
    instead of failing.
    """
    from biotite.structure import BondList

    bonds = atom_array.bonds
    source = atom_array.copy()
    source.bonds = None
    out = source[gather]

    first: dict[int, int] = {}
    duplicated = np.zeros(len(gather), dtype=bool)
    for position, src in enumerate(gather):
        if first.setdefault(int(src), position) != position:
            duplicated[position] = True
    rebuild_res_perm(out, duplicated)
    # The parked slots, for the loss. Set BEFORE the early return below, or a
    # bondless array would silently reach the featuriser without the mask and
    # `fake_atom_weight` would be a no-op on exactly the atoms it targets.
    out.set_annotation(FAKE_ATOM_ANNOTATION, duplicated)

    if bonds is None:
        return out
    kept = [(first[int(i)], first[int(j)], int(t))
            for i, j, t in bonds.as_array()
            if int(i) in first and int(j) in first]
    out.bonds = BondList(
        len(out), np.asarray(kept, dtype=np.uint32).reshape(-1, 3))
    return out
