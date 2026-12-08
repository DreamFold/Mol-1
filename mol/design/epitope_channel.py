"""
Telling the model WHERE on the antigen to bind -- Task 8.

The design mask (Task 8a) says which residues to invent. It does not say what
they should do. Without a second channel the model is asked to design a
paratope with no statement of the target, and the measured consequence is the
one this whole project exists to avoid: **84% of designs in the prior project
bound the wrong epitope**, and a verifier cannot rescue that, because Stage 0
found none that discriminates within a target (best rho 0.053 against a gate
of 0.30; 0.240 after scoring the design pose directly, still short).

So aiming has to come from conditioning, not from selection.

WHAT THE MARK IS
----------------
One class per token, over the SAME three states BoltzGen uses, in the same
order so the two can be compared directly
(``boltzgen/data/const.py:214``)::

    0 UNSPECIFIED   nothing claimed about this token
    1 BINDING       the designed loops should contact this residue
    2 NOT_BINDING   they should not

``NOT_BINDING`` is not redundant with ``UNSPECIFIED``. "I have not told you"
and "I am telling you to stay away" are different instructions, and the
second is what steers a design off an epitope that is already taken -- which
is the whole mechanism a bispecific needs.

WHY IT IS MOSTLY ABSENT DURING TRAINING
---------------------------------------
The marks are dropped out at random so **one checkpoint serves zero, partial
and full specification**. Both reference systems do this and they disagree
sharply on how much:

====================  ==========================  =====================
                      BoltzGen                    RFD4-Proteina
====================  ==========================  =====================
unconditioned share   **0.70**                    0.05
reveal                ``integers(1, n_contacts)`` <= 10% of the pool
cutoff                15 A token, then 5 A atom   7 A, atom level
mechanism             additive zero-init embed    concatenated atom37
====================  ==========================  =====================

We follow BoltzGen's 0.70, for a reason specific to our position rather than
a preference: RFD4 trains from scratch, so a channel that is nearly always on
costs it nothing. We are LoRA-finetuning released weights with ~5M trainable
parameters, and the live risk is eroding the folding prior. A channel present
in 30% of samples is the conservative end, and it is a config knob.

The source of these numbers, since the plan had them wrong: the defaults in
``boltzgen/data/select/protein.py:100-103`` are
``specify_binding 0.15 / specify_not_binding 0.075 /
specify_binding_not_binding 0.075 / specify_none 0.7``, and no shipped
training YAML overrides them.

TWO THINGS COPIED BECAUSE THEY ARE NOT OBVIOUS
-----------------------------------------------
**The pool is the antigen of THIS instance, never "everything not designed".**
DreamFold already hit this in boltzgen and fixed it there with a
``target_mask`` argument whose docstring gives the reason: the Fab's own
framework packs against its CDRs and dominates any contact cutoff, so an
unrestricted pool produces a "binding site" describing the binder's own
scaffold instead of the epitope. Here the restriction is not an optional
argument -- :func:`sample_binding_marks` takes the antigen mask as a required
parameter, so the broken call cannot be written.

**The contact boundary is deliberately fuzzed** (``distance_noise_std`` 1 A in
boltzgen). A hard cutoff is a rule the model can learn exactly, which teaches
it the threshold rather than the interface.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Mapping, Optional

import numpy as np
import torch

from mol.design.channels import TokenChannelEmbedder, classes_from_features

__all__ = [
    "BINDING_FEATURE",
    "BindingMarks",
    "BINDING_TYPES",
    "BINDING_TYPE_IDS",
    "DEFAULT_BINDING_PROBS",
    "EpitopeEmbedder",
    "N_BINDING_CLASSES",
    "binding_from_features",
    "sample_binding_marks",
]

logger = logging.getLogger(__name__)

#: Order is load-bearing: it matches ``boltzgen.data.const.binding_types``, so
#: a mark computed by either codebase means the same thing to the other.
BINDING_TYPES: tuple[str, ...] = ("UNSPECIFIED", "BINDING", "NOT_BINDING")
BINDING_TYPE_IDS = {name: i for i, name in enumerate(BINDING_TYPES)}
N_BINDING_CLASSES: int = len(BINDING_TYPES)

BINDING_FEATURE = "binding_type"

#: BoltzGen's shipped defaults, verbatim. 30% of samples carry a mark.
DEFAULT_BINDING_PROBS: dict[str, float] = {
    "specify_binding": 0.15,
    "specify_not_binding": 0.075,
    "specify_binding_not_binding": 0.075,
    "specify_none": 0.7,
}

_TASKS = ("specify_binding", "specify_not_binding",
          "specify_binding_not_binding", "specify_none")


def binding_from_features(
    input_feature_dict: dict[str, Any],
    n_token: int,
    device: torch.device,
) -> torch.Tensor:
    """``[..., N_token]`` long tensor of binding classes, zeros when absent.

    Absent means ``UNSPECIFIED`` everywhere, which is a state the model is
    trained on 70% of the time -- so an inference caller who does not know
    the epitope simply omits the key and gets the unconditioned model. That
    is why this cannot raise.
    """
    return classes_from_features(input_feature_dict, BINDING_FEATURE, n_token, device)


class EpitopeEmbedder(TokenChannelEmbedder):
    """Per-token binding mark -> an additive term on ``s_inputs``."""

    feature_key = BINDING_FEATURE

    def __init__(self, c_s_inputs: int, n_classes: int = N_BINDING_CLASSES) -> None:
        super().__init__(c_s_inputs=c_s_inputs, n_classes=n_classes)


def resolve_probs(probs: Optional[Mapping[str, float]]) -> tuple[float, ...]:
    """Validate a four-way task distribution and return it in `_TASKS` order.

    Fails loudly on an unknown key. A typo would otherwise be absorbed
    silently and change the schedule -- and a schedule is exactly the kind of
    thing nobody re-reads once a run is going.
    """
    if not probs:
        probs = DEFAULT_BINDING_PROBS
    unknown = set(probs) - set(_TASKS)
    if unknown:
        raise ValueError(
            f"unknown binding task(s) {sorted(unknown)}; expected {list(_TASKS)}")
    weights = tuple(float(probs.get(name, 0.0)) for name in _TASKS)
    if any(w < 0 for w in weights):
        raise ValueError(f"binding task probabilities must be >= 0, got {probs}")
    total = sum(weights)
    if total <= 0 or abs(total - 1.0) > 1e-6:
        raise ValueError(
            f"binding task probabilities must sum to 1, got {total:.9f} "
            f"from {dict(zip(_TASKS, weights))}")
    # Renormalise before handing them to `rng.choice`, whose own tolerance is
    # sqrt(eps) ~= 1.5e-8 -- far tighter than the 1e-6 a hand-written config
    # should have to hit. Without this, four shares that look exactly right
    # in the YAML can still raise "probabilities do not sum to 1" inside a
    # dataloader worker twenty minutes into a run.
    return tuple(w / total for w in weights)


@dataclass(frozen=True)
class BindingMarks:
    """What the sampler drew, not only what it produced.

    `marks` alone cannot be audited. "No mark on this sample" has three
    different causes -- `specify_none` was drawn, a mark was drawn but the
    loops touch nothing, or the sample designs nothing -- and they call for
    three different responses. Returning the drawn `task` beside the array
    is what lets the conformance check compare the realised schedule against
    the configured one instead of against a confounded proxy.
    """

    marks: np.ndarray
    #: one of `_TASKS`, always drawn, even when nothing could be marked.
    task: str
    #: antigen residues inside the cutoff, BEFORE the partial reveal. Zero
    #: with a task of `specify_binding` is the "nothing to mark" case.
    n_contact_residues: int
    n_binding: int
    n_not_binding: int


def _reveal(rng, candidates: np.ndarray) -> np.ndarray:
    """Choose how many of `candidates` to reveal, then which.

    ``rng.integers(1, n + 1)`` draws in ``[1, n]`` INCLUSIVE. boltzgen's
    equivalent is ``random.integers(1, n)``, which is exclusive of ``n`` and
    so never reveals a complete epitope. Deliberate difference: "I know the
    whole epitope" is a legitimate inference query, and the plan's own
    requirement is that one checkpoint serve zero, partial AND full
    specification. Excluding the full case would leave the third unsupported.
    """
    n = len(candidates)
    if n == 0:
        return candidates[:0]
    count = 1 if n == 1 else int(rng.integers(1, n + 1))
    return rng.choice(candidates, size=count, replace=False)


def sample_binding_marks(
    rng,
    *,
    coords: np.ndarray,
    residue_index: np.ndarray,
    design_mask: np.ndarray,
    target_mask: np.ndarray,
    probs: Optional[Mapping[str, float]] = None,
    atom_cutoff: float = 5.0,
    noise_std: float = 1.0,
) -> BindingMarks:
    """Per-ATOM binding class ids, drawn under the dropout schedule.

    `target_mask` is the antigen of the chosen instance **and nothing else**
    -- see the module docstring for why it is required rather than derived
    from ``~design_mask``. `design_mask` selects the atoms of the residues
    being designed; contacts are measured to those, so the mark describes the
    epitope the designed loops actually face rather than the whole paratope.

    `residue_index` is a per-atom integer that is constant within a residue.
    Marks are applied per RESIDUE, not per atom: the featuriser reads one
    value per token off that token's CENTRE atom, so marking only the atoms
    that happen to be in contact would leave most marked residues reading
    ``UNSPECIFIED`` at the centre and the channel would be nearly silent.

    Both masks must already exclude unresolved atoms. Unresolved atoms are
    parked at the origin, which places them a few angstrom from each other
    and would mark most of the antigen.

    Returns a :class:`BindingMarks`. Its `marks` are all-``UNSPECIFIED``
    whenever the draw says so, or when either side is empty -- a
    ``full_fold`` sample designs nothing, so there is no "designed loops" to
    measure contacts from -- but `task` always reports what was drawn.

    Consumes randomness, so it must be the LAST thing the blanker draws.
    """
    from structure_processing.interface import contact_atom_mask

    coords = np.asarray(coords, dtype=float)
    residue_index = np.asarray(residue_index)
    design_mask = np.asarray(design_mask, dtype=bool)
    target_mask = np.asarray(target_mask, dtype=bool)
    n_atoms = len(coords)
    if not (n_atoms == len(residue_index) == len(design_mask) == len(target_mask)):
        raise ValueError(
            f"length mismatch: coords {n_atoms}, residue_index "
            f"{len(residue_index)}, design_mask {len(design_mask)}, "
            f"target_mask {len(target_mask)}")
    if (design_mask & target_mask).any():
        raise ValueError(
            "design_mask and target_mask overlap. A designed token must never "
            "be a binding-site candidate: it would be told to bind itself.")

    marks = np.zeros(n_atoms, dtype=np.uint8)
    weights = resolve_probs(probs)
    # Draw the task FIRST and unconditionally, so the number of rng calls
    # does not depend on the structure. A draw order that varies with the
    # data is reproducible only for that data, which is the subtlest way a
    # seeded pipeline stops being seeded.
    task = _TASKS[int(rng.choice(len(_TASKS), p=weights))]
    if task == "specify_none" or not design_mask.any() or not target_mask.any():
        return BindingMarks(marks, task, 0, 0, 0)

    contact_atoms = contact_atom_mask(
        coords, seed_mask=design_mask, pool_mask=target_mask,
        cutoff=atom_cutoff, noise_std=noise_std, rng=rng)

    contact_res = np.unique(residue_index[contact_atoms])
    target_res = np.unique(residue_index[target_mask])
    # Set difference, not "~contact_atoms & target_mask": a residue with one
    # atom in contact is a contact residue, and its other atoms must not end
    # up in the NOT_BINDING pool.
    far_res = np.setdiff1d(target_res, contact_res, assume_unique=True)

    if task in ("specify_binding", "specify_binding_not_binding"):
        chosen = _reveal(rng, contact_res)
        marks[np.isin(residue_index, chosen) & target_mask] = \
            BINDING_TYPE_IDS["BINDING"]
    if task in ("specify_not_binding", "specify_binding_not_binding"):
        chosen = _reveal(rng, far_res)
        marks[np.isin(residue_index, chosen) & target_mask] = \
            BINDING_TYPE_IDS["NOT_BINDING"]

    # boltzgen asserts this twice in the same function, which is a fair
    # measure of how much it matters.
    if marks[design_mask].any():
        raise AssertionError("a designed atom was marked as a binding site")
    return BindingMarks(
        marks=marks,
        task=task,
        n_contact_residues=int(len(contact_res)),
        n_binding=int(len(np.unique(residue_index[marks == 1]))),
        n_not_binding=int(len(np.unique(residue_index[marks == 2]))),
    )
