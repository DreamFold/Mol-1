"""
Which atoms belong to which CDR loop, written once at data-prep time.

WHY THIS IS PREP-TIME AND THE BLANKING IS NOT
---------------------------------------------
Identifying CDRs needs antibody numbering (ANARCII/Chothia), which is far too
slow to run per training sample. *Choosing* which loops to blank is a dice
roll and belongs at runtime (see :mod:`mol.design.blank`). So the expensive,
deterministic half happens here and rides into the pickle as two per-atom
annotations; the cheap, random half happens per sample.

THE INDEX CONVENTION, MEASURED NOT ASSUMED
------------------------------------------
``all.csv``'s ``heavy_cdr_ranges`` / ``light_cdr_ranges`` are 1-based
inclusive **``label_seq_id``** positions -- the mmCIF entity numbering, which
counts unresolved residues -- and the chain is a **``label_asym_id``**.

Checked against ``heavy_cdr_sequences`` over 200 chains:

===================  ==========
convention           exact match
===================  ==========
``label_seq_id``        95.5%
1-based resolved pos    71%
``auth_seq_id``         37%
===================  ==========

Every one of the 4.5% that were not exact is explained: 2% are modified
residues that the numbering tool renders ``X``, and 2.5% contain residues
with no deposited coordinates. In all of them the residues that *are* present
match at the positions this convention predicts, so the indexing is right and
the disagreement is about letters, not places.

TWO TRAPS THIS MODULE EXISTS TO HANDLE
--------------------------------------
1. ``label_seq_id`` is a **string** annotation (``<U3``) and is empty for
   waters, ligands and assembly-generated atoms. A bare ``.astype(int)``
   raises and kills the structure. :func:`as_int` maps anything non-numeric
   to ``-1``, which matches no range.
2. **The named chain is often not in the bioassembly.** Mol-1 expands to
   assembly 1 and applies the AlphaFold-3 training filters, which drop
   chains; `all.csv` names one copy of the antibody and a *different* copy
   may be the one that survived. Measured on 100 entries: 10% lose every CDR
   to this. :func:`read_chain_entity_map` plus entity expansion recovers
   them, because CDR ranges are ``label_seq_id`` positions in the ENTITY
   sequence and are therefore identical across copies.
3. ``chain_id`` is NOT ``label_asym_id``, and only ``chain_id`` is unique.
   `all.csv` names chains by LABEL, so the lookup below is by label -- but a
   label is shared by every symmetry copy after assembly expansion (1NCC: 7
   labels, 28 chains). Each named label is therefore resolved to ONE
   ``chain_id``, and everything downstream -- the instance table, the
   blanker, the context rule -- keys on that. Mol-1's parser relabels chains when
   it builds the bioassembly -- author chains A/H/L arrive as A/B/C -- so
   matching the wrong one annotates **zero** atoms, leaves an
   empty-but-present annotation, and produces a run where nothing is ever
   designed and nothing complains. Both ids survive as separate annotations;
   the lookup uses ``label_asym_id`` because that is what ``all.csv`` holds,
   and resolves it to ``chain_id`` immediately.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

__all__ = [
    "AntibodyInstance",
    "AnnotationStats",
    "CDR_NAMES",
    "GROUP_ANNOTATION",
    "CONTEXT_CUTOFF",
    "DESIGN_ROLE_COLUMN",
    "INSTANCES_KEY",
    "NO_GROUP",
    "ResolvedInstance",
    "annotate_cdr_groups",
    "as_int",
    "load_cdr_table",
    "read_chain_entity_map",
]

#: Group ids are 1..6 in this order; 0 means "not a CDR".
CDR_NAMES: tuple[str, ...] = ("H1", "H2", "H3", "L1", "L2", "L3")
NO_GROUP = 0

#: Per-atom: 0 = not a CDR, 1-6 = H1 H2 H3 L1 L2 L3. Unambiguous, because a
#: CDR atom belongs to exactly one chain and therefore one antibody.
GROUP_ANNOTATION = "cdr_group"

#: Key under which the resolved instance table is stored in the bioassembly
#: dict. NOT a per-atom annotation, and that is the point -- several Fabs
#: routinely bind ONE antigen chain (7WI0 has three), so chain membership is
#: many-to-many and an int per atom cannot express it: each instance would
#: overwrite the last and all but one would end up with no antigen. BoltzGen
#: reaches the same conclusion -- its ``Record.antibody_instances`` is a list
#: of (antibody_ids, antigen_ids) chain-id sets, not a token feature.
INSTANCES_KEY = "antibody_instances"

#: How close a chain must come to the design site to be kept as context.
#: Wider than a contact (5 A) because a sugar one layer off the surface still
#: occupies volume a designed loop would want. Fixed rather than configurable:
#: the context set is resolved once here, at prep time, and baked into the
#: prepared data, so a runtime knob would describe nothing.
CONTEXT_CUTOFF = 8.0

#: Column written into ``indices.csv`` naming what a row's chains are to the
#: design task: ``antibody`` / ``antigen`` / ``context`` / ``other``. The row
#: chooses the cropper's reference chains, so a row naming a glycan centres
#: the crop on a sugar. Written only when ``--cdr_annotations`` is given.
DESIGN_ROLE_COLUMN = "design_role"


@dataclass(frozen=True)
class AntibodyInstance:
    """One antibody in a PDB entry: its chains and CDR ranges, by label id."""

    heavy_chain: str | None
    light_chain: str | None
    antigen_chain: str | None
    heavy_ranges: tuple[tuple[int, int], ...] = ()
    light_ranges: tuple[tuple[int, int], ...] = ()

    @property
    def n_groups(self) -> int:
        return len(self.heavy_ranges) + len(self.light_ranges)


def read_chain_entity_map(cif_path: str | Path) -> dict[str, str]:
    """``{label_asym_id: entity_id}`` straight from the CIF's `_struct_asym`.

    Read from the RAW file, not the bioassembly, precisely because the chain
    we need to look up is the one the bioassembly dropped.
    """
    import gemmi

    block = gemmi.cif.read(str(cif_path)).sole_block()
    return {row[0]: row[1]
            for row in block.find("_struct_asym.", ["id", "entity_id"])}


@dataclass(frozen=True)
class ResolvedInstance:
    """One antibody-antigen pair, as the chains that actually survived.

    `antibody` and `antigen` are ``chain_id`` values -- NOT
    ``label_asym_id``. A label is shared by every symmetry copy
    (1NCC: 7 labels, 28 chains), so a label-keyed mask would cover all of
    them; `chain_id` is unique. The blanker rebuilds its masks with
    ``np.isin(atom_array.chain_id, instance.antibody)``, which stays correct
    after cropping because chain ids do not change.
    """

    antibody: tuple[str, ...]
    antigen: tuple[str, ...]
    def as_dict(self) -> dict:
        # Only what the record must carry. `context` and `fv_range` used to
        # live here; both are now computed at load time (see
        # `context_chains_for` / `fv_ranges_for`), because baking them meant
        # every change to either rule forced a 45-minute dataset rebuild --
        # and let the demo and training sets drift apart between rebuilds.
        return {"antibody": list(self.antibody), "antigen": list(self.antigen)}


@dataclass
class AnnotationStats:
    """What happened, so a silent no-op cannot pass for success."""

    instances: int = 0
    groups: int = 0
    resolved: list = field(default_factory=list)
    atoms: int = 0
    residues: int = 0
    unresolved_residues: int = 0
    #: Instances dropped because no antibody chain survived -- all.csv names
    #: one, but the assembly filters removed every copy of it. Without an
    #: antibody there is no CDR to blank and no design task, and leaving it
    #: in the table means the blanker can draw it and silently fold instead.
    no_antibody: int = 0
    #: Heavy/light pairs the structure could not supply -- the named partner
    #: was evicted by the assembly filter and no surviving copy of its entity
    #: touches the chain it would be paired with. Recorded as heavy-only.
    mispaired: list = field(default_factory=list)
    missing_chains: list[str] = field(default_factory=list)
    empty_groups: list[str] = field(default_factory=list)
    expanded_chains: list[str] = field(default_factory=list)

    def __str__(self) -> str:
        bits = [f"{self.instances} instance(s)", f"{self.groups} CDR group(s)",
                f"{self.residues} residues", f"{self.atoms} atoms",
                f"{sum(1 for r in self.resolved if r.antigen)} with an antigen"]
        if self.unresolved_residues:
            bits.append(f"{self.unresolved_residues} unresolved")
        if self.no_antibody:
            bits.append(f"{self.no_antibody} dropped (no antibody chain)")
        if self.mispaired:
            bits.append(f"{len(self.mispaired)} unpairable heavy/light")
        if self.missing_chains:
            bits.append(f"MISSING CHAINS {sorted(set(self.missing_chains))}")
        if self.expanded_chains:
            bits.append(f"entity-expanded {self.expanded_chains}")
        if self.empty_groups:
            bits.append(f"EMPTY GROUPS {self.empty_groups}")
        return ", ".join(bits)


def as_int(values: Sequence[str]) -> np.ndarray:
    """String annotation -> int32, with ``-1`` wherever it is not a number.

    ``label_seq_id`` is empty for waters, ligands and assembly-generated
    atoms. ``-1`` matches no 1-based range, so those atoms simply never get a
    group -- which is correct, and does not require the caller to pre-filter.
    """
    text = np.char.strip(np.asarray(values).astype(str))
    out = np.full(len(text), -1, dtype=np.int32)
    numeric = np.char.isdigit(text)
    if numeric.any():
        out[numeric] = text[numeric].astype(np.int32)
    return out


def _ranges(raw) -> tuple[tuple[int, int], ...]:
    """Parse a ``"[(26, 32), (52, 57)]"`` cell; () when absent or unparseable."""
    if not isinstance(raw, str) or not raw.strip():
        return ()
    try:
        return tuple((int(a), int(b)) for a, b in ast.literal_eval(raw))
    except (ValueError, SyntaxError, TypeError):
        return ()


def load_cdr_table(csv_path: str | Path) -> dict[str, list[AntibodyInstance]]:
    """``{PDB_ID (upper): [AntibodyInstance, ...]}`` from an `all.csv`-style table.

    One row is one antibody-antigen PAIR, not one entry, so a structure with
    two Fabs on one antigen contributes two instances. Rows are kept in file
    order, which fixes the instance ids.
    """
    import pandas as pd

    frame = pd.read_csv(csv_path, low_memory=False)
    required = {"pdb_id", "heavy_label_id", "light_label_id",
                "heavy_cdr_ranges", "light_cdr_ranges"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{csv_path}: missing columns {sorted(missing)}")

    table: dict[str, list[AntibodyInstance]] = {}
    for row in frame.itertuples():
        def chain(name):
            value = getattr(row, name, None)
            return None if value is None or str(value) in ("nan", "") else str(value)

        table.setdefault(str(row.pdb_id).upper(), []).append(AntibodyInstance(
            heavy_chain=chain("heavy_label_id"),
            light_chain=chain("light_label_id"),
            antigen_chain=chain("antigen_label_id"),
            heavy_ranges=_ranges(row.heavy_cdr_ranges),
            light_ranges=_ranges(row.light_cdr_ranges),
        ))
    return table


#: A VH-VL pair buries a lot of surface. Measured on the prepared set, real
#: pairs contact at 74, 132, 159 and 181 atoms while mispaired ones contact
#: at exactly 0, so anything in between separates them safely.
MIN_PAIR_CONTACTS = 20

#: What counts as touching, in angstrom. Matches `protein`'s CONTACT_CUTOFF.
PAIR_CUTOFF = 4.5


def _contacts(coords, resolved, mask_a, mask_b, cutoff=PAIR_CUTOFF) -> int:
    """Atoms of `mask_a` within `cutoff` of `mask_b`. Resolved atoms only."""
    from scipy.spatial import cKDTree

    a, b = mask_a & resolved, mask_b & resolved
    if not a.any() or not b.any():
        return 0
    tree = cKDTree(coords[b])
    return int(sum(len(hit) > 0 for hit in tree.query_ball_point(coords[a], cutoff)))


def _pair_threshold(resolved, mask_a, mask_b) -> int:
    """How many contacts to demand before calling two chains one unit.

    :data:`MIN_PAIR_CONTACTS`, but never more atoms than the smaller chain
    has: a short chain cannot reach an absolute threshold, and demanding it
    would reject every pair in a small fixture while saying nothing about
    the real question.
    """
    smaller = min(int((mask_a & resolved).sum()), int((mask_b & resolved).sum()))
    return max(1, min(MIN_PAIR_CONTACTS, smaller))


def _touching(coords, resolved, mask_a, mask_b) -> bool:
    """Are these two chains the same unit, as far as geometry can say."""
    return (_contacts(coords, resolved, mask_a, mask_b)
            >= _pair_threshold(resolved, mask_a, mask_b))


def _resolve_unit(antibody, chains, labels, chain_entity, coords, resolved,
                  stats):
    """The (heavy, light, antigen) chains to use, as ONE biological unit.

    Every chain of an instance must touch the unit built so far. That is the
    whole rule, and it replaces three separate resolutions that could each
    be right alone and wrong together.

    Resolution happens in ``chain_id`` space, NOT ``label_asym_id``.
    `all.csv` names chains by label, but a label is not unique after
    assembly expansion: 1NCC has 7 labels and 28 chains, because the parser
    renames symmetry copies ``A -> A, A.1, A.2, A.3`` while leaving
    ``label_asym_id`` as ``"A"`` on all four. Selecting by label would make
    one instance cover every copy at once -- measured on 5.3% of
    design_train -- so the blanker would erase four paratopes and bank four
    Fvs against one crop budget. Each named label therefore expands to its
    copies, and the same contact rule picks which one.

    Why contact and not an id: there is no field that says which Fab a chain
    belongs to. 6B3M's assembly 1 holds three of them, and `sym_id_int` is a
    per-entity copy counter, not a unit -- keying on it would pair heavy C
    with light M, which share zero atoms within 4.5 A, while C's real
    partner V sits at copy index 2.

    Named chains are kept as they are: `all.csv` is curated from the real
    structure, so its triple IS one unit. Substitution only fills a chain
    the assembly filter evicted, and then only with a copy that touches
    what is already fixed -- without that check 6B3M paired C with another
    Fab's light chain (0 contacts; the right one has 159). A chain that
    cannot be placed is left out and counted, never guessed: a heavy-only
    instance is already legal, a chimeric one is not.
    """
    present = sorted(set(chains.tolist()))
    label_of = {}
    for chain, label in zip(chains.tolist(), labels.tolist()):
        label_of.setdefault(str(chain), str(label))
    wanted = {"heavy": antibody.heavy_chain,
              "light": antibody.light_chain,
              "antigen": antibody.antigen_chain}

    def copies(label):
        """Physical chains carrying this label -- the symmetry copies."""
        return [c for c in present if label_of.get(c) == label]

    def entity_siblings(label):
        """Chains of the same entity, for when the label is gone entirely."""
        if not chain_entity or chain_entity.get(label) is None:
            return []
        return [c for c in present
                if chain_entity.get(label_of.get(c)) == chain_entity.get(label)]

    # A label with exactly one copy needs no choosing; several, and the
    # contact rule below decides which one belongs to this unit.
    got = {role: copies(name)[0] for role, name in wanted.items()
           if name is not None and len(copies(name)) == 1}

    def mask_of(names):
        return np.isin(chains, [n for n in names if n])

    # Fill the missing ones against the chains already fixed. Heavy first:
    # it carries the CDRs, so an instance without it has no task at all.
    for role in ("heavy", "light", "antigen"):
        name = wanted[role]
        if name is None or role in got:
            continue
        siblings = copies(name) or entity_siblings(name)
        if not siblings:
            continue
        anchor = mask_of(got.values())
        if not anchor.any():
            chosen = siblings[0]          # nothing fixed yet to judge against
        else:
            scored = [(c, _contacts(coords, resolved, chains == c, anchor))
                      for c in siblings]
            scored = [(c, n) for c, n in scored
                      if n >= _pair_threshold(resolved, chains == c, anchor)]
            if not scored:
                continue                  # no copy belongs to this unit
            chosen = max(scored, key=lambda cn: cn[1])[0]
        stats.expanded_chains.append(f"{name}->{chosen}")
        got[role] = chosen

    # Final guard, whatever route got us here: heavy and light are one Fab.
    heavy, light = got.get("heavy"), got.get("light")
    if heavy and light and not _touching(coords, resolved,
                                         chains == heavy, chains == light):
        stats.mispaired.append(f"{heavy}+{light}")
        light = None
    if wanted["heavy"] is not None and heavy is None:
        # A heavy was named and could not be placed in this unit. What is
        # left is a light chain alone, which is not an antibody to design:
        # there are no H1-H3, and every consumer reads antibody[0] as the
        # heavy. Returning nothing lets the caller drop the instance, which
        # it already does for one with no antibody at all.
        #
        # Only when a heavy was NAMED: a table entry that deliberately
        # describes a light chain on its own is the caller's business, and
        # the CDR offsets still number its loops 4-6.
        # Heavy-only is always fine -- that is a VHH.
        return None, None, got.get("antigen")
    return heavy, light, got.get("antigen")


def context_chains_for(atom_array, instance, instances,
                       cutoff: float = CONTEXT_CUTOFF) -> tuple[str, ...]:
    """Chains worth keeping beside this instance -- computed AT RUNTIME.

    The design site is the instance's **CDR loops** plus the epitope: the
    antigen atoms within :data:`CONTACT_CUTOFF` of those loops. Anything
    within `cutoff` of that site is context.

    The loops and not the whole antibody: an Fv is long, and measuring from
    all of it admits chains that touch its far end and sit 10-13 A from the
    paratope. On 6B3M that kept chains F, J and RA at 10.1, 12.3 and 12.9 A
    with zero contacts to the loops -- the other side of the assembly.

    Two kinds of chain are subtracted, and both are needed:

    * **Another instance's antibody.** A different Fab has a different
      entity, so only the instance list finds it. One sample is one design
      task, and a second Fab holds surface free at inference (3QUM, 7WI0).
    * **A copy of THIS antibody.** A crystallographic duplicate is in no
      instance list, so only ``label_entity_id`` finds it. 6B3M has one 3 A
      from the site, which distance alone keeps.

    The antigen deliberately gets no entity treatment: other protomers of a
    biological multimer form real quaternary epitopes, so contact decides.

    Runtime rather than baked into the record: it is a KD-tree query costing
    5-19 ms on structures of 4k-30k atoms, under 2% of a sample's cost, and
    baking it meant every change to the rule forced a 45-minute dataset
    rebuild -- which also let the demo and training sets drift apart.

    Consumes no randomness, by construction: the blanker draws from its rng
    in a fixed order and a draw here would shift every decision below it.
    """
    from scipy.spatial import cKDTree

    from structure_processing.interface import CONTACT_CUTOFF, contact_chains

    chains = np.asarray(atom_array.chain_id).astype(str)
    coords = np.asarray(atom_array.coord, dtype=float)
    resolved = (np.asarray(atom_array.is_resolved).astype(bool)
                if "is_resolved" in atom_array.get_annotation_categories()
                else np.ones(len(chains), dtype=bool))
    entities = (np.asarray(atom_array.label_entity_id).astype(str)
                if "label_entity_id" in atom_array.get_annotation_categories()
                else chains.copy())
    groups = np.asarray(atom_array.get_annotation(GROUP_ANNOTATION))

    antibody = [str(c) for c in instance.get("antibody", ())]
    antigen = [str(c) for c in instance.get("antigen", ())]
    own = set(antibody) | set(antigen)

    # Resolved atoms only: unresolved ones sit at the origin, and a tree over
    # those puts every chain next to every other.
    in_antibody = np.isin(chains, antibody) & resolved
    in_antigen = np.isin(chains, antigen) & resolved
    loops = in_antibody & (groups > 0)
    anchor = loops if loops.any() else in_antibody
    if not anchor.any():
        return ()
    site = anchor.copy()
    if in_antigen.any():
        near = cKDTree(coords[anchor]).query_ball_point(
            coords[in_antigen], CONTACT_CUTOFF)
        hit = np.array([len(h) > 0 for h in near], dtype=bool)
        site[np.nonzero(in_antigen)[0][hit]] = True

    nearby = contact_chains(coords[resolved], chains[resolved],
                            site[resolved], cutoff)

    other_fabs: set[str] = set()
    for other in instances:
        other_ab = {str(c) for c in other.get("antibody", ())}
        if other_ab != set(antibody):
            other_fabs |= other_ab
    own_entities = set(entities[np.isin(chains, antibody)].tolist())
    copies = {c for c in nearby
              if c not in own and set(entities[chains == c].tolist()) & own_entities}
    return tuple(sorted(nearby - own - other_fabs - copies))


def fv_ranges_for(atom_array, instance, sequences, fv_spans) -> dict:
    """Each antibody chain's variable-region span -- computed AT RUNTIME.

    Looked up by the chain's ENTITY sequence, which is how the numbering
    table is keyed, and returned in ``label_seq_id`` -- the same coordinate
    as the CDR ranges, because both are positions in the entity sequence.

    A chain the table does not know is simply absent, and the blanker leaves
    it whole: a wasteful crop beats a silently truncated antibody.

    Runtime rather than baked: the VALUE comes from ANARCII, which is far
    too slow per sample, but the result is one ``(first, last)`` pair per
    sequence. Loading that table once at dataset construction costs nothing
    and stops the Fv rule from being frozen into every pickle.
    """
    if not fv_spans or not sequences:
        return {}
    chains = np.asarray(atom_array.chain_id).astype(str)
    if "label_entity_id" not in atom_array.get_annotation_categories():
        return {}
    entities = np.asarray(atom_array.label_entity_id).astype(str)
    spans = {}
    for chain in instance.get("antibody", ()):
        on_chain = chains == str(chain)
        if not on_chain.any():
            continue
        span = fv_spans.get(sequences.get(str(entities[on_chain][0]), ""))
        if span:
            spans[str(chain)] = (int(span[0]), int(span[1]))
    return spans


def annotate_cdr_groups(
    atom_array,
    instances: Iterable[AntibodyInstance],
    strict: bool = False,
    chain_entity: dict[str, str] | None = None,
) -> AnnotationStats:
    """Set ``cdr_group`` on `atom_array` and resolve the instance table.

    Two outputs, deliberately of different shapes:

    * **per atom** -- ``cdr_group``, 0 or 1-6 (H1 H2 H3 L1 L2 L3). One atom
      has exactly one CDR identity, so an array is the right container and it
      rides through cropping with every other annotation.
    * **per structure** -- ``stats.resolved``, a list of
      :class:`ResolvedInstance`. Chain membership is many-to-many (7WI0 has
      three Fabs on one antigen), so it cannot be an int per atom: each
      instance would overwrite the last and all but one would lose its
      antigen. The caller stores this under :data:`INSTANCES_KEY` in the
      bioassembly dict.

    Together they are what an ABSelector-style runtime blanker consumes::

        inst          = bioassembly[INSTANCES_KEY][i]
        antibody_mask = np.isin(atom_array.chain_id, inst["antibody"])
        antigen_mask  = np.isin(atom_array.chain_id, inst["antigen"])
        cdr_windows   = cdr_group, grouped, within antibody_mask

    `cdr_group` is always set, even when nothing matched, so a consumer can
    rely on the key. The stats are how a caller tells "no antibody here" from
    "the chain ids did not match" -- the second is a bug, the first is not,
    and in the data they look identical.

    `strict` raises on a named chain that cannot be resolved at all.
    """
    n_atoms = len(atom_array)
    group = np.zeros(n_atoms, dtype=np.int8)

    # chain_id, not label_asym_id: a label is not unique after assembly
    # expansion (1NCC: 7 labels, 28 chains), so selecting by label would
    # annotate every symmetry copy and the blanker would erase them all.
    chains = np.asarray(atom_array.chain_id).astype(str)
    labels = np.asarray(atom_array.label_asym_id).astype(str)
    seq_ids = as_int(atom_array.label_seq_id)
    coords = np.asarray(atom_array.coord, dtype=float)
    resolved_mask = (np.asarray(atom_array.is_resolved).astype(bool)
                     if "is_resolved" in atom_array.get_annotation_categories()
                     else np.ones(n_atoms, dtype=bool))

    stats = AnnotationStats()
    for antibody in instances:
        stats.instances += 1

        # One unit, one rule: every chain must touch the ones already fixed.
        heavy, light, antigen = _resolve_unit(
            antibody, chains, labels, chain_entity, coords, resolved_mask,
            stats)

        for wanted, got in ((antibody.heavy_chain, heavy),
                            (antibody.light_chain, light),
                            (antibody.antigen_chain, antigen)):
            if wanted is not None and got is None:
                stats.missing_chains.append(wanted)
                if strict:
                    raise ValueError(
                        f"label chain {wanted!r} is not in this structure and "
                        "no copy of its entity survived; present: "
                        f"{sorted(set(chains.tolist()))[:12]}. all.csv uses "
                        "label_asym_id -- matching chain_id instead annotates "
                        "zero atoms and fails silently."
                    )

        stats.resolved.append(ResolvedInstance(
            antibody=tuple(c for c in (heavy, light) if c),
            antigen=tuple(c for c in (antigen,) if c),
        ))

        for offset, chain_id, ranges in ((0, heavy, antibody.heavy_ranges),
                                         (3, light, antibody.light_ranges)):
            if chain_id is None or not ranges:
                continue
            if len(ranges) > 3:
                raise ValueError(
                    f"chain {chain_id!r} has {len(ranges)} CDR ranges; group "
                    "ids allow only 3 per chain (H1-H3 / L1-L3)."
                )
            in_chain = chains == chain_id
            for number, (low, high) in enumerate(ranges, start=1):
                mask = in_chain & (seq_ids >= low) & (seq_ids <= high)
                if not mask.any():
                    stats.empty_groups.append(f"{chain_id}:{low}-{high}")
                    continue
                group[mask] = offset + number
                stats.groups += 1
                stats.atoms += int(mask.sum())
                present = {int(s) for s in seq_ids[mask & resolved_mask]}
                stats.residues += len(present)
                stats.unresolved_residues += (high - low + 1) - len(present)

    atom_array.set_annotation(GROUP_ANNOTATION, group)

    # Drop instances with no antibody. They cannot produce a design task,
    # and `blank_sample` picks an instance at random -- a structure with one
    # good instance and one empty one would quietly fold half the time.
    # Measured on the 2,255-structure set: 24 such instances, 3 of them in
    # structures that also had a usable instance.
    kept = [r for r in stats.resolved if r.antibody]
    stats.no_antibody = len(stats.resolved) - len(kept)
    stats.resolved = kept
    return stats
