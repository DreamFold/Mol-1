"""The designed residue: one fixed, identity-free amino-acid placeholder.

THE IDEA IN ONE PARAGRAPH
-------------------------
Mol-1 is a folding model: you give it a sequence and it places the atoms. The
number of atoms per residue is looked up from the residue *name* before
diffusion starts (GLY has 4, TRP has 14), so the residue must be known in
advance. For design it is not known -- that is what we want the model to
invent. The way out is that every amino acid shares the same first four atoms,
``N CA C O``, and those four say nothing about identity. So we give every
designed position one fixed placeholder residue, diffuse only the part that
needs no identity, and recover the sequence afterwards from the shape.

WHY SIX ATOMS
-------------
The layout is ``N CA C O CB CG``, and it is not a free choice -- it is what
Mol-1 produces. Data prep writes five atoms, then the parser rebuilds the
residue from the CCD definition of ``UNK``, which has six, and the extra
``CG`` arrives unresolved. ``entity_poly_seq`` is authoritative, so arguing
with it would mean forking Mol-1's residue tables; matching it costs nothing,
because an unresolved atom has ``coordinate_mask = 0`` and is excluded from
every loss.

``CB`` is the one that matters, and it is included deliberately, for two
independent reasons:

1. **Mol-1 requires it.** The distogram representative atom is chosen by name
   (``parser.py``): ``CB`` for standard protein residues, with ``CA`` as a
   special case *for GLY only*. A 3-letter residue that is not GLY and has no
   ``CB`` gets no distogram representative at all. Five atoms clears that gate
   with no patch. The other two name-keyed gates -- centre atom and pLDDT
   representative -- key on ``CA`` and are satisfied either way.
2. **The downstream consumer wants it.** Inverse-folding models of the
   ProteinMPNN family take ``N CA C O`` and a virtual ``CB`` derived from
   them. Predicting ``CB`` directly hands stage 2 the input it already
   expects.

``CB`` leaks nothing. It is present in 19 of 20 amino acids, its position is
fixed by the backbone geometry, and -- this is the part that matters -- every
designed position gets exactly five atoms regardless of what the residue
turns out to be.

WHAT THIS REPLACES
------------------
An earlier approach gave each designed residue 14 slots and hid its identity
in where the spare ones were parked (a "geometric codebook"). That entangles
sequence with structure: an error in one is an error in the other. Measured on
xid 294, it produced textbook-correct codewords on loops sitting 6 A from
where they belonged, and cost 28% of sequence recovery against its control.
Here identity is not in the geometry at all, so there is nothing to park, no
codebook, and no coincident atoms in the labels.

THE ONLY INVARIANT THAT MATTERS
-------------------------------
Every designed position has the SAME atom count. Atom count is what would
otherwise leak identity -- 14 atoms can only be tryptophan. Uniformity closes
that, whatever the number happens to be. :func:`assert_uniform` exists to keep
it true.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

#: CCD code reused for a designed position. ``UNK`` already exists in Mol-1's
#: residue tables and already maps to restype 20, so the released checkpoint's
#: embedding row applies unchanged and no vocabulary grows.
DESIGN_RESIDUE = "UNK"

#: The four atoms every amino acid shares. Order is load-bearing: downstream
#: code slices ``[:4]`` expecting exactly this.
BACKBONE_ATOMS: tuple[str, ...] = ("N", "CA", "C", "O")

#: The designed-residue layout AFTER featurization. ``CG`` is always
#: unresolved; it is here because Mol-1's ``UNK`` component has it, not
#: because anything wants it.
DESIGN_ATOMS: tuple[str, ...] = BACKBONE_ATOMS + ("CB", "CG")

#: What data prep writes into the CIF. The parser expands this to
#: :data:`DESIGN_ATOMS`, so the two differ on purpose and each is correct at
#: its own stage.
PREPARED_ATOMS: tuple[str, ...] = BACKBONE_ATOMS + ("CB",)

#: Tolerated as a trailing extra. ``OXT`` exists only on a C-terminal residue,
#: so a designed position at a chain end comes out one atom longer. Measured
#: over ~26,000 designed residues in design_data_v3: exactly one. Both extra
#: atoms are unresolved, and "this residue is C-terminal" is already visible
#: from the chain, so rejecting the structure costs more than the bit is
#: worth.
OPTIONAL_TRAILING_ATOMS: tuple[str, ...] = ("OXT",)

#: Atoms per designed position. Uniform by construction -- that uniformity is
#: the whole anti-leak argument, not the specific value.
N_DESIGN_ATOMS: int = len(DESIGN_ATOMS)

#: Atoms data prep does not write. ``OXT`` is C-terminal only, so emitting it
#: would make the last designed residue a different size from the rest. The
#: parser can still add it back -- see :data:`OPTIONAL_TRAILING_ATOMS`.
EXCLUDED_ATOMS: tuple[str, ...] = ("OXT",)

#: The 20 standard amino acids, as three-letter codes.
STANDARD_AA: tuple[str, ...] = (
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
)


def design_atom_names() -> tuple[str, ...]:
    """The atom names of a designed position, in slot order."""
    return DESIGN_ATOMS


def shared_prefix(res_atoms: Mapping[str, Mapping[str, int]]) -> tuple[str, ...]:
    """The atoms every standard amino acid has, in canonical order.

    Derived from Mol-1's own inventory rather than hardcoded, so that if the
    table ever changes this fails loudly instead of silently designing against
    a layout no residue actually has. GLY is the binding constraint: it has
    only the backbone, so the shared prefix can never exceed four atoms.
    """
    common: Optional[set] = None
    for res in STANDARD_AA:
        names = {n for n in res_atoms[res] if n not in EXCLUDED_ATOMS}
        common = names if common is None else (common & names)
    assert common is not None
    # Return in BACKBONE_ATOMS order, then anything else alphabetically.
    ordered = [a for a in BACKBONE_ATOMS if a in common]
    ordered += sorted(common - set(BACKBONE_ATOMS))
    return tuple(ordered)


def assert_uniform(counts: Sequence[int], stage: str = "featurized") -> None:
    """Every designed position must have the same number of atoms.

    ``stage="prepared"`` checks what data prep writes
    (:data:`PREPARED_ATOMS`); the default checks what featurization produces
    (:data:`DESIGN_ATOMS`). They legitimately differ -- see the module
    docstring -- and checking the wrong one rejects correct data.

    One extra atom is allowed, for a C-terminal ``OXT``
    (:data:`OPTIONAL_TRAILING_ATOMS`). Anything else has leaked identity into
    size, which is the single failure this representation exists to prevent
    and the hardest to notice downstream: shapes still match and losses stay
    finite.
    """
    expected = PREPARED_ATOMS if stage == "prepared" else DESIGN_ATOMS
    want = len(expected)
    # OXT is tolerated only AFTER featurization. Data prep explicitly drops it
    # (EXCLUDED_ATOMS), so allowing it at the prepared stage would make a
    # 6-atom featurized residue indistinguishable from a 5-atom prepared one
    # with a C-terminal extra -- i.e. the stage check would stop catching the
    # thing it exists to catch.
    allowed = ({want} if stage == "prepared"
               else {want, want + len(OPTIONAL_TRAILING_ATOMS)})
    bad = sorted({c for c in counts if c not in allowed})
    if bad:
        tail = ("" if stage == "prepared"
                else f", or {want + 1} with a C-terminal OXT")
        raise ValueError(
            f"{stage} designed positions must have {want} atoms "
            f"({', '.join(expected)}){tail}; found {bad}. A varying atom "
            f"count tells the model which residue it is."
        )


def strip_to_design_layout(atom_names: Sequence[str]) -> list[int]:
    """Indices of ``atom_names`` to keep, in :data:`DESIGN_ATOMS` order.

    Raises if an atom of the layout is absent: a designed position missing its
    ``N`` or its ``CB`` cannot be supervised and must be skipped by the
    caller, not silently shortened.
    """
    lookup: dict[str, int] = {}
    for i, name in enumerate(atom_names):
        lookup.setdefault(str(name), i)
    # PREPARED_ATOMS, not DESIGN_ATOMS: this runs in data prep, before the
    # parser adds CG.
    missing = [a for a in PREPARED_ATOMS if a not in lookup]
    if missing:
        raise KeyError(
            f"designed position is missing {missing}; it has "
            f"{sorted(lookup)}. Skip the residue rather than shortening it."
        )
    return [lookup[a] for a in PREPARED_ATOMS]
