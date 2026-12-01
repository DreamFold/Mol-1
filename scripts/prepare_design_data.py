"""Turn annotated antibody structures into CDR design tasks (5-atom layout).

WHAT IT DOES
------------
Reads a CIF plus CDR annotations, picks the positions to design, and rewrites
each of them to the designed-residue layout: residue name ``UNK``, exactly
five atoms ``N CA C O CB``. The native identity is written to a sidecar JSON
(:mod:`mol.design.native_sequence`), because the CIF no longer contains it and
the sequence head needs it as a target.

Output is a normal CIF. Everything downstream -- ``prepare_training_data.py``,
the dataset, the featurizer, the losses -- runs unmodified.

    python scripts/prepare_design_data.py \\
        --cif-dir  /path/to/cifs \\
        --annotations /path/to/cdr_annotations.csv \\
        --output-dir /path/to/design_data_v3

WHAT CHANGED FROM THE CODEBOOK VERSION
--------------------------------------
The previous script (branch ``rilango/sft``) padded each designed residue to
14 slots and parked the surplus on N or O to encode identity geometrically.
That is gone: no padding, no parking, no codebook. A designed residue is five
real atoms and nothing else. See ``docs/mol1_gen_plan.md``.

Three bugs from that version are deliberately kept, because they are
properties of Mol-1's parser rather than of the codebook:

1. ``entity_poly_seq`` is authoritative. Rewriting only the coordinates
   leaves the entity still claiming the native residue, and the parser
   rebuilds it and discards the designed atoms -- turning the example back
   into ordinary folding, silently. :func:`patch_entity_sequences`.
2. Targets must expand to every subchain sharing an entity, or the file
   contradicts itself in a way nothing notices until training.
   :func:`expand_targets_to_entity_copies`.
3. A designed residue missing any of its five atoms is skipped, not
   shortened -- a varying atom count is exactly what leaks identity.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional

import gemmi
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mol.design.native_sequence import write_sidecar  # noqa: E402
from mol.design.residue import (  # noqa: E402
    DESIGN_ATOMS,
    DESIGN_RESIDUE,
    N_DESIGN_ATOMS,
    STANDARD_AA,
)

logger = logging.getLogger("prepare_design_data")

#: Element per slot, in DESIGN_ATOMS order: N CA C O CB.
SLOT_ELEMENTS: tuple[str, ...] = ("N", "C", "C", "O", "C")


@dataclass
class DesignStats:
    structures: int = 0
    written: int = 0
    failures: int = 0
    cif_missing: int = 0
    residues_designed: int = 0
    residues_skipped_incomplete: int = 0
    residues_skipped_nonstandard: int = 0
    residues_virtual_cb: int = 0

    def merge(self, other: "DesignStats") -> None:
        for f in self.__dataclass_fields__:
            setattr(self, f, getattr(self, f) + getattr(other, f))

    def __str__(self) -> str:
        return "  ".join(f"{f}={getattr(self, f)}"
                         for f in self.__dataclass_fields__)


def virtual_cb(n, ca, c) -> np.ndarray:
    """Reconstruct CB from the backbone, for GLY.

    Same construction as :func:`mol.design.geometry.virtual_cb`; duplicated in
    numpy here because data prep must not import torch.
    """
    b, cc = ca - n, c - ca
    a = np.cross(b, cc)
    return -0.58273431 * a + 0.56802827 * b - 0.54067466 * cc + ca


def rewrite_residue(residue: gemmi.Residue,
                    stats: DesignStats) -> Optional[str]:
    """Rewrite one residue in place to the 5-atom layout.

    Returns the native three-letter code on success, ``None`` when the residue
    cannot be converted -- missing a backbone atom, or not a standard amino
    acid. A skipped residue is left exactly as it was, so the example degrades
    to "this position is not designed" rather than to something malformed.
    """
    native = residue.name
    if native not in STANDARD_AA:
        stats.residues_skipped_nonstandard += 1
        return None

    pos = {atom.name: np.array([atom.pos.x, atom.pos.y, atom.pos.z])
           for atom in residue}
    missing = [a for a in ("N", "CA", "C", "O") if a not in pos]
    if missing:
        stats.residues_skipped_incomplete += 1
        return None

    if "CB" not in pos:
        # GLY, and occasionally a truncated sidechain. A virtual CB keeps the
        # atom count uniform, which is the invariant that stops the count
        # leaking the identity.
        pos["CB"] = virtual_cb(pos["N"], pos["CA"], pos["C"])
        stats.residues_virtual_cb += 1

    template = residue[0]
    new_atoms = []
    for name, element in zip(DESIGN_ATOMS, SLOT_ELEMENTS):
        atom = gemmi.Atom()
        atom.name = name
        atom.element = gemmi.Element(element)
        atom.pos = gemmi.Position(*(float(v) for v in pos[name]))
        atom.occ = template.occ
        atom.b_iso = template.b_iso
        new_atoms.append(atom)

    residue.name = DESIGN_RESIDUE
    del residue[:]
    for atom in new_atoms:
        residue.add_atom(atom)
    assert len(residue) == N_DESIGN_ATOMS
    return native


def expand_targets_to_entity_copies(
    structure: gemmi.Structure, targets: dict[str, set[int]]
) -> dict[str, set[int]]:
    """Extend targets to every subchain sharing an entity with a target.

    The annotation names one chain, but ``entity_poly_seq`` is shared by every
    copy of that entity. Designing one copy and not its twin leaves the file
    claiming two different sequences for one entity, and the parser resolves
    that silently.
    """
    out = {k: set(v) for k, v in targets.items()}
    for entity in structure.entities:
        subchains = list(entity.subchains)
        designed: set[int] = set()
        for sub in subchains:
            designed |= set(targets.get(sub, ()))
        if designed:
            for sub in subchains:
                out.setdefault(sub, set()).update(designed)
    return out


def patch_entity_sequences(structure: gemmi.Structure,
                           converted: dict[str, set[int]],
                           stats: DesignStats) -> None:
    """Mark designed positions in each entity's canonical sequence.

    Mol-1's parser trusts ``entity_poly_seq`` over ``atom_site``. Without this
    it rebuilds the native residue and discards every designed atom, turning
    the example back into ordinary folding with nothing to indicate it.
    """
    for entity in structure.entities:
        if entity.polymer_type == gemmi.PolymerType.Unknown:
            continue
        designed: set[int] = set()
        for sub in entity.subchains:
            designed |= converted.get(sub, set())
        if not designed:
            continue
        sequence = list(entity.full_sequence)
        for label_seq in designed:
            if 1 <= label_seq <= len(sequence):
                sequence[label_seq - 1] = DESIGN_RESIDUE
            else:
                stats.residues_skipped_nonstandard += 1
        entity.full_sequence = sequence


def design_structure(structure: gemmi.Structure,
                     targets: dict[str, set[int]],
                     stats: DesignStats
                     ) -> tuple[dict[str, set[int]], dict[str, dict[int, str]]]:
    """Convert every targeted residue. Returns (converted, native identities)."""
    converted: dict[str, set[int]] = {}
    natives: dict[str, dict[int, str]] = {}
    for model in structure:
        for chain in model:
            for residue in chain:
                want = targets.get(residue.subchain) or targets.get(chain.name)
                if not want or residue.label_seq not in want:
                    continue
                native = rewrite_residue(residue, stats)
                if native is None:
                    continue
                converted.setdefault(residue.subchain, set()).add(residue.label_seq)
                natives.setdefault(chain.name, {})[residue.seqid.num] = native
                stats.residues_designed += 1
        break                      # first model only
    return converted, natives


def parse_ranges(raw: str) -> list[tuple[int, int]]:
    """``"26-33,51-58"`` -> ``[(26, 33), (51, 58)]``."""
    out = []
    for part in str(raw or "").split(","):
        part = part.strip()
        if not part:
            continue
        lo, _, hi = part.partition("-")
        out.append((int(lo), int(hi or lo)))
    return out


def find_cif(cif_dir: Path, pdb_id: str) -> Optional[Path]:
    for name in (pdb_id, pdb_id.lower(), pdb_id.upper()):
        for suffix in (".cif", ".cif.gz"):
            p = cif_dir / f"{name}{suffix}"
            if p.is_file():
                return p
    return None


def process_row(entry: dict, cif_dir: Path, out_dir: Path) -> DesignStats:
    stats = DesignStats(structures=1)
    pdb_id = entry["pdb_id"]
    path = find_cif(cif_dir, pdb_id)
    if path is None:
        stats.cif_missing = 1
        return stats
    try:
        structure = gemmi.read_structure(str(path))
        structure.setup_entities()

        # Refuse a structure that has already been through a design prep.
        # Running this over an earlier pipeline's output produces a file with
        # BOTH layouts in it -- the old pipeline's residues at their own atom
        # count and the new ones at five. Nothing downstream rejects that; the
        # dataset loads, training runs, and the atom count leaks identity for
        # exactly the residues the old pipeline touched. Found by running the
        # end-to-end test against design_data_v2 by mistake, which is how it
        # would be found in practice too.
        # Detect OUR OWN previous output, not any UNK. A deposition may
        # legitimately contain unknown residues -- 1RJL, 6QD7 and 8VXJ each
        # do, with 4-6 atoms -- and rejecting those loses real data. The old
        # codebook pipeline is identifiable by its virtual-slot atom names,
        # which nothing in the PDB uses.
        stale = [r.name for m in structure for ch in m for r in ch
                 if any(a.name.startswith("DV") for a in r)]
        if stale:
            raise ValueError(
                f"{pdb_id} contains {len(stale)} residue(s) with DV* virtual "
                f"slots -- it is the output of the codebook design prep, not "
                f"a native structure. Point --cif-dir at raw CIFs."
            )

        targets = {chain: set() for chain in entry["ranges"]}
        for chain, ranges in entry["ranges"].items():
            for lo, hi in ranges:
                targets[chain] |= set(range(lo, hi + 1))
        targets = expand_targets_to_entity_copies(structure, targets)

        converted, natives = design_structure(structure, targets, stats)
        if not converted:
            stats.failures = 1
            return stats
        patch_entity_sequences(structure, converted, stats)

        out_dir.mkdir(parents=True, exist_ok=True)
        out_cif = out_dir / f"{pdb_id}.cif"
        structure.make_mmcif_document().write_file(str(out_cif))
        write_sidecar(out_cif, pdb_id, natives)
        stats.written = 1
    except Exception as exc:                      # noqa: BLE001
        logger.warning("%s failed: %s", pdb_id, exc)
        stats.failures = 1
    return stats


def _ranges_from_literal(raw: str) -> list[tuple[int, int]]:
    """``"[(26, 32), (52, 57)]"`` -> ``[(26, 32), (52, 57)]``.

    ``ast.literal_eval`` rather than ``eval``: these files are generated, but
    a data file should never be able to execute code.
    """
    import ast

    value = (raw or "").strip()
    if not value or value in ("[]", "nan", "None"):
        return []
    return [(int(lo), int(hi)) for lo, hi in ast.literal_eval(value)]


def entries_from_representative_ab(rows: Iterable[dict],
                                   chains: str) -> list[dict]:
    """The ``representative_ab/all.csv`` schema.

    Columns: ``pdb_id``, ``heavy_label_id`` / ``light_label_id``, and
    ``heavy_cdr_ranges`` / ``light_cdr_ranges`` holding a Python literal like
    ``[(26, 32), (52, 57), (99, 114)]``.

    The ids are **label_asym_id** (gemmi's ``subchain``) and the ranges are
    **label_seq**, not author numbering. Verified over 120 entries: matching
    on subchain+label_seq found every annotated residue in 118 of them, while
    author numbering missed or partly missed 93. Getting this backwards does
    not raise -- it silently designs the wrong residues, or none.
    """
    out = []
    for row in rows:
        ranges: dict[str, list[tuple[int, int]]] = {}
        for domain, id_col, range_col in (
            ("H", "heavy_label_id", "heavy_cdr_ranges"),
            ("L", "light_label_id", "light_cdr_ranges"),
        ):
            if chains != "both" and domain != chains.upper():
                continue
            subchain = (row.get(id_col) or "").strip()
            spans = _ranges_from_literal(row.get(range_col, ""))
            if subchain and spans:
                ranges.setdefault(subchain, []).extend(spans)
        if ranges:
            out.append({"pdb_id": row["pdb_id"], "ranges": ranges})
    return out


#: Columns that begin with "cdr" but are not ranges. ``cdr_bfactor`` holds a
#: float and crashed the range parser on the first real file this was pointed
#: at; a prefix match is too loose for a wide table.
_NON_RANGE_CDR_COLUMNS = frozenset({"cdr_bfactor"})


def entries_from_simple_csv(rows: Iterable[dict], chains: str) -> list[dict]:
    """The simple schema: ``cdrH1``/``cdrH3``/``cdrL2``... holding ``"26-33,51-58"``.

    The letter after ``cdr`` names the DOMAIN, which is only the chain id when
    the deposition labels its chains H and L. Optional ``heavy_chain`` /
    ``light_chain`` columns override it.
    """
    out = []
    for row in rows:
        override = {"H": (row.get("heavy_chain") or "").strip(),
                    "L": (row.get("light_chain") or "").strip()}
        ranges: dict[str, list[tuple[int, int]]] = {}
        for key, value in row.items():
            if not key or not value:
                continue
            k = key.lower()
            if not k.startswith("cdr") or k in _NON_RANGE_CDR_COLUMNS:
                continue
            domain = key[3].upper() if len(key) > 3 else "H"
            if domain not in ("H", "L"):
                continue
            if chains != "both" and domain != chains.upper():
                continue
            ranges.setdefault(override.get(domain) or domain, []).extend(
                parse_ranges(value))
        if ranges:
            out.append({"pdb_id": row["pdb_id"], "ranges": ranges})
    return out


def merge_by_pdb_id(entries: list[dict]) -> list[dict]:
    """Combine annotation rows that name the same structure.

    108 of 2506 rows in ``representative_ab/all.csv`` share a ``pdb_id``:
    one row per Fab, and a crystal often holds two. Writing ``{pdb_id}.cif``
    per row means the second overwrites the first, so only the last Fab is
    ever designed and the others are lost without a word.

    Merging rather than emitting ``_v1``/``_v2`` variants: the structure is
    one training example either way, and designing every Fab in it supervises
    more positions from the same forward pass. Distinct Fabs are distinct
    entities, so the entity-copy expansion does not already cover them.
    """
    merged: dict[str, dict] = {}
    for entry in entries:
        slot = merged.setdefault(entry["pdb_id"],
                                 {"pdb_id": entry["pdb_id"], "ranges": {}})
        for chain, spans in entry["ranges"].items():
            slot["ranges"].setdefault(chain, []).extend(spans)
    return list(merged.values())


def entries_from_csv(rows: Iterable[dict], chains: str) -> list[dict]:
    """Dispatch on the columns present.

    Sniffing rather than a ``--format`` flag: the two schemas are
    distinguishable with certainty, and a flag is one more thing to get wrong
    silently -- the simple parser applied to the other file does not fail
    cleanly, it produces zero entries or garbage ranges.
    """
    rows = list(rows)
    if not rows:
        return []
    columns = set(rows[0])
    if {"heavy_cdr_ranges", "heavy_label_id"} <= columns:
        logger.info("annotations: representative_ab schema "
                    "(label_asym_id + label_seq)")
        return entries_from_representative_ab(rows, chains)
    if any(k.lower().startswith("cdr") and k.lower() not in _NON_RANGE_CDR_COLUMNS
           for k in columns):
        logger.info("annotations: simple cdrH*/cdrL* schema")
        return entries_from_simple_csv(rows, chains)
    raise ValueError(
        f"cannot recognise the annotation schema. Expected either "
        f"heavy_cdr_ranges + heavy_label_id, or cdrH*/cdrL* columns. "
        f"Got: {sorted(columns)[:12]}"
    )


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cif-dir", required=True, type=Path)
    ap.add_argument("--annotations", required=True, type=Path,
                    help="CSV with a pdb_id column and cdrH1/cdrH3/... range columns")
    ap.add_argument("--output-dir", required=True, type=Path)
    ap.add_argument("--chains", default="both", choices=["both", "h", "l"])
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    with open(args.annotations) as handle:
        entries = entries_from_csv(csv.DictReader(handle), args.chains)
    before = len(entries)
    entries = merge_by_pdb_id(entries)
    if before != len(entries):
        logger.info("%d annotation rows merged into %d structures "
                    "(%d had more than one Fab)",
                    before, len(entries), before - len(entries))
    if args.limit:
        entries = entries[: args.limit]
    logger.info("%d annotated structures", len(entries))

    total = DesignStats()
    for entry in entries:
        total.merge(process_row(entry, args.cif_dir, args.output_dir))
    logger.info("%s", total)

    if total.written == 0:
        logger.error("nothing written -- check --cif-dir and --annotations "
                     "(%d entries had no CIF)", total.cif_missing)
        return 1
    # The invariant, asserted over the whole run rather than trusted.
    logger.info("every designed residue has exactly %d atoms by construction "
                "(rewrite_residue asserts it)", N_DESIGN_ATOMS)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
