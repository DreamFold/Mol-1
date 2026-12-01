"""ProteinMPNN as a :class:`SequenceDesigner`.

RUNS OUT OF PROCESS, ON PURPOSE.
--------------------------------
ProteinMPNN and Mol-1 cannot share an interpreter today -- Mol-1's ``[cuda]``
extra pins torch >= 2.11 with cuEquivariance, ProteinMPNN is pinned far
below. Importing it into this process would either fail or quietly downgrade
the environment the folding model needs. So this adapter writes a PDB, shells
out to ProteinMPNN's own CLI in its own environment, and parses the FASTA it
produces.

That is also why the seam in :mod:`.base` carries no torch types: the whole
contract has to survive a process boundary, and designing it that way means
an HTTP service or a Ray actor fits the same interface later.

STATUS: the file format handling here is written against ProteinMPNN's
documented CLI and has NOT been run against a real install -- there is no
ProteinMPNN checkout on this machine. :meth:`available` is the preflight;
call it before relying on this in a pipeline, and treat the first real run as
a test of the parsing, not of the design.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from ..residue import DESIGN_ATOMS
from .base import BackboneDesign, SequenceResult

#: ProteinMPNN speaks one-letter codes; Mol-1 speaks three.
_THREE = {
    "A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS", "Q": "GLN",
    "E": "GLU", "G": "GLY", "H": "HIS", "I": "ILE", "L": "LEU", "K": "LYS",
    "M": "MET", "F": "PHE", "P": "PRO", "S": "SER", "T": "THR", "W": "TRP",
    "Y": "TYR", "V": "VAL",
}
_ONE = {v: k for k, v in _THREE.items()}


def to_one_letter(seq: Sequence[str]) -> str:
    """Three-letter codes -> one-letter string. Unknown residues become X."""
    return "".join(_ONE.get(str(r), "X") for r in seq)


def to_three_letter(seq: str) -> np.ndarray:
    """One-letter string -> array of three-letter codes."""
    return np.array([_THREE.get(c.upper(), "UNK") for c in seq], dtype="<U3")


def write_backbone_pdb(request: BackboneDesign, path: Path) -> None:
    """Write ``request`` as a minimal PDB that ProteinMPNN can read.

    Only the five design atoms are emitted, for every residue -- framework
    included. ProteinMPNN uses N/CA/C/O (and derives CB itself), so the extra
    column is harmless, and keeping the array rectangular means this function
    has no special case for designed vs fixed positions.
    """
    coords = np.asarray(request.coords, dtype=float)
    native = (request.native_sequence if request.native_sequence is not None
              else np.array(["GLY"] * len(coords)))
    resnum = (request.residue_index if request.residue_index is not None
              else np.arange(1, len(coords) + 1))
    lines, serial = [], 1
    for i in range(len(coords)):
        for j, atom in enumerate(DESIGN_ATOMS):
            x, y, z = coords[i, j]
            lines.append(
                f"ATOM  {serial:>5d} {atom:<4s}{str(native[i]):>3s} "
                f"{str(request.chain_id[i])[:1]}{int(resnum[i]):>4d}    "
                f"{x:>8.3f}{y:>8.3f}{z:>8.3f}  1.00  0.00"
            )
            serial += 1
    lines.append("END")
    path.write_text("\n".join(lines) + "\n")


class ProteinMPNNDesigner:
    """Shell out to ProteinMPNN's ``protein_mpnn_run.py``."""

    name = "proteinmpnn"

    def __init__(
        self,
        script: str = "protein_mpnn_run.py",
        python: str = "python",
        temperature: float = 0.1,
        seed: int = 0,
        extra_args: Sequence[str] = (),
        timeout_s: int = 900,
    ) -> None:
        self.script = script
        self.python = python
        self.temperature = temperature
        self.seed = seed
        self.extra_args = list(extra_args)
        self.timeout_s = timeout_s

    def available(self) -> tuple[bool, str]:
        """Can this actually run? Returns ``(ok, explanation)``.

        A pipeline should call this up front. Discovering a missing
        ProteinMPNN after stage 1 has spent GPU hours producing backbones is
        a bad way to find out.
        """
        if Path(self.script).is_file():
            return True, f"found {self.script}"
        if shutil.which(self.script):
            return True, f"found {self.script} on PATH"
        return False, (
            f"{self.script!r} not found. Point --mpnn-script at a "
            f"ProteinMPNN checkout, or use the 'native' designer for a "
            f"plumbing test."
        )

    def design(self, request: BackboneDesign, *,
               num_sequences: int = 1) -> Sequence[SequenceResult]:
        ok, why = self.available()
        if not ok:
            raise RuntimeError(why)

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            pdb = tmp / "backbone.pdb"
            out = tmp / "out"
            out.mkdir()
            write_backbone_pdb(request, pdb)

            cmd = [
                self.python, str(self.script),
                "--pdb_path", str(pdb),
                "--out_folder", str(out),
                "--num_seq_per_target", str(num_sequences),
                "--sampling_temp", str(self.temperature),
                "--seed", str(self.seed),
                *self._fixed_position_args(request, tmp),
                *self.extra_args,
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True,
                                  timeout=self.timeout_s)
            if proc.returncode != 0:
                raise RuntimeError(
                    f"ProteinMPNN exited {proc.returncode}\n"
                    f"cmd: {' '.join(cmd)}\n{proc.stderr[-2000:]}")
            return self._parse(out, request, num_sequences)

    def _fixed_position_args(self, request: BackboneDesign,
                             tmp: Path) -> list[str]:
        """Tell ProteinMPNN which positions it may NOT change.

        ProteinMPNN's own flag is a JSON of positions to keep fixed, indexed
        per chain from 1. Built from ``design_mask`` so there is exactly one
        source of truth for which positions are free.
        """
        import json

        fixed: dict[str, list[int]] = {}
        mask = np.asarray(request.design_mask, dtype=bool)
        chains = np.asarray(request.chain_id)
        for chain in dict.fromkeys(chains.tolist()):
            sel = chains == chain
            # 1-based index within this chain
            within = np.flatnonzero(~mask[sel]) + 1
            if within.size:
                fixed[str(chain)] = within.tolist()
        if not fixed:
            return []
        path = tmp / "fixed.json"
        path.write_text(json.dumps({"backbone": fixed}))
        return ["--fixed_positions_jsonl", str(path)]

    def _parse(self, out: Path, request: BackboneDesign,
               want: int) -> list[SequenceResult]:
        """Read ProteinMPNN's FASTA output.

        Format is alternating header/sequence lines; the first record echoes
        the input and is skipped. Headers carry ``score=...``; a missing
        score becomes NaN rather than a crash, since the sequence is still
        usable and the score is only used for ranking.
        """
        fastas = sorted((out / "seqs").glob("*.fa")) if (out / "seqs").is_dir() \
            else sorted(out.glob("**/*.fa"))
        if not fastas:
            raise RuntimeError(f"ProteinMPNN produced no FASTA under {out}")

        records: list[tuple[str, str]] = []
        for fa in fastas:
            header = None
            for line in fa.read_text().splitlines():
                if line.startswith(">"):
                    header = line
                elif line.strip() and header is not None:
                    records.append((header, line.strip()))
                    header = None

        results = []
        for header, seq in records[1:]:          # [0] echoes the input
            # chains are joined with '/' in the FASTA
            flat = seq.replace("/", "")
            three = to_three_letter(flat)
            if len(three) != len(request.coords):
                raise RuntimeError(
                    f"ProteinMPNN returned {len(three)} residues for a "
                    f"{len(request.coords)}-residue backbone; chain "
                    f"splitting may have gone wrong")
            score = float("nan")
            for part in header.lstrip(">").split(","):
                if "score=" in part:
                    try:
                        score = float(part.split("score=")[1].strip())
                    except ValueError:
                        pass
            res = SequenceResult(sequence=three, score=score,
                                 metadata={"designer": self.name,
                                           "header": header})
            res.validate(request)
            results.append(res)
            if len(results) >= want:
                break
        if not results:
            raise RuntimeError("ProteinMPNN output contained no sequences")
        return results
