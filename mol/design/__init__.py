"""Two-stage CDR design on top of Mol-1.

Stage 1  diffuse a backbone at the designed positions -- :mod:`.residue`
Stage 2  read a sequence off that backbone     -- :mod:`.sequence`

See ``docs/mol1_gen_plan.md`` for why it is split this way.
"""

from .mask import infer_design_mask
from .sequence_head import SequenceHead, sequence_loss
from .residue import (
    BACKBONE_ATOMS, DESIGN_ATOMS, DESIGN_RESIDUE, N_DESIGN_ATOMS,
    OPTIONAL_TRAILING_ATOMS, PREPARED_ATOMS,
    STANDARD_AA, assert_uniform, design_atom_names, shared_prefix,
    strip_to_design_layout,
)

__all__ = [
    "SequenceHead", "infer_design_mask", "sequence_loss",
    "BACKBONE_ATOMS", "DESIGN_ATOMS", "DESIGN_RESIDUE", "N_DESIGN_ATOMS",
    "OPTIONAL_TRAILING_ATOMS", "PREPARED_ATOMS",
    "STANDARD_AA", "assert_uniform", "design_atom_names", "shared_prefix",
    "strip_to_design_layout",
]
