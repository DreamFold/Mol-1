"""The identity mechanism, as a swappable component.

Mol-1 has two ways to make a designed residue reveal which amino acid it is,
and they are alternatives rather than complements:

``sequence``
    A classifier inside the diffusion decoder
    (:mod:`mol.design.sequence_head`). The designed residue is trimmed to its
    four backbone atoms, and a cross-entropy term grades the letter. The head
    pools the denoiser's own atom activations to tokens, so the identity
    objective DOES shape the diffusion module -- which is the point, and
    mirrors BoltzGen's ``predict_res_type`` (`encoders.py:724`).

    It read the trunk ``s`` until 2026-12-08, on the theory that identity
    must not be able to move atoms. That separation is what the codebook
    abandons wholesale; this is the middle position, and the
    ``design_sequence = 0`` control is what tells the two apart.

``codebook``
    No classifier (:mod:`mol.design.codebook`). The designed residue keeps its
    native side chain and is padded to 14 slots whose parking spells the
    amino acid, and the existing diffusion loss supervises all of it. Sequence
    and structure become one prediction.

WHY A PROTOCOL AND NOT AN ``if`` AT EACH SITE
---------------------------------------------
The two differ at FOUR seams -- the data layer, the model, the loss, and the
readout -- and a flag tested separately at each is how three of them end up
agreeing and the fourth does not. That failure is silent: the run trains, and
only the recovery metric is quietly measuring nothing. One object implements
all four or none.

CONTRACT
--------
``sequence`` must stay bit-identical to the behaviour that predates this
module. It is the default, and :func:`get` returns it for an absent config.
"""

from __future__ import annotations

from typing import Any, Optional, Protocol, Sequence, runtime_checkable

import numpy as np

__all__ = ["IdentityMechanism", "SequenceHeadMechanism", "CodebookMechanism",
           "MECHANISMS", "get", "resolve_name"]


@runtime_checkable
class IdentityMechanism(Protocol):
    """What a design mechanism must provide at each of the four seams."""

    #: Config value that selects this mechanism.
    name: str

    #: Whether a designed residue keeps its native side chain in the TARGET.
    #: ``sequence`` trims to backbone; ``codebook`` must not, because the real
    #: side-chain atom count is its primary identity signal.
    keeps_side_chain: bool

    def atom_gather(self, *, atom_indices: Sequence[int],
                    atom_names: Sequence[str], res_name: str) -> np.ndarray:
        """Indices of the parent atom array that this residue becomes.

        A plain subset for ``sequence`` (drop the side chain); a subset with
        repeats for ``codebook`` (duplicate N/O into the surplus slots). One
        hook covers both because fancy-indexing an ``AtomArray`` expresses
        dropping and duplicating equally well.
        """

    def build_head(self, configs: Any,
                   c_in: Optional[int] = None) -> Optional[Any]:
        """The ``nn.Module`` this mechanism needs, or ``None``.

        ``c_in`` is the width of whatever the head will read -- the diffusion
        decoder's ``c_atom`` for ``sequence``. Named for the role and not for
        a particular tensor, so moving the head again does not make the
        argument name a lie.
        """

    def decode(self, coords: np.ndarray) -> list[str]:
        """Residue names read back from designed-token coordinates.

        ONLY callable when :attr:`reads_identity_from_coords` is true. Check
        the flag first; ``sequence`` raises, because its identity lives in
        logits and never enters the coordinates at all.
        """

    #: Whether :meth:`decode` is callable. Every caller must test this before
    #: calling it -- see :func:`mol.design.readout.maybe_codebook_recovery`,
    #: which is the only caller and exists to keep that test in one place.
    reads_identity_from_coords: bool


class SequenceHeadMechanism:
    """Today's behaviour: trim to backbone, grade the letter with a head."""

    name = "sequence"
    keeps_side_chain = False
    reads_identity_from_coords = False

    def atom_gather(self, *, atom_indices, atom_names, res_name):
        from mol.design.blank import BACKBONE_ATOMS

        names = [str(n) for n in atom_names]
        return np.array([i for i, n in zip(atom_indices, names)
                         if n in BACKBONE_ATOMS], dtype=int)

    def build_head(self, configs, c_in: Optional[int] = None):
        """The classifier the diffusion decoder reads its atoms into.

        `c_in` must be the decoder's `c_atom`, not `c_s`: the head now pools
        atom activations rather than the trunk, and the two widths differ
        (128 against 384), so a wrong value fails loudly at the first matmul
        instead of training something meaningless.
        """
        from mol.design.sequence_head import SequenceHead

        head_configs = configs.get("design_sequence_head", {})
        if not head_configs or not head_configs.get("enable", False):
            return None
        if c_in is None:
            raise ValueError(
                "build_head needs the width of the representation the head "
                "will read; pass the diffusion decoder's c_atom")
        return SequenceHead(c_in=c_in,
                            dropout=head_configs.get("dropout", 0.0))

    def decode(self, coords):
        raise NotImplementedError(
            "the sequence head carries identity in logits, not coordinates; "
            "read it from the head's output instead")


class CodebookMechanism:
    """Keep the native side chain, pad to 14, park the surplus on N/O."""

    name = "codebook"
    keeps_side_chain = True
    reads_identity_from_coords = True

    def atom_gather(self, *, atom_indices, atom_names, res_name):
        from mol.design.codebook import gather_indices

        return gather_indices(atom_indices=atom_indices,
                              atom_names=atom_names, res_name=res_name)

    def build_head(self, configs, c_in: Optional[int] = None):
        # Nothing to build. The diffusion module already predicts every atom
        # position, and that is the whole mechanism -- adding a head here
        # would reintroduce the second currency this mechanism exists to avoid.
        return None

    def decode(self, coords):
        from mol.design.codebook import decode_residue

        return decode_residue(coords)


MECHANISMS: dict[str, IdentityMechanism] = {
    s.name: s for s in (SequenceHeadMechanism(), CodebookMechanism())
}


def resolve_name(design_configs: Any) -> str:
    """The configured mechanism name, defaulting to ``sequence``.

    Absent config means the behaviour that predates this module, so an old
    spec keeps running unchanged.
    """
    if design_configs is None:
        return SequenceHeadMechanism.name
    getter = getattr(design_configs, "get", None)
    value = (getter("identity", None) if callable(getter)
             else getattr(design_configs, "identity", None))
    return str(value) if value else SequenceHeadMechanism.name


def get(design_configs: Any = None) -> IdentityMechanism:
    """The mechanism a config selects.

    Raises on an unknown name rather than falling back: silently training the
    default when the spec asked for the codebook would produce a run whose
    recorded config does not describe it.
    """
    name = resolve_name(design_configs)
    if name not in MECHANISMS:
        raise ValueError(
            f"unknown design.identity {name!r}; choose one of "
            f"{sorted(MECHANISMS)}")
    return MECHANISMS[name]
