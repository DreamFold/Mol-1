"""A designer that returns the native sequence unchanged.

Not a toy. It is the control every design experiment needs: run the whole
two-stage pipeline with this in slot 2 and whatever the downstream metrics
report is the score of a *perfect* sequence designer on the backbone stage 1
produced. Any real designer that scores worse is losing something to stage 2;
any pipeline that scores badly even with this is losing it in stage 1.

It is also the fastest possible check that the plumbing is wired correctly,
since it needs no weights, no GPU and no second environment.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from .base import BackboneDesign, SequenceResult


class NativeSequenceDesigner:
    """Echo ``request.native_sequence``. Requires it to be present."""

    name = "native"

    def __init__(self, **_ignored) -> None:
        # Accepts and drops arbitrary kwargs so it is a drop-in substitute in
        # a config that was written for a real designer.
        pass

    def design(self, request: BackboneDesign, *,
               num_sequences: int = 1) -> Sequence[SequenceResult]:
        if request.native_sequence is None:
            raise ValueError(
                "the 'native' designer needs native_sequence; it exists to "
                "upper-bound a pipeline on known structures, so there is "
                "nothing sensible to return on a genuine design task")
        seq = np.asarray(request.native_sequence).copy()
        return [SequenceResult(sequence=seq, score=0.0,
                               metadata={"designer": self.name})
                for _ in range(num_sequences)]
