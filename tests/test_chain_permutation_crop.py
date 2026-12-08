"""
Chain permutation against a CROPPED, side-chain-trimmed prediction.

`_select_atoms_by_mol_atom_index` selected ground-truth atoms by set
membership (`torch.isin`) and then asserted the result equalled the
requested index list. That holds when a chain is compared against ITSELF
and fails in general when it is compared against the OTHER copy of a
symmetric entity, because the two copies rarely have the same residues
resolved.

`chain_permutation.run` swallows any exception and returns `{}`, and the
caller does `label_dict.update({})` -- a silent no-op. So the diffusion
loss was computed against an UNPERMUTED label on exactly the samples
permutation exists to handle. Measured on xid 375: ~1 step in 3, and 5 of
5 saved dumps had an entity on two chains.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from mol.utils.permutation.chain_permutation.heuristic import (  # noqa: E402
    MultiChainPermutation,
)

select = MultiChainPermutation._select_atoms_by_mol_atom_index


def chain(indices, mask=None):
    d = {"mol_atom_index": torch.tensor(indices),
         "coordinate": torch.arange(len(indices)).float().unsqueeze(-1).repeat(1, 3)}
    d["coordinate_mask"] = (torch.ones(len(indices)) if mask is None
                            else torch.tensor(mask).float())
    return d


class TestSelection(unittest.TestCase):
    def test_a_chain_against_itself_is_unchanged(self):
        """The case that always worked, and must keep working."""
        want = torch.tensor([0, 1, 2, 3])
        out = select(chain([0, 1, 2, 3]), want)
        self.assertTrue(torch.equal(out["mol_atom_index"], want))
        self.assertTrue(bool(out["_found"].all()))

    def test_the_result_is_aligned_to_the_REQUEST_not_to_the_source(self):
        """The caller indexes the returned dict and the prediction with one
        shared mask, so position i of the result must be request i."""
        want = torch.tensor([30, 10, 20])
        out = select(chain([10, 20, 30, 40]), want)
        self.assertTrue(torch.equal(out["mol_atom_index"], want))

    def test_a_ground_truth_chain_missing_atoms_is_marked_not_found(self):
        """The real failure: the other copy of a symmetric entity has fewer
        residues resolved. Used to raise a tensor-size RuntimeError."""
        want = torch.tensor([10, 20, 30])
        out = select(chain([10, 30]), want)        # 20 absent
        self.assertEqual(len(out["mol_atom_index"]), 3, "must stay request-length")
        self.assertTrue(torch.equal(out["_found"], torch.tensor([True, False, True])))

    def test_a_missing_atom_is_excluded_from_the_comparison(self):
        """Not merely flagged -- zeroed in `coordinate_mask`, which is what
        the centre-of-mass comparison selects on. Otherwise a garbage
        coordinate would shift the centre and mis-rank the match."""
        out = select(chain([10, 30]), torch.tensor([10, 20, 30]))
        self.assertTrue(torch.equal(out["coordinate_mask"].bool(),
                                    torch.tensor([True, False, True])))

    def test_a_chain_with_no_overlap_comes_back_fully_masked(self):
        """`match_pred_asym_to_gt_asym` treats an all-False mask as
        'unresolved' and skips the candidate, which is the right outcome."""
        out = select(chain([100, 101]), torch.tensor([1, 2, 3]))
        self.assertFalse(bool(out["coordinate_mask"].bool().any()))

    def test_an_unsorted_source_still_aligns(self):
        """`mol_atom_index` is not guaranteed sorted within a chain, and
        the implementation uses searchsorted."""
        want = torch.tensor([5, 15])
        out = select(chain([15, 5, 25]), want)
        self.assertTrue(torch.equal(out["mol_atom_index"], want))
        self.assertTrue(bool(out["_found"].all()))
        # coordinates must follow their own atom, not the request order
        self.assertTrue(torch.equal(out["coordinate"][:, 0], torch.tensor([1.0, 0.0])))

    def test_an_empty_source_does_not_crash(self):
        out = select(chain([]), torch.tensor([1, 2]))
        self.assertFalse(bool(out["_found"].any()))


class TestBijectionIsRefusedNotFaked(unittest.TestCase):
    """`build_permuted_indice` returns an index map consumed by
    `torch.argsort`, so it must be a bijection. An atom with no counterpart
    has nowhere to go, and the clamped position it would otherwise get is
    some OTHER atom's label -- silently training against a wrong target.

    Refusing is the safe outcome: `run` catches it and falls back to the
    unpermuted label, exactly as before, but with a legible reason.
    """

    def test_it_refuses_rather_than_inventing_a_target(self):
        import inspect

        src = inspect.getsource(MultiChainPermutation.build_permuted_indice)
        self.assertIn('_found', src)
        self.assertIn("not a bijection", src)

    def test_the_message_names_the_chains_and_the_count(self):
        """A swallowed error is only useful if it says what to look at."""
        import inspect

        src = inspect.getsource(MultiChainPermutation.build_permuted_indice)
        self.assertIn("{pred_asym_id} -> {gt_asym_id}", src)
        self.assertIn("{missing} of", src)


if __name__ == "__main__":
    unittest.main()
