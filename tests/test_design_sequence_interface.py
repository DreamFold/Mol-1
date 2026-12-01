"""The stage-2 seam: it must hold any designer, and catch a bad one.

These tests never load a model. The point of the interface is that a
replacement can be written and checked without one -- if a test here needs
ProteinMPNN, the seam has leaked.
"""

import unittest

import numpy as np

from mol.design import residue as dr
from mol.design import sequence as seq
from mol.design.sequence.base import BackboneDesign, SequenceResult


def make_request(n=8, n_design=3, native=True):
    rng = np.random.default_rng(0)
    mask = np.zeros(n, bool)
    mask[2:2 + n_design] = True
    return BackboneDesign(
        coords=rng.normal(size=(n, dr.N_DESIGN_ATOMS, 3)),
        chain_id=np.array(["H"] * n),
        design_mask=mask,
        native_sequence=(np.array(["ALA"] * n) if native else None),
        residue_index=np.arange(1, n + 1),
    )


class _Rewriter:
    """A designer that misbehaves: it changes a fixed position."""
    name = "rewriter"

    def design(self, request, *, num_sequences=1):
        s = np.asarray(request.native_sequence).copy()
        s[0] = "TRP"                       # position 0 is NOT designable
        return [SequenceResult(sequence=s, score=1.0)]


class _Truncator:
    name = "truncator"

    def design(self, request, *, num_sequences=1):
        return [SequenceResult(sequence=np.array(["ALA"]), score=1.0)]


class TestRequestValidation(unittest.TestCase):
    def test_mismatched_lengths_are_rejected(self):
        with self.assertRaises(ValueError):
            BackboneDesign(coords=np.zeros((4, 5, 3)),
                           chain_id=np.array(["H"] * 3),
                           design_mask=np.ones(4, bool))

    def test_empty_design_mask_is_rejected(self):
        # A request that designs nothing is a caller bug, not a no-op: it
        # would burn a designer call and return the input.
        with self.assertRaises(ValueError):
            BackboneDesign(coords=np.zeros((4, 5, 3)),
                           chain_id=np.array(["H"] * 4),
                           design_mask=np.zeros(4, bool))

    def test_wrong_coord_rank_is_rejected(self):
        with self.assertRaises(ValueError):
            BackboneDesign(coords=np.zeros((4, 3)),
                           chain_id=np.array(["H"] * 4),
                           design_mask=np.ones(4, bool))

    def test_n_designed_counts_the_mask(self):
        self.assertEqual(make_request(n=8, n_design=3).n_designed, 3)


class TestResultValidation(unittest.TestCase):
    def test_a_designer_that_rewrites_the_framework_is_caught(self):
        # The dangerous failure: the structure still looks plausible and is
        # no longer the molecule that was asked for.
        req = make_request()
        res = _Rewriter().design(req)[0]
        with self.assertRaises(ValueError) as ctx:
            res.validate(req)
        self.assertIn("fixed position", str(ctx.exception))

    def test_a_designer_that_returns_the_wrong_length_is_caught(self):
        req = make_request()
        with self.assertRaises(ValueError):
            _Truncator().design(req)[0].validate(req)

    def test_designed_sequence_extracts_only_the_free_positions(self):
        req = make_request(n=8, n_design=3)
        res = SequenceResult(sequence=np.array(["ALA"] * 8), score=0.0)
        self.assertEqual(len(res.designed_sequence(req)), 3)


class TestRegistry(unittest.TestCase):
    def test_builtins_are_registered(self):
        self.assertIn("native", seq.available())
        self.assertIn("proteinmpnn", seq.available())

    def test_unknown_name_lists_what_is_available(self):
        with self.assertRaises(ValueError) as ctx:
            seq.build("does-not-exist")
        self.assertIn("native", str(ctx.exception))

    def test_a_third_party_designer_slots_in(self):
        # The whole point: adding a designer is a register() call, and the
        # protocol is satisfied structurally with no inheritance.
        from mol.design.sequence.base import SequenceDesigner

        class Mine:
            name = "mine"
            def design(self, request, *, num_sequences=1):
                return [SequenceResult(
                    sequence=np.asarray(request.native_sequence).copy(),
                    score=0.0)]

        seq.register("mine", Mine)
        self.addCleanup(seq.registry._REGISTRY.pop, "mine", None)
        built = seq.build("mine")
        self.assertIsInstance(built, SequenceDesigner)
        req = make_request()
        built.design(req)[0].validate(req)

    def test_registering_twice_is_an_error(self):
        with self.assertRaises(ValueError):
            seq.register("native", object)


class TestNativeDesigner(unittest.TestCase):
    """The control arm: a perfect stage 2, for isolating stage 1."""

    def test_echoes_the_native_sequence(self):
        req = make_request()
        out = seq.build("native").design(req, num_sequences=2)
        self.assertEqual(len(out), 2)
        for r in out:
            r.validate(req)
            np.testing.assert_array_equal(r.sequence, req.native_sequence)

    def test_refuses_a_genuine_design_task(self):
        # Without a ground truth it has nothing to echo; failing loudly beats
        # silently returning poly-glycine.
        req = make_request(native=False)
        with self.assertRaises(ValueError):
            seq.build("native").design(req)


class TestProteinMPNNAdapter(unittest.TestCase):
    """Only what can be checked without a ProteinMPNN install."""

    def test_reports_unavailable_with_a_usable_message(self):
        ok, why = seq.build("proteinmpnn").available()
        if not ok:
            self.assertIn("native", why)    # points at the fallback

    def test_design_raises_rather_than_hanging_when_absent(self):
        d = seq.build("proteinmpnn", script="/nonexistent/protein_mpnn_run.py")
        with self.assertRaises(RuntimeError):
            d.design(make_request())

    def test_letter_conversion_round_trips(self):
        from mol.design.sequence.proteinmpnn import to_one_letter, to_three_letter
        three = np.array(list(dr.STANDARD_AA))
        np.testing.assert_array_equal(
            to_three_letter(to_one_letter(three)), three)

    def test_pdb_has_one_line_per_atom_of_every_residue(self):
        import tempfile
        from pathlib import Path
        from mol.design.sequence.proteinmpnn import write_backbone_pdb

        req = make_request(n=6)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "bb.pdb"
            write_backbone_pdb(req, p)
            atoms = [l for l in p.read_text().splitlines()
                     if l.startswith("ATOM")]
            self.assertEqual(len(atoms), 6 * dr.N_DESIGN_ATOMS)
            self.assertTrue(atoms[0].startswith("ATOM"))
            # column-sensitive format: the name must be where PDB says
            self.assertIn("N", atoms[0][12:16])


if __name__ == "__main__":
    unittest.main()
