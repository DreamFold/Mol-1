"""Carrying the native residue identity from CIF to loss target.

Data prep rewrites a CDR residue to UNK, which is the point -- but it also
destroys the thing the sequence head must predict. The codebook used to keep
it in the parked atoms; without one, it needs an explicit channel. These
tests cover that channel end to end, because every link in it fails silently:
a missing sidecar, a chain-id mismatch, or a cropping misalignment all yield
"nothing was designed" rather than an error.
"""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from mol.design import native_sequence as ns
from mol.design.residue import STANDARD_AA


class _FakeArray:
    """Minimal stand-in for a biotite AtomArray."""

    def __init__(self, chain_id, res_id):
        self.chain_id = np.asarray(chain_id)
        self.res_id = np.asarray(res_id)
        self._ann = {}

    def __len__(self):
        return len(self.chain_id)

    def set_annotation(self, name, value):
        self._ann[name] = np.asarray(value)

    def get_annotation(self, name):
        return self._ann[name]

    def get_annotation_categories(self):
        return list(self._ann)


class TestSidecar(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.cif = self.tmp / "7amr_v1.cif"
        self.cif.write_text("placeholder")

    def test_round_trip(self):
        ns.write_sidecar(self.cif, "7amr_v1", {"H": {99: "TYR", 100: "GLY"}})
        sc = ns.read_sidecar(self.cif)
        self.assertEqual(ns.coverage(sc), 2)
        self.assertEqual(sc["designed"]["H"]["99"], "TYR")

    def test_keys_are_strings_on_both_sides(self):
        # JSON object keys are strings. Writing int keys and reading them back
        # as ints gives an empty lookup that raises nothing.
        ns.write_sidecar(self.cif, "x", {"H": {7: "ALA"}})
        raw = json.loads(self.cif.with_name("7amr_v1.native.json").read_text())
        self.assertIn("7", raw["designed"]["H"])

    def test_absent_sidecar_is_none_not_an_error(self):
        # Every non-design dataset goes down this path.
        self.assertIsNone(ns.read_sidecar(self.tmp / "nothing.cif"))

    def test_path_derivation(self):
        self.assertEqual(ns.sidecar_path("/a/b/1abc.cif").name,
                         "1abc" + ns.SIDECAR_SUFFIX)


class TestAnnotation(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.cif = self.tmp / "s.cif"
        self.cif.write_text("x")
        # 3 residues x 2 atoms, chain H, res_ids 10/11/12
        self.arr = _FakeArray(["H"] * 6, [10, 10, 11, 11, 12, 12])

    def test_annotates_only_the_designed_positions(self):
        ns.write_sidecar(self.cif, "s", {"H": {11: "TRP"}})
        n = ns.attach_native_annotation(self.arr, self.cif)
        self.assertEqual(n, 2)
        got = list(self.arr.get_annotation(ns.NATIVE_ANNOTATION))
        self.assertEqual(got, ["", "", "TRP", "TRP", "", ""])

    def test_no_sidecar_leaves_the_array_untouched(self):
        self.assertEqual(ns.attach_native_annotation(self.arr, self.cif), 0)
        self.assertNotIn(ns.NATIVE_ANNOTATION,
                         self.arr.get_annotation_categories())

    def test_a_chain_id_mismatch_annotates_nothing(self):
        # The quiet failure: the sidecar says chain "A", the structure uses
        # "H", and the result is a run where nothing is ever designed.
        ns.write_sidecar(self.cif, "s", {"A": {11: "TRP"}})
        self.assertEqual(ns.attach_native_annotation(self.arr, self.cif), 0)

    def test_empty_designed_block_is_a_no_op(self):
        ns.write_sidecar(self.cif, "s", {})
        self.assertEqual(ns.attach_native_annotation(self.arr, self.cif), 0)


class TestRestypeClone(unittest.TestCase):
    def _centres(self, natives):
        a = _FakeArray(["H"] * len(natives), list(range(len(natives))))
        a.set_annotation(ns.NATIVE_ANNOTATION, natives)
        return a

    def test_maps_names_to_class_indices(self):
        out = ns.restype_clone_from_centre_atoms(
            self._centres(["", "TRP", "ALA", ""]))
        self.assertEqual(out.tolist(),
                         [ns.IGNORE_INDEX, STANDARD_AA.index("TRP"),
                          STANDARD_AA.index("ALA"), ns.IGNORE_INDEX])

    def test_dtype_is_long_for_cross_entropy(self):
        out = ns.restype_clone_from_centre_atoms(self._centres(["TRP"]))
        self.assertEqual(out.dtype, torch.long)

    def test_no_annotation_returns_none_not_all_ignore(self):
        # None makes the feature key absent, which is what lets the loss
        # distinguish "folding batch" from "data prep forgot to record this".
        a = _FakeArray(["H"], [1])
        self.assertIsNone(ns.restype_clone_from_centre_atoms(a))

    def test_unknown_residue_names_are_ignored_not_guessed(self):
        out = ns.restype_clone_from_centre_atoms(self._centres(["SEP", "UNK"]))
        self.assertEqual(out.tolist(), [ns.IGNORE_INDEX, ns.IGNORE_INDEX])

    def test_feeds_the_loss(self):
        from mol.design.sequence_head import sequence_loss
        clone = ns.restype_clone_from_centre_atoms(
            self._centres(["", "TRP", "ALA", ""]))
        mask = clone >= 0
        loss, m = sequence_loss(torch.zeros(1, 4, 20), clone, mask)
        self.assertAlmostEqual(float(loss), 2.9957, places=3)
        self.assertEqual(float(m["n_residues"]), 2.0)


if __name__ == "__main__":
    unittest.main()
