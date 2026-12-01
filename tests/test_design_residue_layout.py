"""The designed-residue layout, and the invariant it exists to protect.

The single property that matters: every designed position has the SAME atom
count. Atom count is what leaks identity -- 14 atoms can only be tryptophan --
and uniformity is what closes that, whatever the number happens to be.
"""

import unittest

import numpy as np

from mol.data.constants import RES_ATOMS_DICT
from mol.design import residue as dr


class TestLayout(unittest.TestCase):
    def test_backbone_is_shared_by_every_amino_acid(self):
        # The premise of the whole approach: these four say nothing about
        # identity, so they can be diffused without knowing the residue.
        for res in dr.STANDARD_AA:
            names = set(RES_ATOMS_DICT[res])
            for atom in dr.BACKBONE_ATOMS:
                self.assertIn(atom, names, f"{res} lacks {atom}")

    def test_shared_prefix_derived_from_the_table_is_the_backbone(self):
        # Derived, not hardcoded: if Mol-1's inventory changes this is the
        # test that notices. GLY is the binding constraint at 4 atoms.
        self.assertEqual(dr.shared_prefix(RES_ATOMS_DICT), dr.BACKBONE_ATOMS)

    def test_prepared_layout_is_backbone_plus_cb(self):
        # What data prep writes. CB is included for the distogram gate
        # (parser.py keys on CB, with CA special-cased for GLY only) and
        # because ProteinMPNN wants it.
        self.assertEqual(dr.PREPARED_ATOMS, dr.BACKBONE_ATOMS + ("CB",))
        self.assertEqual(len(dr.PREPARED_ATOMS), 5)

    def test_featurized_layout_matches_mol1s_own_unk_component(self):
        # NOT a free choice: the parser rebuilds the residue from the CCD
        # definition of UNK, so whatever that holds is what arrives. Asserting
        # against the table rather than a literal means a change upstream
        # fails here instead of silently at training time.
        native = [a for a in RES_ATOMS_DICT["UNK"] if a not in dr.EXCLUDED_ATOMS]
        self.assertEqual(sorted(dr.DESIGN_ATOMS), sorted(native))
        self.assertEqual(dr.N_DESIGN_ATOMS, 6)

    def test_prepared_is_a_prefix_of_featurized(self):
        # The parser only APPENDS. If it ever reordered, every slot index in
        # mol/design/geometry.py (IDX_CB = 4) would silently point elsewhere.
        self.assertEqual(dr.DESIGN_ATOMS[:len(dr.PREPARED_ATOMS)],
                         dr.PREPARED_ATOMS)

    def test_cb_slot_index_is_what_geometry_assumes(self):
        from mol.design.geometry import IDX_CB
        self.assertEqual(dr.DESIGN_ATOMS[IDX_CB], "CB")

    def test_cb_exists_in_19_of_20_residues(self):
        have = [r for r in dr.STANDARD_AA if "CB" in RES_ATOMS_DICT[r]]
        self.assertEqual(len(have), 19)
        self.assertNotIn("GLY", have)

    def test_oxt_is_excluded(self):
        # OXT is C-terminal only; keeping it would make the last designed
        # residue a different size from the rest.
        self.assertIn("OXT", dr.EXCLUDED_ATOMS)
        self.assertNotIn("OXT", dr.DESIGN_ATOMS)

    def test_layout_is_a_prefix_of_every_non_gly_residue(self):
        # So a native residue can be truncated into the layout without
        # reordering -- strip_to_design_layout never has to permute.
        for res in dr.STANDARD_AA:
            if res == "GLY":
                continue
            order = [n for n, _ in sorted(RES_ATOMS_DICT[res].items(),
                                          key=lambda kv: kv[1])
                     if n not in dr.EXCLUDED_ATOMS]
            self.assertEqual(tuple(order[:5]), dr.PREPARED_ATOMS, res)


class TestUniformityGuard(unittest.TestCase):
    def test_featurized_counts_pass(self):
        dr.assert_uniform([dr.N_DESIGN_ATOMS] * 7)

    def test_prepared_counts_pass_at_their_own_stage(self):
        dr.assert_uniform([len(dr.PREPARED_ATOMS)] * 7, stage="prepared")

    def test_checking_the_wrong_stage_rejects_correct_data(self):
        # Why `stage` exists at all. Both of these are valid data.
        with self.assertRaises(ValueError):
            dr.assert_uniform([len(dr.PREPARED_ATOMS)] * 3)        # prep output
        with self.assertRaises(ValueError):
            dr.assert_uniform([dr.N_DESIGN_ATOMS] * 3, stage="prepared")

    def test_a_c_terminal_oxt_is_tolerated(self):
        # One residue in ~26,000 of design_data_v3. Both extra atoms are
        # unresolved and the chain already reveals which end it is.
        dr.assert_uniform([dr.N_DESIGN_ATOMS, dr.N_DESIGN_ATOMS + 1])

    def test_the_old_14_slot_layout_is_still_rejected(self):
        # The mixed-layout hazard: codebook output alongside new output.
        with self.assertRaises(ValueError) as ctx:
            dr.assert_uniform([6, 6, 14, 6])
        self.assertIn("14", str(ctx.exception))

    def test_two_extra_atoms_is_too_many(self):
        with self.assertRaises(ValueError):
            dr.assert_uniform([dr.N_DESIGN_ATOMS + 2])

    def test_the_error_says_why_it_matters(self):
        with self.assertRaises(ValueError) as ctx:
            dr.assert_uniform([4])
        self.assertIn("which residue", str(ctx.exception))


class TestStripToLayout(unittest.TestCase):
    def test_reorders_into_layout_order(self):
        # Note CA and C are different atoms -- the alpha carbon and the
        # backbone carbonyl carbon. Both are required.
        names = ["CB", "O", "CA", "N", "CG", "C"]
        idx = dr.strip_to_design_layout(names)
        self.assertEqual([names[i] for i in idx], list(dr.PREPARED_ATOMS))

    def test_a_missing_atom_raises_rather_than_shortening(self):
        # Silently returning 4 atoms would break uniformity, which is the one
        # thing that must never happen quietly.
        with self.assertRaises(KeyError):
            dr.strip_to_design_layout(["N", "CA", "C", "O"])   # no CB

    def test_strip_returns_the_prepared_layout_not_the_featurized_one(self):
        # It runs in data prep, before the parser adds CG; asking for CG here
        # would reject every real residue.
        idx = dr.strip_to_design_layout(["N", "CA", "C", "O", "CB"])
        self.assertEqual(len(idx), len(dr.PREPARED_ATOMS))

    def test_real_residues_strip_cleanly(self):
        for res in dr.STANDARD_AA:
            names = [n for n in RES_ATOMS_DICT[res] if n != "OXT"]
            if "CB" not in names:
                self.assertEqual(res, "GLY")
                continue
            idx = dr.strip_to_design_layout(names)
            self.assertEqual(len(idx), len(dr.PREPARED_ATOMS), res)


if __name__ == "__main__":
    unittest.main()
