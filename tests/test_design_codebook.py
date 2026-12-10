"""mol.design.codebook -- identity carried by where surplus atoms sit.

The earlier `rilango/sft_bk` port of this scheme failed because it dropped
the native side chain, leaving the N/O parking to carry identity alone. Most
of these tests pin the property that prevents a repeat: the real side-chain
atom count must be recoverable, because it is the PRIMARY signal and the
parking only a tiebreak.
"""

import unittest

import numpy as np
from biotite.structure import AtomArray
from biotite.structure.bonds import BondList

from mol.design import codebook as cb


class TestTable(unittest.TestCase):
    def test_every_standard_residue_has_a_codeword(self):
        self.assertEqual(len(cb.CODEWORD), 20)

    def test_codewords_are_unique(self):
        self.assertEqual(len(set(cb.CODEWORD.values())), len(cb.CODEWORD))

    def test_every_residue_fills_exactly_the_slots(self):
        """`n_real + on_N + on_O == N_SLOTS` is what makes the real
        side-chain count recoverable by subtraction."""
        for res, (on_n, on_o) in cb.CODEWORD.items():
            self.assertEqual(cb.n_real(res) + on_n + on_o, cb.N_SLOTS, res)

    def test_placements_match_the_codeword(self):
        for res, (on_n, on_o) in cb.CODEWORD.items():
            p = cb.placements(res)
            self.assertEqual(len(p), cb.N_SLOTS, res)
            self.assertEqual(p.count("."), cb.n_real(res), res)
            self.assertEqual(p.count("N"), on_n, res)
            self.assertEqual(p.count("O"), on_o, res)

    def test_unk_has_no_codeword(self):
        """Mol-1's UNK has six heavy atoms, not BoltzGen's five, so its
        codeword would be inconsistent. It is the decode failure value."""
        self.assertNotIn("UNK", cb.CODEWORD)

    def test_identity_is_side_chain_size_first(self):
        """The property `sft_bk` destroyed: within a size class the code is a
        1-D split of a KNOWN total, and four classes are unique outright."""
        by_size = {}
        for res in cb.CODEWORD:
            by_size.setdefault(cb.n_real(res), []).append(res)
        unique = [v[0] for v in by_size.values() if len(v) == 1]
        self.assertIn("TRP", unique)
        self.assertIn("GLY", unique)
        self.assertGreaterEqual(len(unique), 4)

    def test_within_a_size_class_the_margin_is_more_than_one(self):
        """Minimum L1 distance 1 pairs exist globally, but only ACROSS size
        classes -- reaching them needs a real side-chain atom misplaced onto
        the backbone, a ~1.5 A error rather than a 0.5 A one."""
        by_size = {}
        for res in cb.CODEWORD:
            by_size.setdefault(cb.n_real(res), []).append(res)
        for size, members in by_size.items():
            for a in members:
                for b in members:
                    if a >= b:
                        continue
                    d = (abs(cb.CODEWORD[a][0] - cb.CODEWORD[b][0])
                         + abs(cb.CODEWORD[a][1] - cb.CODEWORD[b][1]))
                    self.assertGreaterEqual(d, 2, f"{a} vs {b} at size {size}")


def _residue(n_real, spacing=2.0):
    """Synthetic coordinates: 4 backbone atoms then real side-chain atoms,
    all comfortably further apart than the decode threshold."""
    coords = [[0.0, 0.0, 0.0],              # N
              [1.5, 0.0, 0.0],              # CA
              [3.0, 0.0, 0.0],              # C
              [4.5, 0.0, 0.0]]              # O
    for k in range(n_real - 4):
        coords.append([1.5, spacing * (k + 1), 0.0])
    return coords


class TestGather(unittest.TestCase):
    def _names(self, res):
        return list(cb.BACKBONE_4) + [f"X{i}" for i in range(cb.n_real(res) - 4)]

    def test_it_returns_exactly_the_slot_count(self):
        for res in cb.CODEWORD:
            g = cb.gather_indices(list(range(cb.n_real(res))),
                                  self._names(res), res)
            self.assertEqual(len(g), cb.N_SLOTS, res)

    def test_surplus_slots_repeat_the_residues_own_N_and_O(self):
        g = cb.gather_indices(list(range(4)), list(cb.BACKBONE_4), "GLY")
        # GLY is (0, 10): ten slots on O, which is index 3.
        self.assertEqual(list(g[:4]), [0, 1, 2, 3])
        self.assertEqual(list(g[4:]), [3] * 10)

    def test_a_residue_with_no_surplus_is_its_real_atoms(self):
        names = self._names("TRP")
        g = cb.gather_indices(list(range(14)), names, "TRP")
        self.assertEqual(list(g), list(range(14)))

    def test_a_non_standard_residue_is_refused(self):
        with self.assertRaises(KeyError):
            cb.gather_indices([0, 1, 2, 3], list(cb.BACKBONE_4), "UNK")

    def test_a_wrong_atom_count_is_refused_not_padded(self):
        """A residue with unresolved atoms would otherwise encode as a
        different amino acid."""
        with self.assertRaises(ValueError):
            cb.gather_indices([0, 1, 2], ["N", "CA", "C"], "GLY")

    def test_a_non_backbone_first_four_is_refused(self):
        """The decoder slices slots[:4] as the backbone, so the order is
        load-bearing and must not be assumed silently."""
        with self.assertRaises(ValueError):
            cb.gather_indices([0, 1, 2, 3], ["CA", "N", "C", "O"], "GLY")


class TestDecode(unittest.TestCase):
    def _encode(self, res):
        coords = np.array(_residue(cb.n_real(res)), dtype=float)
        names = list(cb.BACKBONE_4) + [f"X{i}" for i in range(cb.n_real(res) - 4)]
        g = cb.gather_indices(list(range(cb.n_real(res))), names, res)
        return coords[g]

    def test_every_residue_round_trips(self):
        for res in cb.CODEWORD:
            got = cb.decode_residue(self._encode(res)[None])[0]
            self.assertEqual(got, res)

    def test_a_real_side_chain_atom_is_never_counted_as_parked(self):
        """The shortest real bond is ~1.53 A against a 0.5 A threshold."""
        coords = self._encode("TRP")          # 14 real atoms, zero parked
        counts = cb.decode_counts(coords[None])[0]
        self.assertEqual(list(counts), [0, 0, 0, 0])

    def test_one_slot_off_decodes_as_the_NEIGHBOURING_residue(self):
        """The real error mode, and it is quiet rather than loud.

        Unparking one of GLY's ten slots gives (0, 9), which is ALA -- the
        decoder reads it as a residue with one more side-chain atom. This is
        the across-size-class sensitivity: it is reached by moving an atom
        ~1.5 A, not by a 0.5 A wobble, but when it happens there is no error,
        only a different amino acid.
        """
        coords = self._encode("GLY").copy()
        coords[-1] = [100.0, 100.0, 100.0]
        self.assertEqual(cb.decode_residue(coords[None])[0], "ALA")

    def test_an_unmatched_count_decodes_to_unk_rather_than_raising(self):
        """(1, 1) is in no codeword, so it must fail soft and keep its row."""
        coords = self._encode("GLY").copy()
        coords[4] = coords[0]                          # one slot on N
        for slot in range(6, cb.N_SLOTS):              # strip all but one O
            coords[slot] = [100.0 + slot, 0.0, 0.0]
        counts = cb.decode_counts(coords[None])[0]
        self.assertEqual((int(counts[0]), int(counts[3])), (1, 1))
        self.assertEqual(cb.decode_residue(coords[None])[0], "UNK")

    def test_a_slot_parked_on_CA_or_C_is_invalid(self):
        """The code only ever parks on N and O, so anything else is a
        malformed prediction and must not be silently reinterpreted."""
        coords = self._encode("GLY").copy()
        coords[-1] = coords[1]                 # park on CA
        self.assertEqual(cb.decode_residue(coords[None])[0], "UNK")

    def test_the_threshold_is_what_decides_parked(self):
        coords = self._encode("GLY").copy()
        inside = cb.DECODE_THRESHOLD - 0.05
        outside = cb.DECODE_THRESHOLD + 0.05
        coords[-1] = coords[3] + np.array([inside, 0.0, 0.0])
        self.assertEqual(cb.decode_residue(coords[None])[0], "GLY")
        # Just outside, the slot stops counting as parked -- (0, 9) is ALA.
        coords[-1] = coords[3] + np.array([outside, 0.0, 0.0])
        self.assertEqual(cb.decode_residue(coords[None])[0], "ALA")

    def test_it_decodes_a_batch(self):
        batch = np.stack([self._encode("GLY"), self._encode("TRP"),
                          self._encode("THR")])
        self.assertEqual(cb.decode_residue(batch), ["GLY", "TRP", "THR"])

    def test_a_wrong_shape_is_refused(self):
        for bad in (np.zeros((14, 3)), np.zeros((2, 13, 3)), np.zeros((2, 14, 2))):
            with self.assertRaises(ValueError):
                cb.decode_counts(bad)


class TestSlotNames(unittest.TestCase):
    def test_names_are_positional_and_type_independent(self):
        """The leak guard: the slot names of a designed GLY and a designed
        TRP must be identical, or the naming reveals the side-chain size."""
        names = cb.slot_names()
        self.assertEqual(len(names), cb.N_SLOTS)
        self.assertEqual(len(set(names)), cb.N_SLOTS)   # still distinguishable
        self.assertEqual(names, cb.slot_names())        # same for every residue

    def test_names_fit_the_four_character_encoding(self):
        for n in cb.slot_names():
            self.assertLessEqual(len(n), 4, n)


class TestNativeNameIsRequired(unittest.TestCase):
    """The blanker renames a designed residue to UNK BEFORE the gather.

    Found end to end: `build_gather` read `cano_seq_resname` off the array,
    the blanker had already written UNK there, every residue raised KeyError
    and was silently left intact. The run still produced designed-looking
    tokens -- they just had their native atom count and no slots -- so
    nothing failed and nothing was encoded. Hence the explicit argument.
    """

    def _array(self, res_name, written_name):
        names = list(cb.BACKBONE_4) + [
            f"S{i}" for i in range(cb.n_real(res_name) - 4)]
        array = AtomArray(len(names))
        array.coord = np.zeros((len(names), 3), dtype=np.float32)
        array.coord[4:, 0] = np.arange(1, len(names) - 3) * 2.0
        array.res_id = np.ones(len(names), dtype=int)
        array.set_annotation("atom_name", np.array(names, dtype="<U4"))
        array.set_annotation("chain_id", np.array(["H"] * len(names), dtype="<U2"))
        array.set_annotation(
            "cano_seq_resname",
            np.array([written_name] * len(names), dtype="<U5"))
        return array

    def test_the_native_name_encodes(self):
        array = self._array("SER", "UNK")
        plan = cb.build_gather(
            array, np.ones(len(array), dtype=bool),
            np.ones(len(array), dtype=bool),
            res_names=np.array(["SER"] * len(array)))
        self.assertEqual(len(plan.gather), cb.N_SLOTS)
        self.assertEqual(plan.undesignable, [])

    def test_the_renamed_array_encodes_NOTHING(self):
        """The bug, pinned: reading the array leaves the residue intact."""
        array = self._array("SER", "UNK")
        plan = cb.build_gather(array, np.ones(len(array), dtype=bool),
                                     np.ones(len(array), dtype=bool))
        self.assertEqual(len(plan.undesignable), 1)
        self.assertFalse(plan.designed.any())
        self.assertEqual(len(plan.gather), len(array))


class TestApplyGather(unittest.TestCase):
    """Biotite refuses a duplicate index outright, so bonds are rebuilt.

    `BondList.__getitem__` raises NotImplementedError on a repeated index,
    which is what the surplus slots are. Dropping bonds instead is not an
    option: `featurizer.py:507` reads them for the token-bond feature, so a
    bond-free array would featurise wrongly rather than fail.
    """

    def _array(self):
        names = list(cb.BACKBONE_4) + ["CB", "OG"]   # SER, 6 atoms
        array = AtomArray(len(names))
        array.coord = np.zeros((len(names), 3), dtype=np.float32)
        array.coord[4:, 0] = [2.0, 4.0]
        array.res_id = np.ones(len(names), dtype=int)
        array.set_annotation("atom_name", np.array(names, dtype="<U4"))
        array.set_annotation("chain_id", np.array(["H"] * len(names), dtype="<U2"))
        array.set_annotation("cano_seq_resname",
                             np.array(["SER"] * len(names), dtype="<U5"))
        array.bonds = BondList(len(names), np.array(
            [[0, 1, 1], [1, 2, 1], [2, 3, 2], [1, 4, 1], [4, 5, 1]],
            dtype=np.uint32))
        return array

    def test_a_duplicate_index_no_longer_raises(self):
        array = self._array()
        plan = cb.build_gather(array, np.ones(len(array), dtype=bool),
                                     np.ones(len(array), dtype=bool))
        out = cb.apply_gather(array, plan.gather)
        self.assertEqual(len(out), cb.N_SLOTS)

    def test_the_parked_slots_carry_the_backbone_coordinate(self):
        array = self._array()
        plan = cb.build_gather(array, np.ones(len(array), dtype=bool),
                                     np.ones(len(array), dtype=bool))
        out = cb.apply_gather(array, plan.gather)
        on_n, on_o = cb.CODEWORD["SER"]
        self.assertEqual((on_n, on_o), (8, 0))
        for slot in range(6, cb.N_SLOTS):
            np.testing.assert_allclose(out.coord[slot], array.coord[0])

    def test_real_atoms_keep_their_bonds_and_parked_slots_have_none(self):
        array = self._array()
        plan = cb.build_gather(array, np.ones(len(array), dtype=bool),
                                     np.ones(len(array), dtype=bool))
        out = cb.apply_gather(array, plan.gather)
        pairs = {tuple(sorted((int(i), int(j))))
                 for i, j, _ in out.bonds.as_array()}
        self.assertEqual(pairs, {(0, 1), (1, 2), (2, 3), (1, 4), (4, 5)})
        for slot in range(6, cb.N_SLOTS):
            self.assertEqual(len(out.bonds.get_bonds(slot)[0]), 0,
                             f"slot {slot} is a fake atom and must bond to nothing")

    def test_an_array_without_bonds_is_still_gathered(self):
        array = self._array()
        array.bonds = None
        plan = cb.build_gather(array, np.ones(len(array), dtype=bool),
                                     np.ones(len(array), dtype=bool))
        out = cb.apply_gather(array, plan.gather)
        self.assertEqual(len(out), cb.N_SLOTS)
        self.assertIsNone(out.bonds)


class TestResPermRebuild(unittest.TestCase):
    """`res_perm` is a residue-LOCAL index map, so a duplicated slot that
    inherits its source's row claims a position the source already holds.
    `atom_permutation.py:177` asserts `perm.max() == N_res_atom - 1`, the
    exception is swallowed, and the label then goes unpermuted for the whole
    crop -- not just the designed residue. Measured on xid 389: 46 dumps in
    43 steps."""

    def _residue(self, res_name, n_perm=1):
        from biotite.structure import BondList, array as bt_array, Atom
        from mol.design.codebook import gather_indices, n_real

        names = ["N", "CA", "C", "O"] + [
            f"X{i}" for i in range(n_real(res_name) - 4)]
        arr = bt_array([
            Atom([float(i), 0.0, 0.0], atom_name=nm, res_name=res_name,
                 res_id=1, chain_id="A", element="C") for i, nm in enumerate(names)])
        arr.set_annotation("res_perm", np.array(
            ["_".join([str(i)] * n_perm) for i in range(len(names))]))
        arr.bonds = BondList(len(arr), np.array([[0, 1, 1]], dtype=np.uint32))
        return arr, gather_indices(list(range(len(names))), names, res_name)

    def _perm(self, out):
        return np.array([[int(j) for j in v.split("_")] for v in out.res_perm])

    def test_the_permutation_assert_now_holds(self):
        for res_name in ("GLY", "SER", "TYR", "TRP"):
            arr, gather = self._residue(res_name)
            perm = self._perm(cb.apply_gather(arr, gather))
            self.assertEqual(perm.max(), cb.N_SLOTS - 1, res_name)

    def test_parked_slots_become_the_identity(self):
        arr, gather = self._residue("SER")
        perm = self._perm(cb.apply_gather(arr, gather))
        real = cb.n_real("SER")
        self.assertEqual(perm[real:, 0].tolist(), list(range(real, cb.N_SLOTS)))

    def test_real_atoms_keep_their_symmetry_rows(self):
        """The alternative -- dropping symmetry for designed residues
        entirely -- is simpler to state but throws away a correction that
        fires on 15.5% of them, the same rate as the rest of the crop."""
        arr, gather = self._residue("TYR", n_perm=2)
        perm = self._perm(cb.apply_gather(arr, gather))
        real = cb.n_real("TYR")
        self.assertEqual(perm.shape[1], 2)
        self.assertEqual(perm[:real, 1].tolist(), list(range(real)))

    def test_the_rows_stay_rectangular(self):
        """`featurizer.py:790` does `np.array(rows)`; a ragged residue
        raises there instead of here."""
        arr, gather = self._residue("GLY", n_perm=3)
        out = cb.apply_gather(arr, gather)
        self.assertEqual(self._perm(out).shape, (cb.N_SLOTS, 3))

    def test_a_wider_index_is_not_truncated(self):
        """The annotation is a fixed-width numpy string: writing "13" into a
        column sized for "5" silently truncates it to "1"."""
        arr, gather = self._residue("GLY")
        perm = self._perm(cb.apply_gather(arr, gather))
        self.assertIn(13, perm[:, 0].tolist())

    def test_non_designed_residues_are_untouched(self):
        arr, _ = self._residue("SER", n_perm=2)
        before = [str(v) for v in arr.res_perm]
        out = cb.apply_gather(arr, np.arange(len(arr)))
        self.assertEqual([str(v) for v in out.res_perm], before)

    def test_a_non_trailing_parked_run_is_refused(self):
        """The kept rows are only valid while the real atoms lead. If that
        ever changes, scrambling a designed label silently is exactly the
        bug this function exists to prevent."""
        arr, _ = self._residue("GLY")
        bad = np.array([0, 0, 1, 2, 3] + [0] * 9)
        with self.assertRaises(ValueError) as caught:
            cb.apply_gather(arr, bad)
        self.assertIn("trailing run", str(caught.exception))


class TestFakeAtomAnnotation(unittest.TestCase):
    """`apply_gather` must mark the parked slots, because `MSELoss` has no
    other way to tell a duplicated backbone coordinate from a real atom --
    and `fake_atom_weight` would otherwise be a silent no-op on exactly the
    atoms it targets."""

    def _residue(self, res_name, with_bonds=True):
        from biotite.structure import BondList, array as bt_array, Atom
        from mol.design.codebook import gather_indices, n_real

        names = ["N", "CA", "C", "O"] + [
            f"X{i}" for i in range(n_real(res_name) - 4)]
        arr = bt_array([
            Atom([float(i), 0.0, 0.0], atom_name=nm, res_name=res_name,
                 res_id=1, chain_id="A", element="C")
            for i, nm in enumerate(names)])
        if with_bonds:
            arr.bonds = BondList(len(arr), np.array([[0, 1, 1]], dtype=np.uint32))
        return arr, gather_indices(list(range(len(names))), names, res_name)

    def test_the_mask_counts_exactly_the_surplus_slots(self):
        for res_name, (on_n, on_o) in cb.CODEWORD.items():
            arr, gather = self._residue(res_name)
            out = cb.apply_gather(arr, gather)
            mask = getattr(out, cb.FAKE_ATOM_ANNOTATION)
            self.assertEqual(len(mask), cb.N_SLOTS, res_name)
            self.assertEqual(int(mask.sum()), on_n + on_o, res_name)

    def test_the_real_atoms_are_never_marked(self):
        for res_name in cb.CODEWORD:
            arr, gather = self._residue(res_name)
            mask = getattr(cb.apply_gather(arr, gather), cb.FAKE_ATOM_ANNOTATION)
            n = cb.n_real(res_name)
            self.assertFalse(mask[:n].any(), res_name)
            self.assertTrue(mask[n:].all(), res_name)

    def test_a_marked_slot_duplicates_a_backbone_coordinate(self):
        for res_name in cb.CODEWORD:
            arr, gather = self._residue(res_name)
            out = cb.apply_gather(arr, gather)
            mask = getattr(out, cb.FAKE_ATOM_ANNOTATION).astype(bool)
            backbone = out.coord[:4]
            for c in out.coord[mask]:
                self.assertTrue(
                    np.isclose(backbone, c).all(axis=1).any(),
                    f"{res_name}: parked slot at {c} is on no backbone atom")

    def test_it_is_set_even_without_bonds(self):
        # `apply_gather` returns early when `bonds is None`. The annotation
        # must be set before that return, or a bondless array reaches the
        # featuriser unmarked.
        arr, gather = self._residue("SER", with_bonds=False)
        out = cb.apply_gather(arr, gather)
        self.assertIn(cb.FAKE_ATOM_ANNOTATION, out.get_annotation_categories())
        self.assertEqual(int(getattr(out, cb.FAKE_ATOM_ANNOTATION).sum()),
                         sum(cb.CODEWORD["SER"]))

    def test_trp_is_marked_empty_not_absent(self):
        # TRP fills all 14 slots with real atoms. The annotation must still
        # exist -- an absent key reads as "no codebook here" downstream.
        arr, gather = self._residue("TRP")
        out = cb.apply_gather(arr, gather)
        self.assertIn(cb.FAKE_ATOM_ANNOTATION, out.get_annotation_categories())
        self.assertEqual(int(getattr(out, cb.FAKE_ATOM_ANNOTATION).sum()), 0)


class TestMaskReference(unittest.TestCase):
    """`ref_pos` at designed slots.

    The property that matters is slot-uniformity, not which value is used.
    Slot 5 is a real `CG` in LEU and a parked fake in GLY, so a reference
    geometry that varies by slot encodes `n_real` -- and `n_real` IS the
    identity the codebook is hiding. An earlier version violated this by
    accident: `unk_reference.get("CB", fallback)` on a dict with no `CB`
    returned the dict's first value, which is `N`, so ten slots were parked
    exactly on top of a real atom.
    """

    UNK = {"N": (1.0, 2.0, 3.0), "CA": (4.0, 5.0, 6.0),
           "C": (7.0, 8.0, 9.0), "O": (10.0, 11.0, 12.0)}

    def _array(self, res_name):
        from biotite.structure import array as bt_array, Atom

        names = ["N", "CA", "C", "O"] + [
            f"X{i}" for i in range(cb.n_real(res_name) - 4)]
        arr = bt_array([
            Atom([float(i), 0.0, 0.0], atom_name=nm, res_name=res_name,
                 res_id=1, chain_id="A", element="C")
            for i, nm in enumerate(names)])
        arr.set_annotation("ref_pos", np.arange(
            len(names) * 3, dtype=np.float32).reshape(-1, 3) + 100.0)
        gather = cb.gather_indices(list(range(len(names))), names, res_name)
        out = cb.apply_gather(arr, gather)
        designed = np.ones(len(out), dtype=bool)
        slot = np.arange(len(out))
        return out, designed, slot

    def test_zero_arm_puts_every_designed_slot_at_the_origin(self):
        out, designed, slot = self._array("SER")
        cb.mask_reference(out, designed, slot, None)
        self.assertTrue(np.array_equal(
            np.asarray(out.ref_pos), np.zeros((cb.N_SLOTS, 3))))

    def test_unk_arm_gives_the_backbone_and_zeroes_the_rest(self):
        out, designed, slot = self._array("SER")
        cb.mask_reference(out, designed, slot, dict(self.UNK))
        ref = np.asarray(out.ref_pos)
        for index, name in enumerate(cb.BACKBONE_4):
            self.assertEqual(tuple(ref[index]), self.UNK[name], name)
        self.assertTrue(np.array_equal(ref[4:], np.zeros((cb.N_SLOTS - 4, 3))))

    def test_no_surplus_slot_lands_on_a_real_atom(self):
        """The regression, and it only has content on the "unk" arm.

        That arm keeps four physically-placed backbone atoms, so a surplus
        slot sharing one of their positions is a false geometric claim --
        exactly what `.get("CB", fallback)` produced, parking ten slots on
        the nitrogen. The zero arm places NOTHING, so every slot coinciding
        with every other is the whole point rather than a defect; asserted
        separately in `test_zero_arm_puts_every_designed_slot_at_the_origin`.
        """
        for res_name in ("GLY", "SER", "TYR"):
            out, designed, slot = self._array(res_name)
            cb.mask_reference(out, designed, slot, dict(self.UNK))
            ref = np.asarray(out.ref_pos)
            for index in range(4, cb.N_SLOTS):
                for backbone in range(4):
                    self.assertFalse(
                        np.array_equal(ref[index], ref[backbone]),
                        f"{res_name}: slot {index} coincides with backbone "
                        f"slot {backbone}")

    def test_the_reference_does_not_depend_on_the_residue(self):
        """Slot-uniformity across residues: TRP has no parked slots and GLY
        has ten, and their `ref_pos` arrays must still be identical. Any
        difference is `n_real` leaking, which is the identity."""
        for arm in (None, dict(self.UNK)):
            seen = []
            for res_name in ("GLY", "SER", "LEU", "TYR", "TRP"):
                out, designed, slot = self._array(res_name)
                cb.mask_reference(out, designed, slot, arm)
                seen.append(np.asarray(out.ref_pos).copy())
            for other in seen[1:]:
                self.assertTrue(np.array_equal(seen[0], other))

    def test_undesignated_atoms_are_untouched(self):
        out, designed, slot = self._array("SER")
        before = np.asarray(out.ref_pos).copy()
        designed[: 3] = False
        cb.mask_reference(out, designed, slot, None)
        ref = np.asarray(out.ref_pos)
        self.assertTrue(np.array_equal(ref[:3], before[:3]))
        self.assertTrue(np.array_equal(ref[3:], np.zeros((cb.N_SLOTS - 3, 3))))

    def test_a_missing_backbone_key_raises_instead_of_defaulting(self):
        """The slip that caused this test to exist was a `dict.get` default.
        A partial dict must be an error, not a quietly-substituted atom."""
        out, designed, slot = self._array("SER")
        with self.assertRaises(KeyError) as ctx:
            cb.mask_reference(out, designed, slot, {"N": (1.0, 2.0, 3.0)})
        self.assertIn("CA", str(ctx.exception))


class TestNothingReachesTheModelThatNamesTheResidue(unittest.TestCase):
    """The masking contract, stated over EVERY per-atom input, not a list.

    `mask_reference` grew one overwrite at a time -- `atom_name`, then
    `element`, then `ref_pos` -- and `ref_charge` was simply never added.
    The CCD gives LYS `NZ`, ARG `NH2` and HIS `ND1` a formal `+1`, and
    those land on slots 8, 10 and 6, so three of the twenty residues were
    literally labelled in the input. It survived review because the
    docstring that cleared charge was measured on the SEQUENCE path, which
    trims to `N CA C O CB` -- neutral in every residue type. The codebook
    keeps the side chain, and the charge lives on the side chain.

    So these tests do not enumerate the four fields that are masked today.
    They enumerate the fields Mol-1's featuriser READS and require
    uniformity across residue types, which is the property that actually
    matters and which a fifth unmasked annotation would also break.
    """

    #: Everything `Featurizer` turns into a per-atom model input
    #: (`mol/data/core/featurizer.py:444-466`). `ref_space_uid` is
    #: deliberately absent: it identifies the residue INSTANCE, is constant
    #: within a residue and varies between them by position in the chain,
    #: never by residue type.
    FEATURISED = ("ref_pos", "ref_mask", "element", "ref_charge", "atom_name")

    #: One per real-charge case plus the extremes of `n_real`: GLY parks ten
    #: slots and TRP parks none.
    RESIDUES = ("GLY", "SER", "LEU", "LYS", "ARG", "HIS", "TYR", "TRP")

    def _designed(self, res_name):
        """One designed residue, built from the REAL CCD so the charges,
        elements and atom names are the ones production actually sees."""
        from biotite.structure import array as bt_array, Atom
        from mol.data.core.ccd import get_component_atom_array

        comp = get_component_atom_array(res_name)
        names = [str(n) for n in comp.atom_name]
        elements = [str(e) for e in comp.element]
        charges = [int(c) for c in comp.charge]
        keep = [i for i, (n, e) in enumerate(zip(names, elements))
                if e != "H" and n not in cb.EXCLUDED_ATOMS]

        arr = bt_array([
            Atom([float(i), 0.0, 0.0], atom_name=names[j], res_name=res_name,
                 res_id=1, chain_id="A", element=elements[j])
            for i, j in enumerate(keep)])
        arr.set_annotation("ref_pos", np.arange(
            len(keep) * 3, dtype=np.float32).reshape(-1, 3) + 100.0)
        arr.set_annotation("ref_charge",
                           np.array([charges[j] for j in keep], dtype=np.int64))
        arr.set_annotation("ref_mask", np.ones(len(keep), dtype=np.int64))

        gather = cb.gather_indices(list(range(len(keep))),
                                   [names[j] for j in keep], res_name)
        out = cb.apply_gather(arr, gather)
        cb.mask_reference(out, np.ones(len(out), dtype=bool),
                          np.arange(len(out)), None)
        return out

    def test_the_fixture_really_does_carry_the_charges(self):
        """Guard the test itself. If the CCD ever stops reporting formal
        charges this class would pass against a mask_reference that does
        nothing, so assert the leak exists BEFORE masking."""
        from biotite.structure import array as bt_array, Atom
        from mol.data.core.ccd import get_component_atom_array

        charged = {}
        for res_name in ("LYS", "ARG", "HIS"):
            comp = get_component_atom_array(res_name)
            names = [str(n) for n in comp.atom_name]
            elements = [str(e) for e in comp.element]
            keep = [i for i, (n, e) in enumerate(zip(names, elements))
                    if e != "H" and n not in cb.EXCLUDED_ATOMS]
            nz = [names[i] for i in keep if int(comp.charge[i]) != 0]
            charged[res_name] = nz
            self.assertTrue(nz, f"{res_name} should carry a formal charge")
        self.assertEqual(charged["LYS"], ["NZ"])

    def test_no_featurised_annotation_varies_with_the_residue(self):
        """THE invariant. Two designed residues of different types must be
        byte-identical in everything the model is shown."""
        masked = {r: self._designed(r) for r in self.RESIDUES}
        first = self.RESIDUES[0]
        for field in self.FEATURISED:
            reference = np.asarray(masked[first].get_annotation(field))
            for other in self.RESIDUES[1:]:
                value = np.asarray(masked[other].get_annotation(field))
                self.assertTrue(
                    np.array_equal(reference, value),
                    f"{field} differs between {first} and {other}:\n"
                    f"  {first}: {reference}\n  {other}: {value}")

    def test_ref_charge_is_zero_on_every_designed_slot(self):
        for res_name in self.RESIDUES:
            charge = np.asarray(self._designed(res_name).ref_charge)
            self.assertEqual(len(charge), cb.N_SLOTS, res_name)
            self.assertTrue((charge == 0).all(),
                            f"{res_name} leaks a charge: {charge}")

    def test_an_undesignated_residue_keeps_its_charge(self):
        """The mask must not reach the framework. A real LYS elsewhere in
        the chain is an INPUT the model is entitled to, and zeroing it would
        quietly change ordinary folding."""
        from biotite.structure import array as bt_array, Atom

        arr = bt_array([
            Atom([float(i), 0.0, 0.0], atom_name=nm, res_name="LYS",
                 res_id=1, chain_id="A", element="C")
            for i, nm in enumerate(["N", "CA", "C", "O", "CB"])])
        arr.set_annotation("ref_charge", np.array([0, 0, 0, 0, 7],
                                                  dtype=np.int64))
        arr.set_annotation("ref_pos", np.zeros((5, 3), dtype=np.float32))
        designed = np.zeros(5, dtype=bool)
        designed[:2] = True
        cb.mask_reference(arr, designed, np.arange(5), None)
        self.assertEqual(int(np.asarray(arr.ref_charge)[4]), 7)

    def test_a_missing_ref_charge_annotation_is_not_an_error(self):
        """Old pickles predate the annotation; masking must skip, not raise."""
        from biotite.structure import array as bt_array, Atom

        arr = bt_array([
            Atom([0.0, 0.0, 0.0], atom_name="N", res_name="GLY",
                 res_id=1, chain_id="A", element="N")])
        self.assertNotIn("ref_charge", arr.get_annotation_categories())
        cb.mask_reference(arr, np.ones(1, dtype=bool), np.zeros(1, dtype=int),
                          None)
        self.assertEqual(str(np.asarray(arr.element)[0]), "C")


if __name__ == "__main__":
    unittest.main()
