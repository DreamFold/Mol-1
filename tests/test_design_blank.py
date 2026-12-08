"""mol.design.blank -- erasing CDR loops at load time.

Task 4 of Stage 1. The invariant that matters most is the atom count:
a blanked residue must look exactly like every other blanked residue, because
the number of atoms is itself an identity leak (14 atoms can only be TRP).
"""

import collections
import unittest

import numpy as np
from biotite.structure import AtomArray

from dfutils.sampling import TaskSchedule
from mol.data.constants import STD_RESIDUES
from mol.data.tokenizer import Token, TokenArray
from mol.design.blank import (
    BACKBONE_ATOMS,
    BLANK_RESNAME,
    IGNORE_INDEX,
    blank_sample,
)
from mol.design.cdr import GROUP_ANNOTATION, INSTANCES_KEY

ONLY_DESIGN = TaskSchedule({"loop_design": 1.0})
ONLY_FOLD = TaskSchedule({"full_fold": 1.0})

#: side-chain atoms per residue, so the atom count differs by residue type
SIDE = {"TRP": ["CB", "CG", "CD1", "CD2"], "TYR": ["CB", "CG"],
        "GLY": [], "ALA": ["CB"], "SER": ["CB", "OG"]}


def make_system(residues, instances, chain_x=None, entities=None):
    """residues = [(chain, seq_id, res_name, cdr_group), ...] -> bioassembly dict.

    `chain_x` places a chain along x, in angstrom: context is decided by
    geometry at load time now, so a test that cares about it has to say
    where its chains are. Default 0 puts everything on top of everything.
    """
    rows = []
    for chain, seq, name, group in residues:
        for atom in list(BACKBONE_ATOMS) + SIDE.get(name, []):
            rows.append((chain, str(seq), name, atom, group))
    n = len(rows)
    array = AtomArray(n)
    array.coord = np.zeros((n, 3), dtype=np.float32)
    if chain_x:
        array.coord[:, 0] = [float(chain_x.get(r[0], 0.0)) for r in rows]
    array.set_annotation("label_asym_id", np.array([r[0] for r in rows], dtype="<U4"))
    # chain_id is what the design module keys on: unique per physical
    # chain, where label_asym_id is shared by symmetry copies.
    array.set_annotation("chain_id", np.array([r[0] for r in rows], dtype="<U6"))
    array.set_annotation("label_seq_id", np.array([r[1] for r in rows], dtype="<U4"))
    # res_id, which biotite's `get_residue_starts` segments on. Without it
    # every atom carries res_id -1 and two adjacent residues of the SAME name
    # merge into one -- so a fixture that omits it passes or fails by accident
    # of which residue names happen to sit next to each other.
    array.res_id = np.array([int(r[1]) if str(r[1]).isdigit() else -1
                             for r in rows], dtype=int)
    for field in ("res_name", "cano_seq_resname"):
        array.set_annotation(field, np.array([r[2] for r in rows], dtype="<U5"))
    array.set_annotation("atom_name", np.array([r[3] for r in rows], dtype="<U5"))
    array.set_annotation(GROUP_ANNOTATION, np.array([r[4] for r in rows], dtype=np.int8))
    array.set_annotation("distogram_rep_atom_mask",
                         np.array([1 if r[3] == "CB" else 0 for r in rows], dtype=np.int8))
    array.set_annotation("is_ligand", np.zeros(n, dtype=bool))
    array.set_annotation("is_resolved", np.ones(n, dtype=bool))
    # ref_pos is the CCD ideal conformer of the TRUE residue, which is a
    # perfect codebook for identity -- give each residue type a distinct
    # one so a test can tell whether blanking erased it.
    offset = {name: float(i + 1) for i, name in enumerate(sorted(SIDE))}
    array.set_annotation("ref_pos", np.array(
        [[offset.get(r[2], 0.0), 0.0, 0.0] for r in rows], dtype=np.float32))
    array.set_annotation("label_entity_id", np.array(
        [(entities or {}).get(r[0], r[0]) for r in rows], dtype="<U4"))

    tokens, cursor = [], 0
    for chain, seq, name, group in residues:
        size = len(BACKBONE_ATOMS) + len(SIDE.get(name, []))
        token = Token(STD_RESIDUES.get(name, 20))
        token.atom_indices = list(range(cursor, cursor + size))
        token.atom_names = list(BACKBONE_ATOMS) + SIDE.get(name, [])
        token.centre_atom_index = cursor + 1          # CA
        tokens.append(token)
        cursor += size
    return {"atom_array": array, "token_array": TokenArray(tokens),
            INSTANCES_KEY: instances}


def one_fab():
    return make_system(
        [("H", 26, "TRP", 1), ("H", 27, "GLY", 1), ("H", 28, "TYR", 1),
         ("H", 50, "SER", 2), ("H", 99, "ALA", 3),
         ("H", 10, "TYR", 0),                      # framework
         ("A", 5, "SER", 0), ("A", 6, "ALA", 0)],  # antigen
        [{"antibody": ["H"], "antigen": ["A"]}])


def rng(seed=0):
    return np.random.default_rng(seed)


class TestAtomCountInvariant(unittest.TestCase):
    """A varying atom count is exactly what would leak identity."""

    def test_every_blanked_residue_has_the_same_atom_count(self):
        d = one_fab()
        r = blank_sample(d, rng(), ONLY_DESIGN, loop_design_rate=1.0, mask_full_prob=1.0)
        blanked = [t for t, m in zip(d["token_array"], r.design_mask) if m]
        self.assertGreater(len(blanked), 1)
        self.assertEqual({len(t.atom_indices) for t in blanked},
                         {len(BACKBONE_ATOMS)})

    def test_TRP_and_GLY_end_up_indistinguishable(self):
        # TRP has the most side-chain atoms and GLY has none. If the count
        # survived blanking, a 4-atom blank would simply mean "glycine".
        d = one_fab()
        r = blank_sample(d, rng(), ONLY_DESIGN, loop_design_rate=1.0, mask_full_prob=1.0)
        by_name = {}
        for token, blank in zip(d["token_array"], r.design_mask):
            if blank:
                by_name.setdefault(tuple(token.atom_names), 0)
                by_name[tuple(token.atom_names)] += 1
        self.assertEqual(list(by_name), [tuple(BACKBONE_ATOMS)])

    def test_the_fifth_atom_is_not_CB_because_GLY_would_get_OXT(self):
        # The reason the layout is four atoms and not five.
        from mol.data.constants import RES_ATOMS_DICT
        self.assertEqual(list(RES_ATOMS_DICT["GLY"])[4], "OXT")
        self.assertEqual(list(RES_ATOMS_DICT["TYR"])[4], "CB")
        self.assertNotIn("CB", BACKBONE_ATOMS)


class TestBlanking(unittest.TestCase):
    def test_blanked_residues_are_renamed_in_both_name_fields(self):
        # The featuriser reads cano_seq_resname for restype and res_name at
        # three further places; leaving either would leak the identity.
        d = one_fab()
        r = blank_sample(d, rng(), ONLY_DESIGN, loop_design_rate=1.0, mask_full_prob=1.0)
        array = d["atom_array"]
        centres = [t.centre_atom_index for t, m in zip(d["token_array"], r.design_mask) if m]
        for field in ("res_name", "cano_seq_resname"):
            values = np.asarray(array.get_annotation(field)).astype(str)
            self.assertEqual(set(values[centres]), {BLANK_RESNAME})

    def test_restype_clone_holds_the_erased_identity(self):
        d = one_fab()
        r = blank_sample(d, rng(), ONLY_DESIGN, loop_design_rate=1.0, mask_full_prob=1.0)
        recovered = {int(v) for v in r.restype_clone[r.design_mask]}
        self.assertTrue(recovered <= set(range(20)))
        self.assertIn(STD_RESIDUES["TRP"], recovered)

    def test_unblanked_positions_carry_the_ignore_index(self):
        d = one_fab()
        r = blank_sample(d, rng(), ONLY_DESIGN, loop_design_rate=1.0, mask_full_prob=1.0)
        self.assertTrue((r.restype_clone[~r.design_mask] == IGNORE_INDEX).all())

    def test_framework_and_antigen_are_never_blanked(self):
        d = one_fab()
        r = blank_sample(d, rng(), ONLY_DESIGN, loop_design_rate=1.0, mask_full_prob=1.0)
        chains = np.asarray(d["atom_array"].label_asym_id).astype(str)
        centres = np.array([t.centre_atom_index for t in d["token_array"]])
        groups = np.asarray(d["atom_array"].get_annotation(GROUP_ANNOTATION))[centres]
        self.assertFalse(bool((r.design_mask & (groups == 0)).any()))

    def test_the_distogram_representative_moves_to_CA(self):
        # CB carried it and CB is gone; CA is already the convention for GLY.
        d = one_fab()
        r = blank_sample(d, rng(), ONLY_DESIGN, loop_design_rate=1.0, mask_full_prob=1.0)
        array = d["atom_array"]
        rep = np.asarray(array.distogram_rep_atom_mask).astype(bool)
        names = np.asarray(array.atom_name).astype(str)
        for token, blank in zip(d["token_array"], r.design_mask):
            if blank:
                flagged = [names[i] for i in token.atom_indices if rep[i]]
                self.assertEqual(flagged, ["CA"], f"token flagged {flagged}")

    def test_full_fold_changes_nothing(self):
        before = one_fab()
        n_atoms, n_tokens = len(before["atom_array"]), len(before["token_array"])
        r = blank_sample(before, rng(), ONLY_FOLD)
        self.assertEqual(r.blanked_residues, 0)
        self.assertEqual(len(before["atom_array"]), n_atoms)
        self.assertEqual(len(before["token_array"]), n_tokens)
        self.assertFalse(r.design_mask.any())


class TestTokenRebasing(unittest.TestCase):
    def test_atom_indices_stay_consistent_with_the_trimmed_array(self):
        d = one_fab()
        blank_sample(d, rng(), ONLY_DESIGN, loop_design_rate=1.0, mask_full_prob=1.0)
        array, tokens = d["atom_array"], d["token_array"]
        seen = []
        for token in tokens:
            self.assertEqual(len(token.atom_indices), len(token.atom_names))
            for index, name in zip(token.atom_indices, token.atom_names):
                self.assertEqual(str(array.atom_name[index]), name)
            seen.extend(token.atom_indices)
        self.assertEqual(sorted(seen), list(range(len(array))))

    def test_centre_atom_is_still_CA(self):
        d = one_fab()
        blank_sample(d, rng(), ONLY_DESIGN, loop_design_rate=1.0, mask_full_prob=1.0)
        array = d["atom_array"]
        for token in d["token_array"]:
            self.assertEqual(str(array.atom_name[token.centre_atom_index]), "CA")


class TestDroppingOtherFabs(unittest.TestCase):
    def _two_fabs(self):
        return make_system(
            [("B", 26, "TRP", 1), ("D", 26, "TYR", 4),
             ("C", 26, "SER", 1), ("E", 26, "ALA", 4),
             ("A", 5, "SER", 0)],
            [{"antibody": ["B", "D"], "antigen": ["A"]},
             {"antibody": ["C", "E"], "antigen": ["A"]}])

    def test_the_other_fabs_chains_are_removed(self):
        d = self._two_fabs()
        r = blank_sample(d, rng(), ONLY_DESIGN, instance=0)
        kept = set(np.asarray(d["atom_array"].label_asym_id).astype(str))
        self.assertEqual(r.dropped_chains, ("C", "E"))
        self.assertFalse({"C", "E"} & kept)
        self.assertTrue({"B", "D"} <= kept)

    def test_the_shared_antigen_survives(self):
        # Several Fabs routinely bind one antigen chain; it belongs to all.
        d = self._two_fabs()
        blank_sample(d, rng(), ONLY_DESIGN, instance=1)
        self.assertIn("A", set(np.asarray(d["atom_array"].label_asym_id).astype(str)))

    def test_a_single_fab_structure_drops_nothing(self):
        d = one_fab()
        r = blank_sample(d, rng(), ONLY_DESIGN)
        self.assertEqual(r.dropped_chains, ())


class TestNoAntibody(unittest.TestCase):
    def test_a_structure_with_no_instances_is_left_alone(self):
        d = make_system([("A", 1, "SER", 0), ("A", 2, "ALA", 0)], [])
        n = len(d["atom_array"])
        r = blank_sample(d, rng(), ONLY_DESIGN)
        self.assertEqual(r.mode, "full_fold")
        self.assertEqual(r.blanked_residues, 0)
        self.assertEqual(len(d["atom_array"]), n)
        self.assertFalse(r.design_mask.any())


class TestDeterminism(unittest.TestCase):
    def test_the_same_seed_reproduces_the_same_task(self):
        a = blank_sample(one_fab(), rng(7), ONLY_DESIGN)
        b = blank_sample(one_fab(), rng(7), ONLY_DESIGN)
        self.assertEqual((a.mode, a.instance, a.window), (b.mode, b.instance, b.window))
        np.testing.assert_array_equal(a.design_mask, b.design_mask)

    def test_different_seeds_give_different_windows(self):
        windows = {blank_sample(one_fab(), rng(s), ONLY_DESIGN).window
                   for s in range(40)}
        self.assertGreater(len(windows), 1)


class TestPartialMasking(unittest.TestCase):
    """How MUCH of the chosen loop is blanked, at constant loop length.

    A CDR of length 15 may be asked for 4 residues or for all 15. The loop
    itself is never shortened -- an unmasked CDR residue keeps its name, its
    side chain and its coordinates, and is simply context.
    """

    def _long_cdr(self, length=15):
        return make_system(
            [("H", 26 + i, "TRP" if i % 2 else "SER", 1) for i in range(length)]
            + [("H", 10, "TYR", 0), ("A", 5, "ALA", 0)],
            [{"antibody": ["H"], "antigen": ["A"]}])

    def _window_tokens(self, d):
        array = d["atom_array"]
        groups = np.asarray(array.get_annotation(GROUP_ANNOTATION))
        return [t for t in d["token_array"] if groups[t.centre_atom_index] > 0]

    def test_full_prob_one_blanks_the_whole_window(self):
        d = self._long_cdr()
        r = blank_sample(d, rng(3), ONLY_DESIGN, loop_design_rate=1.0,
                         mask_full_prob=1.0)
        self.assertEqual(r.blanked_of_window, (15, 15))
        self.assertEqual(int(r.design_mask.sum()), 15)

    def test_full_prob_zero_blanks_only_part_of_it(self):
        counts = {blank_sample(self._long_cdr(), rng(s), ONLY_DESIGN,
                               loop_design_rate=1.0, mask_full_prob=0.0,
                               mask_ratio_min=0.15).blanked_of_window[0]
                  for s in range(60)}
        self.assertGreater(len(counts), 3, f"no variety: {sorted(counts)}")
        self.assertLessEqual(max(counts), 15)
        self.assertGreaterEqual(min(counts), 3)   # ceil(0.15 * 15)

    def test_the_cdr_keeps_its_length_whatever_is_masked(self):
        # The point of the whole exercise: masking 4 of 15 must leave 15
        # residues standing, not 4 plus a gap.
        for seed in range(12):
            d = self._long_cdr()
            r = blank_sample(d, rng(seed), ONLY_DESIGN, loop_design_rate=1.0,
                             mask_full_prob=0.0)
            self.assertEqual(len(self._window_tokens(d)), 15,
                             f"seed {seed} changed the loop length")
            self.assertLess(r.blanked_of_window[0], 16)

    def test_unmasked_cdr_residues_keep_their_identity_and_side_chains(self):
        d = self._long_cdr()
        r = blank_sample(d, rng(1), ONLY_DESIGN, loop_design_rate=1.0,
                         mask_full_prob=0.0)
        array = d["atom_array"]
        names = np.asarray(array.get_annotation("cano_seq_resname")).astype(str)
        in_window = [t for t in self._window_tokens(d)
                     if names[t.centre_atom_index] != BLANK_RESNAME]
        self.assertGreater(len(in_window), 0, "nothing was left unmasked")
        for token in in_window:
            self.assertIn(names[token.centre_atom_index], {"TRP", "SER"})
            self.assertGreater(len(token.atom_indices), len(BACKBONE_ATOMS),
                               "an unmasked residue lost its side chain")
        # ... and none of them is in the design mask.
        masked = {t.centre_atom_index
                  for t, m in zip(d["token_array"], r.design_mask) if m}
        self.assertFalse(masked & {t.centre_atom_index for t in in_window})
        self.assertEqual(len(in_window) + len(masked), 15)

    def test_unmasked_cdr_residues_are_not_graded(self):
        # They are context, not blanks. A -100 here is what keeps the loss
        # from rewarding the model for echoing what it was shown.
        d = self._long_cdr()
        r = blank_sample(d, rng(1), ONLY_DESIGN, loop_design_rate=1.0,
                         mask_full_prob=0.0)
        self.assertTrue((r.restype_clone[~r.design_mask] == IGNORE_INDEX).all())
        self.assertEqual(int(r.design_mask.sum()), r.blanked_of_window[0])

    def test_masked_residues_still_have_exactly_the_backbone(self):
        # The atom-count invariant must survive partial masking too.
        for seed in range(8):
            d = self._long_cdr()
            r = blank_sample(d, rng(seed), ONLY_DESIGN, loop_design_rate=1.0,
                             mask_full_prob=0.0)
            sizes = {len(t.atom_indices)
                     for t, m in zip(d["token_array"], r.design_mask) if m}
            self.assertEqual(sizes, {len(BACKBONE_ATOMS)}, f"seed {seed}")

    def test_the_same_seed_masks_the_same_residues(self):
        a = blank_sample(self._long_cdr(), rng(5), ONLY_DESIGN, mask_full_prob=0.0)
        b = blank_sample(self._long_cdr(), rng(5), ONLY_DESIGN, mask_full_prob=0.0)
        np.testing.assert_array_equal(a.design_mask, b.design_mask)


class TestContextChains(unittest.TestCase):
    """Only the design system survives: this Fab, its antigen, its context.

    Context is computed from geometry at load time (not read off the
    record), so these place their chains explicitly.
    """

    def _system(self, g_at=5.0, z_at=60.0):
        return make_system(
            [("H", 26, "TRP", 1), ("A", 5, "SER", 0),
             ("G", 1, "ALA", 0),          # near the site
             ("Z", 1, "ALA", 0)],         # ballast, far away
            [{"antibody": ["H"], "antigen": ["A"]}],
            chain_x={"H": 0.0, "A": 3.0, "G": g_at, "Z": z_at})

    def _chains(self, d):
        return set(np.asarray(d["atom_array"].label_asym_id).astype(str).tolist())

    def test_a_nearby_chain_is_kept(self):
        d = self._system()
        r = blank_sample(d, rng(), ONLY_DESIGN)
        self.assertIn("G", self._chains(d))
        self.assertEqual(r.dropped_chains, ("Z",))

    def test_a_distant_chain_is_dropped(self):
        d = self._system()
        blank_sample(d, rng(), ONLY_DESIGN)
        self.assertNotIn("Z", self._chains(d))

    def test_the_cutoff_is_honoured(self):
        # The knob is a runtime parameter now, so this is a config question
        # rather than a dataset rebuild.
        d = self._system(g_at=60.0)
        blank_sample(d, rng(), ONLY_DESIGN, context_cutoff=200.0)
        self.assertIn("G", self._chains(d))

    def test_the_instances_own_chains_always_survive(self):
        # INVARIANT 2. If the antibody chain went, the drawn window would
        # silently differ from the window the schedule chose.
        d = self._system()
        blank_sample(d, rng(), ONLY_DESIGN)
        self.assertTrue({"H", "A"} <= self._chains(d))

    def test_a_preferred_chain_is_never_dropped(self):
        # A failed crop costs the whole sample, so the row's chains win.
        d = self._system()
        r = blank_sample(d, rng(), ONLY_DESIGN, prefer_chains=("Z",))
        self.assertIn("Z", self._chains(d))
        self.assertNotIn("Z", r.dropped_chains)

    def test_pruning_applies_in_every_mode(self):
        # INVARIANT 3. Chain composition is a property of the system; the
        # schedule decides what is ERASED within it.
        for schedule in (ONLY_FOLD, ONLY_DESIGN):
            d = self._system()
            blank_sample(d, rng(), schedule)
            self.assertNotIn("Z", self._chains(d))


class TestFvTrim(unittest.TestCase):
    """Cropping the antibody to its variable region.

    The constant domain carries no design signal and is about half a Fab.
    Dropping it hands that budget to the antigen -- measured on design_demo,
    102 residues per sample, and the antigen's share of a 384-token crop
    went from a median of 67 tokens to 142.
    """

    #: what the dataset loads once from the numbering table
    SPANS = {"SEQH": (1, 120)}
    SEQS = {"1": "SEQH", "2": "SEQA"}

    def _fab(self):
        residues = ([("H", s, "TRP", 1 if s < 30 else 0) for s in (26, 27, 28)]
                    + [("H", s, "TYR", 0) for s in (150, 151)]      # constant
                    + [("A", 5, "SER", 0)])
        d = make_system(residues, [{"antibody": ["H"], "antigen": ["A"]}],
                        chain_x={"H": 0.0, "A": 3.0},
                        entities={"H": "1", "A": "2"})
        d["sequences"] = dict(self.SEQS)
        return d

    def _seq_ids(self, d, chain="H"):
        array = d["atom_array"]
        ch = np.asarray(array.label_asym_id).astype(str)
        sid = np.asarray(array.label_seq_id).astype(str)
        return sorted({int(x) for x in sid[ch == chain]})

    def test_residues_outside_the_fv_are_dropped(self):
        d = self._fab()
        r = blank_sample(d, rng(), ONLY_DESIGN, loop_design_rate=1.0,
                     fv_spans=self.SPANS, sequences=d["sequences"])
        self.assertEqual(self._seq_ids(d), [26, 27, 28])
        self.assertEqual(r.trimmed_residues, 2)

    def test_the_antigen_is_never_trimmed(self):
        d = self._fab()
        blank_sample(d, rng(), ONLY_DESIGN, loop_design_rate=1.0,
                     fv_spans=self.SPANS, sequences=d["sequences"])
        self.assertEqual(self._seq_ids(d, "A"), [5])

    def test_without_a_numbering_table_the_antibody_is_left_whole(self):
        # No table configured, or a sequence it does not know. A wasteful
        # crop beats a silently truncated antibody, so nothing is guessed.
        d = self._fab()
        r = blank_sample(d, rng(), ONLY_DESIGN, loop_design_rate=1.0,
                         fv_spans=None, sequences=d["sequences"])
        self.assertEqual(self._seq_ids(d), [26, 27, 28, 150, 151])
        self.assertEqual(r.trimmed_residues, 0)

    def test_the_masks_the_cropper_needs_are_emitted(self):
        d = self._fab()
        r = blank_sample(d, rng(), ONLY_DESIGN, loop_design_rate=1.0,
                     fv_spans=self.SPANS, sequences=d["sequences"])
        # keep = the whole surviving antibody; centre = its CDRs only
        self.assertIsNotNone(r.keep_mask)
        self.assertIsNotNone(r.centre_mask)
        self.assertTrue((r.centre_mask <= r.keep_mask).all(),
                        "a centre token must also be kept")
        self.assertGreaterEqual(int(r.keep_mask.sum()), int(r.centre_mask.sum()))

    def test_the_blanked_loops_are_inside_the_kept_set(self):
        # Otherwise banking the keep set would not protect them.
        d = self._fab()
        r = blank_sample(d, rng(), ONLY_DESIGN, loop_design_rate=1.0,
                     fv_spans=self.SPANS, sequences=d["sequences"])
        self.assertTrue((r.design_mask <= r.keep_mask).all())


class TestReferenceConformerLeak(unittest.TestCase):
    """`ref_pos` must not still name the residue we just erased.

    Measured on the demo set before this was fixed: the N-O distance in
    `ref_pos` had ZERO within-type variance and 19 distinct values across
    residue types, spanning 1.31 A -- a single scalar recovering the hidden
    answer exactly, and invariant to the featuriser's random rigid
    transform because rotations preserve distances. Hiding the atom count
    and the residue name while leaving this in place achieves nothing.
    """

    def _blanked_reference(self, resname):
        d = make_system(
            [("H", 26, resname, 1), ("A", 5, "SER", 0)],
            [{"antibody": ["H"], "antigen": ["A"]}],
            chain_x={"H": 0.0, "A": 3.0})
        r = blank_sample(d, rng(), ONLY_DESIGN, loop_design_rate=1.0,
                         mask_full_prob=1.0)
        array = d["atom_array"]
        ch = np.asarray(array.label_asym_id).astype(str)
        self.assertTrue(r.design_mask.any(), "nothing was blanked")
        return np.asarray(array.ref_pos)[ch == "H"]

    def test_two_different_residues_blank_to_the_same_reference(self):
        trp = self._blanked_reference("TRP")
        gly = self._blanked_reference("GLY")
        self.assertEqual(trp.shape, gly.shape)
        np.testing.assert_allclose(trp, gly, atol=1e-6,
                                   err_msg="ref_pos still distinguishes the "
                                           "residue that was erased")

    def test_the_substituted_geometry_is_UNK_s_own(self):
        from mol.design.blank import _unk_reference

        d = make_system([("H", 26, "TRP", 1), ("A", 5, "SER", 0)],
                        [{"antibody": ["H"], "antigen": ["A"]}],
                        chain_x={"H": 0.0, "A": 3.0})
        blank_sample(d, rng(), ONLY_DESIGN, loop_design_rate=1.0,
                     mask_full_prob=1.0)
        array = d["atom_array"]
        names = np.asarray(array.atom_name).astype(str)
        ref = np.asarray(array.ref_pos)
        ch = np.asarray(array.label_asym_id).astype(str)
        for atom_name, xyz in _unk_reference().items():
            pick = (ch == "H") & (names == atom_name)
            if pick.any():
                np.testing.assert_allclose(ref[pick][0], xyz, atol=1e-6)

    def test_an_unblanked_residue_keeps_its_own_reference(self):
        # Only the erased ones are rewritten; context must be untouched.
        d = make_system([("H", 26, "TRP", 1), ("A", 5, "SER", 0)],
                        [{"antibody": ["H"], "antigen": ["A"]}],
                        chain_x={"H": 0.0, "A": 3.0})
        before = np.asarray(d["atom_array"].ref_pos).copy()
        ch_before = np.asarray(d["atom_array"].label_asym_id).astype(str)
        antigen = before[ch_before == "A"]
        blank_sample(d, rng(), ONLY_DESIGN, loop_design_rate=1.0,
                     mask_full_prob=1.0)
        array = d["atom_array"]
        ch = np.asarray(array.label_asym_id).astype(str)
        np.testing.assert_allclose(np.asarray(array.ref_pos)[ch == "A"], antigen)


if __name__ == "__main__":
    unittest.main()
