"""mol.design.cdr -- CDR group annotation, and the two ways it fails silently.

Task 2 of Stage 1. The failure this file mostly guards is not an exception:
it is annotating ZERO atoms, leaving an empty-but-present annotation, and
producing a training run in which nothing is ever designed and nothing
complains.
"""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from biotite.structure import AtomArray

from mol.design.cdr import (
    CDR_NAMES,
    CONTEXT_CUTOFF,
    context_chains_for,
    fv_ranges_for,
    GROUP_ANNOTATION,
    AntibodyInstance,
    annotate_cdr_groups,
    as_int,
    load_cdr_table,
)


def make_array(rows, coords=None, entities=None):
    """rows = [(label_asym_id, label_seq_id, chain_id, is_resolved), ...]

    `entities` maps label_asym_id -> label_entity_id, for the tests that care
    which chains are copies of one another.
    """
    array = AtomArray(len(rows))
    array.coord = (np.zeros((len(rows), 3), dtype=np.float32) if coords is None
                   else np.asarray(coords, dtype=np.float32))
    array.set_annotation("label_asym_id", np.array([r[0] for r in rows], dtype="<U4"))
    array.set_annotation("label_seq_id", np.array([r[1] for r in rows], dtype="<U4"))
    array.set_annotation("chain_id", np.array([r[2] for r in rows], dtype="<U4"))
    array.set_annotation("is_resolved", np.array([r[3] for r in rows], dtype=bool))
    if entities is not None:
        array.set_annotation("label_entity_id", np.array(
            [entities.get(r[0], r[0]) for r in rows], dtype="<U4"))
    return array


def heavy_only(chain="C", ranges=((2, 3),)):
    """A heavy chain and nothing else -- no antigen, so tests that do not set
    one up are not charged for its absence."""
    return AntibodyInstance(heavy_chain=chain, light_chain=None,
                            antigen_chain=None, heavy_ranges=ranges)


class TestAsInt(unittest.TestCase):
    def test_numbers_parse(self):
        np.testing.assert_array_equal(as_int(["1", "27", "300"]), [1, 27, 300])

    def test_empty_and_non_numeric_become_minus_one(self):
        # label_seq_id is empty for waters, ligands and assembly-generated
        # atoms. A bare .astype(int) raises and kills the whole structure.
        np.testing.assert_array_equal(as_int(["", ".", "A", "12"]), [-1, -1, -1, 12])

    def test_whitespace_is_stripped(self):
        np.testing.assert_array_equal(as_int([" 7 "]), [7])

    def test_minus_one_matches_no_one_based_range(self):
        array = make_array([("C", "", "B", True), ("C", "2", "B", True)])
        annotate_cdr_groups(array, [heavy_only(ranges=((1, 5),))])
        np.testing.assert_array_equal(array.get_annotation(GROUP_ANNOTATION), [0, 1])


class TestAnnotation(unittest.TestCase):
    def test_group_ids_are_h1_h2_h3_l1_l2_l3(self):
        rows = [("C", str(i), "B", True) for i in (10, 20, 30)] + \
               [("D", str(i), "E", True) for i in (10, 20, 30)]
        array = make_array(rows)
        annotate_cdr_groups(array, [AntibodyInstance(
            heavy_chain="C", light_chain="D", antigen_chain="A",
            heavy_ranges=((10, 10), (20, 20), (30, 30)),
            light_ranges=((10, 10), (20, 20), (30, 30)))])
        np.testing.assert_array_equal(
            array.get_annotation(GROUP_ANNOTATION), [1, 2, 3, 4, 5, 6])
        self.assertEqual(CDR_NAMES, ("H1", "H2", "H3", "L1", "L2", "L3"))

    def test_it_matches_label_asym_id_not_chain_id(self):
        # The silent killer. Mol-1's parser relabels chains when it builds the
        # bioassembly, so author H/L arrive as chain_id B/C. all.csv names the
        # LABEL id; matching chain_id annotates nothing and says nothing.
        array = make_array([("C", "26", "B", True), ("B", "26", "C", True)])
        stats = annotate_cdr_groups(array, [heavy_only("C", ((26, 26),))])
        np.testing.assert_array_equal(array.get_annotation(GROUP_ANNOTATION), [1, 0])
        self.assertEqual(stats.atoms, 1)

    def test_a_missing_chain_is_recorded_not_swallowed(self):
        array = make_array([("A", "26", "A", True)])
        stats = annotate_cdr_groups(array, [heavy_only("Z", ((26, 26),))])
        self.assertEqual(stats.atoms, 0)
        self.assertEqual(stats.missing_chains, ["Z"])

    def test_strict_mode_raises_on_a_missing_chain(self):
        array = make_array([("A", "26", "A", True)])
        with self.assertRaises(ValueError):
            annotate_cdr_groups(array, [heavy_only("Z", ((26, 26),))], strict=True)

    def test_a_range_that_matches_nothing_is_recorded(self):
        array = make_array([("C", "26", "B", True)])
        stats = annotate_cdr_groups(array, [heavy_only("C", ((90, 95),))])
        self.assertEqual(stats.groups, 0)
        # keyed by the resolved chain_id, not the label all.csv named
        self.assertEqual(stats.empty_groups, ["B:90-95"])

    def test_the_group_annotation_exists_even_when_nothing_matched(self):
        array = make_array([("A", "1", "A", True)])
        annotate_cdr_groups(array, [])
        self.assertIn(GROUP_ANNOTATION, array.get_annotation_categories())
        np.testing.assert_array_equal(array.get_annotation(GROUP_ANNOTATION), [0])

    def test_unresolved_residues_inside_a_cdr_are_counted(self):
        # 2.5% of CDRs contain residues with no deposited coordinates; the
        # blanker cannot erase an atom that is not there.
        array = make_array([("C", "26", "B", True), ("C", "27", "B", False)])
        stats = annotate_cdr_groups(array, [heavy_only("C", ((26, 28),))])
        self.assertEqual(stats.residues, 1)
        self.assertEqual(stats.unresolved_residues, 2)   # 27 unresolved, 28 absent

    def test_a_light_chain_sharing_a_label_with_a_heavy_one_does_not_collide(self):
        array = make_array([("C", "26", "B", True)])
        annotate_cdr_groups(array, [AntibodyInstance(
            heavy_chain=None, light_chain="C", antigen_chain="A",
            light_ranges=((26, 26),))])
        # light CDR1 is group 4, not group 1
        np.testing.assert_array_equal(array.get_annotation(GROUP_ANNOTATION), [4])


class TestInstanceTable(unittest.TestCase):
    """Chain membership is per structure, not per atom."""

    def _run(self, rows, instances, **kw):
        array = make_array(rows)
        return array, annotate_cdr_groups(array, instances, **kw)

    def test_resolved_instance_lists_the_chains_that_survived(self):
        rows = [("C", "26", "B", True), ("D", "26", "E", True),
                ("A", "55", "F", True)]
        _, stats = self._run(rows, [AntibodyInstance(
            heavy_chain="C", light_chain="D", antigen_chain="A",
            heavy_ranges=((26, 26),), light_ranges=((26, 26),))])
        # labels C/D/A resolve to chain_ids B/E/F -- a label is shared by
        # symmetry copies, so the record carries the unique chain_id.
        self.assertEqual(stats.resolved[0].antibody, ("B", "E"))
        self.assertEqual(stats.resolved[0].antigen, ("F",))

    def test_several_antibodies_can_share_one_antigen(self):
        # 7WI0 has three Fabs on chain A. A single int-per-atom instance id
        # cannot express this: each instance overwrites the last and all but
        # one ends up with NO antigen. This is why the table is per structure.
        rows = [("B", "26", "x", True), ("C", "26", "y", True),
                ("A", "55", "z", True)]
        _, stats = self._run(rows, [
            AntibodyInstance("B", None, "A", heavy_ranges=((26, 26),)),
            AntibodyInstance("C", None, "A", heavy_ranges=((26, 26),))])
        self.assertEqual(len(stats.resolved), 2)
        # labels B/C/A resolve to chain_ids x/y/z
        self.assertEqual(stats.resolved[0].antigen, ("z",))
        self.assertEqual(stats.resolved[1].antigen, ("z",))
        self.assertEqual(stats.resolved[0].antibody, ("x",))
        self.assertEqual(stats.resolved[1].antibody, ("y",))

    def test_the_masks_a_blanker_needs_are_derivable(self):
        rows = [("C", "26", "B", True), ("A", "55", "F", True),
                ("Z", "9", "Y", True)]
        array, stats = self._run(rows, [AntibodyInstance(
            heavy_chain="C", light_chain=None, antigen_chain="A",
            heavy_ranges=((26, 26),))])
        inst = stats.resolved[0]
        # the mask is built on chain_id, which is unique per physical
        # chain -- a label_asym_id would also catch every symmetry copy
        chain_ids = np.asarray(array.chain_id)
        self.assertEqual(
            list(chain_ids[np.isin(chain_ids, inst.antibody)]), ["B"])
        self.assertEqual(
            list(chain_ids[np.isin(chain_ids, inst.antigen)]), ["F"])

    def test_an_unbound_antibody_has_an_empty_antigen_tuple(self):
        _, stats = self._run([("C", "26", "B", True)],
                             [AntibodyInstance("C", None, None,
                                               heavy_ranges=((26, 26),))])
        self.assertEqual(stats.resolved[0].antigen, ())
        self.assertEqual(stats.resolved[0].antibody, ("B",))

    def test_as_dict_is_picklable_plain_data(self):
        _, stats = self._run([("C", "26", "B", True)],
                             [heavy_only("C", ((26, 26),))])
        self.assertEqual(
            stats.resolved[0].as_dict(),
            {"antibody": ["B"], "antigen": []})

    def test_more_than_three_cdr_ranges_raises(self):
        # A 4th heavy range would silently become light CDR1.
        array = make_array([("C", "26", "B", True)])
        with self.assertRaises(ValueError):
            annotate_cdr_groups(
                array, [heavy_only("C", ((1, 2), (3, 4), (5, 6), (7, 8)))])


class TestLoadTable(unittest.TestCase):
    CSV = ('pdb_id,heavy_label_id,light_label_id,antigen_label_id,'
           'heavy_cdr_ranges,light_cdr_ranges\n'
           '1abc,C,D,A,"[(26, 32), (52, 57)]","[(24, 34)]"\n'
           '1abc,G,H,A,"[(26, 32)]","[(24, 34)]"\n'
           '2xyz,B,,A,"[(26, 32)]",\n')

    def _table(self):
        path = Path(tempfile.mkdtemp()) / "all.csv"
        path.write_text(self.CSV)
        return load_cdr_table(path)

    def test_rows_group_into_instances_per_entry(self):
        table = self._table()
        self.assertEqual(sorted(table), ["1ABC", "2XYZ"])
        self.assertEqual(len(table["1ABC"]), 2)

    def test_ranges_parse_into_tuples(self):
        self.assertEqual(self._table()["1ABC"][0].heavy_ranges, ((26, 32), (52, 57)))

    def test_a_missing_light_chain_is_none_not_the_string_nan(self):
        entry = self._table()["2XYZ"][0]
        self.assertIsNone(entry.light_chain)
        self.assertEqual(entry.light_ranges, ())

    def test_pdb_ids_are_upper_cased(self):
        self.assertIn("1ABC", self._table())

    def test_missing_columns_raise(self):
        path = Path(tempfile.mkdtemp()) / "bad.csv"
        path.write_text("pdb_id\n1abc\n")
        with self.assertRaises(ValueError):
            load_cdr_table(path)


class TestInstancesWithoutAnAntibody(unittest.TestCase):
    """all.csv names a chain the assembly filters removed."""

    def test_an_instance_with_no_antibody_chain_is_dropped(self):
        # It cannot produce a design task, and blank_sample draws an
        # instance at random -- so leaving it in means a structure with one
        # good instance quietly folds half the time instead of designing.
        array = make_array([("A", "1", "A", True)])
        stats = annotate_cdr_groups(array, [AntibodyInstance(
            heavy_chain="H", light_chain=None, antigen_chain="A",
            heavy_ranges=((26, 26),))])
        self.assertEqual(stats.resolved, [])
        self.assertEqual(stats.no_antibody, 1)

    def test_a_usable_instance_beside_it_survives(self):
        array = make_array([("C", "26", "C", True), ("A", "1", "A", True)])
        good = AntibodyInstance(heavy_chain="C", light_chain=None,
                                antigen_chain="A", heavy_ranges=((26, 26),))
        missing = AntibodyInstance(heavy_chain="Q", light_chain=None,
                                   antigen_chain="A", heavy_ranges=((26, 26),))
        stats = annotate_cdr_groups(array, [good, missing])
        self.assertEqual(len(stats.resolved), 1)
        self.assertEqual(stats.resolved[0].antibody, ("C",))
        self.assertEqual(stats.no_antibody, 1)

    def test_the_drop_is_counted_not_silent(self):
        array = make_array([("A", "1", "A", True)])
        stats = annotate_cdr_groups(array, [AntibodyInstance(
            heavy_chain="H", light_chain=None, antigen_chain="A",
            heavy_ranges=((26, 26),))])
        self.assertIn("no antibody chain", str(stats))


class TestContextChains(unittest.TestCase):
    """Which non-instance chains are kept beside a design task.

    Computed at LOAD time now, not baked into the record: it is a KD-tree
    query of 5-19 ms, and baking it meant every change to the rule forced a
    45-minute dataset rebuild. Measured motivation: over the prepared demo
    set, 83% of glycan TOKENS sit further than CONTEXT_CUTOFF from the
    design site, and ligands are tokenised per atom -- that ballast took
    17.9% of a 256-token crop.
    """

    def _system(self, extra, entities=None):
        """One Fab (H) on one antigen (A), plus `extra` chains at given x."""
        rows = [("H", "26", "H", True), ("A", "1", "A", True)]
        coords = [[0., 0, 0], [4, 0, 0]]
        for chain, x in extra:
            rows.append((chain, "1", chain, True))
            coords.append([x, 0., 0.])
        array = make_array(rows, coords, entities)
        inst = AntibodyInstance(heavy_chain="H", light_chain=None,
                                antigen_chain="A", heavy_ranges=((26, 26),))
        annotate_cdr_groups(array, [inst])        # writes cdr_group
        return array, [{"antibody": ["H"], "antigen": ["A"]}]

    def test_a_chain_at_the_site_is_kept(self):
        array, inst = self._system([("G", 6.0)])
        self.assertEqual(context_chains_for(array, inst[0], inst), ("G",))

    def test_a_distant_chain_is_dropped(self):
        array, inst = self._system([("G", 60.0)])
        self.assertEqual(context_chains_for(array, inst[0], inst), ())

    def test_the_cutoff_is_the_module_constant(self):
        # Measured from the far edge of the SITE, which reaches x=4: the
        # antigen atom there is within a contact of the loops at the origin.
        self.assertEqual(CONTEXT_CUTOFF, 8.0)
        for offset, expected in ((4.0 + CONTEXT_CUTOFF - 1.0, ("G",)),
                                 (4.0 + CONTEXT_CUTOFF + 1.0, ())):
            array, inst = self._system([("G", offset)])
            self.assertEqual(context_chains_for(array, inst[0], inst), expected,
                             f"at {offset} A")

    def test_the_cutoff_is_a_parameter_not_a_constant(self):
        # The whole point of moving this to runtime: changing it is a config
        # edit, not a dataset rebuild.
        array, inst = self._system([("G", 20.0)])
        self.assertEqual(context_chains_for(array, inst[0], inst), ())
        self.assertEqual(context_chains_for(array, inst[0], inst, cutoff=40.0),
                         ("G",))

    def test_the_instances_own_chains_are_never_context(self):
        array, inst = self._system([("G", 6.0)])
        got = context_chains_for(array, inst[0], inst)
        self.assertNotIn("H", got)
        self.assertNotIn("A", got)

    def test_another_instances_fab_is_dropped_even_when_touching(self):
        rows = [("H", "26", "H", True), ("A", "1", "A", True),
                ("K", "26", "K", True)]
        array = make_array(rows, [[0., 0, 0], [4, 0, 0], [5, 0, 0]])
        first = AntibodyInstance(heavy_chain="H", light_chain=None,
                                 antigen_chain="A", heavy_ranges=((26, 26),))
        second = AntibodyInstance(heavy_chain="K", light_chain=None,
                                  antigen_chain="A", heavy_ranges=((26, 26),))
        annotate_cdr_groups(array, [first, second])
        instances = [{"antibody": ["H"], "antigen": ["A"]},
                     {"antibody": ["K"], "antigen": ["A"]}]
        self.assertEqual(context_chains_for(array, instances[0], instances), ())

    def test_a_same_entity_copy_of_the_scaffold_is_dropped_even_at_3A(self):
        array, inst = self._system([("K", 3.0)], entities={"H": "1", "K": "1"})
        self.assertEqual(context_chains_for(array, inst[0], inst), ())

    def test_a_second_antigen_protomer_in_contact_is_KEPT(self):
        # Asymmetric with the scaffold on purpose: other protomers of a
        # biological multimer form real quaternary epitopes.
        array, inst = self._system([("B", 5.0)], entities={"A": "2", "B": "2"})
        self.assertEqual(context_chains_for(array, inst[0], inst), ("B",))

    def test_unresolved_atoms_do_not_drag_in_the_whole_structure(self):
        rows = [("H", "26", "H", True), ("A", "1", "A", True),
                ("Z", "1", "Z", False)]
        array = make_array(rows, [[0., 0, 0], [4, 0, 0], [0, 0, 0]])
        inst = AntibodyInstance(heavy_chain="H", light_chain=None,
                                antigen_chain="A", heavy_ranges=((26, 26),))
        annotate_cdr_groups(array, [inst])
        instances = [{"antibody": ["H"], "antigen": ["A"]}]
        self.assertEqual(context_chains_for(array, instances[0], instances), ())


class TestFvRange(unittest.TestCase):
    """The variable-region span, looked up at LOAD time.

    The value comes from ANARCII, which is far too slow per sample -- but
    the result is one (first, last) pair per sequence, so the table is
    loaded once by the dataset and the lookup is free. Baking it into every
    pickle froze the rule into the data.
    """

    def _system(self):
        rows = [("C", "26", "C", True), ("C", "200", "C", True),
                ("A", "1", "A", True)]
        array = make_array(rows, entities={"C": "1", "A": "2"})
        return array, {"antibody": ["C"], "antigen": ["A"]}

    def test_the_span_is_found_per_chain(self):
        array, inst = self._system()
        got = fv_ranges_for(array, inst, {"1": "SEQC", "2": "SEQA"},
                            {"SEQC": (1, 117)})
        self.assertEqual(got, {"C": (1, 117)})

    def test_only_antibody_chains_get_one(self):
        array, inst = self._system()
        got = fv_ranges_for(array, inst, {"1": "SEQC", "2": "SEQA"},
                            {"SEQC": (1, 117), "SEQA": (1, 50)})
        self.assertNotIn("A", got)

    def test_a_chain_the_table_does_not_know_is_absent_not_guessed(self):
        # The blanker then leaves it whole: a wasteful crop beats a silently
        # truncated antibody.
        array, inst = self._system()
        self.assertEqual(
            fv_ranges_for(array, inst, {"1": "SEQC", "2": "SEQA"},
                          {"OTHER": (1, 9)}), {})

    def test_without_a_table_nothing_is_trimmed(self):
        array, inst = self._system()
        self.assertEqual(fv_ranges_for(array, inst, {"1": "SEQC"}, None), {})
        self.assertEqual(fv_ranges_for(array, inst, None, {"SEQC": (1, 9)}), {})


class TestHeavyLightPairing(unittest.TestCase):
    """Heavy and light must be the SAME Fab.

    6B3M is the case that found this: the assembly filter evicted light
    chain V, and the nearest surviving copy of its entity by centroid
    belonged to another Fab -- 0 contacting atoms with the heavy C, 150 with
    the H it really pairs with. 13 of 2,316 two-chain instances were wrong
    this way, and in 6CDI it was the HEAVY that had been substituted.
    """

    def _system(self, coords, entities):
        rows = [("H", "26", "H", True), ("L", "26", "L", True),
                ("X", "26", "X", True), ("A", "1", "A", True)]
        return make_array(rows, coords, entities)

    def test_a_substituted_light_must_touch_the_heavy(self):
        # L (named) is absent; X is a copy of it. X sits far away, so there
        # is no light chain to be had -- heavy-only beats a wrong pair.
        rows = [("H", "26", "H", True), ("X", "26", "X", True),
                ("A", "1", "A", True)]
        array = make_array(rows, [[0., 0, 0], [80, 0, 0], [4, 0, 0]],
                           entities={"H": "1", "X": "2", "A": "3"})
        inst = AntibodyInstance(heavy_chain="H", light_chain="L",
                                antigen_chain="A", heavy_ranges=((26, 26),))
        stats = annotate_cdr_groups(array, [inst],
                                    chain_entity={"H": "1", "L": "2",
                                                  "X": "2", "A": "3"})
        self.assertEqual(stats.resolved[0].antibody, ("H",))

    def test_a_touching_copy_is_accepted(self):
        rows = [("H", "26", "H", True), ("X", "26", "X", True),
                ("A", "1", "A", True)]
        array = make_array(rows, [[0., 0, 0], [1, 0, 0], [40, 0, 0]],
                           entities={"H": "1", "X": "2", "A": "3"})
        inst = AntibodyInstance(heavy_chain="H", light_chain="L",
                                antigen_chain="A", heavy_ranges=((26, 26),))
        stats = annotate_cdr_groups(array, [inst],
                                    chain_entity={"H": "1", "L": "2",
                                                  "X": "2", "A": "3"})
        self.assertEqual(stats.resolved[0].antibody, ("H", "X"))

    def test_an_exact_pair_that_does_not_touch_is_refused(self):
        # 6CDI: the heavy was substituted and the light was exact, so
        # checking only substituted chains would have let it through.
        rows = [("H", "26", "H", True), ("L", "26", "L", True),
                ("A", "1", "A", True)]
        array = make_array(rows, [[0., 0, 0], [90, 0, 0], [4, 0, 0]],
                           entities={"H": "1", "L": "2", "A": "3"})
        inst = AntibodyInstance(heavy_chain="H", light_chain="L",
                                antigen_chain="A", heavy_ranges=((26, 26),))
        stats = annotate_cdr_groups(array, [inst])
        self.assertEqual(stats.resolved[0].antibody, ("H",))
        self.assertEqual(len(stats.mispaired), 1)
        self.assertIn("unpairable", str(stats))

    def test_a_normal_pair_is_untouched(self):
        rows = [("H", "26", "H", True), ("L", "26", "L", True),
                ("A", "1", "A", True)]
        array = make_array(rows, [[0., 0, 0], [1, 0, 0], [3, 0, 0]],
                           entities={"H": "1", "L": "2", "A": "3"})
        inst = AntibodyInstance(heavy_chain="H", light_chain="L",
                                antigen_chain="A", heavy_ranges=((26, 26),))
        stats = annotate_cdr_groups(array, [inst])
        self.assertEqual(stats.resolved[0].antibody, ("H", "L"))
        self.assertEqual(stats.mispaired, [])


class TestSymmetryCopies(unittest.TestCase):
    """One label, several physical chains -- pick ONE.

    `all.csv` names chains by `label_asym_id`, but the parser renames
    symmetry copies `A -> A, A.1, A.2` while leaving the label `"A"` on all
    of them. 1NCC has 7 labels and 28 chains. Measured over design_train,
    5.3% of structures are like this -- and a label-keyed mask covers every
    copy, so the blanker would erase four paratopes and bank four Fvs
    against one crop budget, which is not "one sample is ONE design task".
    """

    def _two_copies(self):
        # label H twice (chains H, H.1), label A twice (A, A.1); the copies
        # are far apart, so contact decides which pair belongs together.
        rows = [("H", "26", "H", True), ("A", "1", "A", True),
                ("H", "26", "H.1", True), ("A", "1", "A.1", True)]
        coords = [[0., 0, 0], [3, 0, 0], [80, 0, 0], [83, 0, 0]]
        array = make_array(rows, coords)
        inst = AntibodyInstance(heavy_chain="H", light_chain=None,
                                antigen_chain="A", heavy_ranges=((26, 26),))
        return array, inst

    def test_only_one_copy_is_selected(self):
        array, inst = self._two_copies()
        stats = annotate_cdr_groups(array, [inst])
        got = stats.resolved[0]
        self.assertEqual(len(got.antibody), 1, f"covered {got.antibody}")
        self.assertIn(got.antibody[0], ("H", "H.1"))
        self.assertEqual(len(got.antigen), 1, f"covered {got.antigen}")

    def test_the_antigen_picked_is_the_one_in_contact(self):
        # H at x=0 contacts A at x=3, not A.1 at x=83.
        array, inst = self._two_copies()
        got = annotate_cdr_groups(array, [inst]).resolved[0]
        pair = {got.antibody[0], got.antigen[0]}
        self.assertIn(pair, [{"H", "A"}, {"H.1", "A.1"}],
                      f"mixed two different copies: {pair}")

    def test_cdr_groups_land_on_one_copy_only(self):
        array, inst = self._two_copies()
        annotate_cdr_groups(array, [inst])
        chain_ids = np.asarray(array.chain_id).astype(str)
        groups = np.asarray(array.get_annotation(GROUP_ANNOTATION))
        marked = sorted(set(chain_ids[groups > 0]))
        self.assertEqual(len(marked), 1,
                         f"CDR groups written on {marked} -- every copy")


if __name__ == "__main__":
    unittest.main()
