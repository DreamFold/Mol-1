"""mol.design.readout -- recovery for a mechanism that emits no logits.

A codebook run has no sequence loss, so it has no `ln(20)` canary and
nothing in its loss curve distinguishes designing well from designing
nothing. These tests pin the one number that does.
"""

import unittest

import numpy as np
import torch

from mol.data.constants import STD_RESIDUES
from mol.design import codebook as cb
from mol.design import identity
from mol.design.readout import RECOVERY_PREFIX, codebook_recovery, \
    maybe_codebook_recovery

IGNORE = -100


def _residue_slots(res_name, jitter=0.0):
    """14 slot coordinates whose parking spells `res_name`."""
    backbone = np.array([[0.0, 0.0, 0.0],      # N
                         [1.5, 0.0, 0.0],      # CA
                         [3.0, 0.0, 0.0],      # C
                         [4.5, 0.0, 0.0]])     # O
    on_n, on_o = cb.CODEWORD[res_name]
    real = cb.n_real(res_name)
    side = np.stack([np.array([0.0, 8.0 + i, 0.0]) for i in range(real - 4)]) \
        if real > 4 else np.zeros((0, 3))
    offset = np.array([jitter, 0.0, 0.0])
    parked = ([backbone[0] + offset] * on_n) + ([backbone[3] + offset] * on_o)
    slots = np.concatenate(
        [backbone, side, np.asarray(parked).reshape(-1, 3)], axis=0)
    assert len(slots) == cb.N_SLOTS, (res_name, len(slots))
    return slots


def _batch(res_names, predicted=None, jitter=0.0):
    """One designed token per name, plus a 3-atom undesigned token."""
    predicted = predicted or res_names
    coords, atom_to_token, design, clone = [], [], [], []
    for token, (truth, guess) in enumerate(zip(res_names, predicted)):
        coords.append(_residue_slots(guess, jitter))
        atom_to_token += [token] * cb.N_SLOTS
        design.append(True)
        clone.append(STD_RESIDUES[truth])
    coords.append(np.zeros((3, 3)))
    atom_to_token += [len(res_names)] * 3
    design.append(False)
    clone.append(IGNORE)
    return (torch.tensor(np.concatenate(coords), dtype=torch.float32)[None],
            torch.tensor(atom_to_token),
            torch.tensor(design),
            torch.tensor(clone))


class TestRecovery(unittest.TestCase):
    def test_a_perfect_prediction_scores_one(self):
        out = codebook_recovery(*_batch(["SER", "TRP", "GLY", "ARG"]))
        self.assertAlmostEqual(float(out[f"{RECOVERY_PREFIX}recovery"]), 1.0)
        self.assertEqual(int(out[f"{RECOVERY_PREFIX}n_residues"]), 4)
        self.assertAlmostEqual(float(out[f"{RECOVERY_PREFIX}undecodable"]), 0.0)

    def test_a_wrong_but_valid_prediction_scores_zero_and_decodes(self):
        """The codebook's real error mode: a clean miss, not a crash."""
        out = codebook_recovery(*_batch(["SER", "TRP"], predicted=["LYS", "TRP"]))
        self.assertAlmostEqual(float(out[f"{RECOVERY_PREFIX}recovery"]), 0.5)
        self.assertAlmostEqual(float(out[f"{RECOVERY_PREFIX}undecodable"]), 0.0)

    def test_undecodable_is_reported_separately_from_wrong(self):
        """Recovery alone cannot tell "no codeword" from "wrong residue",
        and they mean different things about the model."""
        coords, a2t, design, clone = _batch(["SER"])
        coords[0, 6] = torch.tensor([1.5, 0.0, 0.0])    # park a slot on CA
        out = codebook_recovery(coords, a2t, design, clone)
        self.assertAlmostEqual(float(out[f"{RECOVERY_PREFIX}undecodable"]), 1.0)
        self.assertAlmostEqual(float(out[f"{RECOVERY_PREFIX}recovery"]), 0.0)

    def test_undesigned_tokens_are_not_graded(self):
        out = codebook_recovery(*_batch(["GLY", "ALA"]))
        self.assertEqual(int(out[f"{RECOVERY_PREFIX}n_residues"]), 2)

    def test_a_batch_that_designs_nothing_adds_no_keys(self):
        """An inert batch must not log a misleading zero."""
        coords, a2t, design, clone = _batch(["SER"])
        self.assertEqual(
            codebook_recovery(coords, a2t, torch.zeros_like(design), clone), {})

    def test_a_layout_that_is_not_14_slots_refuses_to_guess(self):
        """A reshape that happens to fit would score a misaligned decode,
        which reads as a model that cannot learn."""
        coords, a2t, design, clone = _batch(["SER"])
        self.assertEqual(
            codebook_recovery(coords[:, 1:], a2t[1:], design, clone), {})

    def test_sub_threshold_jitter_still_decodes(self):
        """The model will never place a fake atom exactly on the backbone."""
        out = codebook_recovery(*_batch(["LYS", "ASP"], jitter=0.3))
        self.assertAlmostEqual(float(out[f"{RECOVERY_PREFIX}recovery"]), 1.0)

    def test_jitter_past_the_threshold_becomes_a_different_residue(self):
        """Documented failure: a displaced slot reads as one fewer parked
        atom, i.e. the neighbouring residue -- quietly, never as an error."""
        out = codebook_recovery(*_batch(["LYS"], jitter=0.7))
        self.assertAlmostEqual(float(out[f"{RECOVERY_PREFIX}recovery"]), 0.0)

    def test_every_sample_is_graded_not_just_the_first(self):
        coords, a2t, design, clone = _batch(["SER", "TRP"])
        wrong, _, _, _ = _batch(["SER", "TRP"], predicted=["LYS", "TRP"])
        both = torch.cat([coords, wrong], dim=0)
        out = codebook_recovery(both, a2t, design, clone)
        self.assertAlmostEqual(float(out[f"{RECOVERY_PREFIX}recovery"]), 0.75)


class TestDispatch(unittest.TestCase):
    """The readout asks the mechanism, never a config string."""

    def _feats(self):
        coords, a2t, design, clone = _batch(["SER"])
        return coords, {"atom_to_token_idx": a2t, "design_mask": design,
                        "restype_clone": clone}

    def test_the_sequence_mechanism_emits_nothing(self):
        coords, feats = self._feats()
        self.assertEqual(maybe_codebook_recovery(
            identity.MECHANISMS["sequence"], {"coordinate_mini": coords},
            feats), {})

    def test_the_codebook_mechanism_emits_recovery(self):
        coords, feats = self._feats()
        out = maybe_codebook_recovery(
            identity.MECHANISMS["codebook"], {"coordinate_mini": coords}, feats)
        self.assertIn(f"{RECOVERY_PREFIX}recovery", out)

    def test_the_mini_rollout_is_preferred_over_the_denoiser_output(self):
        """On the training path `coordinate` is one step from a random noise
        level; scoring it would measure the noise draw, not the model."""
        good, feats = self._feats()
        bad, _, _, _ = _batch(["SER"], predicted=["LYS"])
        out = maybe_codebook_recovery(
            identity.MECHANISMS["codebook"],
            {"coordinate_mini": good, "coordinate": bad}, feats)
        self.assertAlmostEqual(float(out[f"{RECOVERY_PREFIX}recovery"]), 1.0)

    def test_the_sample_is_used_when_there_is_no_mini_rollout(self):
        """The eval path has no mini-rollout; `coordinate` is a real sample."""
        coords, feats = self._feats()
        out = maybe_codebook_recovery(
            identity.MECHANISMS["codebook"], {"coordinate": coords}, feats)
        self.assertAlmostEqual(float(out[f"{RECOVERY_PREFIX}recovery"]), 1.0)

    def test_a_missing_feature_is_not_an_exception(self):
        coords, _ = self._feats()
        self.assertEqual(maybe_codebook_recovery(
            identity.MECHANISMS["codebook"], {"coordinate_mini": coords},
            {}), {})


class TestNamespacing(unittest.TestCase):
    def test_the_keys_reach_the_design_section(self):
        """Both mechanisms must land in ONE W&B section, or they cannot be
        compared on one chart."""
        from mol.runner.train import design_metric_name
        self.assertEqual(
            design_metric_name(f"{RECOVERY_PREFIX}recovery"), "recovery")
        self.assertEqual(
            design_metric_name("design_sequence_loss/recovery"), "recovery")

    def test_the_trainer_does_not_filter_the_readout_away(self):
        """`train_step` keeps only keys containing "loss". The readout keys
        do not, so the filter needs its exemption -- without it recovery is
        computed and silently dropped."""
        from pathlib import Path
        source = Path("mol/runner/train.py").read_text()
        self.assertIn(
            'if "loss" not in key and not key.startswith(READOUT_PREFIX):',
            source)


if __name__ == "__main__":
    unittest.main()


class TestParkedSlotStats(unittest.TestCase):
    """The counts move continuously; recovery does not. On xid 389 these
    would have said in one glance that the model was aiming at CA."""

    def test_a_perfect_prediction_matches_its_own_target_counts(self):
        out = codebook_recovery(*_batch(["SER", "TRP", "GLY"]))
        for atom in ("n", "o"):
            self.assertAlmostEqual(
                float(out[f"{RECOVERY_PREFIX}parked_on_{atom}"]),
                float(out[f"{RECOVERY_PREFIX}target_on_{atom}"]), places=5)
        self.assertAlmostEqual(float(out[f"{RECOVERY_PREFIX}misparked"]), 0.0)

    def test_target_counts_come_from_the_codeword_not_the_coordinates(self):
        """They must survive a model that predicts nothing useful, or the
        chart loses its reference line exactly when it is needed."""
        coords, a2t, design, clone = _batch(["SER"])
        coords[:] = 0.0
        out = codebook_recovery(coords, a2t, design, clone)
        self.assertAlmostEqual(
            float(out[f"{RECOVERY_PREFIX}target_on_n"]), float(cb.CODEWORD["SER"][0]))

    def test_parking_on_ca_is_counted_as_misparked(self):
        """The xid 389 failure: slots collapse onto the backbone but onto
        CA, which the convention forbids, so every residue is undecodable."""
        coords, a2t, design, clone = _batch(["SER"])
        coords[0, 6] = torch.tensor([1.5, 0.0, 0.0])        # CA
        coords[0, 7] = torch.tensor([3.0, 0.0, 0.0])        # C
        out = codebook_recovery(coords, a2t, design, clone)
        self.assertAlmostEqual(float(out[f"{RECOVERY_PREFIX}parked_on_ca"]), 1.0)
        self.assertAlmostEqual(float(out[f"{RECOVERY_PREFIX}parked_on_c"]), 1.0)
        self.assertAlmostEqual(float(out[f"{RECOVERY_PREFIX}misparked"]), 0.2)
        self.assertAlmostEqual(float(out[f"{RECOVERY_PREFIX}undecodable"]), 1.0)

    def test_an_unparked_prediction_reads_zero_in_parked_frac(self):
        """A model that has learned nothing scatters its slots, and
        `parked_frac` says so.

        It does NOT read as undecodable: TRP's codeword is (0, 0), i.e.
        "nothing parked", so the decode returns TRP. That aliasing is
        inherent to the encoding and is exposed by `decoded_trp` rather
        than removed -- see `test_an_unparked_prediction_aliases_to_trp`.
        """
        coords, a2t, design, clone = _batch(["SER"])
        coords[0, 6:14] = torch.arange(8.0).reshape(8, 1) * 20.0 + 50.0
        out = codebook_recovery(coords, a2t, design, clone)
        self.assertAlmostEqual(float(out[f"{RECOVERY_PREFIX}parked_frac"]), 0.0)

    def test_an_unparked_prediction_aliases_to_trp(self):
        """The trap, pinned. A total failure on a SER scores `undecodable`
        0.0 and is reported as TRP -- so `undecodable` alone would call this
        a clean decode. `decoded_trp` is what makes it visible."""
        coords, a2t, design, clone = _batch(["SER"])
        coords[0, 6:14] = torch.arange(8.0).reshape(8, 1) * 20.0 + 50.0
        out = codebook_recovery(coords, a2t, design, clone)
        self.assertAlmostEqual(float(out[f"{RECOVERY_PREFIX}undecodable"]), 0.0)
        self.assertAlmostEqual(float(out[f"{RECOVERY_PREFIX}decoded_trp"]), 1.0)
        self.assertAlmostEqual(float(out[f"{RECOVERY_PREFIX}target_trp"]), 0.0)
        self.assertAlmostEqual(float(out[f"{RECOVERY_PREFIX}recovery"]), 0.0)

    def test_a_real_trp_is_not_flagged_as_degenerate(self):
        """The gauge must not cry wolf: a correct TRP has decoded_trp and
        target_trp both 1.0, which is agreement, not collapse."""
        out = codebook_recovery(*_batch(["TRP"]))
        self.assertAlmostEqual(float(out[f"{RECOVERY_PREFIX}decoded_trp"]), 1.0)
        self.assertAlmostEqual(float(out[f"{RECOVERY_PREFIX}target_trp"]), 1.0)
        self.assertAlmostEqual(float(out[f"{RECOVERY_PREFIX}recovery"]), 1.0)

    def test_undecodable_is_non_monotonic_in_coordinate_error(self):
        """Measured on real data and reproduced here: jittering the label
        drives `undecodable` UP then back DOWN, because at large error every
        residue reads (0, 0) = TRP. A falling `undecodable` is not progress.
        """
        torch.manual_seed(0)
        names = ["SER", "GLY", "LEU", "TYR"] * 4
        undec, trp = [], []
        for sigma in (0.3, 3.0):
            coords, a2t, design, clone = _batch(names)
            out = codebook_recovery(
                coords + torch.randn_like(coords) * sigma, a2t, design, clone)
            undec.append(float(out[f"{RECOVERY_PREFIX}undecodable"]))
            trp.append(float(out[f"{RECOVERY_PREFIX}decoded_trp"]))
        self.assertGreater(undec[0], undec[1],
                           "undecodable should FALL as error grows")
        self.assertGreater(trp[1], trp[0],
                           "decoded_trp is what rises instead")
        self.assertGreater(trp[1], 0.5)

    def test_the_stats_are_graded_only_over_gradable_residues(self):
        out = codebook_recovery(*_batch(["GLY"]))
        self.assertEqual(int(out[f"{RECOVERY_PREFIX}n_residues"]), 1)
        self.assertAlmostEqual(
            float(out[f"{RECOVERY_PREFIX}parked_frac"]), 1.0)   # GLY parks all 10

    def test_every_stat_reaches_the_design_namespace(self):
        from mol.runner.train import design_metric_name
        out = codebook_recovery(*_batch(["SER"]))
        for key in out:
            self.assertIsNotNone(design_metric_name(key), key)


class TestCountAndSplitDecomposition(unittest.TestCase):
    """`misparked` counts only slots on CA or C. Once the model learns that
    rule it reads ~0 while recovery sits far below 1, and nothing says why.

    These two pairs say why. The invariant `n_real + on_N + on_O == 14`
    means the TOTAL parked count fixes the residue's atom count -- its
    group -- and the N/O split chooses within the group. Getting the total
    wrong is unrecoverable; getting only the split wrong confuses residues
    that share an atom count (ASP 2+4, LEU 4+2, MET 6+0 are all n_real=8).
    """

    def _get(self, out, key):
        return float(out[f"{RECOVERY_PREFIX}{key}"])

    def test_a_perfect_prediction_zeroes_both(self):
        out = codebook_recovery(*_batch(["LEU", "GLY", "TRP", "SER"]))
        self.assertAlmostEqual(self._get(out, "count_error"), 0.0, places=5)
        self.assertAlmostEqual(self._get(out, "count_exact"), 1.0, places=5)
        self.assertAlmostEqual(self._get(out, "split_error"), 0.0, places=5)
        self.assertAlmostEqual(self._get(out, "split_exact"), 1.0, places=5)

    def test_a_split_error_leaves_the_count_perfect(self):
        # ASP(2+4) and LEU(4+2): same total, same group, different member.
        out = codebook_recovery(*_batch(["LEU"], predicted=["ASP"]))
        self.assertAlmostEqual(self._get(out, "count_exact"), 1.0, places=5)
        self.assertAlmostEqual(self._get(out, "count_error"), 0.0, places=5)
        self.assertAlmostEqual(self._get(out, "split_exact"), 0.0, places=5)
        self.assertAlmostEqual(self._get(out, "split_error"), 2.0, places=5)
        self.assertAlmostEqual(self._get(out, "recovery"), 0.0, places=5)
        # ...and the old metric is blind to it, which is the whole point.
        self.assertAlmostEqual(self._get(out, "misparked"), 0.0, places=5)

    def test_a_count_error_is_unrecoverable_and_excludes_the_split(self):
        # GLY(0+10) vs TRP(0+0): different group entirely.
        out = codebook_recovery(*_batch(["GLY"], predicted=["TRP"]))
        self.assertAlmostEqual(self._get(out, "count_error"), 10.0, places=5)
        self.assertAlmostEqual(self._get(out, "count_exact"), 0.0, places=5)
        # No residue had the right total, so a split accuracy would be an
        # average over nothing. Absent, not zero and not nan.
        self.assertNotIn(f"{RECOVERY_PREFIX}split_error", out)
        self.assertNotIn(f"{RECOVERY_PREFIX}split_exact", out)

    def test_count_exact_is_the_ceiling_on_recovery(self):
        for truth, guess in (("LEU", "ASP"), ("GLY", "TRP"), ("SER", "SER"),
                             ("MET", "ILE"), ("ARG", "PHE")):
            out = codebook_recovery(*_batch([truth], predicted=[guess]))
            self.assertLessEqual(self._get(out, "recovery"),
                                 self._get(out, "count_exact") + 1e-6,
                                 f"{truth}->{guess}")

    def test_the_product_identity_holds(self):
        # count_exact * split_exact == recovery. This is what makes the
        # pair self-checking: if a future edit breaks the conditioning,
        # the identity stops holding and this fails.
        truth = ["LEU", "GLY", "TRP", "SER", "ASP", "MET", "ARG", "TYR"]
        guess = ["ASP", "GLY", "TRP", "SER", "ASP", "ILE", "PHE", "TYR"]
        out = codebook_recovery(*_batch(truth, predicted=guess))
        self.assertAlmostEqual(
            self._get(out, "count_exact") * self._get(out, "split_exact"),
            self._get(out, "recovery"), places=5)

    def test_a_slot_parked_nowhere_shows_up_only_in_the_count(self):
        # The failure mode neither `misparked` nor the split can see: a
        # surplus slot that lands near no backbone atom at all. It is not
        # on CA or C, so `misparked` stays clean; it simply makes the
        # codeword short.
        coords, a2t, design, clone = _batch(["GLY"])        # GLY parks 10
        coords = coords.clone()
        coords[0, 4:, 2] += 50.0        # shove every surplus slot off in z
        out = codebook_recovery(coords, a2t, design, clone)
        self.assertAlmostEqual(self._get(out, "misparked"), 0.0, places=5)
        self.assertAlmostEqual(self._get(out, "parked_frac"), 0.0, places=5)
        self.assertAlmostEqual(self._get(out, "count_error"), 10.0, places=5)
        self.assertAlmostEqual(self._get(out, "count_exact"), 0.0, places=5)

    def test_an_inert_batch_adds_none_of_them(self):
        coords, a2t, design, clone = _batch(["LEU"])
        out = codebook_recovery(coords, a2t, torch.zeros_like(design), clone)
        self.assertEqual(out, {})
