"""The designed-residue classifier, and the flag that gates it.

Two properties carry most of the weight here:

* **Disabled is genuinely inert.** Not "numerically equivalent" -- the head
  must add no state-dict keys at all, or the released checkpoint stops
  loading strictly for every existing run.
* **The loss grades only designed positions.** Framework identity is an
  input; scoring the model for reproducing it rewards copying and, on a
  typical CDR task, outnumbers the designed region ten to one.
"""

import unittest

import torch

from mol.design import mask as dm
from mol.design import sequence_head as sh


class TestHead(unittest.TestCase):
    def test_shape(self):
        head = sh.SequenceHead(c_s=16)
        out = head(torch.randn(1, 7, 16))
        self.assertEqual(tuple(out.shape), (1, 7, 20))

    def test_zero_init_gives_a_uniform_distribution(self):
        # So step 0 logs exactly log(20) = 2.9957. A first value that is not
        # that means something is wired wrong, visible at a glance.
        head = sh.SequenceHead(c_s=16)
        logits = head(torch.randn(4, 16))
        self.assertTrue(torch.allclose(logits, torch.zeros_like(logits)))
        loss = torch.nn.functional.cross_entropy(
            logits, torch.zeros(4, dtype=torch.long))
        self.assertAlmostEqual(float(loss), float(torch.log(torch.tensor(20.0))),
                               places=5)

    def test_classes_match_the_residue_table(self):
        from mol.design.residue import STANDARD_AA
        self.assertEqual(sh.CLASSES, STANDARD_AA)
        self.assertEqual(len(sh.CLASSES), 20)


class TestTargets(unittest.TestCase):
    def test_known_residues_map_to_their_index(self):
        t = sh.restype_targets(["ALA", "TRP", "GLY"])
        self.assertEqual(t.tolist(),
                         [sh.CLASSES.index(r) for r in ("ALA", "TRP", "GLY")])

    def test_unknown_residues_become_ignore_index(self):
        # -100 is torch's ignore_index: the residue drops out of the loss
        # instead of being forced into a class it does not belong to.
        self.assertEqual(sh.restype_targets(["UNK", "SEP"]).tolist(), [-100, -100])


class TestLoss(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.n = 10
        self.logits = torch.zeros(1, self.n, 20)
        self.targets = torch.full((self.n,), 3, dtype=torch.long)
        self.mask = torch.zeros(self.n, dtype=torch.bool)
        self.mask[2:5] = True

    def test_uniform_logits_give_log_20(self):
        loss, m = sh.sequence_loss(self.logits, self.targets, self.mask)
        self.assertAlmostEqual(float(loss), 2.9957, places=3)
        self.assertEqual(float(m["n_residues"]), 3.0)

    def test_only_designed_positions_are_graded(self):
        # Make the FIXED positions catastrophically wrong. The loss must not
        # move, because those positions are inputs, not predictions.
        logits = self.logits.clone()
        logits[0, 0, 7] = 50.0
        logits[0, 9, 7] = 50.0
        a, _ = sh.sequence_loss(self.logits, self.targets, self.mask)
        b, _ = sh.sequence_loss(logits, self.targets, self.mask)
        self.assertAlmostEqual(float(a), float(b), places=6)

    def test_a_correct_prediction_drives_the_loss_down(self):
        logits = self.logits.clone()
        logits[0, 2:5, 3] = 20.0
        loss, m = sh.sequence_loss(logits, self.targets, self.mask)
        self.assertLess(float(loss), 1e-5)
        self.assertEqual(float(m["recovery"]), 1.0)

    def test_recovery_counts_argmax_hits(self):
        logits = self.logits.clone()
        logits[0, 2, 3] = 20.0          # right
        logits[0, 3, 11] = 20.0         # wrong
        _, m = sh.sequence_loss(logits, self.targets, self.mask)
        self.assertAlmostEqual(float(m["recovery"]), 1 / 3, places=5)

    def test_gradients_reach_the_logits(self):
        logits = torch.zeros(1, self.n, 20, requires_grad=True)
        loss, _ = sh.sequence_loss(logits, self.targets, self.mask)
        loss.backward()
        g = logits.grad[0]
        self.assertGreater(float(g[self.mask].abs().sum()), 0.0)
        # ...and nowhere else
        self.assertEqual(float(g[~self.mask].abs().sum()), 0.0)

    def test_empty_mask_costs_nothing(self):
        loss, m = sh.sequence_loss(self.logits, self.targets,
                                   torch.zeros(self.n, dtype=torch.bool))
        self.assertEqual(float(loss), 0.0)
        self.assertEqual(m, {})

    def test_all_targets_ignored_costs_nothing(self):
        loss, m = sh.sequence_loss(
            self.logits, torch.full((self.n,), -100), self.mask)
        self.assertEqual(float(loss), 0.0)
        self.assertEqual(m, {})


class TestDesignMask(unittest.TestCase):
    def test_unk_protein_tokens_are_designed(self):
        feat = {"restype": torch.tensor([0, 20, 20, 5]),
                "is_protein": torch.ones(4)}
        self.assertEqual(dm.infer_design_mask(feat).tolist(),
                         [False, True, True, False])

    def test_ligand_atoms_are_not_designed(self):
        # The featurizer encodes every ligand as "unknown amino acid" and
        # atomises it one token per atom, so restype alone flags each of its
        # atoms as a designed residue.
        feat = {"restype": torch.tensor([20, 20]),
                "is_protein": torch.tensor([1.0, 0.0])}
        self.assertEqual(dm.infer_design_mask(feat).tolist(), [True, False])

    def test_one_hot_restype_is_handled(self):
        oh = torch.zeros(3, 32)
        oh[0, 20] = 1; oh[1, 2] = 1; oh[2, 20] = 1
        feat = {"restype": oh, "is_protein": torch.ones(3)}
        self.assertEqual(dm.infer_design_mask(feat).tolist(),
                         [True, False, True])

    def test_folding_batch_returns_none_not_all_false(self):
        # None lets the caller take the upstream path exactly, rather than a
        # numerically equivalent one.
        feat = {"restype": torch.tensor([0, 1, 2]), "is_protein": torch.ones(3)}
        self.assertIsNone(dm.infer_design_mask(feat))

    def test_explicit_design_mask_wins(self):
        feat = {"design_mask": torch.tensor([True, False]),
                "restype": torch.tensor([0, 0])}
        self.assertEqual(dm.infer_design_mask(feat).tolist(), [True, False])


class TestCheckpointGuard(unittest.TestCase):
    def test_only_head_keys_missing_is_fine(self):
        sh.check_missing_keys(
            ["design_sequence_head.linear.weight",
             "design_sequence_head.norm.bias"], [])

    def test_a_real_mismatch_still_raises(self):
        # load_strict=false is blunt -- it would equally hide an architecture
        # mismatch, which surfaces as a model training badly for a day.
        with self.assertRaises(ValueError):
            sh.check_missing_keys(["trunk.layer3.weight"], [])

    def test_unexpected_keys_raise(self):
        with self.assertRaises(ValueError):
            sh.check_missing_keys([], ["some.old.head.weight"])


class TestFlagIsInert(unittest.TestCase):
    """Disabled must add nothing -- not even a key."""

    @staticmethod
    def _config(enable):
        from mol.config.base import configs as base
        from mol.config.data import data_configs
        from mol.config.model_type import model_configs
        from mol.config.parser import parse_configs

        def deep(d, u):
            for k, v in u.items():
                if isinstance(v, dict) and isinstance(d.get(k), dict):
                    deep(d[k], v)
                else:
                    d[k] = v
            return d

        c = {**base, **{"data": data_configs}}
        deep(c, model_configs["mol-1-base"])
        return parse_configs(
            c,
            f"--design_sequence_head.enable {str(enable).lower()} "
            f"--data.test_sets ''",
            fill_required_with_null=True)

    def test_default_is_off(self):
        from mol.config.base import configs as base
        self.assertFalse(base["design_sequence_head"]["enable"])
        self.assertEqual(base["loss"]["weight"]["alpha_sequence"], 0.0)

    def test_disabled_adds_no_state_dict_keys(self):
        from mol.model.mol import Mol
        off = Mol(self._config(False))
        self.assertIsNone(off.design_sequence_head)
        self.assertFalse([k for k in off.state_dict()
                          if "design_sequence_head" in k])

    def test_enabled_adds_exactly_the_head(self):
        from mol.model.mol import Mol
        on = Mol(self._config(True))
        self.assertIsNotNone(on.design_sequence_head)
        keys = sorted(k for k in on.state_dict() if "design_sequence_head" in k)
        self.assertEqual(keys, [
            "design_sequence_head.linear.bias",
            "design_sequence_head.linear.weight",
            "design_sequence_head.norm.bias",
            "design_sequence_head.norm.weight",
        ])

    def test_enabling_is_the_only_difference_in_the_state_dict(self):
        from mol.model.mol import Mol
        off = set(Mol(self._config(False)).state_dict())
        on = set(Mol(self._config(True)).state_dict())
        self.assertEqual(off - on, set())
        self.assertTrue(all("design_sequence_head" in k for k in on - off))

    def test_loss_weight_follows_the_flag(self):
        from mol.model.loss import MolLoss
        self.assertEqual(
            MolLoss(self._config(False)).loss_weight["sequence_loss"], 0.0)


if __name__ == "__main__":
    unittest.main()


class TestCoordinateMode(unittest.TestCase):
    """The head reading the generated backbone as well as the trunk."""

    @staticmethod
    def _head(c_geom):
        from mol.design.geometry import feature_dim
        return sh.SequenceHead(c_s=32, c_geom=feature_dim() if c_geom else 0)

    def test_trunk_only_head_rejects_geometry(self):
        # Accepting and ignoring it would make the flag a lie, and the run
        # would look configured for per-sample prediction while not being.
        with self.assertRaises(ValueError):
            self._head(False)(torch.randn(1, 4, 32), torch.randn(1, 4, 69))

    def test_coordinate_head_requires_geometry(self):
        with self.assertRaises(ValueError):
            self._head(True)(torch.randn(1, 4, 32))

    def test_zero_init_survives_the_extra_input(self):
        from mol.design.geometry import feature_dim
        out = self._head(True)(torch.randn(1, 4, 32),
                               torch.randn(1, 4, feature_dim()))
        self.assertTrue(torch.allclose(out, torch.zeros_like(out)))

    def test_one_trunk_state_broadcasts_over_several_samples(self):
        from mol.design.geometry import feature_dim
        head = self._head(True)
        s = torch.randn(1, 6, 32)
        geom = torch.randn(1, 3, 6, feature_dim())
        self.assertEqual(tuple(head(s, geom).shape), (1, 3, 6, 20))
        self.assertEqual(tuple(head(s.unsqueeze(1), geom).shape), (1, 3, 6, 20))

    def test_different_samples_give_different_predictions(self):
        # The entire reason for this mode. With the trunk-only head, ten
        # sampled structures give ten identical sequences.
        from mol.design.geometry import feature_dim
        torch.manual_seed(0)
        head = self._head(True)
        torch.nn.init.normal_(head.linear.weight, std=0.1)   # undo zero-init
        s = torch.randn(1, 6, 32)
        geom = torch.randn(1, 2, 6, feature_dim())
        out = head(s, geom)
        self.assertGreater(float((out[0, 0] - out[0, 1]).abs().max()), 1e-3)

    def test_loss_grades_every_sample(self):
        tgt = torch.full((10,), 3)
        mask = torch.zeros(10, dtype=torch.bool); mask[2:5] = True
        _, one = sh.sequence_loss(torch.zeros(1, 10, 20), tgt, mask)
        _, four = sh.sequence_loss(torch.zeros(1, 4, 10, 20), tgt, mask)
        self.assertEqual(float(one["n_residues"]), 3.0)
        self.assertEqual(float(four["n_residues"]), 12.0)

    def test_config_defaults_to_trunk_only(self):
        from mol.config.base import configs as base
        cfg = base["design_sequence_head"]
        self.assertFalse(cfg["use_coordinates"])
        self.assertEqual(cfg["knn"], 16)

    def test_model_builds_the_right_head_for_each_setting(self):
        from mol.design.geometry import feature_dim
        from mol.model.mol import Mol

        def cfg(use_coords):
            from mol.config.base import configs as base
            from mol.config.data import data_configs
            from mol.config.model_type import model_configs
            from mol.config.parser import parse_configs

            def deep(d, u):
                for k, v in u.items():
                    if isinstance(v, dict) and isinstance(d.get(k), dict):
                        deep(d[k], v)
                    else:
                        d[k] = v
                return d
            c = {**base, **{"data": data_configs}}
            deep(c, model_configs["mol-1-base"])
            return parse_configs(
                c,
                "--design_sequence_head.enable true "
                f"--design_sequence_head.use_coordinates {str(use_coords).lower()} "
                "--data.test_sets ''",
                fill_required_with_null=True)

        off = Mol(cfg(False))
        self.assertEqual(off.design_sequence_head.c_geom, 0)
        self.assertFalse(off.design_head_uses_coords)

        on = Mol(cfg(True))
        self.assertEqual(on.design_sequence_head.c_geom, feature_dim(16))
        self.assertTrue(on.design_head_uses_coords)
