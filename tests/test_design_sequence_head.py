"""The classifier that names the designed residues, and its loss.

Task 5 of Stage 1. Three things are being protected here, in order of how
expensive they are to discover the hard way:

1. **The zero-init contract.** A loss that does not start at exactly
   `ln(20) = 2.9957` means the head is miswired; one that never leaves it
   means the head is frozen. Both are otherwise a day of staring at a flat
   curve.
2. **The empty batch stays connected to the graph.** `full_fold` and
   `loop_fold` blank nothing, so ~40% of batches design no residue. Mol-1
   trains with `find_unused_parameters: False` and this head's parameters
   have no other consumer, so a disconnected zero would break DDP -- on
   multi-GPU only, which is the worst place to find out.
3. **The vocabulary agrees with the blanker.** `restype_clone` holds
   `STD_RESIDUES` indices whose range runs past the twenty classes; UNK is
   20 and the nucleotides follow. Handing those to `cross_entropy` raises.
"""

import math
import os
import unittest

import torch

from mol.data.constants import STD_RESIDUES
from mol.design.sequence_head import (CLASSES, IGNORE_INDEX, LOGITS_KEY,
                                      N_CLASSES, SequenceHead,
                                      check_missing_keys, decode_logits,
                                      restype_targets, sequence_loss)

C_S = 32
LN20 = math.log(20)


def _head(**kw):
    torch.manual_seed(0)
    return SequenceHead(c_s=C_S, **kw)


def _batch(n_token=8, n_design=3):
    """Logits from a real head, plus a mask/target pair that matches."""
    head = _head()
    s = torch.randn(n_token, C_S)
    logits = head(s)
    design = torch.zeros(n_token, dtype=torch.bool)
    design[:n_design] = True
    targets = torch.full((n_token,), IGNORE_INDEX, dtype=torch.long)
    targets[:n_design] = torch.arange(n_design)
    return head, logits, targets, design


class TestVocabulary(unittest.TestCase):
    """The head's classes and the blanker's indices must be the same thing."""

    def test_there_are_twenty_classes(self):
        self.assertEqual(N_CLASSES, 20)
        self.assertEqual(len(CLASSES), 20)

    def test_class_order_is_mol1s_own_restype_order(self):
        # Not a copied literal: a silent reordering upstream would otherwise
        # train the model to name the wrong residue at a plausible loss.
        for i, name in enumerate(CLASSES):
            self.assertEqual(STD_RESIDUES[name], i, name)

    def test_unk_sits_just_past_the_classes(self):
        # Which is exactly why `sequence_loss` has to fold it into ignore.
        self.assertEqual(STD_RESIDUES["UNK"], N_CLASSES)

    def test_restype_targets_maps_names_and_ignores_the_rest(self):
        got = restype_targets(["ALA", "TRP", "UNK", "MSE"])
        self.assertEqual(got.tolist(), [0, 17, IGNORE_INDEX, IGNORE_INDEX])

    def test_decode_logits_is_the_inverse_of_an_argmax(self):
        logits = torch.full((3, N_CLASSES), -10.0)
        for row, cls in enumerate([5, 0, 19]):
            logits[row, cls] = 10.0
        self.assertEqual(decode_logits(logits),
                         [CLASSES[5], CLASSES[0], CLASSES[19]])


class TestZeroInit(unittest.TestCase):
    """The canary the whole of Stage 1a is read against."""

    def test_the_final_linear_starts_at_zero(self):
        head = _head()
        self.assertTrue(torch.all(head.linear.weight == 0))
        self.assertTrue(torch.all(head.linear.bias == 0))

    def test_logits_are_uniform_at_init(self):
        head = _head()
        logits = head(torch.randn(6, C_S))
        self.assertEqual(logits.shape, (6, N_CLASSES))
        self.assertTrue(torch.all(logits == 0))

    def test_the_loss_is_exactly_ln20_at_init(self):
        _, logits, targets, design = _batch()
        loss, metrics = sequence_loss(logits, targets, design)
        self.assertAlmostEqual(float(loss), LN20, places=5)
        self.assertAlmostEqual(float(loss), 2.9957, places=4)
        self.assertEqual(int(metrics["n_residues"]), 3)
        self.assertAlmostEqual(float(metrics["perplexity"]), 20.0, places=3)

    def test_the_head_is_about_eight_thousand_parameters(self):
        head = SequenceHead(c_s=384)
        n = sum(p.numel() for p in head.parameters())
        self.assertEqual(n, 384 * 2 + (384 * 20 + 20))
        self.assertLess(n, 10_000)


class TestEmptyBatchStaysConnected(unittest.TestCase):
    """~40% of batches design nothing. That is the schedule, not a fault."""

    def test_an_empty_mask_gives_exactly_zero(self):
        _, logits, targets, _ = _batch()
        empty = torch.zeros(logits.shape[0], dtype=torch.bool)
        loss, metrics = sequence_loss(logits, targets, empty)
        self.assertEqual(float(loss), 0.0)
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(metrics, {})

    def test_an_empty_mask_is_not_nan(self):
        # The trap this guards: cross_entropy over an empty selection returns
        # NaN, and `aggregate_losses` logs "Skipping..." then adds it anyway
        # (mol/model/loss.py:1591).
        _, logits, targets, _ = _batch()
        empty = torch.zeros(logits.shape[0], dtype=torch.bool)
        loss, _ = sequence_loss(logits, targets, empty)
        self.assertFalse(torch.isnan(loss))

    def test_an_all_ignored_mask_gives_exactly_zero(self):
        # Designed positions whose native identity we cannot grade -- every
        # one a modified residue, say. Same degenerate cross_entropy.
        _, logits, _, design = _batch()
        targets = torch.full((logits.shape[0],), IGNORE_INDEX, dtype=torch.long)
        loss, metrics = sequence_loss(logits, targets, design)
        self.assertEqual(float(loss), 0.0)
        self.assertFalse(torch.isnan(loss))
        self.assertEqual(metrics, {})

    def test_the_empty_zero_keeps_its_grad_fn(self):
        _, logits, targets, _ = _batch()
        empty = torch.zeros(logits.shape[0], dtype=torch.bool)
        loss, _ = sequence_loss(logits, targets, empty)
        self.assertIsNotNone(loss.grad_fn)

    def test_every_head_parameter_gets_a_gradient_on_an_empty_batch(self):
        # THE DDP test. find_unused_parameters is False and nothing else
        # consumes these parameters, so a parameter left with `.grad is None`
        # is a multi-GPU crash that single-GPU testing cannot see.
        head = _head()
        logits = head(torch.randn(8, C_S))
        empty = torch.zeros(8, dtype=torch.bool)
        targets = torch.full((8,), IGNORE_INDEX, dtype=torch.long)
        loss, _ = sequence_loss(logits, targets, empty)
        loss.backward()
        for name, param in head.named_parameters():
            self.assertIsNotNone(param.grad, name)

    def test_a_fresh_constant_would_have_failed_that_test(self):
        # Pins the reason, so nobody "simplifies" the guard back to a scalar.
        head = _head()
        head(torch.randn(8, C_S))
        detached = torch.tensor(0.0, requires_grad=True)
        detached.backward()
        self.assertTrue(all(p.grad is None for p in head.parameters()))


class TestOutOfRangeTargets(unittest.TestCase):
    """`restype_clone` is a STD_RESIDUES index, not a class index."""

    def test_a_native_unk_is_ignored_rather_than_raising(self):
        # 8 such residues were sampled from the prepared set, so this is a
        # real case; cross_entropy would raise "Target 20 is out of bounds".
        _, logits, targets, design = _batch()
        targets = targets.clone()
        targets[0] = STD_RESIDUES["UNK"]  # 20
        loss, metrics = sequence_loss(logits, targets, design)
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(int(metrics["n_residues"]), 2)

    def test_a_nucleotide_index_is_ignored_too(self):
        _, logits, targets, design = _batch()
        targets = targets.clone()
        targets[1] = STD_RESIDUES["A"]  # 21
        loss, metrics = sequence_loss(logits, targets, design)
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(int(metrics["n_residues"]), 2)

    def test_all_targets_out_of_range_is_the_connected_zero(self):
        _, logits, _, design = _batch()
        targets = torch.full((logits.shape[0],), STD_RESIDUES["UNK"],
                             dtype=torch.long)
        loss, _ = sequence_loss(logits, targets, design)
        self.assertEqual(float(loss), 0.0)
        self.assertIsNotNone(loss.grad_fn)


class TestItActuallyLearns(unittest.TestCase):
    """A head that cannot overfit four residues cannot overfit eight PDBs."""

    def test_the_loss_falls_from_ln20_when_trained(self):
        torch.manual_seed(0)
        head = SequenceHead(c_s=C_S)
        s = torch.randn(4, C_S)
        targets = torch.tensor([3, 11, 0, 17])
        design = torch.ones(4, dtype=torch.bool)
        first, _ = sequence_loss(head(s), targets, design)
        self.assertAlmostEqual(float(first), LN20, places=5)

        opt = torch.optim.Adam(head.parameters(), lr=0.1)
        for _ in range(100):
            opt.zero_grad()
            loss, _ = sequence_loss(head(s), targets, design)
            loss.backward()
            opt.step()
        last, metrics = sequence_loss(head(s), targets, design)
        self.assertLess(float(last), 0.1)
        self.assertEqual(float(metrics["recovery"]), 1.0)

    def test_framework_positions_are_not_graded(self):
        # Their identity is an input. Scoring the model for echoing it would
        # reward copying and dilute the gradient by an order of magnitude.
        torch.manual_seed(0)
        head = SequenceHead(c_s=C_S)
        s = torch.randn(6, C_S)
        design = torch.tensor([True, True, False, False, False, False])
        a = torch.tensor([3, 11, 5, 5, 5, 5])
        b = torch.tensor([3, 11, 9, 2, 0, 19])  # framework differs
        loss_a, _ = sequence_loss(head(s), a, design)
        loss_b, _ = sequence_loss(head(s), b, design)
        self.assertEqual(float(loss_a), float(loss_b))


class TestGeometryFlagIsHonest(unittest.TestCase):
    """c_geom is plumbed but its feature extractor is not ported."""

    def test_a_c_geom_head_refuses_to_run_without_geometry(self):
        head = SequenceHead(c_s=C_S, c_geom=4)
        with self.assertRaises(ValueError):
            head(torch.randn(3, C_S))

    def test_a_trunk_only_head_refuses_geometry_it_would_ignore(self):
        head = SequenceHead(c_s=C_S, c_geom=0)
        with self.assertRaises(ValueError):
            head(torch.randn(3, C_S), geom=torch.randn(3, 4))

    def test_geometry_broadcasts_across_a_sample_axis(self):
        head = SequenceHead(c_s=C_S, c_geom=4)
        s = torch.randn(1, 5, C_S)
        geom = torch.randn(3, 5, 4)
        self.assertEqual(head(s, geom).shape, (3, 5, N_CLASSES))


class TestSampleAxisBroadcast(unittest.TestCase):
    def test_a_per_sample_logit_tensor_is_graded_per_sample(self):
        _, logits, targets, design = _batch(n_token=8, n_design=3)
        stacked = logits.unsqueeze(0).expand(4, -1, -1)
        loss, metrics = sequence_loss(stacked, targets, design)
        self.assertAlmostEqual(float(loss), LN20, places=5)
        self.assertEqual(int(metrics["n_residues"]), 3 * 4)


class TestCheckMissingKeys(unittest.TestCase):
    """`load_strict: false` is blunt; this narrows it back down."""

    def test_head_only_misses_are_accepted(self):
        check_missing_keys(["design_sequence_head.linear.weight",
                            "design_sequence_head.norm.bias"], [])

    def test_a_stray_missing_key_raises(self):
        with self.assertRaises(ValueError):
            check_missing_keys(["pairformer_stack.blocks.0.weight"], [])

    def test_an_unexpected_key_raises(self):
        with self.assertRaises(ValueError):
            check_missing_keys([], ["something.else"])


class TestPredDictKey(unittest.TestCase):
    def test_the_logits_key_is_stable(self):
        # The loss looks this up by name; renaming it silently drops the term.
        self.assertEqual(LOGITS_KEY, "design_restype_logits")


if __name__ == "__main__":
    unittest.main()


@unittest.skipUnless(os.environ.get("MOL_SLOW_TESTS"),
                     "builds the full 577M model twice (~160s); "
                     "set MOL_SLOW_TESTS=1")
class TestTheModelIsUnchangedWhenDisabled(unittest.TestCase):
    """The promise that lets everyone else keep `load_strict: True`.

    Measured 2026-12-02 on this branch, which is why the numbers are exact
    rather than approximate:

        head off -> 4,048 keys / 576,788,351 parameters
        head on  -> 4,052 keys, the four extra all `design_sequence_head.*`
        head itself -> 8,468 parameters
    """

    @staticmethod
    def _model(arg_str=""):
        import copy
        from collections.abc import Mapping

        from mol.config import configs as base_configs
        from mol.config import parse_configs
        from mol.config.data import data_configs
        from mol.config.model_type import model_configs
        from mol.model.mol import Mol

        cfg = {**copy.deepcopy(base_configs),
               **{"data": copy.deepcopy(data_configs)}}

        def deep_update(d, u):
            for k, v in u.items():
                if isinstance(v, Mapping) and k in d and isinstance(d[k], Mapping):
                    deep_update(d[k], v)
                else:
                    d[k] = v
            return d

        deep_update(cfg, model_configs["mol-1-base"])
        return Mol(parse_configs(cfg, arg_str=arg_str,
                                 fill_required_with_null=True))

    def test_disabled_adds_no_state_dict_keys(self):
        model = self._model()
        self.assertEqual(len(model.state_dict()), 4048)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 576788351)
        self.assertIsNone(model.design_sequence_head)

    def test_enabled_adds_only_the_heads_own_keys(self):
        off = set(self._model().state_dict())
        model = self._model("--design_sequence_head.enable true "
                            "--load_strict false")
        extra = set(model.state_dict()) - off
        self.assertEqual(extra, {
            "design_sequence_head.norm.weight",
            "design_sequence_head.norm.bias",
            "design_sequence_head.linear.weight",
            "design_sequence_head.linear.bias",
        })
        self.assertEqual(
            sum(p.numel() for n, p in model.named_parameters()
                if "design_sequence_head" in n), 8468)
        # And the load that `load_strict: false` permits is exactly this one.
        check_missing_keys(sorted(extra), [])


class TestLossWiring(unittest.TestCase):
    """`MolLoss` must find the term under the name the model registers it by.

    A mismatch between the `loss_fns` key and the `loss_weight` key is a
    KeyError at `mol/model/loss.py:1581` -- but only on a step where the term
    is registered, so it would survive any test that never enables the head.
    """

    @staticmethod
    def _loss(arg_str=""):
        import copy
        from collections.abc import Mapping

        from mol.config import configs as base_configs
        from mol.config import parse_configs
        from mol.config.data import data_configs
        from mol.config.model_type import model_configs
        from mol.model.loss import MolLoss

        cfg = {**copy.deepcopy(base_configs),
               **{"data": copy.deepcopy(data_configs)}}

        def deep_update(d, u):
            for k, v in u.items():
                if isinstance(v, Mapping) and k in d and isinstance(d[k], Mapping):
                    deep_update(d[k], v)
                else:
                    d[k] = v
            return d

        deep_update(cfg, model_configs["mol-1-base"])
        return MolLoss(parse_configs(cfg, arg_str=arg_str,
                                     fill_required_with_null=True))

    def test_the_weight_is_not_scaled_by_alpha_diffusion(self):
        # The sequence term grades the letter and the diffusion terms grade
        # the place; the two have to be tunable apart. It was `alpha_sequence`
        # on rilango/mol1_gen, which claimed an AF3 provenance it never had.
        mol_loss = self._loss("--loss.weight.design_sequence 0.5")
        self.assertEqual(mol_loss.loss_weight["design_sequence_loss"], 0.5)
        self.assertEqual(mol_loss.alpha_diffusion, 4.0)
        self.assertNotEqual(mol_loss.loss_weight["design_sequence_loss"],
                            0.5 * mol_loss.alpha_diffusion)
        # ...while the diffusion terms are.
        self.assertEqual(mol_loss.loss_weight["mse_loss"], 4.0)

    def test_the_default_weight_is_zero(self):
        self.assertEqual(self._loss().loss_weight["design_sequence_loss"], 0.0)

    def test_aggregate_losses_finds_the_term_by_name(self):
        mol_loss = self._loss("--loss.weight.design_sequence 0.5")
        logits = torch.zeros(4, N_CLASSES, requires_grad=True)
        targets = torch.tensor([1, 2, 3, 4])
        design = torch.ones(4, dtype=torch.bool)
        cum, metrics = mol_loss.aggregate_losses(
            {"design_sequence_loss": lambda: sequence_loss(
                logits, targets, design)})
        self.assertAlmostEqual(float(cum), 0.5 * LN20, places=5)
        self.assertAlmostEqual(float(metrics["design_sequence_loss"]), LN20,
                               places=5)
        self.assertIn("design_sequence_loss/recovery", metrics)

    def test_weight_zero_still_backpropagates_to_the_head(self):
        # The Stage-1c A/B control. `cum_loss + weight * loss` runs
        # unconditionally, so the head keeps receiving a (zero) gradient and
        # DDP stays happy with find_unused_parameters=False.
        mol_loss = self._loss("--loss.weight.design_sequence 0.0")
        head = _head()
        logits = head(torch.randn(4, C_S))
        targets = torch.tensor([1, 2, 3, 4])
        design = torch.ones(4, dtype=torch.bool)
        cum, _ = mol_loss.aggregate_losses(
            {"design_sequence_loss": lambda: sequence_loss(
                logits, targets, design)})
        self.assertEqual(float(cum), 0.0)
        self.assertIsNotNone(cum.grad_fn)
        cum.backward()
        for name, param in head.named_parameters():
            self.assertIsNotNone(param.grad, name)
