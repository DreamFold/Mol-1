"""LoRA adapters, and the four traps that are silent when you hit them.

Task 6 of Stage 1. Each of the four has already cost a cluster-hour on an
earlier branch, and none of them raises:

1. **Wrapping instead of hooking** renames every base weight, so the released
   checkpoint stops loading under `load_strict: True`.
2. **Adapting a fused-kernel module** attaches a hook that never fires. On
   `tri_mul_in`/`tri_mul_out` it is worse than inert: the non-fused fallback
   *does* call the module, so the same adapter applies on one kernel path and
   not the other.
3. **Freezing the new heads** leaves `design_sequence_head` at its zero init,
   emitting uniform logits and a `sequence_loss` pinned at ln(20) = 2.9957.
4. **EMA not tracking the new modules** hides (3) completely, because
   evaluation reads the EMA copy.

(4) is enforced by `mol.design.check_config` and tested in
`tests/test_design_config.py`; the rest are here.
"""

import math
import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn

from mol.model import lora


def _toy(c_in=16, c_out=16):
    """A model whose module names match the real target patterns."""

    class Attention(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear_q = nn.Linear(c_in, c_out)
            self.linear_k = nn.Linear(c_in, c_out)
            self.linear_v = nn.Linear(c_in, c_out)
            self.linear_o = nn.Linear(c_out, c_out)

        def forward(self, x):
            return self.linear_o(self.linear_q(x) + self.linear_k(x)
                                 + self.linear_v(x))

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.attention = Attention()

        def forward(self, x):
            return self.attention(x)

    class Toy(nn.Module):
        """Nested one level, because the real patterns are `*.attention.*`
        and a flat `attention.linear_q` would not match them -- the toy has
        to exercise the same globs the model does."""

        def __init__(self):
            super().__init__()
            self.blocks = nn.ModuleList([Block()])
            self.design_sequence_head = nn.Linear(c_out, 20)

        def forward(self, x):
            return self.design_sequence_head(self.blocks[0](x))

    torch.manual_seed(0)
    return Toy()


class TestInjectionIsANoOp(unittest.TestCase):
    """`inject` must be safe to call before measuring a baseline."""

    def test_lora_b_starts_at_zero(self):
        model = _toy()
        lora.inject(model)
        for _, module in lora.injected_modules(model):
            self.assertTrue(torch.all(module.lora_B == 0))
            self.assertFalse(torch.all(module.lora_A == 0))

    def test_the_output_is_bit_identical_at_init(self):
        model = _toy()
        x = torch.randn(4, 16)
        before = model(x)
        lora.inject(model)
        after = model(x)
        self.assertTrue(torch.equal(before, after))

    def test_base_weight_names_are_unchanged(self):
        # The whole reason for a hook rather than a wrapper: wrapping renames
        # `...linear_q.weight` to `...linear_q.base.weight` and the released
        # checkpoint stops loading.
        model = _toy()
        before = set(model.state_dict())
        lora.inject(model)
        after = set(model.state_dict())
        self.assertTrue(before <= after)
        added = after - before
        self.assertTrue(all(k.endswith(("lora_A", "lora_B")) for k in added))
        self.assertEqual(len(added), 8)  # 4 linears x 2 tensors

    def test_the_targeted_module_keeps_its_type(self):
        model = _toy()
        lora.inject(model)
        self.assertIsInstance(model.blocks[0].attention.linear_q, nn.Linear)


class TestItActuallyAdapts(unittest.TestCase):
    def test_a_trained_adapter_changes_the_output(self):
        model = _toy()
        lora.inject(model)
        x = torch.randn(4, 16)
        before = model(x).clone()
        with torch.no_grad():
            model.blocks[0].attention.linear_q.lora_B.normal_(0, 0.1)
        self.assertFalse(torch.equal(before, model(x)))

    def test_the_base_weights_are_never_written_to(self):
        model = _toy()
        base = model.blocks[0].attention.linear_q.weight.detach().clone()
        lora.inject(model)
        lora.mark_only_lora_trainable(model)
        opt = torch.optim.Adam([p for p in model.parameters()
                                if p.requires_grad], lr=0.1)
        for _ in range(5):
            opt.zero_grad()
            model(torch.randn(4, 16)).sum().backward()
            opt.step()
        self.assertTrue(torch.equal(base, model.blocks[0].attention.linear_q.weight))

    def test_set_enabled_false_restores_the_base_output_exactly(self):
        model = _toy()
        x = torch.randn(4, 16)
        base = model(x).clone()
        lora.inject(model)
        with torch.no_grad():
            model.blocks[0].attention.linear_q.lora_B.normal_(0, 0.1)
        self.assertFalse(torch.equal(base, model(x)))
        lora.set_enabled(model, False)
        # Exact, not approximate -- this is the A/B the plan relies on.
        self.assertTrue(torch.equal(base, model(x)))

    def test_scaling_follows_alpha_over_r(self):
        model = _toy()
        lora.inject(model, lora.LoRAConfig(r=4, alpha=16.0))
        self.assertAlmostEqual(model.blocks[0].attention.linear_q._lora_scaling, 4.0)


class TestTheFusedKernelGuard(unittest.TestCase):
    """Trap 2. A hook on these would never fire."""

    def test_unsafe_names_are_refused_loudly(self):
        class WithTriMul(nn.Module):
            def __init__(self):
                super().__init__()
                self.tri_mul_in = nn.Module()
                self.tri_mul_in.linear_q = nn.Linear(8, 8)

        model = WithTriMul()
        with self.assertRaises(ValueError) as ctx:
            lora.inject(model, lora.LoRAConfig(targets=("*.linear_q",)))
        self.assertIn("fused kernel", str(ctx.exception))

    def test_linear_nobias_z_is_refused(self):
        class WithPairBias(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear_nobias_z = nn.Linear(8, 8)

        with self.assertRaises(ValueError):
            lora.inject(WithPairBias(),
                        lora.LoRAConfig(targets=("*linear_nobias_z",)))

    def test_openfold_linear_is_caught_by_type_not_just_by_name(self):
        # A layout change could move it out from under the name patterns.
        from mol.model.triangular.layers import OpenfoldLinear

        class Odd(nn.Module):
            def __init__(self):
                super().__init__()
                self.somewhere_else = OpenfoldLinear(8, 8)

        with self.assertRaises(ValueError):
            lora.inject(Odd(), lora.LoRAConfig(targets=("*.somewhere_else",)))

    def test_allow_unsafe_skips_rather_than_raising(self):
        class Mixed(nn.Module):
            def __init__(self):
                super().__init__()
                self.tri_mul_in = nn.Module()
                self.tri_mul_in.linear_q = nn.Linear(8, 8)
                self.attention = nn.Module()
                self.attention.linear_q = nn.Linear(8, 8)

        model = Mixed()
        report = lora.inject(model, lora.LoRAConfig(
            targets=("*.linear_q",), allow_unsafe_targets=True))
        self.assertEqual(report.adapted, ["attention.linear_q"])
        self.assertEqual(report.skipped_unsafe, ["tri_mul_in.linear_q"])

    def test_matching_nothing_raises_rather_than_training_nothing(self):
        with self.assertRaises(ValueError):
            lora.inject(_toy(), lora.LoRAConfig(targets=("*.nonexistent",)))

    def test_unused_adapters_catches_a_hook_that_never_fires(self):
        # The empirical backstop: UNSAFE_TARGETS can only list the bypasses
        # we already know about.
        model = _toy()
        lora.inject(model)
        lora.reset_call_counts(model)
        self.assertEqual(len(lora.unused_adapters(model)), 4)
        model(torch.randn(2, 16))
        self.assertEqual(lora.unused_adapters(model), [])


class TestFreezing(unittest.TestCase):
    """Trap 3. A frozen head is invisible in the training curve."""

    def test_only_adapters_and_named_extras_stay_trainable(self):
        model = _toy()
        lora.inject(model)
        trainable, frozen = lora.mark_only_lora_trainable(model)
        self.assertGreater(trainable, 0)
        self.assertGreater(frozen, 0)
        names = {n for n, p in model.named_parameters() if p.requires_grad}
        self.assertTrue(all("lora_" in n or "design_sequence_head" in n
                            for n in names), names)

    def test_the_sequence_head_is_trainable_by_default(self):
        model = _toy()
        lora.inject(model)
        lora.mark_only_lora_trainable(model)
        self.assertTrue(model.design_sequence_head.weight.requires_grad)
        self.assertTrue(model.design_sequence_head.bias.requires_grad)

    def test_a_pattern_that_matches_nothing_warns(self):
        # Almost always a renamed module, and the symptom -- a head that
        # never learns -- reads as a modelling failure rather than wiring.
        model = _toy()
        lora.inject(model)
        with self.assertLogs("mol.model.lora", level="WARNING") as logged:
            lora.mark_only_lora_trainable(model, also_trainable=("typo_head",))
        self.assertIn("FROZEN", "".join(logged.output))

    def test_freezing_before_injecting_raises(self):
        with self.assertRaises(ValueError):
            lora.mark_only_lora_trainable(_toy())

    def test_the_base_weights_receive_no_gradient(self):
        model = _toy()
        lora.inject(model)
        lora.mark_only_lora_trainable(model)
        model(torch.randn(4, 16)).sum().backward()
        self.assertIsNone(model.blocks[0].attention.linear_q.weight.grad)
        self.assertIsNotNone(model.blocks[0].attention.linear_q.lora_A.grad)
        self.assertIsNotNone(model.blocks[0].attention.linear_q.lora_B.grad)


class TestPersistence(unittest.TestCase):
    def test_an_adapter_round_trips(self):
        model = _toy()
        cfg = lora.LoRAConfig(r=4, alpha=8.0)
        lora.inject(model, cfg)
        with torch.no_grad():
            model.blocks[0].attention.linear_q.lora_B.normal_(0, 0.1)
        x = torch.randn(4, 16)
        expected = model(x).clone()

        with tempfile.TemporaryDirectory() as tmp:
            path = lora.save_adapter(model, Path(tmp) / "a.pt", cfg)
            fresh = _toy()
            loaded_cfg, _ = lora.load_adapter(fresh, path)
        self.assertEqual(loaded_cfg.r, 4)
        self.assertTrue(torch.allclose(expected, fresh(x)))

    def test_a_rank_mismatch_raises_rather_than_loading_garbage(self):
        model = _toy()
        lora.inject(model, lora.LoRAConfig(r=4))
        state = lora.lora_state_dict(model)
        other = _toy()
        lora.inject(other, lora.LoRAConfig(r=8))
        with self.assertRaises(ValueError):
            lora.load_lora_state_dict(other, state)

    def test_the_adapter_is_only_the_adapter(self):
        model = _toy()
        lora.inject(model)
        state = lora.lora_state_dict(model)
        self.assertTrue(all(k.endswith(("lora_A", "lora_B")) for k in state))
        self.assertEqual(len(state), 8)


class TestMerging(unittest.TestCase):
    def test_merge_reproduces_the_adapted_output(self):
        model = _toy()
        lora.inject(model)
        with torch.no_grad():
            model.blocks[0].attention.linear_q.lora_B.normal_(0, 0.1)
        x = torch.randn(4, 16)
        expected = model(x).clone()
        lora.merge(model)
        self.assertTrue(lora.is_merged(model))
        self.assertTrue(torch.allclose(expected, model(x), atol=1e-6))

    def test_unmerge_restores_the_weight_to_within_float_noise(self):
        # Exact in real arithmetic, NOT bit-exact in fp32 -- which is why
        # set_enabled, not merge/unmerge, is the A/B mechanism.
        model = _toy()
        lora.inject(model)
        with torch.no_grad():
            model.blocks[0].attention.linear_q.lora_B.normal_(0, 0.1)
        base = model.blocks[0].attention.linear_q.weight.detach().clone()
        lora.merge(model)
        lora.unmerge(model)
        self.assertFalse(lora.is_merged(model))
        self.assertTrue(torch.allclose(base, model.blocks[0].attention.linear_q.weight,
                                       atol=1e-6))

    def test_saving_a_merged_model_raises(self):
        model = _toy()
        cfg = lora.LoRAConfig()
        lora.inject(model, cfg)
        lora.merge(model)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                lora.save_adapter(model, Path(tmp) / "a.pt", cfg)


class TestRemove(unittest.TestCase):
    def test_remove_restores_the_stock_module_tree(self):
        model = _toy()
        before = set(model.state_dict())
        x = torch.randn(4, 16)
        expected = model(x).clone()
        lora.inject(model)
        self.assertEqual(lora.remove(model), 4)
        self.assertEqual(set(model.state_dict()), before)
        self.assertTrue(torch.equal(expected, model(x)))
        self.assertFalse(hasattr(model.blocks[0].attention.linear_q, "lora_A"))


class TestConfigValidation(unittest.TestCase):
    def test_rank_must_be_positive(self):
        with self.assertRaises(ValueError):
            lora.LoRAConfig(r=0)

    def test_alpha_must_be_positive(self):
        with self.assertRaises(ValueError):
            lora.LoRAConfig(alpha=0.0)

    def test_empty_targets_is_refused(self):
        with self.assertRaises(ValueError):
            lora.LoRAConfig(targets=())

    def test_the_config_round_trips_through_a_dict(self):
        cfg = lora.LoRAConfig(r=8, alpha=16.0, dropout=0.1,
                              targets=("*.linear_q",))
        self.assertEqual(lora.LoRAConfig.from_dict(cfg.to_dict()), cfg)


if __name__ == "__main__":
    unittest.main()


class TestTargetSets(unittest.TestCase):
    """The `lora.targets` config string, resolved in one place.

    Shared by `MolTrainer.init_model` and `mol.design.check_config`, so a
    name that passes preflight cannot fail at injection.
    """

    def test_attention_is_the_default_ladder_rung(self):
        self.assertEqual(lora.resolve_targets("attention"),
                         lora.ATTENTION_TARGETS)

    def test_transitions_extend_rather_than_replace(self):
        got = lora.resolve_targets("attention+transitions")
        self.assertEqual(got,
                         lora.ATTENTION_TARGETS + lora.TRANSITION_TARGETS)
        self.assertTrue(set(lora.ATTENTION_TARGETS) <= set(got))

    def test_an_unknown_name_says_what_the_options_were(self):
        with self.assertRaises(ValueError) as ctx:
            lora.resolve_targets("everything")
        self.assertIn("attention+transitions", str(ctx.exception))


class TestApplyLr:
    """
    xid 334 trained its adapters at 1.8e-3 while logging
    "overriding lr 0.0018 -> 0.0003". Setting `lr` and `adam.lr` is not
    enough: `af3_lr_scheduler.lr` is a GlobalConfigValue resolved at parse
    time, and AlphaFold3LRScheduler rewrites every param group from its own
    copy, so the scheduler beats the optimizer.
    """

    def _configs(self):
        from mol.config.base import configs as base
        from mol.config.data import data_configs
        from mol.config.parser import parse_configs

        return parse_configs({**base, "data": data_configs}, arg_str="",
                             fill_required_with_null=True)

    def test_the_scheduler_lr_is_updated_not_just_the_optimizer(self):
        from mol.model.lora import apply_lr

        c = self._configs()
        assert c.af3_lr_scheduler.lr == c.lr == c.adam.lr      # all 1.8e-3
        apply_lr(c, 3e-4)
        assert c.af3_lr_scheduler.lr == 3e-4, "the scheduler still wins"
        assert c.lr == 3e-4 and c.adam.lr == 3e-4

    def test_every_lr_the_trainer_reads_is_covered(self):
        """A new lr-bearing config block must be added to LR_KEYS."""
        from mol.model.lora import LR_KEYS, apply_lr

        c = self._configs()
        apply_lr(c, 3e-4)
        stale = [k for k, v in c.to_dict().items()
                 if isinstance(v, dict) and isinstance(v.get("lr"), float)
                 and v["lr"] != 3e-4 and k != "lora"]
        assert not stale, f"lr not overridden in {stale}; add them to {LR_KEYS}"

    def test_it_reports_what_it_changed(self):
        from mol.model.lora import apply_lr

        c = self._configs()
        assert "af3_lr_scheduler.lr" in apply_lr(c, 3e-4)
        assert apply_lr(c, 3e-4) == []        # idempotent, nothing left to do

    def test_a_missing_block_is_skipped_not_created(self):
        from mol.model.lora import apply_lr

        c = self._configs()
        apply_lr(c, 3e-4, keys=("lr", "no_such_block.lr"))
        assert "no_such_block" not in c.to_dict()


class TestAtomInputProjection(unittest.TestCase):
    """`lora.train_atom_inputs` -- the codebook's per-slot input map.

    Under the codebook every reference field on a designed slot is masked
    to a constant: `ref_pos` to the origin, `element` to carbon, `ref_mask`
    to 1, `ref_charge` to 0. The only thing separating slot 0 from slot 13
    is `ref_atom_name_chars`, and the projection that reads it --
    `AtomAttentionEncoder.linear_no_bias_f` -- matches no attention glob, so
    `targets=attention` leaves it frozen at weights pretrained on real PDB
    atom names that have never included `DS00`.

    These tests use the REAL `AtomAttentionEncoder`, not a toy with a
    same-named attribute, because the whole point is that the constant and
    the model agree. A toy would still pass if the module were renamed.
    """

    def _encoder_model(self):
        from mol.model.modules.transformer import AtomAttentionEncoder

        class Wrapped(nn.Module):
            """Mirrors the real nesting: the encoder lives under the
            diffusion module, and there is an attention block elsewhere for
            `inject` to find -- `mark_only_lora_trainable` refuses to run
            on a model with no adapters."""

            def __init__(self):
                super().__init__()
                self.blocks = nn.ModuleList([_toy().blocks[0]])
                self.atom_attention_encoder = AtomAttentionEncoder(
                    has_coords=False, c_token=32, c_atom=16, c_atompair=4,
                    c_s=32, c_z=16, n_blocks=1, n_heads=2,
                    n_queries=4, n_keys=8)

        torch.manual_seed(0)
        return Wrapped()

    def test_the_projection_the_constant_names_really_exists(self):
        """If `linear_no_bias_f` is ever renamed, `also_trainable` would
        warn into a log nobody reads and the run would silently be the
        frozen one again."""
        model = self._encoder_model()
        self.assertTrue(hasattr(model.atom_attention_encoder,
                                "linear_no_bias_f"))
        matched = [n for n, _ in model.named_parameters()
                   if any(e in n for e in lora.ATOM_INPUT_TRAINABLE)]
        self.assertEqual(
            matched, ["atom_attention_encoder.linear_no_bias_f.weight"],
            f"the substring should match exactly the projection, got {matched}")

    def test_it_is_frozen_by_default(self):
        """The default must not change: in sequence mode designed residues
        keep real atom names, so there is no unseen vocabulary to learn."""
        model = self._encoder_model()
        lora.inject(model)
        lora.mark_only_lora_trainable(model)
        self.assertFalse(
            model.atom_attention_encoder.linear_no_bias_f.weight.requires_grad)

    def test_opting_in_unfreezes_it(self):
        model = self._encoder_model()
        lora.inject(model)
        lora.mark_only_lora_trainable(
            model,
            also_trainable=lora.DEFAULT_ALSO_TRAINABLE
            + lora.ATOM_INPUT_TRAINABLE)
        self.assertTrue(
            model.atom_attention_encoder.linear_no_bias_f.weight.requires_grad)

    def test_opting_in_unfreezes_nothing_else(self):
        """The reason to prefer a named constant over a free-form glob: a
        broad pattern that also caught `linear_no_bias_d` or the attention
        projections would quietly turn this into a much larger finetune."""
        model = self._encoder_model()
        lora.inject(model)
        base = {n for n, p in model.named_parameters() if p.requires_grad}
        lora.mark_only_lora_trainable(model)
        default = {n for n, p in model.named_parameters() if p.requires_grad}
        lora.mark_only_lora_trainable(
            model,
            also_trainable=lora.DEFAULT_ALSO_TRAINABLE
            + lora.ATOM_INPUT_TRAINABLE)
        opted = {n for n, p in model.named_parameters() if p.requires_grad}
        del base
        self.assertEqual(
            opted - default, {"atom_attention_encoder.linear_no_bias_f.weight"})

    def test_the_knob_defaults_to_off_in_the_config(self):
        from mol.config.base import basic_configs

        self.assertIs(basic_configs["lora"]["train_atom_inputs"], False)
