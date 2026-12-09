"""The antibody-design config switches, and the promise that they are off.

Task 1 of Stage 1. These tests assert one thing above all: a run that does
not ask for design behaves exactly as it did before the design code existed.
That is what lets the released `mol-1-base` checkpoint keep loading with
`load_strict: True` for everyone else.
"""

import pathlib
import copy
import tempfile
import unittest
from collections.abc import Mapping
from pathlib import Path

from mol.config import configs as base_configs
from mol.config import parse_configs
from mol.config.data import data_configs
from mol.config.model_type import model_configs
from mol.config.parser import save_config

#: Mol("mol-1-base") on this branch, with every design switch off.
#: Task 6 adds the sequence head; its test must show this number UNCHANGED
#: when the head is disabled, and larger only when it is enabled. Measured,
#: not guessed: 576.8M parameters across these keys.
BASELINE_STATE_DICT_KEYS = 4048


def build(arg_str: str = "", with_model: bool = False):
    """The trainer's own config path, from `mol/runner/train.py:749-780`."""
    cfg = {**copy.deepcopy(base_configs), **{"data": copy.deepcopy(data_configs)}}
    if with_model:
        def deep_update(d, u):
            for k, v in u.items():
                if isinstance(v, Mapping) and k in d and isinstance(d[k], Mapping):
                    deep_update(d[k], v)
                else:
                    d[k] = v
            return d
        deep_update(cfg, model_configs["mol-1-base"])
    return parse_configs(cfg, arg_str=arg_str, fill_required_with_null=True)


class TestDefaultsAreOff(unittest.TestCase):
    """The whole point of Task 1."""

    def setUp(self):
        self.cfg = build()

    def test_every_design_switch_defaults_off(self):
        self.assertFalse(self.cfg.design_sequence_head.enable)
        self.assertFalse(self.cfg.lora.enable)
        self.assertEqual(self.cfg.loss.weight.design_sequence, 0.0)

    def test_strict_loading_is_still_the_default(self):
        # If this ever flips, a genuine architecture mismatch stops being an
        # exception and becomes a model that trains badly for a day.
        self.assertTrue(self.cfg.load_strict)

    def test_untouched_loss_weights_keep_their_values(self):
        self.assertEqual(self.cfg.loss.weight.alpha_diffusion, 4.0)
        self.assertEqual(self.cfg.loss.weight.alpha_distogram, 3e-2)
        self.assertEqual(self.cfg.loss.weight.alpha_confidence, 1e-4)


class TestAlphaSequencePlacement(unittest.TestCase):
    def test_it_lives_beside_the_other_loss_weights(self):
        # MolLoss reads `configs.loss.weight.*`; anywhere else and it would be
        # silently unreadable rather than loudly absent.
        self.assertIn("design_sequence", build().loss.weight)

    def test_it_is_independent_of_alpha_diffusion(self):
        # design_sequence grades the LETTER, alpha_diffusion grades the PLACE.
        # Changing one must not move the other.
        cfg = build("--loss.weight.alpha_diffusion 8.0")
        self.assertEqual(cfg.loss.weight.alpha_diffusion, 8.0)
        self.assertEqual(cfg.loss.weight.design_sequence, 0.0)


class TestCommandLineOverrides(unittest.TestCase):
    """Every leaf is auto-registered as `--dotted.key value` by the parser."""

    def test_booleans_ints_and_floats_all_coerce(self):
        cfg = build("--lora.enable true --lora.rank 8 --lora.alpha 16.0 "
                    "--design_sequence_head.enable true "
                    "--loss.weight.design_sequence 0.5")
        self.assertIs(cfg.lora.enable, True)
        self.assertEqual(cfg.lora.rank, 8)
        self.assertIsInstance(cfg.lora.rank, int)
        self.assertEqual(cfg.lora.alpha, 16.0)
        self.assertIsInstance(cfg.lora.alpha, float)
        self.assertIs(cfg.design_sequence_head.enable, True)
        self.assertEqual(cfg.loss.weight.design_sequence, 0.5)

    def test_adapter_lr_is_separate_from_the_top_level_lr(self):
        # 3e-4, not the top-level 1.8e-3. Measured at 1e-3 the adapter delta
        # exceeded the weight it modifies on 14 of 445 matrices, peaking 18x.
        cfg = build()
        self.assertEqual(cfg.lora.lr, 3e-4)
        self.assertNotEqual(cfg.lora.lr, cfg.lr)

    def test_overriding_one_switch_leaves_the_others_off(self):
        cfg = build("--lora.enable true")
        self.assertTrue(cfg.lora.enable)
        self.assertFalse(cfg.design_sequence_head.enable)
        self.assertEqual(cfg.loss.weight.design_sequence, 0.0)


class TestRoundTrip(unittest.TestCase):
    def test_the_new_blocks_survive_the_startup_yaml_dump(self):
        # init_basics() writes <base_dir>/<run_name>/config.yaml at startup;
        # a block that cannot serialise would crash a run at minute zero.
        cfg = build("--lora.enable true --design_sequence_head.enable true")
        path = Path(tempfile.mkdtemp()) / "config.yaml"
        save_config(cfg, str(path))
        text = path.read_text()
        for key in ("lora", "design_sequence_head", "design_sequence",
                    "use_coordinates", "targets"):
            self.assertIn(key, text)


class TestModelConfigInteraction(unittest.TestCase):
    def test_the_model_preset_does_not_clobber_the_design_switches(self):
        # train.py deep-updates mol-1-base over the base config before the
        # second parse. A preset key colliding with ours would silently win.
        cfg = build(with_model=True)
        self.assertFalse(cfg.design_sequence_head.enable)
        self.assertFalse(cfg.lora.enable)
        self.assertEqual(cfg.loss.weight.design_sequence, 0.0)

    def test_design_switches_are_not_in_the_model_preset(self):
        preset = model_configs["mol-1-base"]
        for key in ("design_sequence_head", "lora"):
            self.assertNotIn(key, preset)


if __name__ == "__main__":
    unittest.main()


class TestPreflight(unittest.TestCase):
    """`mol.design.check_config` -- every case here is otherwise silent.

    Silent meaning: the run starts, consumes GPU hours, logs a plausible loss
    curve, and learns nothing. The preflight is called from
    `MolTrainer.__init__` before anything is built.
    """

    def test_all_off_is_a_no_op(self):
        from mol.design import check_config
        self.assertEqual(check_config(build()),
                         {"sequence_head": False, "lora": False, "mask_channel": False, "epitope": False, "codebook": False})

    def test_loss_weight_without_a_head_raises(self):
        # Nothing would ever emit sequence logits.
        from mol.design import DesignConfigError, check_config
        with self.assertRaises(DesignConfigError):
            check_config(build("--loss.weight.design_sequence 0.5"))

    def test_enabling_a_module_under_strict_loading_raises(self):
        # New modules add state-dict keys the released checkpoint lacks.
        from mol.design import DesignConfigError, check_config
        with self.assertRaises(DesignConfigError):
            check_config(build("--design_sequence_head.enable true "
                               "--loss.weight.design_sequence 0.5"))
        with self.assertRaises(DesignConfigError):
            check_config(build("--lora.enable true --load_strict true"))

    def test_ema_that_does_not_cover_the_new_modules_raises(self):
        # The EMA copy would stay at init while the live weights trained, and
        # evaluation reads the EMA copy. Invisible in the training curve.
        from mol.design import DesignConfigError, check_config
        with self.assertRaises(DesignConfigError):
            check_config(build("--design_sequence_head.enable true "
                               "--loss.weight.design_sequence 0.5 "
                               "--load_strict false --ema_decay 0.999 "
                               "--ema_mutable_param_keywords pairformer"))

    def test_the_default_ema_keyword_list_covers_everything(self):
        # `EMA` strips blank keywords and, left with none, updates EVERY
        # parameter -- so the shipped default `[""]` already covers the new
        # modules. Rejecting it would refuse to start a correct run.
        from mol.design import check_config
        out = check_config(build("--design_sequence_head.enable true "
                                 "--loss.weight.design_sequence 0.5 "
                                 "--load_strict false --ema_decay 0.999"))
        self.assertEqual(out, {"sequence_head": True, "lora": False, "mask_channel": False, "epitope": False, "codebook": False})

    def test_a_correct_design_config_passes(self):
        from mol.design import check_config
        out = check_config(build(
            "--design_sequence_head.enable true --lora.enable true "
            "--loss.weight.design_sequence 0.5 --load_strict false "
            "--ema_decay 0.999 "
            "--ema_mutable_param_keywords lora_,design_sequence_head"))
        self.assertEqual(out, {"sequence_head": True, "lora": True, "mask_channel": False, "epitope": False, "codebook": False})

    def test_a_head_with_zero_weight_warns_but_does_not_raise(self):
        # The design_sequence = 0 A/B control is a legitimate configuration.
        from mol.design import check_config
        with self.assertLogs("mol.design", level="WARNING") as logged:
            check_config(build("--design_sequence_head.enable true "
                               "--load_strict false"))
        self.assertIn("2.9957", "".join(logged.output))


class TestPreflightTask5(unittest.TestCase):
    """Guards added with the sequence head (Task 5)."""

    BASE = ("--design_sequence_head.enable true --load_strict false "
            "--loss.weight.design_sequence 0.5 --data.design.enable true ")

    def test_use_coordinates_is_refused_while_geometry_is_unported(self):
        # Otherwise the head is built with c_geom=0 and the flag is a lie.
        from mol.design import DesignConfigError, check_config
        with self.assertRaises(DesignConfigError):
            check_config(build(self.BASE
                               + "--design_sequence_head.use_coordinates true"))

    def test_confidence_only_finetuning_is_refused(self):
        # It asserts alpha_diffusion == 0, leaving the sequence head as the
        # only gradient into the trunk.
        from mol.design import DesignConfigError, check_config
        with self.assertRaises(DesignConfigError):
            check_config(build(self.BASE + "--train_confidence_only true"))

    def test_a_head_without_the_blanker_warns(self):
        # Nothing is blanked, so the loss reads exactly 0.0 forever -- which
        # is a different signature from the 2.9957 of an untrained head.
        from mol.design import check_config
        with self.assertLogs("mol.design", level="WARNING") as logged:
            check_config(build("--design_sequence_head.enable true "
                               "--load_strict false "
                               "--loss.weight.design_sequence 0.5"))
        self.assertIn("0.0", "".join(logged.output))

    def test_the_full_task5_config_passes(self):
        from mol.design import check_config
        self.assertEqual(check_config(build(self.BASE)),
                         {"sequence_head": True, "lora": False, "mask_channel": False, "epitope": False, "codebook": False})


class TestPreflightFvTrim(unittest.TestCase):
    """`crop_to_fv` with no spans table is a trim that never runs.

    `dataset.py:373` reads an empty `fv_spans_path` as "no spans" and
    disables the trim without a word, so the run keeps both constant domains
    in the crop and the antigen gets a fraction of the budget the config
    implies. Measured on xid 389: not one residue trimmed in 44 samples.
    """

    ON = "--data.design.enable true --data.design.crop_to_fv true "

    def test_crop_to_fv_without_a_spans_path_is_refused(self):
        from mol.design import DesignConfigError, check_config
        with self.assertRaises(DesignConfigError) as caught:
            check_config(build(self.ON))
        self.assertIn("fv_spans_path", str(caught.exception))

    def test_a_spans_path_that_does_not_exist_is_refused(self):
        """Read lazily at the first sample, so otherwise it surfaces as a
        dataloader worker crash minutes in."""
        from mol.design import DesignConfigError, check_config
        with self.assertRaises(DesignConfigError) as caught:
            check_config(build(self.ON + "--data.design.fv_spans_path /nope.parquet"))
        self.assertIn("does not exist", str(caught.exception))

    def test_a_real_spans_path_passes(self):
        import tempfile
        from mol.design import check_config
        with tempfile.NamedTemporaryFile(suffix=".parquet") as handle:
            check_config(build(self.ON
                               + f"--data.design.fv_spans_path {handle.name}"))

    def test_turning_the_trim_off_passes(self):
        from mol.design import check_config
        check_config(build("--data.design.enable true "
                           "--data.design.crop_to_fv false"))

    def test_the_guard_is_silent_when_blanking_is_off(self):
        """A folding run carries the default `crop_to_fv: True` and has no
        blanker, so it must not be refused."""
        from mol.design import check_config
        check_config(build(""))


class TestPreflightLoRA(unittest.TestCase):
    """Guards added with the LoRA port (Task 6)."""

    BASE = "--lora.enable true --load_strict false "

    def test_an_unknown_target_set_is_refused_before_the_model_is_built(self):
        from mol.design import DesignConfigError, check_config
        with self.assertRaises(DesignConfigError):
            check_config(build(self.BASE + "--lora.targets everything"))

    def test_both_valid_target_sets_pass(self):
        from mol.design import check_config
        for targets in ("attention", "attention+transitions"):
            out = check_config(build(self.BASE + f"--lora.targets {targets}"))
            self.assertEqual(out, {"sequence_head": False, "lora": True, "mask_channel": False, "epitope": False, "codebook": False})

    def test_a_zero_rank_is_refused(self):
        from mol.design import DesignConfigError, check_config
        with self.assertRaises(DesignConfigError):
            check_config(build(self.BASE + "--lora.rank 0"))

    def test_the_shipped_adapter_lr_is_the_measured_one(self):
        # 3e-4, not 1e-3: at 1e-3 (xid 284) the delta exceeded the weight it
        # modifies on 14 of 445 matrices, peaking 18x. Note the top-level
        # `lr` ships at 1.8e-3, which is why init_model overrides it.
        cfg = build()
        self.assertEqual(cfg.lora.lr, 3e-4)
        self.assertGreater(cfg.adam.lr, cfg.lora.lr)


class TestWandbConfigIsReadable:
    """
    `wandb.init(config=vars(self.configs))` logged the ConfigDict's own
    attributes -- _fields, _locked, _sort_keys -- with the real config buried
    inside _fields as YAML strings. Reading xid 334's settings meant parsing
    that by hand.
    """

    def test_to_dict_is_what_gets_logged(self):
        # The call is now two statements rather than one -- the dict is
        # built, `submit_command` is added to it, and the result is passed
        # -- so this asserts the assignment and the hand-off separately.
        # The guard is unchanged: to_dict(), never vars().
        source = (pathlib.Path(__file__).resolve().parents[1]
                  / "mol" / "runner" / "train.py").read_text()
        assert "config = self.configs.to_dict()" in source
        assert "config=config," in source
        assert "config=vars(self.configs)" not in source

    def test_to_dict_exposes_the_settings_a_reader_wants(self):
        from mol.config.base import configs as base
        from mol.config.data import data_configs
        from mol.config.parser import parse_configs

        d = parse_configs({**base, "data": data_configs}, arg_str="",
                          fill_required_with_null=True).to_dict()
        assert not any(k.startswith("_") for k in d), "ConfigDict internals leaked"
        for key in ("lora", "design_sequence_head", "loss", "lr", "data"):
            assert key in d, key
        assert isinstance(d["lora"]["rank"], int)       # values, not YAML text
