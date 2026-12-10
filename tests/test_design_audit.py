"""
mol.design.audit -- does the pipeline produce the data.design.* it was given?

Three kinds of check, and the tests are weighted towards the third because
it is the one that found a real defect on its first run: a knob switched on
in the config that had never once had an effect.

 1. rates     -- a configured share against a drawn one, with an interval
 2. invariants-- per-sample promises; one violation is a bug
 3. inert     -- knobs that are on and did nothing, visible only in aggregate
"""

from __future__ import annotations

import sys
import unittest

import numpy as np
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from mol.design.audit import DesignAudit, observe_sample  # noqa: E402

CONFIG = {
    "enable": True,
    "full_fold": 0.2, "loop_fold": 0.2, "loop_design": 0.6,
    "loop_design_rate": 0.5, "mask_full_prob": 0.5, "mask_ratio_min": 0.15,
    "crop_to_fv": True, "context_cutoff": 8.0, "fv_spans_path": "",
    "crop_mode": "paratope", "crop_spatial_only": True,
    "specify_binding_sites": True,
    "specify_binding": 0.15, "specify_not_binding": 0.075,
    "specify_binding_not_binding": 0.075, "specify_none": 0.7,
    "binding_atom_cutoff": 5.0, "binding_noise_std": 1.0,
}


def obs(mode="loop_design", *, blanked=10, window=10, window_size=3,
        trimmed=100, task="specify_none", contacts=0, n_binding=0,
        n_not_binding=0, design_post=None, binding_post=0,
        banked=228, crop_tokens=384):
    """One observation, with everything conforming unless overridden.

    `banked` defaults to a set that FITS the crop, so the blanked-token
    guarantee applies by default; raise it above `crop_tokens` to exercise
    the case where the crop never made the promise.
    """
    return {
        "banked_paratope": banked,
        "banked_epitope": banked,
        "crop_tokens": crop_tokens,
        "mode": mode,
        "window_size": window_size,
        "blanked_residues": blanked,
        "window_residues": window,
        "full_window": (blanked == window) if window else None,
        "mask_ratio": (blanked / window) if window else None,
        "trimmed_residues": trimmed,
        "dropped_chains": 0,
        "binding_task": task,
        "binding_contacts": contacts,
        "n_binding": n_binding,
        "n_not_binding": n_not_binding,
        "design_tokens_post_crop": blanked if design_post is None else design_post,
        "binding_tokens_post_crop": binding_post,
        "has_binding_feature": True,
    }


def audit_of(samples, **cfg):
    a = DesignAudit({**CONFIG, **cfg})
    for sample in samples:
        a.observe(sample)
    return a


def rate(a, name):
    return next(r for r in a.rates() if r.name == name)


class TestRates(unittest.TestCase):
    def test_a_matching_mix_conforms(self):
        a = audit_of([obs("full_fold", blanked=0, window=0)] * 20
                     + [obs("loop_fold", blanked=0, window=0)] * 20
                     + [obs("loop_design")] * 60)
        for mode in ("full_fold", "loop_fold", "loop_design"):
            self.assertTrue(rate(a, f"mode.{mode}").conforms, mode)

    def test_a_mix_that_is_not_the_configured_one_is_caught(self):
        """The whole point: 0.6 configured, 0.1 drawn."""
        a = audit_of([obs("full_fold", blanked=0, window=0)] * 90
                     + [obs("loop_design")] * 10)
        self.assertFalse(rate(a, "mode.loop_design").conforms)
        self.assertEqual(rate(a, "mode.loop_design").verdict, "OFF")

    def test_thin_evidence_concludes_nothing(self):
        """The interval is wide when the evidence is thin, which is what
        stops a smoke test accusing the config of anything.

        The boundary is worth writing down because it MOVED. Judged on its
        own at 95%, 0 design samples out of 3 against a configured 0.6 is
        already flagged -- three straight misses at p=0.6 is a 6.4% event.
        Judged family-wise over the eight rates this table reports, the
        same evidence is not enough and the boundary sits at n=5. Both are
        correct; they answer different questions, and the family-wise one
        is the question the table actually asks ("is ANY of these off?").

        It is also why the trainer waits for 200 samples before warning,
        rather than complaining through the first few steps of every run.
        """
        for n in (2, 3, 4):
            a = audit_of([obs("full_fold", blanked=0, window=0)] * n)
            self.assertTrue(rate(a, "mode.loop_design").conforms, f"n={n}")
        for n in (5, 8):
            a = audit_of([obs("full_fold", blanked=0, window=0)] * n)
            self.assertFalse(rate(a, "mode.loop_design").conforms, f"n={n}")

    def test_mask_full_prob_is_measured_only_where_there_was_a_window(self):
        """A sample with nothing to mask is not evidence about how often
        the whole window is masked -- counting it as a 0 would drag the
        realised rate down and report a correct config as broken."""
        a = audit_of([obs("full_fold", blanked=0, window=0)] * 50
                     + [obs(blanked=10, window=10)] * 5
                     + [obs(blanked=5, window=10)] * 5)
        row = rate(a, "mask_full_prob")
        self.assertEqual(row.n, 10)
        self.assertAlmostEqual(row.realised, 0.5)
        self.assertTrue(row.conforms)

    def test_the_binding_shares_are_over_samples_that_drew_a_task(self):
        a = audit_of([obs(task="specify_binding", contacts=10, n_binding=4)] * 15
                     + [obs(task="specify_not_binding", n_not_binding=3)] * 8
                     + [obs(task="specify_binding_not_binding", contacts=9,
                            n_binding=2, n_not_binding=2)] * 7
                     + [obs(task="specify_none")] * 70)
        self.assertEqual(rate(a, "binding.specify_none").n, 100)
        self.assertTrue(rate(a, "binding.specify_binding").conforms)
        self.assertTrue(rate(a, "binding.specify_none").conforms)

    def test_a_schedule_that_never_fires_is_caught(self):
        """An observed zero. A naive interval collapses to [0, 0] and would
        call this a perfect match for 0.15."""
        a = audit_of([obs(task="specify_none")] * 300)
        self.assertFalse(rate(a, "binding.specify_binding").conforms)

    def test_every_row_names_the_config_key_to_edit(self):
        a = audit_of([obs()] * 10)
        for row in a.rates():
            if row.expected is not None:
                self.assertTrue(row.source.startswith("data.design."), row.name)


class TestInvariants(unittest.TestCase):
    def test_a_clean_run_reports_none(self):
        self.assertEqual(audit_of([obs()] * 30).violations, {})

    def test_crop_to_fv_off_yet_trimming_is_flagged(self):
        a = audit_of([obs(trimmed=50)] * 5, crop_to_fv=False)
        self.assertIn("crop_to_fv", a.violations)

    def test_the_blanked_token_guarantee_is_rechecked_every_sample(self):
        """It was 61% broken before it was a guarantee, and nothing in the
        trainer would notice it breaking again."""
        a = audit_of([obs(blanked=10, design_post=4)] * 3)
        self.assertEqual(a.violations["crop_keeps_blanked_tokens"][0], 3)

    def test_crop_mode_none_promises_nothing_so_flags_nothing(self):
        a = audit_of([obs(blanked=10, design_post=4)] * 3, crop_mode="none")
        self.assertNotIn("crop_keeps_blanked_tokens", a.violations)

    def test_the_epitope_guarantee_is_only_checked_when_promised(self):
        lost = obs(task="specify_binding", contacts=9, n_binding=5,
                   binding_post=0)
        self.assertNotIn("crop_keeps_epitope", audit_of([lost] * 3).violations)
        strict = audit_of([lost] * 3, crop_mode="paratope+epitope")
        self.assertEqual(strict.violations["crop_keeps_epitope"][0], 3)

    def test_marks_drawn_while_switched_off_are_flagged(self):
        a = audit_of([obs(task="specify_binding")] * 3,
                     specify_binding_sites=False)
        self.assertIn("specify_binding_sites", a.violations)

    def test_specify_none_that_marked_something_is_flagged(self):
        a = audit_of([obs(task="specify_none", n_binding=2)] * 2)
        self.assertIn("specify_none_marks_nothing", a.violations)

    def test_only_loop_design_may_blank(self):
        a = audit_of([obs("loop_fold", blanked=5, window=10)] * 2)
        self.assertIn("only_loop_design_blanks", a.violations)

    def test_mask_ratio_min_is_not_enforced_on_a_window_too_short_for_it(self):
        """One residue of three is 0.33 whatever the config says; the floor
        is simply not representable, and flagging it would be noise."""
        short = audit_of([obs(blanked=1, window=3)] * 5, mask_ratio_min=0.5)
        self.assertNotIn("mask_ratio_min", short.violations)
        long = audit_of([obs(blanked=1, window=20)] * 5, mask_ratio_min=0.5)
        self.assertIn("mask_ratio_min", long.violations)

    def test_the_first_example_is_kept_not_the_last(self):
        a = DesignAudit({**CONFIG, "crop_to_fv": False})
        a.observe(obs(trimmed=11))
        a.observe(obs(trimmed=22))
        count, first = a.violations["crop_to_fv"]
        self.assertEqual(count, 2)
        self.assertIn("11", first)


class TestInertKnobs(unittest.TestCase):
    """Knobs that are on and did nothing -- invisible one sample at a time."""

    def test_crop_to_fv_that_never_trims_is_caught(self):
        """The first thing this check found for real: crop_to_fv is True in
        every shipped spec and fv_spans_path is empty, so the trim has
        never run in a submitted job."""
        a = audit_of([obs(trimmed=0)] * 40)
        self.assertIn("crop_to_fv_is_inert", a.aggregate_violations())
        self.assertIn("fv_spans_path",
                      a.aggregate_violations()["crop_to_fv_is_inert"])

    def test_one_antibody_trimming_nothing_is_not_evidence(self):
        """A VHH has no constant domain. The check is about EVERY sample."""
        a = audit_of([obs(trimmed=0)] + [obs(trimmed=100)] * 39)
        self.assertNotIn("crop_to_fv_is_inert", a.aggregate_violations())

    def test_it_stays_quiet_below_twenty_samples(self):
        a = audit_of([obs(trimmed=0)] * 19)
        self.assertEqual(a.aggregate_violations(), {})

    def test_nothing_is_ever_designed_is_caught(self):
        """A named silent failure with no instrument until now."""
        a = audit_of([obs("full_fold", blanked=0, window=0)] * 40)
        self.assertIn("nothing_is_ever_designed", a.aggregate_violations())

    def test_design_samples_that_blank_nothing_are_caught(self):
        """The cdr_group annotation missing or all-zero."""
        a = audit_of([obs(blanked=0, window=0)] * 40)
        self.assertIn("design_samples_blank_nothing", a.aggregate_violations())

    def test_an_epitope_that_never_survives_the_crop_is_caught(self):
        a = audit_of([obs(task="specify_binding", contacts=9, n_binding=5,
                          binding_post=0)] * 40)
        found = a.aggregate_violations()["epitope_never_survives_the_crop"]
        self.assertIn("paratope+epitope", found)

    def test_a_healthy_run_reports_nothing_inert(self):
        a = audit_of([obs(task="specify_binding", contacts=9, n_binding=5,
                          binding_post=5)] * 40)
        self.assertEqual(a.aggregate_violations(), {})


class TestOutputs(unittest.TestCase):
    def test_metrics_are_flat_scalars_wandb_can_take(self):
        a = audit_of([obs()] * 30)
        metrics = a.metrics()
        self.assertTrue(all(k.startswith("design/") for k in metrics))
        self.assertTrue(all(isinstance(v, float) for v in metrics.values()))
        self.assertEqual(metrics["design/n_samples"], 30.0)

    def test_metrics_count_both_kinds_of_problem(self):
        a = audit_of([obs(trimmed=0, blanked=10, design_post=2)] * 40)
        self.assertGreater(a.metrics()["design/violations"], 0)
        self.assertGreater(a.metrics()["design/inert_knobs"], 0)

    def test_an_empty_audit_does_not_raise(self):
        """A run that crashes before its first batch still gets logged."""
        a = DesignAudit(CONFIG)
        a.metrics()
        a.report()
        self.assertEqual(a.warn(), 0)

    def test_observe_ignores_a_sample_with_no_design_info(self):
        a = DesignAudit(CONFIG)
        a.observe(None)
        a.observe({})
        self.assertEqual(a.n, 0)

    def test_the_report_names_both_problem_classes(self):
        text = audit_of([obs(trimmed=0)] * 40).report()
        self.assertIn("data.design.* over 40 samples", text)
        self.assertIn("### invariants", text)
        self.assertIn("### knobs that are on and inert", text)
        # and the inert one is actually named, not merely sectioned
        self.assertIn("crop_to_fv_is_inert", text)

    def test_warn_counts_everything_it_logged(self):
        a = audit_of([obs("full_fold", blanked=0, window=0)] * 90
                     + [obs(blanked=5, window=10, trimmed=0)] * 10)
        with self.assertLogs("mol.design.audit", level="WARNING") as logs:
            found = a.warn()
        self.assertGreater(found, 0)
        self.assertEqual(found, len(logs.output))


class TestObserveSample(unittest.TestCase):
    """The bridge from BlankResult + features to plain scalars."""

    class _Blank:
        mode = "loop_design"
        window = (1, 2)
        blanked_residues = 7
        blanked_of_window = (7, 10)
        trimmed_residues = 100
        dropped_chains = ("Z",)
        binding_task = "specify_binding"
        binding_contacts = 12
        binding_marks = (4, 0)
        # What the cropper was asked to bank, which is what decides whether
        # the blanked-token guarantee applies at all.
        keep_mask = np.array([True, True, False])
        design_mask = np.array([True, False, False])
        epitope_mask = np.array([False, False, True])

    def test_it_reads_both_halves(self):
        import torch

        feats = {"design_mask": torch.tensor([True, True, False]),
                 "binding_type": torch.tensor([0, 1, 1])}
        got = observe_sample(self._Blank(), feats)
        self.assertEqual(got["blanked_residues"], 7)       # pre-crop
        self.assertEqual(got["design_tokens_post_crop"], 2)  # post-crop
        self.assertEqual(got["binding_tokens_post_crop"], 2)
        self.assertAlmostEqual(got["mask_ratio"], 0.7)
        self.assertFalse(got["full_window"])
        # keep|design = 2 tokens; keep|design|epitope = 3
        self.assertEqual(got["banked_paratope"], 2)
        self.assertEqual(got["banked_epitope"], 3)
        self.assertEqual(got["crop_tokens"], 3)

    def test_a_missing_binding_feature_is_not_an_error(self):
        """specify_binding_sites off, or an older prepared set."""
        import torch

        got = observe_sample(self._Blank(),
                             {"design_mask": torch.tensor([True])})
        self.assertFalse(got["has_binding_feature"])
        self.assertEqual(got["binding_tokens_post_crop"], 0)

    def test_everything_is_a_plain_scalar(self):
        """It rides in the batch through `to_device`, which raises on any
        type it does not recognise."""
        import torch

        got = observe_sample(self._Blank(),
                             {"design_mask": torch.tensor([True])})
        for key, value in got.items():
            self.assertIsInstance(value, (int, float, str, bool, type(None)), key)


SPEC = str(REPO / "config" / "train" / "sft.yaml")


class TestSpecEnv(unittest.TestCase):
    """The audit must read what a submitted job would read.

    `mol/config/data.py:28` resolves MOL_ROOT_DIR at IMPORT time and falls
    back to $HOME, so an audit run without it points every cache path at a
    home directory that has none of them -- and the failure lands twenty
    frames deep in a dataloader worker rather than at the command.
    """

    def setUp(self):
        import os

        self._saved = dict(os.environ)

    def tearDown(self):
        import os

        os.environ.clear()
        os.environ.update(self._saved)

    def test_the_specs_env_is_applied_when_unset(self):
        import os

        from mol.design.audit import apply_spec_env

        os.environ.pop("MOL_ROOT_DIR", None)
        applied = apply_spec_env(SPEC)
        self.assertEqual(os.environ["MOL_ROOT_DIR"],
                         "/mnt/shared_storage/.cache/mol1")
        self.assertIn("MOL_ROOT_DIR", applied)

    def test_a_variable_you_exported_wins(self):
        """Fidelity to the spec is the goal, but silently overriding
        something set by hand is a worse surprise than the mismatch."""
        import os

        from mol.design.audit import apply_spec_env

        os.environ["MOL_ROOT_DIR"] = "/tmp/mine"
        with self.assertLogs("mol.design.audit", level="WARNING") as logs:
            applied = apply_spec_env(SPEC)
        self.assertEqual(os.environ["MOL_ROOT_DIR"], "/tmp/mine")
        self.assertNotIn("MOL_ROOT_DIR", applied)
        self.assertTrue(any("MOL_ROOT_DIR" in line for line in logs.output))

    def test_an_identical_value_is_not_warned_about(self):
        """Every spec key pre-set to its spec value: nothing to report.

        Built from the spec rather than hand-listed, because this box's own
        shell has TORCHINDUCTOR_CACHE_DIR and HF_HOME pointing somewhere
        else, and a hand-listed subset would pick those up and fail for a
        reason that has nothing to do with the code.
        """
        import os

        from dfutils.launch import RunSpec

        from mol.design.audit import apply_spec_env

        for key, value in dict(RunSpec.from_yaml(SPEC).env).items():
            os.environ[key] = str(value)
        with self.assertNoLogs("mol.design.audit", level="WARNING"):
            applied = apply_spec_env(SPEC)
        self.assertEqual(applied, {})

    def test_missing_caches_fail_with_one_line_naming_the_paths(self):
        from types import SimpleNamespace

        from mol.design.audit import check_caches

        configs = SimpleNamespace(data=SimpleNamespace(
            ccd_components_file="/tmp/nope/common/components.cif",
            ccd_components_rdkit_mol_file="/tmp/nope/common/x.pkl"))
        with self.assertRaises(SystemExit) as caught:
            check_caches(configs)
        message = str(caught.exception)
        self.assertIn("MOL_ROOT_DIR", message)
        self.assertIn("/tmp/nope/common/components.cif", message)
        self.assertIn("download_mol_data.sh", message)

    def test_present_caches_pass_quietly(self):
        from types import SimpleNamespace

        from mol.design.audit import check_caches

        here = str(REPO / "config" / "train" / "sft.yaml")
        check_caches(SimpleNamespace(data=SimpleNamespace(
            ccd_components_file=here, ccd_components_rdkit_mol_file=here)))


DEMO = Path("/mnt/shared_storage/.cache/mol1/design_demo")


@unittest.skipUnless(
    __import__("tests.test_design_cropping", fromlist=["x"])
    .can_read_prepared_data(),
    "needs design_demo, MOL_ROOT_DIR, and a biotite that can read the pickles")
class TestEndToEnd(unittest.TestCase):
    """The CLI path on real structures.

    The unit tests above feed the audit hand-built observations, so they
    cannot catch the audit measuring the wrong thing -- only the real
    dataloader can. The first run of this path found that `crop_to_fv` had
    never trimmed anything in a submitted config, which no amount of
    fixture-based testing would have surfaced.
    """

    def _audit(self, n=24, crop_size=384, **overrides):
        """Audit `design_demo` at an EXPLICIT crop size.

        Pinned rather than inherited. Everything these tests assert --
        whether the banked set overflows, whether the epitope survives --
        is a statement about a budget, so a test that silently tracks
        `train_crop_size` stops testing what its name says the moment the
        default moves. It did: the spec went to 512 and three of these
        started failing on premises that are simply no longer true at that
        size.
        """
        from mol.design.audit import draw, resolve_config

        sets = [f"train_crop_size={crop_size}"]
        sets += [f"{k}={v}" for k, v in overrides.items()]
        configs = resolve_config("config/train/sft.yaml", sets)
        return draw(configs, n, "design_demo", seed=42, dataset_dir=str(DEMO))

    def test_the_shipped_spec_resolves_and_audits(self):
        audit = self._audit()
        self.assertEqual(audit.n, 24)
        names = {r.name for r in audit.rates()}
        self.assertIn("mode.loop_design", names)
        self.assertIn("binding.specify_none", names)
        self.assertIn("### invariants", audit.report())

    FV_SPANS = ("/mnt/shared_storage/datasets/pdb_antibody/"
                "4_numbering/domains.parquet")

    def test_the_fv_trim_is_what_makes_the_banked_set_fit(self):
        """Why `fv_spans_path` is a correctness setting, not a budget one.

        Without the trim the cropper is asked to bank the WHOLE antibody
        rather than its Fv. A banked set larger than the budget cannot be
        kept whole, `get_crop_indices` skips its own assertion in exactly
        that case (`n_task <= crop_size`, cropping.py:976), and blanked
        loops can be evicted with nothing promising otherwise. So the trim
        is what makes Task 4b's guarantee APPLICABLE, not merely what frees
        budget for the antigen.

        Replaces `test_the_shipped_spec_overflows_the_crop`, which pinned
        the defect while the spec left `fv_spans_path` empty and whose
        docstring said to delete it once the spec set the path. Now the two
        arms are an A/B on the trim rather than a statement about the
        shipped default, so it keeps testing the mechanism even if the spec
        changes again. Measured: the trim removes ~154 residues a sample,
        and the banked set then fits at every size down to 256.
        """
        off = {"data.design.crop_to_fv": "false"}
        self.assertIn("banked_set_exceeds_the_crop",
                      self._audit(crop_size=384, **off).violations)
        self.assertNotIn("banked_set_exceeds_the_crop",
                         self._audit(crop_size=384).violations)
        # A 512 crop holds the whole UNtrimmed antibody, which is why
        # `train_crop_size` moved to 512 before the trim worked.
        self.assertNotIn("banked_set_exceeds_the_crop",
                         self._audit(crop_size=512, **off).violations)

    def test_with_the_fv_trim_the_guarantee_applies_and_holds(self):
        """The other arm, and the one that matters: once the banked set
        fits, every blanked token must survive -- re-derived from the
        features, not taken on trust. It was 61% broken before Task 4b."""
        if not Path(self.FV_SPANS).is_file():
            self.skipTest(f"no numbering table at {self.FV_SPANS}")
        found = self._audit(**{"data.design.fv_spans_path": self.FV_SPANS}).violations
        self.assertEqual(found, {})

    def test_the_shipped_spec_names_a_real_spans_table(self):
        """Replaces `test_crop_to_fv_is_inert_in_the_shipped_spec`, which
        pinned the defect and whose docstring said to delete it once
        `fv_spans_path` was set. This is the other side of that pin: the
        spec must keep naming a table that exists, or the trim goes back to
        being inert -- now loudly, since `check_config` refuses it."""
        import yaml
        spec = yaml.safe_load((REPO / "config" / "train" / "sft.yaml").read_text())
        path = Path(spec["flags"]["data.design.fv_spans_path"])
        if not path.is_file():
            self.skipTest(f"no numbering table at {path}")
        self.assertNotIn("crop_to_fv_is_inert",
                         self._audit(n=24).aggregate_violations())

    def test_pointing_fv_spans_at_the_table_makes_the_trim_happen(self):
        """The other half: the check is wired to something real, and the
        path recorded in work_plan.md is the right one."""
        table = Path("/mnt/shared_storage/datasets/pdb_antibody/"
                     "4_numbering/domains.parquet")
        if not table.is_file():
            self.skipTest(f"no numbering table at {table}")
        audit = self._audit(**{"data.design.fv_spans_path": str(table)})
        self.assertNotIn("crop_to_fv_is_inert", audit.aggregate_violations())
        self.assertGreater(audit.tally.mean("trimmed_residues"), 0)

    #: Small enough that the two crop modes still differ. With the Fv trim
    #: on, the default mode already keeps every mark at 256 and above, so a
    #: comparison at the shipped size would assert nothing -- which is the
    #: good news about the trim, not a reason to drop the test.
    CROP_WHERE_MODES_DIFFER = 192

    def test_the_epitope_crop_mode_shows_up_in_the_audit(self):
        """The audit has to be able to see the difference between the two
        crop modes, or it cannot be used to choose between them.

        At crop 192: the default mode keeps 0 of 14 marks, `paratope+epitope`
        keeps 14 of 14.
        """
        # `paratope` is named rather than left to the default: the default
        # is now `paratope+epitope`, so relying on it would compare a mode
        # with itself and the test would pass while asserting nothing.
        default = self._audit(crop_size=self.CROP_WHERE_MODES_DIFFER,
                              **{"data.design.specify_binding": 1.0,
                                 "data.design.specify_not_binding": 0.0,
                                 "data.design.specify_binding_not_binding": 0.0,
                                 "data.design.specify_none": 0.0,
                                 "data.design.crop_mode": "paratope"})
        epitope = self._audit(crop_size=self.CROP_WHERE_MODES_DIFFER,
                              **{"data.design.specify_binding": 1.0,
                                 "data.design.specify_not_binding": 0.0,
                                 "data.design.specify_binding_not_binding": 0.0,
                                 "data.design.specify_none": 0.0,
                                 "data.design.crop_mode": "paratope+epitope"})
        marked = default.tally.count("binding.marked")
        self.assertGreater(marked, 0, "no sample carried a mark to compare")
        self.assertLess(default.tally.count("binding.survived_crop"), marked)
        self.assertEqual(epitope.tally.count("binding.survived_crop"),
                         epitope.tally.count("binding.marked"))


class TestMetricNamespace(unittest.TestCase):
    """Design metrics belong in their own W&B section.

    W&B builds a section from the text before the first "/", so everything
    the aggregator emits as `train/...` lands in one undifferentiated panel
    alongside eleven folding losses. The design diagnostics -- recovery,
    perplexity, how many residues were graded at all -- are the numbers a
    reader scans, and they were buried.
    """

    def test_design_metrics_are_renamed_and_the_prefix_dropped(self):
        from mol.runner.train import design_metric_name

        # Returns (namespace, short key): the namespace is part of the
        # answer because the codebook decode goes to `codebook/` while the
        # sequence head stays in `design/`.
        self.assertEqual(design_metric_name("design_sequence_loss"),
                         ("design", "sequence_loss"))
        self.assertEqual(design_metric_name("weighted_design_sequence_loss"),
                         ("design", "weighted_sequence_loss"))
        for sub in ("recovery", "perplexity", "n_residues"):
            self.assertEqual(
                design_metric_name(f"design_sequence_loss/{sub}"),
                ("design", sub),
                f"{sub} should lose the redundant prefix, since the "
                f"namespace already carries it")

    def test_folding_losses_are_left_alone(self):
        """The change must not quietly relocate the rest of the loss tree."""
        from mol.runner.train import design_metric_name

        for key in ("mse_loss", "weighted_mse_loss", "plddt_loss",
                    "distogram_loss", "pae_loss", "bond_loss",
                    "smooth_lddt_loss", "resolved_loss", "pde_loss"):
            self.assertIsNone(design_metric_name(key), key)

    def test_every_design_key_still_passes_the_loss_filter(self):
        """`train_step` skips any key without "loss" in it, and it applies
        that filter BEFORE renaming. If it renamed first, `recovery` and
        `n_residues` would be dropped and never reach W&B at all."""
        for key in ("design_sequence_loss", "design_sequence_loss/recovery",
                    "design_sequence_loss/perplexity",
                    "design_sequence_loss/n_residues"):
            self.assertIn("loss", key)

    def test_the_namespace_matches_the_conformance_metrics(self):
        """So the sequence objective and the conformance counters render as
        one section rather than two adjacent ones."""
        from mol.design.audit import DesignAudit
        from mol.runner.train import DESIGN_METRIC_NAMESPACE

        sample = next(iter(DesignAudit({}).metrics()))
        self.assertTrue(sample.startswith(f"{DESIGN_METRIC_NAMESPACE}/"))


if __name__ == "__main__":
    unittest.main()
