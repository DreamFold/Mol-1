"""
Did the design pipeline do what ``data.design.*`` asked for?

Every knob in that config block is a claim, and until now nothing checked
any of them. The claims pass through a seeded schedule, a blanker, a
contact query and a cropper before they become a batch, and when the batch
disagrees with the config the symptom is never an error. It is a run that
trains, logs a plausible curve, and learns something other than what was
specified -- which is the failure mode this whole plan has been bitten by
most often.

The check comes in two halves because the knobs do.

**Rates.** ``full_fold`` / ``loop_fold`` / ``loop_design``,
``mask_full_prob``, ``loop_design_rate`` and the four ``specify_*`` shares
are dice rolls. A realised share never equals its configured one, so the
comparison is against a **Wilson interval** on the observed count
(:mod:`dfutils.stats.conformance`) rather than a fixed tolerance -- which
would flag noise at n=50 and wave a broken schedule through at n=20,000.

**Invariants.** ``crop_to_fv``, ``crop_mode``, ``crop_spatial_only``,
``context_cutoff``, ``specify_binding_sites`` and the contact cutoffs are
not distributions. Either every sample honours them or the code is wrong,
so one violation is worth reporting and no interval is involved.

TWO WAYS TO RUN IT
------------------
Before submitting, over the exact spec you are about to submit::

    python -m mol.design.audit --spec config/train/sft.yaml -n 500

and during the run, where the counters accumulate over every batch the
trainer actually drew and reach W&B under ``design/``. The pair matters:
the preflight tells you the config is wrong before the GPU-hours, and the
in-run counters tell you what the finished run was really trained on, which
is the thing a later reader of the W&B page needs and cannot reconstruct.

A mismatch WARNS and does not stop anything. A sampler is stochastic and a
run should not die over a tail draw -- but the signature gets named at the
moment it appears rather than inferred from a loss curve three days later.

ONE LIMIT, STATED
-----------------
Under DDP each rank sees its own samples and only rank 0 logs, so the
counts are one rank's. Rates are unaffected; absolute counts are
``1/world_size`` of the truth and are labelled ``n`` rather than "samples
trained on".
"""

from __future__ import annotations

import argparse
import logging
import shlex
import sys
from typing import Any, Mapping, Optional, Sequence

from dfutils.launch import RunSpec
from dfutils.stats.conformance import (RateCheck, Tally, conformance_markdown,
                                       conformance_rows)

__all__ = ["DesignAudit", "apply_spec_env", "check_caches", "draw",
           "main", "observe_sample", "resolve_config"]

logger = logging.getLogger(__name__)

MODES = ("full_fold", "loop_fold", "loop_design")
BINDING_TASKS = ("specify_binding", "specify_not_binding",
                 "specify_binding_not_binding", "specify_none")

#: Crop modes that promise every blanked token survives the crop. `none`
#: makes no promise, which is the whole point of having it.
GUARANTEEING_CROP_MODES = ("paratope", "paratope+epitope", "loops")


def observe_sample(blanked: Any, feats: Mapping[str, Any]) -> dict[str, Any]:
    """One sample's worth of evidence, as plain scalars.

    Taken from the :class:`~mol.design.blank.BlankResult` (what the blanker
    decided) and the finished feature dict (what survived the crop). Both
    halves are needed: the config is honoured or not by the blanker, but a
    knob can be honoured and then undone by the cropper, and only comparing
    the two tells those apart.

    Plain scalars rather than tensors so the dict can ride in the batch
    through ``to_device`` untouched, be logged, and be compared across
    processes without a device in the picture.
    """
    import numpy as np

    design_mask = feats.get("design_mask")
    binding = feats.get("binding_type")
    design_post = int(np.asarray(design_mask).sum()) if design_mask is not None else 0
    marks_post = (np.asarray(binding) if binding is not None else None)

    window_total = blanked.blanked_of_window[1]
    blanked_n = blanked.blanked_of_window[0]
    # What the cropper was ASKED to bank, so the invariant below can hold
    # the crop only to the promise it actually makes. `get_crop_indices`
    # guards its own assertion with `n_task <= crop_size`
    # (mol/utils/cropping.py:976): a banked set larger than the budget
    # cannot be kept whole and the crop never claimed it would.
    def _count(*masks) -> int:
        union = None
        for m in masks:
            if m is None:
                continue
            m = np.asarray(m, dtype=bool)
            union = m if union is None else (union | m)
        return int(union.sum()) if union is not None else 0

    banked_paratope = _count(blanked.keep_mask, blanked.design_mask)
    banked_epitope = _count(blanked.keep_mask, blanked.design_mask,
                            blanked.epitope_mask)
    return {
        "banked_paratope": banked_paratope,
        "banked_epitope": banked_epitope,
        "crop_tokens": int(len(np.asarray(design_mask)))
                       if design_mask is not None else 0,
        "mode": blanked.mode,
        "window_size": len(blanked.window),
        "blanked_residues": int(blanked.blanked_residues),
        "window_residues": int(window_total),
        # None, not 0, when there is no window: a sample with nothing to
        # mask is not evidence about `mask_full_prob`, and folding it into
        # the denominator as a 0 would drag the realised rate down and
        # report a conforming config as broken.
        "full_window": (bool(blanked_n == window_total) if window_total else None),
        "mask_ratio": (blanked_n / window_total) if window_total else None,
        "trimmed_residues": int(blanked.trimmed_residues),
        "dropped_chains": len(blanked.dropped_chains),
        "binding_task": blanked.binding_task,
        "binding_contacts": int(blanked.binding_contacts),
        "n_binding": int(blanked.binding_marks[0]),
        "n_not_binding": int(blanked.binding_marks[1]),
        "design_tokens_post_crop": design_post,
        "binding_tokens_post_crop": (int((marks_post == 1).sum())
                                     if marks_post is not None else 0),
        "has_binding_feature": binding is not None,
    }


class DesignAudit:
    """Accumulates observations and compares them against the config."""

    def __init__(self, design_configs: Mapping[str, Any]) -> None:
        self.cfg = dict(design_configs)
        self.tally = Tally()
        self.n = 0
        #: violation name -> (count, one example message). The first example
        #: is kept rather than the last, because the first is the one whose
        #: cause is still on screen.
        self.violations: dict[str, tuple[int, str]] = {}

    # -- accumulation ------------------------------------------------------
    def observe(self, obs: Optional[Mapping[str, Any]]) -> None:
        if not obs:
            return
        self.n += 1
        t = self.tally
        t.hit(f"mode.{obs['mode']}")
        if obs["mode"] == "loop_design":
            t.add("window_size", obs["window_size"])
            t.add("blanked_residues", obs["blanked_residues"])
            t.add("design_tokens_post_crop", obs["design_tokens_post_crop"])
        if obs["full_window"] is not None:
            t.hit("window.observed")
            if obs["full_window"]:
                t.hit("window.full")
            t.add("mask_ratio", obs["mask_ratio"])
        if obs["binding_task"]:
            t.hit("binding.observed")
            t.hit(f"binding.{obs['binding_task']}")
            if obs["binding_contacts"]:
                t.add("binding_contacts", obs["binding_contacts"])
                t.add("binding_revealed_frac",
                      obs["n_binding"] / obs["binding_contacts"])
            if obs["n_binding"]:
                t.hit("binding.marked")
                if obs["binding_tokens_post_crop"]:
                    t.hit("binding.survived_crop")
        t.add("trimmed_residues", obs["trimmed_residues"])
        self._check_invariants(obs)

    def _flag(self, name: str, message: str) -> None:
        count, first = self.violations.get(name, (0, message))
        self.violations[name] = (count + 1, first)

    def _check_invariants(self, obs: Mapping[str, Any]) -> None:
        """Per-sample promises. One violation is a bug, not a fluctuation."""
        cfg = self.cfg
        crop_mode = str(cfg.get("crop_mode", "paratope"))

        if not cfg.get("crop_to_fv", False) and obs["trimmed_residues"]:
            self._flag("crop_to_fv",
                       f"crop_to_fv is False yet {obs['trimmed_residues']} "
                       f"residues were trimmed as constant domain")

        # The Task 4b guarantee, re-checked on every sample rather than
        # trusted: it was 61% broken before it was a guarantee, and nothing
        # in the trainer would notice it breaking again.
        # Only when the banked set FITS. Holding the crop to more than it
        # promises produced a false alarm once already, and a check that
        # cries wolf on a documented limitation is worse than no check.
        banked = {"paratope": obs.get("banked_paratope", 0),
                  "paratope+epitope": obs.get("banked_epitope", 0),
                  "loops": obs["blanked_residues"]}.get(crop_mode, 0)
        fits = banked <= obs.get("crop_tokens", 0) or not obs.get("crop_tokens")
        if (crop_mode in GUARANTEEING_CROP_MODES
                and obs["blanked_residues"]
                and fits
                and obs["design_tokens_post_crop"] != obs["blanked_residues"]):
            self._flag(
                "crop_keeps_blanked_tokens",
                f"crop_mode={crop_mode} promises every blanked token "
                f"survives, but {obs['blanked_residues']} were blanked and "
                f"{obs['design_tokens_post_crop']} reached the loss "
                f"({banked} banked tokens into a {obs['crop_tokens']} crop)")
        if (crop_mode in GUARANTEEING_CROP_MODES and obs["blanked_residues"]
                and not fits):
            # Not a violation -- a budget that cannot hold the request. Worth
            # counting, because it is a crop-size decision rather than a bug.
            self._flag(
                "banked_set_exceeds_the_crop",
                f"{banked} banked tokens asked of a {obs['crop_tokens']} "
                f"crop, so the blanked-token guarantee does not apply")

        if crop_mode == "paratope+epitope" and obs["n_binding"] and not \
                obs["binding_tokens_post_crop"]:
            self._flag(
                "crop_keeps_epitope",
                f"crop_mode=paratope+epitope promises the marked epitope "
                f"survives, but {obs['n_binding']} marked residues reached "
                f"the loss as 0")

        if not cfg.get("specify_binding_sites", True) and obs["binding_task"]:
            self._flag("specify_binding_sites",
                       "specify_binding_sites is False yet a binding task "
                       f"({obs['binding_task']}) was drawn")

        if obs["binding_task"] == "specify_none" and obs["n_binding"]:
            self._flag("specify_none_marks_nothing",
                       f"specify_none was drawn yet {obs['n_binding']} "
                       f"residues carry a BINDING mark")

        if obs["mode"] != "loop_design" and obs["blanked_residues"]:
            self._flag("only_loop_design_blanks",
                       f"mode={obs['mode']} blanked "
                       f"{obs['blanked_residues']} residues")

        ratio_min = float(cfg.get("mask_ratio_min", 0.0))
        # A short window cannot express a small ratio -- one residue of
        # three is 0.33 whatever the config says -- so this only bites once
        # the window is long enough for the floor to be representable.
        if (obs["mask_ratio"] is not None and obs["window_residues"] >= 10
                and obs["mask_ratio"] + 1e-9 < ratio_min):
            self._flag("mask_ratio_min",
                       f"mask_ratio {obs['mask_ratio']:.3f} is below "
                       f"mask_ratio_min={ratio_min} on a "
                       f"{obs['window_residues']}-residue window")

    # -- aggregate checks --------------------------------------------------
    def aggregate_violations(self) -> dict[str, str]:
        """Knobs that are switched on and did nothing, across every sample.

        Separate from the per-sample invariants because these are invisible
        one sample at a time. A single antibody trimming zero constant
        domain is a VHH; *every* antibody trimming zero means the trim is
        not running. A config that is on and inert is the most expensive
        kind of wrong, because the run looks exactly like the one you meant
        to launch -- the first thing this check found was that
        `crop_to_fv: True` has never actually trimmed anything in a
        submitted job, `fv_spans_path` being empty.

        Only fires with enough samples to mean something, so a 5-sample
        smoke test does not accuse the config of anything.
        """
        cfg, t = self.cfg, self.tally
        out: dict[str, str] = {}
        if self.n < 20:
            return out

        if cfg.get("crop_to_fv", False) and t.total("trimmed_residues") == 0:
            path = cfg.get("fv_spans_path") or ""
            out["crop_to_fv_is_inert"] = (
                f"crop_to_fv is True but not one of {self.n} samples trimmed "
                f"a residue. fv_spans_path is {path!r}" +
                ("; an empty path disables the trim entirely "
                 "(mol/data/pipeline/dataset.py:fv_spans)" if not path else
                 ", so the table has no span for these sequences"))

        if (_as_float(cfg.get("loop_design")) or 0) > 0 \
                and t.count("mode.loop_design") == 0:
            out["nothing_is_ever_designed"] = (
                f"loop_design is configured at {cfg.get('loop_design')} but "
                f"not one of {self.n} samples drew it")

        if t.count("mode.loop_design") and t.total("blanked_residues") == 0:
            out["design_samples_blank_nothing"] = (
                f"{t.count('mode.loop_design')} samples drew loop_design and "
                f"none blanked a residue -- the cdr_group annotation is "
                f"missing or all-zero, so the blanker finds no loops")

        if cfg.get("specify_binding_sites", True) and t.count("binding.observed") == 0:
            out["binding_sites_never_drawn"] = (
                "specify_binding_sites is True but no sample drew a binding "
                "task")

        if t.count("binding.marked") and t.count("binding.survived_crop") == 0:
            out["epitope_never_survives_the_crop"] = (
                f"{t.count('binding.marked')} samples carried an epitope "
                f"mark and none reached the loss. crop_mode is "
                f"{cfg.get('crop_mode')!r}; paratope+epitope is what "
                f"guarantees it")
        return out

    # -- reporting ---------------------------------------------------------
    def rates(self) -> list[RateCheck]:
        cfg, t = self.cfg, self.tally
        rows: list[tuple[str, int, int, Optional[float], str]] = []
        for mode in MODES:
            rows.append((f"mode.{mode}", t.count(f"mode.{mode}"), self.n,
                         _as_float(cfg.get(mode)), f"data.design.{mode}"))
        rows.append(("mask_full_prob", t.count("window.full"),
                     t.count("window.observed"),
                     _as_float(cfg.get("mask_full_prob")),
                     "data.design.mask_full_prob"))
        observed_binding = t.count("binding.observed")
        for task in BINDING_TASKS:
            rows.append((f"binding.{task}", t.count(f"binding.{task}"),
                         observed_binding, _as_float(cfg.get(task)),
                         f"data.design.{task}"))
        # No configured target: a diagnostic, not a claim. `expected=None`
        # makes the table print it without a verdict rather than inventing
        # one, which is the honest way to show a number nobody promised.
        rows.append(("binding.survived_crop", t.count("binding.survived_crop"),
                     t.count("binding.marked"), None,
                     "epitope marks surviving the crop"))
        return conformance_rows(rows)

    def metrics(self, prefix: str = "design/") -> dict[str, float]:
        """Flat scalars for W&B."""
        out: dict[str, float] = {f"{prefix}n_samples": float(self.n)}
        for row in self.rates():
            if row.n:
                out[f"{prefix}{row.name}"] = row.realised
        for key in ("window_size", "blanked_residues", "mask_ratio",
                    "design_tokens_post_crop", "trimmed_residues",
                    "binding_contacts", "binding_revealed_frac"):
            if self.tally.count(key):
                out[f"{prefix}mean_{key}"] = self.tally.mean(key)
        out[f"{prefix}violations"] = float(
            sum(count for count, _ in self.violations.values()))
        out[f"{prefix}inert_knobs"] = float(len(self.aggregate_violations()))
        return out

    def report(self) -> str:
        parts = [conformance_markdown(self.rates(),
                                      f"data.design.* over {self.n} samples")]
        means = [(k, self.tally.mean(k)) for k in
                 ("window_size", "blanked_residues", "mask_ratio",
                  "design_tokens_post_crop", "trimmed_residues",
                  "binding_contacts", "binding_revealed_frac")
                 if self.tally.count(k)]
        if means:
            parts += ["", "### means", "", "| quantity | mean | n |",
                      "|---|---|---|"]
            parts += [f"| {k} | {v:.4g} | {self.tally.count(k)} |"
                      for k, v in means]
        parts += ["", "### invariants", ""]
        if self.violations:
            parts += ["| invariant | violations | example |", "|---|---|---|"]
            parts += [f"| {name} | {count} | {first} |"
                      for name, (count, first) in sorted(self.violations.items())]
        else:
            parts.append("All per-sample invariants held on every sample.")
        aggregate = self.aggregate_violations()
        parts += ["", "### knobs that are on and inert", ""]
        if aggregate:
            parts += ["| knob | what was measured |", "|---|---|"]
            parts += [f"| {name} | {why} |"
                      for name, why in sorted(aggregate.items())]
        else:
            parts.append("Every switched-on knob had an observable effect.")
        return "\n".join(parts)

    def warn(self) -> int:
        """Log every disagreement. Returns how many were found."""
        off = [r for r in self.rates() if not r.conforms]
        for row in off:
            logger.warning(
                "design conformance: %s configured %.4g but realised %.4g "
                "(95%% interval [%.3f, %.3f], n=%d). Check %s.",
                row.name, row.expected, row.realised, row.low, row.high,
                row.n, row.source)
        for name, (count, first) in sorted(self.violations.items()):
            logger.warning("design invariant %s violated on %d of %d "
                           "samples. First: %s", name, count, self.n, first)
        aggregate = self.aggregate_violations()
        for name, why in sorted(aggregate.items()):
            logger.warning("design config %s: %s", name, why)
        return len(off) + len(self.violations) + len(aggregate)


def _as_float(value: Any) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


# -- the standalone command -----------------------------------------------
def apply_spec_env(spec_path: str, overrides: Sequence[str] = ()) -> dict[str, str]:
    """Put the spec's ``env:`` into this process, and return what changed.

    The submitted job gets that block; a local audit did not, so the two
    were not auditing the same thing. ``MOL_ROOT_DIR`` is the one that
    bites: ``mol/config/data.py:28`` reads it **at import time** and falls
    back to ``$HOME``, so without it every cache path points at a home
    directory that has none of them, and the failure arrives twenty frames
    deep inside a dataloader worker rather than here.

    Must therefore run BEFORE anything imports ``mol.config.data`` -- which
    is why this module's own imports stop at argparse and dfutils.

    A variable already exported wins. Fidelity to the spec is the goal, but
    silently overriding something the user set by hand is a worse surprise
    than the mismatch it prevents, so the override is reported instead.
    """
    import os

    from mol.launch.sft import LIST_FLAGS

    spec = RunSpec.from_yaml(spec_path,
                             {"flags": RunSpec.parse_overrides(list(overrides))},
                             list_keys=LIST_FLAGS)
    applied: dict[str, str] = {}
    for key, value in dict(spec.env).items():
        if key in os.environ:
            if os.environ[key] != str(value):
                logger.warning(
                    "%s: using your %s, not the spec's %s. A submitted job "
                    "would get the spec's value%s.",
                    key, os.environ[key], value,
                    " -- and for this one that means different DATA"
                    if key == "MOL_ROOT_DIR" else "")
            continue
        os.environ[key] = str(value)
        applied[key] = str(value)
    if applied:
        logger.info("applied from the spec's env: %s", ", ".join(sorted(applied)))
    return applied


def check_caches(configs: Any) -> None:
    """Fail in a second, with one line, instead of deep in a worker.

    The paths come from the resolved config rather than being hardcoded, so
    this says what the run would actually have looked for.
    """
    import os

    missing = [(name, path) for name, path in (
        ("data.ccd_components_file", configs.data.ccd_components_file),
        ("data.ccd_components_rdkit_mol_file",
         configs.data.ccd_components_rdkit_mol_file),
    ) if path and not os.path.exists(str(path))]
    if missing:
        lines = "\n".join(f"  {name}: {path}" for name, path in missing)
        raise SystemExit(
            f"MOL_ROOT_DIR={os.environ.get('MOL_ROOT_DIR', '(unset)')} and "
            f"these are not there:\n{lines}\n"
            f"Set MOL_ROOT_DIR (the spec's env: block has it) or fetch the "
            f"caches with scripts/database/download_mol_data.sh.")


def resolve_config(spec_path: str, overrides: Sequence[str] = ()) -> Any:
    """The Mol-1 config a submit of this spec would produce.

    Rendered through the SAME `flag_argv` the submit path uses, then parsed
    by the same `parse_configs`. Auditing a config that is merely similar to
    the one you submit is worse than not auditing: it reports conformance
    for a run that was never launched.
    """
    from dfutils.cli import flag_argv

    from mol.config.base import configs as configs_base
    from mol.config.data import data_configs
    from mol.config.parser import parse_configs
    from mol.launch.sft import LIST_FLAGS

    spec = RunSpec.from_yaml(spec_path,
                             {"flags": RunSpec.parse_overrides(list(overrides))},
                             list_keys=LIST_FLAGS)
    argv = flag_argv(spec.flags, list_keys=LIST_FLAGS)
    # `shlex.join`, not `" ".join`: an empty value -- `data.test_sets` is
    # `[]` in the shipped spec -- renders as a bare token that a plain join
    # swallows, and the next flag then eats the one after it. This is
    # exactly what `mol/config/parser.py:parse_sys_args` does, so the audit
    # tokenises the argv the same way the trainer will.
    return parse_configs({**configs_base, "data": data_configs},
                         arg_str=shlex.join(argv), fill_required_with_null=True)


def draw(configs: Any, n: int, dataset_name: str, seed: int = 42,
         dataset_dir: str = "") -> DesignAudit:
    """Pull `n` samples through the REAL dataloader and audit them.

    The real one on purpose. A reimplementation of the sampling here would
    be auditing itself, and the two things that went wrong in this plan --
    the crop discarding the blanked loops, then the crop discarding the
    epitope -- were both invisible to anything short of the actual pipeline.
    """
    import os

    from mol.data.pipeline.dataloader import IterDataLoader, WeightedSampler
    from mol.data.pipeline.dataset import BaseSingleDataset
    from mol.design.blank import blank_for_sample
    from mol.utils.torch_utils import collate_fn_first

    # `dataset_dir` points at a prepared set that is not declared in
    # mol/config/data.py -- design_demo's 12 structures, for a fast local
    # loop. The cropping config still comes from the spec, so the thing
    # being audited is the run's own crop behaviour on smaller data.
    declared = dataset_name in configs.data
    if not declared and not dataset_dir:
        names = [k for k in configs.data.keys()
                 if hasattr(configs.data[k], "base_info")]
        raise SystemExit(
            f"{dataset_name!r} is not declared in mol/config/data.py. "
            f"Declared: {sorted(names)}. For a prepared set that is not "
            f"declared, pass --dataset-dir.")
    reference = configs.data[dataset_name if declared
                             else list(configs.data.train_sets)[0]]
    if dataset_dir:
        root = os.path.abspath(dataset_dir)
        paths = dict(mmcif_dir=root,
                     bioassembly_dict_dir=os.path.join(root, "bioassembly"),
                     indices_fpath=os.path.join(root, "indices.csv"))
    else:
        paths = dict(mmcif_dir=reference.base_info.mmcif_dir,
                     bioassembly_dict_dir=reference.base_info.bioassembly_dict_dir,
                     indices_fpath=reference.base_info.indices_fpath)
    design = dict(configs.data.design.to_dict())
    design["enable"] = True
    dataset = BaseSingleDataset(
        **paths,
        cropping_configs=reference.cropping_configs.to_dict(),
        name=dataset_name, design=design, seed=seed, pdb_list=[],
        random_sample_if_failed=False,
    )
    sampler = WeightedSampler(weights=[1.0] * len(dataset.indices_list),
                              num_samples=n, replacement=True, seed=seed)
    sampler.set_epoch(0)
    order = list(iter(sampler))
    loader = IterDataLoader(dataset=dataset, batch_size=1, sampler=sampler,
                            num_workers=0, collate_fn=collate_fn_first)
    loader.counter = 0

    audit = DesignAudit(design)
    for position, batch in enumerate(loader):
        index = order[position]
        # `_get_bioassembly_data`, NOT `_get_sample_indice` + a separate
        # load. For an `interface` row the pipeline replaces the CSV's
        # chain ids with one concrete pair drawn from the entity pair
        # (dataset.py:_get_bioassembly_data), and those chains decide which
        # antibody instance the blanker picks -- so the task itself differs.
        #
        # Measured on row 9405 (7z3a): the CSV says chains (J, YA), which
        # blanks 2 residues as `loop_design`; the pipeline draws (N, S),
        # which is `loop_fold` and blanks nothing. Re-deriving from the CSV
        # therefore reported "2 blanked, 0 reached the loss" and the audit
        # logged a `crop_keeps_blanked_tokens` violation against a crop that
        # had done nothing wrong. The draw is seeded now, so going through
        # the same function reproduces it exactly.
        row, fresh, _ = dataset._get_bioassembly_data(idx=index)
        blanked = blank_for_sample(fresh, row, design, dataset.design_schedule,
                                   fv_spans=dataset.fv_spans, seed=seed,
                                   epoch=dataset.epoch, name=dataset.name,
                                   idx=index)
        audit.observe(observe_sample(blanked, batch["input_feature_dict"]))
    return audit


def main(argv_in: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m mol.design.audit",
        description="Check that data.design.* is what the pipeline produces.")
    parser.add_argument("--spec", default="config/train/sft.yaml",
                        help="the run spec whose data.design.* to audit")
    parser.add_argument("--set", action="append", default=[], metavar="K=V",
                        help="override, exactly as submit_sft.py takes it")
    parser.add_argument("-n", "--num-samples", type=int, default=200)
    parser.add_argument("--dataset", default="",
                        help="defaults to the spec's first data.train_sets")
    parser.add_argument("--dataset-dir", default="",
                        help="audit an undeclared prepared set at this path "
                             "(expects indices.csv and bioassembly/)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="",
                        help="write the markdown report here as well")
    args = parser.parse_args(list(argv_in) if argv_in is not None else None)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    # Before resolve_config: `mol.config.data` reads MOL_ROOT_DIR at import
    # time, and resolve_config is what imports it.
    apply_spec_env(args.spec, args.set)
    configs = resolve_config(args.spec, args.set)
    check_caches(configs)
    dataset_name = args.dataset or list(configs.data.train_sets)[0]
    logger.info("auditing %s over %d samples of %s",
                args.spec, args.num_samples, dataset_name)
    audit = draw(configs, args.num_samples, dataset_name, args.seed,
                 dataset_dir=args.dataset_dir)
    report = audit.report()
    print(report)
    if args.out:
        with open(args.out, "w") as handle:
            handle.write(report + "\n")
    # Warnings, never a non-zero exit. A tail draw is not a reason to block
    # a submit, and a gate that blocks on noise gets switched off and then
    # nothing is checked at all.
    audit.warn()
    return 0


if __name__ == "__main__":
    sys.exit(main())
