"""Design-aware cropping -- the guarantee that a blanked loop survives.

Task 4b. Before this the cropper knew nothing about CDRs: it discarded 61%
of the residues the blanker had just erased, and the sequence loss then
trained on nothing at all. That is a silent failure -- the run looks healthy
and the model never learns -- so the guarantee is asserted here and again
inside `CropData` itself.

The other half of the file is the no-op half: with no task mask, every crop
method must behave exactly as it did before.
"""

import os
import unittest
from pathlib import Path

import numpy as np
import torch

from mol.utils.cropping import (get_continues_crop_index,
                                get_spatial_crop_index,
                                pick_token_nearest_centroid)

DEMO = Path("/mnt/shared_storage/.cache/mol1/design_demo")


def can_read_prepared_data() -> bool:
    """Can THIS interpreter actually load a prepared bioassembly?

    Not just "does the directory exist". Biotite pickles are not portable
    across biotite versions in either direction, and the stock `python3` on
    this box has 1.6.0 against the 1.7.1 that wrote them -- so the import
    succeeds, the path exists, and the load dies with
    `BondList has no attribute '_from_state'` three frames deep. Probing it
    turns a confusing red test into an honest skip.
    """
    if not (DEMO.is_dir() and os.environ.get("MOL_ROOT_DIR")):
        return False
    try:
        from mol.data.pipeline.data_pipeline import DataPipeline
        probe = next(iter(sorted((DEMO / "bioassembly").glob("*.pkl.gz"))), None)
        if probe is None:
            return False
        DataPipeline.get_data_bioassembly(str(probe))
        return True
    except Exception:            # noqa: BLE001 - any failure means "cannot run here"
        return False


def line_of_tokens(n=20, n_chains=1):
    """Tokens on a line 1 A apart, so distances are easy to reason about."""
    tokens = torch.arange(n)
    chain_id = torch.div(torch.arange(n), n // n_chains, rounding_mode="floor")
    coords = torch.arange(n).float()[:, None]
    distance = (coords - coords.T).abs()
    mask = torch.ones(n, n)
    return tokens, chain_id, distance, mask, torch.arange(n)


class TestSpatialInclusion(unittest.TestCase):
    def _crop(self, task=None, crop_size=5, seed=0, n=20):
        tokens, chain_id, distance, mask, in_ref = line_of_tokens(n)
        torch.manual_seed(seed)
        return get_spatial_crop_index(
            tokens=tokens, chain_id=chain_id, token_distance=distance,
            token_distance_mask=mask, reference_chain_id=torch.tensor([0]),
            ref_space_uid_token=torch.arange(n).float(), crop_size=crop_size,
            task_token_mask=task,
            token_indices_in_ref=np.arange(n) if task is not None else None)

    def test_a_far_task_token_is_still_kept(self):
        # THE GUARANTEE. Token 19 is 19 A from one end; a crop of 5 would
        # never reach it on distance alone.
        task = np.zeros(20, bool); task[19] = True
        selected, _ = self._crop(task=task, crop_size=5)
        self.assertIn(19, selected.tolist())

    def test_every_task_token_is_kept_whatever_the_seed(self):
        task = np.zeros(20, bool); task[[2, 9, 17]] = True
        for seed in range(25):
            selected, _ = self._crop(task=task, crop_size=6, seed=seed)
            self.assertTrue(set(np.nonzero(task)[0]) <= set(selected.tolist()),
                            f"seed {seed} lost a task token")

    def test_the_crop_size_is_still_respected(self):
        task = np.zeros(20, bool); task[[1, 5, 11]] = True
        selected, _ = self._crop(task=task, crop_size=7)
        self.assertLessEqual(len(selected), 7)

    def test_the_reference_is_drawn_from_the_task_window(self):
        task = np.zeros(20, bool); task[[15, 16]] = True
        picked = {int(self._crop(task=task, crop_size=5, seed=s)[1])
                  for s in range(30)}
        self.assertTrue(picked <= {15, 16}, f"reference landed outside: {picked}")

    def test_an_unresolved_task_token_is_not_forced_in(self):
        # Its distance is inf by design; forcing it in would put atoms with
        # no coordinates into the crop.
        n = 20
        tokens, chain_id, distance, mask, _ = line_of_tokens(n)
        mask[:, 19] = 0                      # token 19 unresolved
        task = np.zeros(n, bool); task[19] = True
        torch.manual_seed(0)
        selected, _ = get_spatial_crop_index(
            tokens=tokens, chain_id=chain_id, token_distance=distance,
            token_distance_mask=mask, reference_chain_id=torch.tensor([0]),
            ref_space_uid_token=torch.arange(n).float(), crop_size=5,
            task_token_mask=task, token_indices_in_ref=np.arange(n))
        self.assertNotIn(19, selected.tolist())

    def test_no_mask_reproduces_the_stock_crop_exactly(self):
        # Recorded from the pre-change implementation (git show HEAD before
        # Task 4b) and checked bit-identical over 60 seeds. Comparing the new
        # code against itself would prove nothing; these literals are the
        # only thing that pins "no mask changes nothing".
        expected = {0: ([1, 2, 3, 4, 5, 6, 7], 4), 1: ([2, 3, 4, 5, 6, 7, 8], 5),
                    2: ([5, 6, 7, 8, 9, 10, 11], 8), 3: ([3, 4, 5, 6, 7, 8, 9], 6),
                    4: ([7, 8, 9, 10, 11, 12, 13], 10)}
        for seed, (indices, reference) in expected.items():
            got, got_ref = self._crop(task=None, crop_size=7, seed=seed)
            self.assertEqual(got.tolist(), indices, f"seed {seed}")
            self.assertEqual(int(got_ref), reference, f"seed {seed}")


class TestContiguousInclusion(unittest.TestCase):
    def _crop(self, task=None, crop_size=8, seed=0, n=20):
        tokens, chain_id, _, _, _ = line_of_tokens(n)
        torch.manual_seed(seed)
        return get_continues_crop_index(
            tokens=tokens, chain_id=chain_id,
            ref_space_uid_token=torch.arange(n).float(),
            atom_sums=torch.ones(n), crop_size=crop_size,
            task_token_mask=task)

    def test_the_window_is_covered(self):
        task = np.zeros(20, bool); task[[12, 13, 14]] = True
        for seed in range(25):
            selected = self._crop(task=task, crop_size=8, seed=seed)
            self.assertTrue({12, 13, 14} <= set(selected.tolist()),
                            f"seed {seed} cut the window")

    def test_a_window_longer_than_the_span_is_centred_not_missed(self):
        task = np.zeros(20, bool); task[2:18] = True
        for seed in range(15):
            selected = self._crop(task=task, crop_size=5, seed=seed)
            overlap = len(set(selected.tolist()) & set(range(2, 18)))
            self.assertGreaterEqual(overlap, 4, f"seed {seed} kept {overlap}")

    def test_two_chains_both_carrying_windows_are_both_covered(self):
        # THE REGRESSION. A Fab carries CDRs on the heavy AND the light
        # chain. Without reserving budget per chain the first one takes its
        # full length and the second gets nothing -- observed on real data
        # as "ContiguousCropping dropped 24 of 52 task tokens".
        n = 40
        tokens = torch.arange(n)
        chain_id = torch.div(torch.arange(n), 20, rounding_mode="floor")
        task = np.zeros(n, bool)
        task[[2, 3, 17]] = True          # chain 0, span 16
        task[[22, 23, 37]] = True        # chain 1, span 16
        wanted = set(np.nonzero(task)[0])
        for seed in range(30):
            torch.manual_seed(seed)
            selected = get_continues_crop_index(
                tokens=tokens, chain_id=chain_id,
                ref_space_uid_token=torch.arange(n).float(),
                atom_sums=torch.ones(n), crop_size=36, task_token_mask=task)
            self.assertTrue(wanted <= set(selected.tolist()),
                            f"seed {seed} lost {sorted(wanted - set(selected.tolist()))}")

    def test_no_mask_reproduces_the_stock_crop_exactly(self):
        # As above: recorded from the pre-change implementation.
        expected = {0: [2, 3, 4, 5, 6, 7, 8, 9], 1: [9, 10, 11, 12, 13, 14, 15, 16],
                    2: [9, 10, 11, 12, 13, 14, 15, 16],
                    3: [6, 7, 8, 9, 10, 11, 12, 13], 4: [3, 4, 5, 6, 7, 8, 9, 10]}
        for seed, indices in expected.items():
            self.assertEqual(self._crop(task=None, crop_size=8, seed=seed).tolist(),
                             indices, f"seed {seed}")


@unittest.skipUnless(can_read_prepared_data(),
                     "needs design_demo, MOL_ROOT_DIR, and an interpreter whose "
                     "biotite can read the pickles (use the mol1 venv)")
class TestEndToEnd(unittest.TestCase):
    """The guarantee on real structures, through the real dataloader."""

    def test_no_blanked_residue_is_ever_cropped_away(self):
        import copy as _copy
        import logging

        from dfutils.sampling import derive
        from mol.config import configs as base_configs, parse_configs
        from mol.config.data import data_configs
        from mol.data.pipeline.data_pipeline import DataPipeline
        from mol.data.pipeline.dataloader import IterDataLoader, WeightedSampler
        from mol.data.pipeline.dataset import BaseSingleDataset
        from mol.design.blank import blank_sample
        from mol.utils.torch_utils import collate_fn_first

        logging.disable(logging.INFO)
        cfg = parse_configs({**_copy.deepcopy(base_configs),
                             **{"data": _copy.deepcopy(data_configs)}},
                            arg_str="", fill_required_with_null=True)
        design = dict(cfg.data.design.to_dict()); design["enable"] = True
        seed = 42
        dataset = BaseSingleDataset(
            mmcif_dir=str(DEMO), bioassembly_dict_dir=str(DEMO / "bioassembly"),
            indices_fpath=str(DEMO / "indices.csv"),
            cropping_configs=cfg.data.weightedPDB_before210930_v20260101
                                .cropping_configs.to_dict(),
            name="design_demo", design=design, seed=seed, pdb_list=[],
            random_sample_if_failed=False)
        sampler = WeightedSampler(weights=[1.0] * len(dataset.indices_list),
                                  num_samples=12, replacement=True, seed=seed)
        sampler.set_epoch(0)
        order = list(iter(sampler))
        loader = IterDataLoader(dataset=dataset, batch_size=1, sampler=sampler,
                                num_workers=0, collate_fn=collate_fn_first)
        loader.counter = 0
        for position, batch in enumerate(loader):
            index = order[position]
            row = dataset._get_sample_indice(idx=index)
            fresh = DataPipeline.get_data_bioassembly(
                str(DEMO / "bioassembly" / f"{row.pdb_id}.pkl.gz"))
            report = blank_sample(
                fresh, np.random.default_rng(derive(seed, 0, dataset.name, index)),
                dataset.design_schedule,
                loop_design_rate=float(design["loop_design_rate"]),
                mask_full_prob=float(design["mask_full_prob"]),
                mask_ratio_min=float(design["mask_ratio_min"]),
                prefer_chains=(row.get("chain_1_id"), row.get("chain_2_id")))
            after = int(batch["input_feature_dict"]["design_mask"].numpy().sum())
            self.assertEqual(
                after, report.blanked_residues,
                f"{row.pdb_id} row {index}: blanked {report.blanked_residues} "
                f"pre-crop but {after} reached the loss")

    def test_the_epitope_mark_reaches_the_feature_dict(self):
        """Task 8, end to end on real structures.

        The mark is written as a per-ATOM annotation before cropping and read
        back off the token CENTRE atoms afterwards. Three things in between
        could drop it silently -- the crop's fancy-index, the featuriser's
        annotation-presence test, and the collate -- and the symptom of any
        of them is a channel that trains on all-zeros and looks merely
        useless rather than broken.
        """
        import copy as _copy
        import logging

        from mol.config import configs as base_configs, parse_configs
        from mol.config.data import data_configs
        from mol.data.pipeline.dataloader import IterDataLoader, WeightedSampler
        from mol.data.pipeline.dataset import BaseSingleDataset
        from mol.design.epitope_channel import N_BINDING_CLASSES
        from mol.utils.torch_utils import collate_fn_first

        logging.disable(logging.INFO)
        cfg = parse_configs({**_copy.deepcopy(base_configs),
                             **{"data": _copy.deepcopy(data_configs)}},
                            arg_str="", fill_required_with_null=True)
        design = dict(cfg.data.design.to_dict())
        design["enable"] = True
        # Force a mark on every sample, so "no mark anywhere" is a failure
        # rather than the 70% the shipped schedule would legitimately give.
        design.update(specify_binding=1.0, specify_not_binding=0.0,
                      specify_binding_not_binding=0.0, specify_none=0.0)
        seed = 42
        dataset = BaseSingleDataset(
            mmcif_dir=str(DEMO), bioassembly_dict_dir=str(DEMO / "bioassembly"),
            indices_fpath=str(DEMO / "indices.csv"),
            cropping_configs=cfg.data.weightedPDB_before210930_v20260101
                                .cropping_configs.to_dict(),
            name="design_demo", design=design, seed=seed, pdb_list=[],
            random_sample_if_failed=False)
        sampler = WeightedSampler(weights=[1.0] * len(dataset.indices_list),
                                  num_samples=12, replacement=True, seed=seed)
        sampler.set_epoch(0)
        loader = IterDataLoader(dataset=dataset, batch_size=1, sampler=sampler,
                                num_workers=0, collate_fn=collate_fn_first)
        loader.counter = 0
        marked_somewhere = 0
        for batch in loader:
            feats = batch["input_feature_dict"]
            self.assertIn("binding_type", feats)
            marks = feats["binding_type"].numpy()
            self.assertEqual(marks.shape, feats["design_mask"].numpy().shape)
            self.assertTrue((marks >= 0).all() and (marks < N_BINDING_CLASSES).all())
            # A designed token told to bind would be told to bind itself.
            self.assertEqual(int(marks[feats["design_mask"].numpy().astype(bool)].sum()), 0)
            marked_somewhere += int((marks > 0).any())
        self.assertGreater(
            marked_somewhere, 0,
            "specify_binding=1.0 yet no sample reached the loss with a mark")

    def test_the_epitope_crop_mode_keeps_the_mark_without_costing_the_loops(self):
        """Task 4e's cheap half, and the two guarantees must not compete.

        With `paratope` the crop discards the WHOLE epitope on two thirds of
        the design samples, so the channel is mute exactly where it matters.
        `paratope+epitope` has to fix that AND leave the blanked-token
        guarantee (Task 4b) at 100%, or it has simply traded one loss for
        another.
        """
        import copy as _copy
        import logging

        from mol.config import configs as base_configs, parse_configs
        from mol.config.data import data_configs
        from mol.data.pipeline.dataloader import IterDataLoader, WeightedSampler
        from mol.data.pipeline.dataset import BaseSingleDataset
        from mol.utils.torch_utils import collate_fn_first

        logging.disable(logging.INFO)
        cfg = parse_configs({**_copy.deepcopy(base_configs),
                             **{"data": _copy.deepcopy(data_configs)}},
                            arg_str="", fill_required_with_null=True)

        def measure(crop_mode, n=24, crop_size=384):
            # The crop size is PINNED, not inherited. This test is a
            # statement about a budget -- `paratope` loses the epitope
            # because 384 tokens cannot hold the Fv and the epitope both --
            # so tracking `train_crop_size` would quietly stop testing that
            # the moment the default moved. It did, to 512, where the
            # premise is false because both fit.
            design = dict(cfg.data.design.to_dict())
            design["enable"] = True
            design["crop_mode"] = crop_mode
            design.update(specify_binding=1.0, specify_not_binding=0.0,
                          specify_binding_not_binding=0.0, specify_none=0.0)
            cropping = dict(cfg.data.weightedPDB_before210930_v20260101
                            .cropping_configs.to_dict())
            cropping["crop_size"] = crop_size
            dataset = BaseSingleDataset(
                mmcif_dir=str(DEMO),
                bioassembly_dict_dir=str(DEMO / "bioassembly"),
                indices_fpath=str(DEMO / "indices.csv"),
                cropping_configs=cropping,
                name="design_demo", design=design, seed=42, pdb_list=[],
                random_sample_if_failed=False)
            sampler = WeightedSampler(
                weights=[1.0] * len(dataset.indices_list), num_samples=n,
                replacement=True, seed=42)
            sampler.set_epoch(0)
            loader = IterDataLoader(dataset=dataset, batch_size=1,
                                    sampler=sampler, num_workers=0,
                                    collate_fn=collate_fn_first)
            loader.counter = 0
            designing = with_epitope = design_tokens = 0
            for batch in loader:
                feats = batch["input_feature_dict"]
                marks = feats["binding_type"].numpy()
                mask = feats["design_mask"].numpy().astype(bool)
                design_tokens += int(mask.sum())
                if mask.any():
                    designing += 1
                    with_epitope += int((marks == 1).any())
            return designing, with_epitope, design_tokens

        base_designing, base_kept, base_tokens = measure("paratope")
        new_designing, new_kept, new_tokens = measure("paratope+epitope")

        self.assertEqual(base_designing, new_designing)
        # The default really does lose it -- otherwise this test proves
        # nothing about the switch being wired to anything.
        self.assertLess(base_kept, base_designing)
        self.assertEqual(new_kept, new_designing)
        # Task 4b's guarantee is untouched: no loop was evicted to make room.
        self.assertEqual(base_tokens, new_tokens)

    def test_an_unknown_crop_mode_is_refused(self):
        from mol.data.pipeline.dataset import BaseSingleDataset

        import copy as _copy
        from mol.config import configs as base_configs, parse_configs
        from mol.config.data import data_configs

        cfg = parse_configs({**_copy.deepcopy(base_configs),
                             **{"data": _copy.deepcopy(data_configs)}},
                            arg_str="", fill_required_with_null=True)
        design = dict(cfg.data.design.to_dict())
        design["enable"] = True
        design["crop_mode"] = "epitope"      # plausible, and not a mode
        dataset = BaseSingleDataset(
            mmcif_dir=str(DEMO), bioassembly_dict_dir=str(DEMO / "bioassembly"),
            indices_fpath=str(DEMO / "indices.csv"),
            cropping_configs=cfg.data.weightedPDB_before210930_v20260101
                                .cropping_configs.to_dict(),
            name="design_demo", design=design, seed=42, pdb_list=[],
            random_sample_if_failed=False)
        # The dataset's own error handler re-raises as a bare `Exception`,
        # so the type carries no information and the MESSAGE is the contract.
        with self.assertRaisesRegex(Exception, r"crop_mode must be"):
            dataset[0]

    def test_every_sampled_row_names_the_designed_antibody(self):
        import copy as _copy
        import logging

        from mol.config import configs as base_configs, parse_configs
        from mol.config.data import data_configs
        from mol.data.pipeline.dataset import BaseSingleDataset
        from mol.design.cdr import DESIGN_ROLE_COLUMN

        logging.disable(logging.INFO)
        cfg = parse_configs({**_copy.deepcopy(base_configs),
                             **{"data": _copy.deepcopy(data_configs)}},
                            arg_str="", fill_required_with_null=True)
        design = dict(cfg.data.design.to_dict()); design["enable"] = True
        dataset = BaseSingleDataset(
            mmcif_dir=str(DEMO), bioassembly_dict_dir=str(DEMO / "bioassembly"),
            indices_fpath=str(DEMO / "indices.csv"),
            cropping_configs=cfg.data.weightedPDB_before210930_v20260101
                                .cropping_configs.to_dict(),
            name="design_demo", design=design, seed=42, pdb_list=[],
            random_sample_if_failed=False)
        self.assertEqual(
            set(dataset.indices_list[DESIGN_ROLE_COLUMN].unique()), {"antibody"})
        self.assertGreater(len(dataset.indices_list), 0)


@unittest.skipUnless(can_read_prepared_data(), "prepared data not readable here")
class TestTheRowFilterIsAntibodyOnly(unittest.TestCase):
    """`design_role` is a CDR-derived column, so requiring it is a CDR-only
    requirement -- and `generate` exists precisely to design structures that
    have no CDR table.

    Under `abselector` the loud raise stays: there, a missing column really
    does mean "most rows will centre the crop away from the CDRs", which is
    the silent failure the guard was written for. Under `generate` there are
    no CDRs to miss, so every row is an equally good candidate -- the same
    assumption plain pretraining already makes.
    """

    def _dataset(self, indices_fpath, task_mode, enable=True):
        import copy as _copy
        import logging

        from mol.config import configs as base_configs, parse_configs
        from mol.config.data import data_configs
        from mol.data.pipeline.dataset import BaseSingleDataset

        logging.disable(logging.INFO)
        cfg = parse_configs({**_copy.deepcopy(base_configs),
                             **{"data": _copy.deepcopy(data_configs)}},
                            arg_str="", fill_required_with_null=True)
        design = dict(cfg.data.design.to_dict())
        design["enable"] = enable
        design["task_mode"] = task_mode
        return BaseSingleDataset(
            mmcif_dir=str(DEMO), bioassembly_dict_dir=str(DEMO / "bioassembly"),
            indices_fpath=str(indices_fpath),
            cropping_configs=cfg.data.weightedPDB_before210930_v20260101
                                .cropping_configs.to_dict(),
            name="design_demo", design=design, seed=42, pdb_list=[],
            random_sample_if_failed=False)

    def _without_the_column(self):
        """The demo index with `design_role` dropped -- a stand-in for any
        corpus not prepared with `--cdr_annotations`, e.g. protenix."""
        import tempfile

        import pandas as pd

        from mol.design.cdr import DESIGN_ROLE_COLUMN

        frame = pd.read_csv(DEMO / "indices.csv")
        self.assertIn(DESIGN_ROLE_COLUMN, frame.columns)
        stripped = frame.drop(columns=[DESIGN_ROLE_COLUMN])
        handle = tempfile.NamedTemporaryFile(
            "w", suffix=".csv", delete=False, encoding="utf-8")
        stripped.to_csv(handle.name, index=False)
        handle.close()
        self.addCleanup(os.unlink, handle.name)
        return handle.name, len(frame)

    def test_generate_keeps_every_row_when_the_column_is_absent(self):
        path, total = self._without_the_column()
        dataset = self._dataset(path, "generate")
        self.assertEqual(len(dataset.indices_list), total)

    def test_generate_matches_a_plain_folding_run_row_for_row(self):
        """The point of the gate: switching design ON must not silently
        change which rows a non-antibody corpus trains on."""
        path, _ = self._without_the_column()
        designing = self._dataset(path, "generate")
        folding = self._dataset(path, "abselector", enable=False)
        self.assertEqual(len(designing.indices_list), len(folding.indices_list))

    def test_abselector_still_raises_when_the_column_is_absent(self):
        path, _ = self._without_the_column()
        with self.assertRaises(ValueError) as caught:
            self._dataset(path, "abselector")
        self.assertIn("design_role", str(caught.exception))

    def test_generate_still_filters_when_the_column_is_present(self):
        """A mixed design_train + protenix run keeps the antibody behaviour
        on the antibody half -- the gate is on the COLUMN, not on the mode
        alone."""
        from mol.design.cdr import DESIGN_ROLE_COLUMN

        dataset = self._dataset(DEMO / "indices.csv", "generate")
        self.assertEqual(
            set(dataset.indices_list[DESIGN_ROLE_COLUMN].unique()), {"antibody"})
        self.assertGreater(len(dataset.indices_list), 0)


class TestCentroidPicker(unittest.TestCase):
    """Where the crop CENTRES, which is not where it KEEPS.

    An antibody crop banks the whole Fv but centres on the CDRs: the Fv's
    own centre of mass sits between the two domains rather than at the
    paratope, so centring on the kept set would aim the crop at the middle
    of the antibody and spend the budget on framework.
    """

    def setUp(self):
        self.coords = np.array([[0., 0, 0], [10, 0, 0], [20, 0, 0], [30, 0, 0]])
        self.resolved = np.ones(4, bool)

    def test_it_picks_the_token_nearest_the_centroid(self):
        centre = np.array([True, True, False, False])     # centroid at x=5
        # token 0 and 1 are equidistant; either is the centre, neither is 2 or 3
        self.assertIn(pick_token_nearest_centroid(centre, self.coords, self.resolved),
                      (0, 1))

    def test_the_centre_is_always_one_of_the_selected_tokens(self):
        # token 1 sits nearest the centroid of {0, 2} but is not in the set;
        # returning it would centre the crop off the paratope.
        centre = np.array([True, False, True, False])
        self.assertIn(pick_token_nearest_centroid(centre, self.coords, self.resolved),
                      (0, 2))

    def test_unresolved_tokens_do_not_drag_the_centroid(self):
        # An unresolved token carries coordinates of exactly the origin.
        coords = np.array([[100., 0, 0], [101, 0, 0], [0, 0, 0]])
        centre = np.array([True, True, True])
        resolved = np.array([True, True, False])
        self.assertIn(pick_token_nearest_centroid(centre, coords, resolved), (0, 1))

    def test_nothing_selected_returns_none(self):
        # The caller then falls back to the stock random pick.
        self.assertIsNone(
            pick_token_nearest_centroid(np.zeros(4, bool), self.coords, self.resolved))

    def test_it_is_deterministic(self):
        centre = np.array([True, True, True, False])
        picks = {pick_token_nearest_centroid(centre, self.coords, self.resolved)
                 for _ in range(10)}
        self.assertEqual(len(picks), 1)


if __name__ == "__main__":
    unittest.main()
