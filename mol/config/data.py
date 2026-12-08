# Copyright 2024 ByteDance and/or its affiliates.
# Modifications Copyright 2026 Molence Bio
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# This file has been modified by Molence Bio
# Based on Protenix: https://github.com/bytedance/Protenix
# Upstream revision: bd54a05d047b8925a241056f36d619700604068a
# Upstream file: configs/configs_data.py

# pylint: disable=C0114,C0301
import os
from copy import deepcopy
from pathlib import Path

from mol.config.types import GlobalConfigValue, ListValue

MOL_ROOT_DIR = os.environ.get("MOL_ROOT_DIR", str(Path.home()))

default_test_configs = {
    "sampler_configs": {
        "sampler_type": "uniform",
    },
    "cropping_configs": {
        "method_weights": [
            0.0,  # ContiguousCropping
            0.0,  # SpatialCropping
            1.0,  # SpatialInterfaceCropping
        ],
        "crop_size": -1,
    },
    "lig_atom_rename": GlobalConfigValue("test_lig_atom_rename"),
    "shuffle_mols": GlobalConfigValue("test_shuffle_mols"),
    "shuffle_sym_ids": GlobalConfigValue("test_shuffle_sym_ids"),
}

default_weighted_pdb_configs = {
    "sampler_configs": {
        "sampler_type": "weighted",
        "beta_dict": {
            "chain": 0.5,
            "interface": 1,
        },
        "alpha_dict": {
            "prot": 3,
            "nuc": 3,
            "ligand": 1,
        },
        "force_recompute_weight": True,
    },
    "cropping_configs": {
        "method_weights": ListValue([0.2, 0.4, 0.4]),
        "crop_size": GlobalConfigValue("train_crop_size"),
    },
    "sample_weight": 0.5,
    "limits": -1,
    "lig_atom_rename": GlobalConfigValue("train_lig_atom_rename"),
    "shuffle_mols": GlobalConfigValue("train_shuffle_mols"),
    "shuffle_sym_ids": GlobalConfigValue("train_shuffle_sym_ids"),
}


data_configs = {
    "num_dl_workers": 16,
    "epoch_size": 10000,
    "train_ref_pos_augment": True,
    "test_ref_pos_augment": True,
    "train_sets": ListValue(["weightedPDB_before210930_v20260101"]),
    # For SFT: Antibody CDR design: blank CDR loops at load time. Off by default.
    "design": {
        "enable": False,
        "full_fold": 0.2,
        "loop_fold": 0.2,
        "loop_design": 0.6,
        "loop_design_rate": 0.5,
        "mask_full_prob": 0.5,
        "mask_ratio_min": 0.15,
        "crop_to_fv": True,
        "context_cutoff": 8.0,
        "fv_spans_path": "",
        "crop_mode": "paratope",
        "crop_spatial_only": True,
        # Epitope marks (Task 8). The four shares are boltzgen's shipped
        # defaults and must sum to 1; specify_none=1.0 switches the marks
        # off while leaving the draw order intact.
        "specify_binding_sites": True,
        "specify_binding": 0.15,
        "specify_not_binding": 0.075,
        "specify_binding_not_binding": 0.075,
        "specify_none": 0.7,
        "binding_atom_cutoff": 5.0,
        "binding_noise_std": 1.0,
    },
    "train_sampler": {
        "train_sample_weights": ListValue([1.0]),
        "sampler_type": "weighted",
    },
    # Eval blanking uses a FIXED seed, independent of the run seed, so every
    # evaluation asks the same questions and a change in the metric is a
    # change in the model.
    "test_design_seed": 0,
    "test_sets": ListValue(["recentPDB_1536_sample384_0925"]),
    "weightedPDB_before210930_v20260101": {
        "base_info": {
            "mmcif_dir": os.path.join(MOL_ROOT_DIR, "mmcif"),
            "bioassembly_dict_dir": os.path.join(
                MOL_ROOT_DIR, "mmcif_bioassembly"
            ),
            "indices_fpath": os.path.join(
                MOL_ROOT_DIR,
                "indices/indices_20260107-20chains_before_2021-09-30_res4.5.csv.gz",
            ),
            "pdb_list": "",
            "random_sample_if_failed": True,
            "max_n_token": -1,  # can be used for removing data with too many tokens.
            "use_reference_chains_only": False,
            "exclusion": {  # do not sample the data based on ions.
                "mol_1_type": ListValue(["ions"]),
                "mol_2_type": ListValue(["ions"]),
            },
        },
        **deepcopy(default_weighted_pdb_configs),
    },

    # For SFT: overfitting test
    "design_overfit": {
        "base_info": {
            "mmcif_dir": os.path.join(MOL_ROOT_DIR, "mmcif"),
            # the same pickles; only the index is subset
            "bioassembly_dict_dir": os.path.join(MOL_ROOT_DIR, "design_train/bioassembly"),
            "indices_fpath": os.path.join(MOL_ROOT_DIR, "design_overfit/indices.csv"),
            "pdb_list": "",
            "random_sample_if_failed": False,   # an overfit run must not hide a failure
            "max_n_token": -1,
            "use_reference_chains_only": False,
            "exclusion": {
                "mol_1_type": ListValue(["ions"]),
                "mol_2_type": ListValue(["ions"]),
            },
        },
        **deepcopy(default_weighted_pdb_configs),
    },
    # For SFT: antibody CDR design. Prepared by
    # scripts/prepare_training_data.py, which writes the bioassembly pickles
    # and an indices.csv carrying the cdr_group and design_role columns the
    # runtime blanker needs. Named rather than overridden onto
    # weightedPDB_*, so `train_sets` says which data a run used.
    "design_train": {
        "base_info": {
            "mmcif_dir": os.path.join(MOL_ROOT_DIR, "mmcif"),
            "bioassembly_dict_dir": os.path.join(
                MOL_ROOT_DIR, "design_train/bioassembly"
            ),
            "indices_fpath": os.path.join(MOL_ROOT_DIR, "design_train/indices.csv"),
            "pdb_list": "",
            "random_sample_if_failed": True,
            "max_n_token": -1,
            "use_reference_chains_only": False,
            "exclusion": {
                "mol_1_type": ListValue(["ions"]),
                "mol_2_type": ListValue(["ions"]),
            },
        },
        **deepcopy(default_weighted_pdb_configs),
    },
    # For SFT: the held-out arm of design_train. Same preparation, same
    # flags; only the structures differ. Uniform sampling, because an eval
    # set weighted like the training set would measure the weighting.
    "design_eval": {
        "base_info": {
            "mmcif_dir": os.path.join(MOL_ROOT_DIR, "mmcif"),
            "bioassembly_dict_dir": os.path.join(
                MOL_ROOT_DIR, "design_eval/bioassembly"
            ),
            "indices_fpath": os.path.join(MOL_ROOT_DIR, "design_eval/indices.csv"),
            "pdb_list": "",
            "random_sample_if_failed": False,
            "max_n_token": -1,
            "use_reference_chains_only": False,
            "exclusion": {
                "mol_1_type": ListValue(["ions"]),
                "mol_2_type": ListValue(["ions"]),
            },
        },
        **deepcopy(default_test_configs),
        # Overrides the test defaults deliberately. `default_test_configs`
        # has crop_size -1 (no crop) and a pure interface crop, which would
        # measure a different task from the one that was trained: an
        # uncropped Fab-plus-antigen is ~900 tokens against a 384 crop.
        # Same crop size and same method weights as design_train, so the
        # only difference between train and eval is the structures.
        "cropping_configs": {
            "method_weights": ListValue([0.2, 0.4, 0.4]),
            "crop_size": GlobalConfigValue("train_crop_size"),
        },
        # The first N rows of the index, deterministically. An eval runs the
        # full sampler (N_sample 5 x N_step 200 = 1,000 sequential denoiser
        # calls per structure), so all 133 holdout structures is a long job
        # to repeat at every `eval_interval`. -1 evaluates the whole set.
        # Raise it once the per-structure cost is known -- `eval_first`
        # measures that for you before any training time is spent.
        "limits": 24,
    },
    # For SFT: Drug targets from datasets/pharma_targets_698_pdb_chains.csv
    "pharma_targets": {
        "base_info": {
            "mmcif_dir": os.path.join(MOL_ROOT_DIR, "mmcif"),
            "bioassembly_dict_dir": os.path.join(
                MOL_ROOT_DIR, "pharma_targets/bioassembly"
            ),
            "indices_fpath": os.path.join(MOL_ROOT_DIR, "pharma_targets/indices.csv"),
            "pdb_list": "",
            "random_sample_if_failed": True,
            "max_n_token": -1,
            "use_reference_chains_only": False,
            "exclusion": {
                "mol_1_type": ListValue(["ions"]),
                "mol_2_type": ListValue(["ions"]),
            },
        },
        **deepcopy(default_weighted_pdb_configs),
    },
    "recentPDB_1536_sample384_0925": {
        "base_info": {
            "mmcif_dir": os.path.join(MOL_ROOT_DIR, "mmcif"),
            "bioassembly_dict_dir": os.path.join(
                MOL_ROOT_DIR, "recentPDB_bioassembly"
            ),
            "indices_fpath": os.path.join(
                MOL_ROOT_DIR, "indices/recentPDB_low_homology_maxtoken1536.csv"
            ),
            "pdb_list": os.path.join(
                MOL_ROOT_DIR,
                "indices/recentPDB_low_homology_maxtoken1024_sample384_pdb_id.txt",
            ),
            "max_n_token": GlobalConfigValue("test_max_n_token"),  # filter data
            "sort_by_n_token": False,
            "group_by_pdb_id": True,
            "find_eval_chain_interface": True,
        },
        **deepcopy(default_test_configs),
    },
    "posebusters_0925": {
        "base_info": {
            "mmcif_dir": os.path.join(MOL_ROOT_DIR, "posebusters_mmcif"),
            "bioassembly_dict_dir": os.path.join(
                MOL_ROOT_DIR, "posebusters_bioassembly"
            ),
            "indices_fpath": os.path.join(
                MOL_ROOT_DIR, "indices/posebusters_indices_mainchain_interface.csv"
            ),
            "pdb_list": "",
            "find_pocket": True,
            "find_all_pockets": False,
            "max_n_token": GlobalConfigValue("test_max_n_token"),  # filter data
        },
        **deepcopy(default_test_configs),
    },
    "msa": {
        "enable_prot_msa": True,
        "prot_seq_or_filename_to_msadir_jsons": ListValue(
            [os.path.join(MOL_ROOT_DIR, "common/seq_to_pdb_index.json")]
        ),
        "prot_msadir_raw_paths": ListValue(
            [os.path.join(MOL_ROOT_DIR, "mmcif_msa_template")]
        ),
        "prot_pairing_dbs": ListValue(["pairing"]),
        "prot_non_pairing_dbs": ListValue(
            ["pairing-non_pairing"]
        ),  # Separated by "-", "pairing-non_pairing" means both pairing and non_pairing are used as non_pairing,
        # with pairing used first.
        "prot_indexing_methods": ListValue(["sequence"]),
        "enable_rna_msa": True,  # enable rna msa
        "rna_seq_or_filename_to_msadir_jsons": ListValue(
            [os.path.join(MOL_ROOT_DIR, "rna_msa/rna_sequence_to_pdb_chains.json")]
        ),
        "rna_msadir_raw_paths": ListValue(
            [os.path.join(MOL_ROOT_DIR, "rna_msa/msas")]
        ),
        "rna_indexing_methods": ListValue(["sequence"]),
        "min_size": {
            "train": 1,
            "test": 1,
        },
        "max_size": {
            "train": 16384,
            "test": 16384,
        },
        "sample_cutoff": {
            "train": 16384,
            "test": 16384,
        },
    },
    "template": {
        "enable_prot_template": True,
        "template_dropout_rate": 0.0,
        "prot_template_mmcif_dir": os.path.join(MOL_ROOT_DIR, "mmcif"),
        "prot_template_cache_dir": "",
        "prot_template_raw_paths": ListValue(
            [os.path.join(MOL_ROOT_DIR, "mmcif_msa_template")]
        ),
        "prot_seq_or_filename_to_templatedir_jsons": ListValue(
            [os.path.join(MOL_ROOT_DIR, "common/seq_to_pdb_index.json")]
        ),
        "prot_indexing_methods": ListValue(["sequence"]),
        "release_dates_path": os.path.join(
            MOL_ROOT_DIR, "common/release_date_cache.json"
        ),
        "obsolete_pdbs_path": os.path.join(
            MOL_ROOT_DIR, "common/obsolete_to_successor.json"
        ),
    },
    "ccd_components_file": os.path.join(MOL_ROOT_DIR, "common/components.cif"),
    "ccd_components_rdkit_mol_file": os.path.join(
        MOL_ROOT_DIR, "common/components.cif.rdkit_mol.pkl"
    ),
    "obsolete_release_data_csv": os.path.join(
        MOL_ROOT_DIR, "common/obsolete_release_date.csv"
    ),
    "pdb_cluster_file": os.path.join(
        MOL_ROOT_DIR, "common/clusters-by-entity-40.txt"
    ),
}
