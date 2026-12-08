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
# Upstream file: scripts/prepare_training_data.py


"""
CLI for dataprep.prepare: build prepared training data from mmCIFs.
"""

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from dataprep.prepare import run_gen_data  # noqa: E402

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-i",
        "--input_path",
        type=Path,
        default=None,
        help="Path to the input directory containing MMCIF files or a .txt file listing MMCIF file paths.",
    )
    parser.add_argument(
        "-o",
        "--output_csv",
        type=Path,
        default=None,
        help="Path to the output CSV file where indices will be saved.",
    )
    parser.add_argument(
        "-b",
        "--bio_output_dir",
        type=Path,
        default=None,
        help="Directory where bioassembly outputs will be saved.",
    )
    parser.add_argument(
        "--max_chains",
        type=int,
        default=20,
        help="Cap on chains kept in the assembly. The default evicts the chain "
             "the CDR table names on large entries -- 6B3M has 52 subchains and "
             "lost the light chain its heavy pairs with -- which forces a "
             "substitution that can pair two different Fabs. Raise it for "
             "design data; the runtime blanker prunes the extra chains anyway.",
    )
    parser.add_argument(
        "--cdr_annotations",
        type=Path,
        default=None,
        help=(
            "Optional antibody CDR table (representative_ab/all.csv schema: "
            "pdb_id, heavy_label_id, light_label_id, heavy_cdr_ranges, "
            "light_cdr_ranges). When given, every structure gains cdr_group "
            "and ab_instance per-atom annotations, which is what lets the "
            "runtime blanker choose CDR loops per sample. Ranges are 1-based "
            "inclusive label_seq_id and chains are label_asym_id."
        ),
    )
    parser.add_argument(
        "-c",
        "--cluster_file",
        type=Path,
        default=None,
        help="Path to the cluster txt file, if any",
    )

    parser.add_argument(
        "-d",
        "--distillation",
        action="store_true",
        help="Whether to use the 'Distillation' setting",
    )

    parser.add_argument(
        "-n",
        "--n_cpu",
        type=int,
        default=1,
        help="Number of worker processes to use. Defaults to 1.",
    )

    args = parser.parse_args()

    run_gen_data(
        input_path=args.input_path,
        output_indices_csv=args.output_csv,
        bioassembly_output_dir=args.bio_output_dir,
        cdr_annotations=args.cdr_annotations,
        max_chains=args.max_chains,
        cluster_file=args.cluster_file,
        distillation=args.distillation,
        num_workers=args.n_cpu,
    )
