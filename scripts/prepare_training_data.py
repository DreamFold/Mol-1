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

import argparse
import csv
import random
from pathlib import Path
from typing import Optional

import pandas as pd
from joblib import Parallel, delayed
from tqdm import tqdm

from mol.data.pipeline.data_pipeline import DataPipeline
from mol.utils.file_io import dump_gzip_pickle
from mol.utils.logger import get_logger

logger = get_logger(__name__)


def gen_a_bioassembly_data(
    mmcif: Path,
    bioassembly_output_dir: Path,
    cluster_file: Optional[Path],
    distillation: bool = False,
    cdr_table: Optional[dict] = None,
    max_chains: int = 20,
) -> Optional[list[dict]]:
    """
    Generates bioassembly data from an mmCIF file and saves it to the specified output directory.

    Args:
        mmcif (Path): Path to the mmCIF file.
        bioassembly_output_dir (Path): Directory where the bioassembly data will be saved.
        cluster_file (Optional[Path]): Path to the cluster file, if available.
        distillation (bool, optional): Flag indicating whether to use the 'Distillation' setting. Defaults to False.
        cdr_table (Optional[dict]): {PDB_ID: [AntibodyInstance]} from
            mol.design.cdr.load_cdr_table. When given, each structure gets
            `cdr_group` and `ab_instance` per-atom annotations so the runtime
            blanker knows which residues it may erase.

    Returns:
        Optional[list[dict]]: A list of sample indices if data is successfully generated, otherwise None.
    """
    if distillation:
        dataset = "Distillation"
    else:
        dataset = "WeightedPDB"

    sample_indices_list, bioassembly_dict = DataPipeline.get_data_from_mmcif(
        mmcif, cluster_file, dataset, max_chains=max_chains
    )

    if sample_indices_list and bioassembly_dict:
        pdb_id = bioassembly_dict["pdb_id"]
        if cdr_table is not None:
            # Annotate AFTER parsing and BEFORE the pickle is written. Safe
            # here even though tokenization has already run: adding a per-atom
            # annotation changes neither atom order nor count, and every
            # annotation rides through the crop's fancy-index automatically.
            from mol.design.cdr import (DESIGN_ROLE_COLUMN, INSTANCES_KEY,
                                        annotate_cdr_groups,
                                        read_chain_entity_map)

            # The entity map comes from the RAW cif, because the chain we may
            # need to look up is exactly the one the assembly filter dropped.
            try:
                chain_entity = read_chain_entity_map(mmcif)
            except Exception:  # noqa: BLE001 - a missing map only costs recall
                chain_entity = None
            stats = annotate_cdr_groups(
                bioassembly_dict["atom_array"],
                cdr_table.get(str(pdb_id).upper(), []),
                chain_entity=chain_entity,
            )
            bioassembly_dict[INSTANCES_KEY] = [r.as_dict() for r in stats.resolved]

            # Tag each index row with what its chains are to the design task.
            # The row decides which chains the cropper takes as its reference
            # (data_pipeline.py:310), and most rows name neither the antibody
            # nor its antigen -- 8ULU contributes 71 rows, of which a handful
            # name the designed Fab and the rest name a glycan or an
            # unrelated protomer. The dataset filters on this column when
            # design is enabled; nothing reads it otherwise.
            # Only antibody/antigen: `context` is decided at load time now,
            # and the dataset filter keys on "antibody" alone.
            roles = (("antibody", {c for r in stats.resolved for c in r.antibody}),
                     ("antigen", {c for r in stats.resolved for c in r.antigen}))
            for row in sample_indices_list:
                named = {str(row.get("chain_1_id", "")),
                         str(row.get("chain_2_id", ""))} - {"", "nan"}
                row[DESIGN_ROLE_COLUMN] = next(
                    (name for name, chains in roles if named & chains), "other")
            if stats.instances and not stats.groups:
                # Named as an antibody but nothing matched -- almost always a
                # chain-id convention error, which otherwise produces a run
                # where nothing is ever designed and nothing complains.
                logger.warning("%s: %d antibody instance(s) but 0 CDR groups "
                               "annotated (%s)", pdb_id, stats.instances, stats)
        # save to output dir
        dump_gzip_pickle(bioassembly_dict, bioassembly_output_dir / f"{pdb_id}.pkl.gz")
        return sample_indices_list


def gen_data_from_mmcifs(
    mmcif_list: list[Path],
    output_indices_csv: Path,
    bioassembly_output_dir: Path,
    cluster_file: Optional[Path],
    distillation: bool = False,
    num_workers: int = 1,
    cdr_annotations: Optional[Path] = None,
    max_chains: int = 20,
):
    """
    Generates training data from a list of mmCIF files and saves the results to a CSV file.

    Args:
        mmcif_list (list[Path]): List of paths to mmCIF files.
        output_indices_csv (Path): Path to the output CSV file where the indices will be saved.
        bioassembly_output_dir (Path): Directory where the bioassembly output will be stored.
        cluster_file (Optional[Path]): Path to the cluster file. If None, clustering is not performed.
        distillation (bool, optional): Flag indicating whether to use the 'Distillation' setting. Defaults to False.
        num_workers (int, optional): Number of parallel workers to use. Defaults to 1.
    """
    cdr_table = None
    if cdr_annotations is not None:
        from mol.design.cdr import load_cdr_table

        cdr_table = load_cdr_table(cdr_annotations)
        logger.info("CDR annotations: %d entries, %d antibody instances from %s",
                    len(cdr_table), sum(len(v) for v in cdr_table.values()),
                    cdr_annotations)

    random.shuffle(mmcif_list)

    # joblib's `return_as` arrives in 1.3; both environments on this cluster
    # ship 1.2.0, where passing it is a TypeError at construction -- i.e. this
    # script does not run at all as written. Feature-test rather than pin:
    # without it Parallel returns a list instead of a generator, which tqdm
    # and the comprehension below handle identically.
    try:
        runner = Parallel(n_jobs=num_workers, return_as="generator_unordered")
    except TypeError:
        logger.warning("joblib is too old for return_as; falling back to a "
                       "list result (same output, higher peak memory)")
        runner = Parallel(n_jobs=num_workers)

    all_sample_indices_list = [
        r
        for r in tqdm(
            runner(
                delayed(gen_a_bioassembly_data)(
                    mmcif, bioassembly_output_dir, cluster_file, distillation,
                    cdr_table, max_chains,
                )
                for mmcif in mmcif_list
            ),
            total=len(mmcif_list),
        )
    ]

    merged_results = []
    for sample_indices_list in all_sample_indices_list:
        if sample_indices_list:
            merged_results += sample_indices_list
    df = pd.DataFrame(merged_results)

    df.to_csv(output_indices_csv, index=False, quoting=csv.QUOTE_NONNUMERIC)


def run_gen_data(
    input_path: Path,
    output_indices_csv: Path,
    bioassembly_output_dir: Path,
    cluster_file: Optional[Path],
    distillation: bool = False,
    num_workers: int = 1,
    cdr_annotations: Optional[Path] = None,
    max_chains: int = 20,
):
    """
    Generates data from MMCIF files and saves the output to specified locations.

    Args:
        input_path (str): Path to the input directory containing MMCIF files or a text file listing MMCIF file paths.
        output_indices_csv (str): Path to the output CSV file where indices will be saved.
        bioassembly_output_dir (str): Directory where bioassembly outputs will be saved.
        cluster_file (Optional[str]): Path to the cluster file, if any.
        distillation (bool, optional): Flag indicating whether to use the 'Distillation' setting. Defaults to False.
        num_workers (int, optional): Number of worker processes to use. Defaults to 1.

    Raises:
        NotImplementedError: If the input path is not a directory or a text file.
    """

    input_path = Path(input_path)
    bioassembly_output_dir = Path(bioassembly_output_dir)
    output_indices_csv = Path(output_indices_csv)

    # create directory for output
    output_indices_csv.parent.mkdir(parents=True, exist_ok=True)
    bioassembly_output_dir.mkdir(parents=True, exist_ok=True)

    if input_path.is_dir():
        mmcif_list = list(input_path.glob("*.cif")) + list(input_path.glob("*.cif.gz"))
    elif input_path.suffix == ".txt":
        with open(input_path) as f:
            mmcif_list = [i.strip() for i in f.readlines()]
    else:
        raise NotImplementedError(f"Unsupported input path: {input_path}")

    gen_data_from_mmcifs(
        mmcif_list,
        output_indices_csv,
        bioassembly_output_dir,
        cluster_file,
        distillation,
        num_workers,
        cdr_annotations,
        max_chains,
    )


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
