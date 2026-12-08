#!/usr/bin/env python3
"""Check a prepared design set before a GPU-hour is spent on it.

Every failure this guards is silent. A set whose `cdr_group` is all zero, or
whose `design_role` column is missing, or whose cluster ids all collapsed to
one, trains perfectly happily and teaches the model nothing -- the loss curve
looks normal because the design loss simply never fires.

    python3 scripts/verify_design_data.py /path/to/design_train \\
        --cdr_annotations /mnt/shared_storage/datasets/representative_ab/all.csv
"""
from __future__ import annotations

import argparse
import collections
import gzip
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mol.data.constants import PROT_STD_RESIDUES_ONE_TO_THREE  # noqa: E402
from mol.design.cdr import (CDR_NAMES, DESIGN_ROLE_COLUMN,  # noqa: E402
                            GROUP_ANNOTATION, INSTANCES_KEY)

#: Three-letter -> one-letter, inverted from the mapping Mol-1 already ships.
THREE_TO_ONE = {three: one
                for one, three in PROT_STD_RESIDUES_ONE_TO_THREE.items()}

#: Above this share of chains missing from the cluster file, the
#: 1/cluster_size sampling weight makes most of the set compete for one slot.
MAX_NOT_IN_CLUSTER = 0.50


def pdb_id_of(path: Path) -> str:
    """`Path.stem` of "1adq.pkl.gz" is "1adq.pkl" -- it strips ONE suffix.
    Using it directly made the canary match nothing and report nothing, which
    is precisely the silent pass this script exists to prevent."""
    return path.name.split(".")[0].upper()


def one_letter(res_name: str) -> str:
    return THREE_TO_ONE.get(res_name, "X")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--cdr_annotations", type=Path, default=None)
    ap.add_argument("--canary", type=int, default=200,
                    help="how many structures to sequence-check against all.csv")
    args = ap.parse_args()

    indices = pd.read_csv(args.root / "indices.csv")
    pickles = sorted((args.root / "bioassembly").glob("*.pkl.gz"))
    print(f"{len(pickles)} structures, {len(indices)} index rows")

    problems: list[str] = []

    # --- the index rows ----------------------------------------------------
    if DESIGN_ROLE_COLUMN not in indices.columns:
        problems.append(f"indices.csv has no {DESIGN_ROLE_COLUMN!r} column -- "
                        "re-run prepare_training_data.py with --cdr_annotations")
    else:
        roles = indices[DESIGN_ROLE_COLUMN].value_counts().to_dict()
        print(f"design_role: {roles}")
        if not roles.get("antibody"):
            problems.append("no rows are tagged 'antibody'; the dataset filter "
                            "would leave nothing to train on")

    not_clustered = (indices["cluster_id"] == "NotInClusterTxt").mean()
    print(f"NotInClusterTxt: {100 * not_clustered:.1f}% of rows")
    if not_clustered > MAX_NOT_IN_CLUSTER:
        problems.append(
            f"{100 * not_clustered:.0f}% of rows missed the cluster lookup. The "
            "sampling weight is 1/cluster_size, so they share one cluster's "
            "weight and most of the set competes for a single slot.")

    # --- the structures ----------------------------------------------------
    stats = collections.Counter()
    groups_per_instance = []
    no_groups: list[str] = []
    for path in pickles:
        data = pickle.load(gzip.open(path, "rb"))
        array = data["atom_array"]
        instances = data.get(INSTANCES_KEY) or []
        stats["structures"] += 1
        stats["instances"] += len(instances)
        if not instances:
            stats["no_instance"] += 1
            continue
        # chain_id, NOT label_asym_id: `ResolvedInstance.antibody` holds
        # chain_ids (mol/design/cdr.py), and the parser renames chains when
        # it builds the bioassembly -- so matching labels here selects the
        # wrong atoms, or none, and reports "ZERO CDR groups" on data that
        # is perfectly fine.
        chains = np.asarray(array.chain_id).astype(str)
        group = np.asarray(array.get_annotation(GROUP_ANNOTATION))
        for instance in instances:
            mine = np.isin(chains, list(instance["antibody"]))
            present = {int(g) for g in group[mine] if g > 0}
            groups_per_instance.append(len(present))
            if not present:
                no_groups.append(f"{path.stem}:{instance['antibody']}")

    print(f"instances: {stats['instances']} over {stats['structures']} structures "
          f"({stats['no_instance']} with none)")
    if groups_per_instance:
        counts = collections.Counter(groups_per_instance)
        print(f"CDR groups per instance: {dict(sorted(counts.items()))}")
        # context and fv_range are computed at load time now, so there is
        # nothing to check for them here -- see mol/design/cdr.py.
    if no_groups:
        problems.append(f"{len(no_groups)} instance(s) have ZERO CDR groups, e.g. "
                        f"{no_groups[:3]} -- nothing would ever be designed")

    # --- the canary: do the annotated residues spell what all.csv says? ----
    if args.cdr_annotations:
        import ast as _ast

        # All CDR sequences all.csv names for an entry, as a SET. Pairing
        # rows to instances is not needed and not reliable -- 3QUM has two
        # different Fabs -- and the question here is only "does each
        # annotated loop spell something all.csv says".
        expected: dict[str, set[str]] = {}
        for row in pd.read_csv(args.cdr_annotations).itertuples():
            bucket = expected.setdefault(str(row.pdb_id).upper(), set())
            for column in (row.heavy_cdr_sequences, row.light_cdr_sequences):
                if isinstance(column, str) and column.strip():
                    bucket |= {str(x) for x in _ast.literal_eval(column)}

        def subsequence(got: str, want: str) -> bool:
            """`got` is `want` with some residues missing, in order.

            Unresolved CDR positions are dropped from the structure wherever
            they fall -- 6B3M H3 is 'GPYYYGNSHDF' against all.csv's
            'GPYYYGNSHLDF', one residue short in the MIDDLE, so a substring
            test is not enough. "X" is a modified residue the numbering tool
            could not name.
            """
            it = iter(want)
            return all(any(c == g or "X" in (c, g) for c in it) for g in got)

        #: How much of a loop may be missing before it stops being an
        #: unresolved-residue story and starts being a wrong annotation.
        MIN_RESOLVED = 0.7

        def agrees(got: str, wants: set[str]) -> bool:
            return any(len(got) >= MIN_RESOLVED * len(want)
                       and subsequence(got, want) for want in wants)

        checked = mismatched = 0
        examples: list[str] = []
        for path in pickles[: args.canary]:
            data = pickle.load(gzip.open(path, "rb"))
            array = data["atom_array"]
            wants = expected.get(pdb_id_of(path), set())
            if not wants:
                continue
            # chain_id again: a label is shared by every symmetry copy, so
            # grouping by it merges copies into one pseudo-chain.
            chains = np.asarray(array.chain_id).astype(str)
            group = np.asarray(array.get_annotation(GROUP_ANNOTATION))
            names = np.asarray(array.get_annotation("cano_seq_resname")).astype(str)
            seq_ids = np.asarray(array.label_seq_id).astype(str)
            # Per CHAIN, not per structure: several Fabs share one group id.
            for chain in sorted(set(chains[group > 0].tolist())):
                for number in range(1, 7):
                    mask = (chains == chain) & (group == number)
                    if not mask.any():
                        continue
                    seen: dict[str, str] = {}
                    for sid, nm in zip(seq_ids[mask], names[mask]):
                        seen.setdefault(sid, one_letter(nm))
                    got = "".join(seen[k] for k in sorted(seen, key=int))
                    checked += 1
                    if agrees(got, wants):
                        continue
                    mismatched += 1
                    if len(examples) < 5:
                        examples.append(f"{pdb_id_of(path)} {chain} "
                                        f"{CDR_NAMES[number - 1]}: {got!r}")
        if not checked:
            problems.append(
                "the canary checked ZERO loops -- the annotation table and the "
                "prepared structures do not share a single pdb id")
        else:
            rate = 100 * mismatched / checked
            print(f"canary: {checked} CDR loops checked against all.csv, "
                  f"{mismatched} spell nothing it names ({rate:.1f}%)")
            for line in examples:
                print(f"  {line}")
            if rate > 10:
                problems.append(f"{rate:.0f}% of CDR loops do not spell what "
                                "all.csv says -- likely a chain-id convention error")

    print()
    if problems:
        print("PROBLEMS")
        for item in problems:
            print(f"  - {item}")
        return 1
    print("OK: usable for design training")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
