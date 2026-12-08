"""
Build a prepared Mol-1 dataset from a list of PDB ids.

Thin by design. The work is done by two things that already exist:

- ``structure_processing.parallel.run_chunks`` for the orchestration --
  content-hashed chunks, ``.done`` markers so a rerun only computes what is
  new, and a process pool that halves itself and retries when a worker is
  killed for running out of memory. That last part is why this is not a shell
  loop: one OOM used to cost a whole chunk of work.
- ``dataprep.prepare.gen_data_from_mmcifs`` for the per-structure parsing.

What this module adds is only the glue: ids to CIF paths, a picklable chunk
function, and writing ``indices.csv`` where the dataset config expects it.
"""

from __future__ import annotations

import argparse
import functools
import logging
import tempfile
from pathlib import Path
from typing import Iterable, Optional, Sequence

logger = logging.getLogger(__name__)

__all__ = ["build_dataset", "resolve_cifs"]


def resolve_cifs(
    pdb_ids: Iterable[str],
    cif_dir: Path | str,
    download: bool = False,
) -> list[Path]:
    """
    One CIF path per id, in the given order.

    Raises on the first missing file unless ``download``. A dataset silently
    short by a few hundred structures is the failure worth being loud about:
    nothing downstream can tell it from a dataset that was meant to be small.
    """
    cif_dir = Path(cif_dir)
    paths, missing = [], []
    for pdb_id in pdb_ids:
        path = cif_dir / f"{pdb_id.upper()}.cif"
        if not path.exists() and download:
            from structure_processing.rcsb import download_cif

            path = Path(download_cif(pdb_id.upper(), cif_dir))
        (paths if path.exists() else missing).append(path)
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} of {len(missing) + len(paths)} CIFs are not in "
            f"{cif_dir}, e.g. {[p.name for p in missing[:5]]}. "
            f"Pass download=True to fetch them from RCSB."
        )
    return paths


def _build_chunk(
    chunk: Sequence[str],
    *,
    cif_dir: str,
    bio_dir: str,
    cluster_file: Optional[str],
    cdr_annotations: Optional[str],
    max_chains: int,
) -> dict:
    """
    One chunk of ids -> ``{"indices": DataFrame}``.

    A module-level function rather than a closure because the local backend
    pickles it with the stdlib pickler, which cannot take a closure.
    """
    import pandas as pd

    from dataprep.prepare import gen_data_from_mmcifs

    cifs = [str(Path(cif_dir) / f"{i.upper()}.cif") for i in chunk]
    with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as tmp:
        out_csv = Path(tmp.name)
    try:
        gen_data_from_mmcifs(
            cifs,
            out_csv,
            Path(bio_dir),
            Path(cluster_file) if cluster_file else None,
            False,                      # distillation
            1,                          # run_chunks already runs chunks in parallel
            Path(cdr_annotations) if cdr_annotations else None,
            max_chains,
        )
        # A chunk where every structure failed to parse still gets a CSV
        # written -- `pd.DataFrame().to_csv()` emits a bare newline, so the
        # file is one byte and a size test passes while `read_csv` raises
        # EmptyDataError. Treat "no columns" as "no rows", or one bad chunk
        # kills the whole build and never writes its `.done` marker.
        try:
            frame = pd.read_csv(out_csv)
        except pd.errors.EmptyDataError:
            frame = pd.DataFrame()
        return {"indices": frame}
    finally:
        out_csv.unlink(missing_ok=True)


def build_dataset(
    pdb_ids: Sequence[str],
    out_dir: Path | str,
    cif_dir: Path | str,
    *,
    cdr_annotations: Optional[Path | str] = None,
    cluster_file: Optional[Path | str] = None,
    max_chains: int = 40,
    chunk_size: int = 100,
    backend: str = "local",
    max_workers: Optional[int] = None,
    download: bool = False,
) -> Path:
    """
    Build ``out_dir`` with ``bioassembly/`` and ``indices.csv``; return it.

    ``cdr_annotations`` is what makes a dataset an *antibody design* set: it
    adds the per-atom ``cdr_group`` and instance annotations the runtime
    blanker needs. Leave it ``None`` and every sample is a plain folding
    sample, because ``mol/design/blank.py`` returns ``mode="full_fold"`` with
    an empty mask when a structure has no antibody instances. That is the
    difference between a design set and a prior-preservation set, and it is
    one argument.

    Rerunnable: finished chunks are reused, so adding ids computes only the
    new ones.
    """
    from structure_processing.parallel import run_chunks

    out_dir, cif_dir = Path(out_dir), Path(cif_dir)
    ids = list(dict.fromkeys(i.upper() for i in pdb_ids))
    resolve_cifs(ids, cif_dir, download=download)       # fail before any work
    (out_dir / "bioassembly").mkdir(parents=True, exist_ok=True)
    (out_dir / "list.txt").write_text("".join(f"{i}\n" for i in ids))

    logger.info("building %s from %d ids (%s)", out_dir, len(ids),
                "design set" if cdr_annotations else "folding set, no CDR annotations")

    tables = run_chunks(
        functools.partial(
            _build_chunk,
            cif_dir=str(cif_dir),
            bio_dir=str(out_dir / "bioassembly"),
            cluster_file=str(cluster_file) if cluster_file else None,
            cdr_annotations=str(cdr_annotations) if cdr_annotations else None,
            max_chains=max_chains,
        ),
        ids,
        out_dir / "chunks",
        chunk_size=chunk_size,
        backend=backend,
        max_workers=max_workers,
    )

    indices = tables["indices"]
    if indices.empty:
        raise RuntimeError(
            f"no rows produced for {len(ids)} ids. Check the chunk logs in "
            f"{out_dir / 'chunks'}; every chunk failing usually means the CIFs "
            f"parsed but every assembly was rejected."
        )
    indices.to_csv(out_dir / "indices.csv", index=False)
    logger.info("%s: %d rows from %d structures",
                out_dir / "indices.csv", len(indices), indices["pdb_id"].nunique())
    return out_dir


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--ids", type=Path, help="text file of PDB ids (comma or newline separated)")
    src.add_argument("--csv", type=Path, help="CSV with a column of PDB ids")
    p.add_argument("--column", default="pdb_id", help="id column when --csv is used")
    p.add_argument("--out", type=Path, required=True, help="dataset directory to build")
    p.add_argument("--cif-dir", type=Path, required=True)
    p.add_argument("--cdr-annotations", type=Path, default=None,
                   help="antibody CDR table; omit for a folding-only set")
    p.add_argument("--cluster-file", type=Path, default=None)
    p.add_argument("--max-chains", type=int, default=40)
    p.add_argument("--chunk-size", type=int, default=100)
    p.add_argument("--backend", choices=("local", "ray"), default="local")
    p.add_argument("--max-workers", type=int, default=None,
                   help="cap the process pool; large assemblies need >10 GB each")
    p.add_argument("--download", action="store_true", help="fetch missing CIFs from RCSB")
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(message)s",
                        datefmt="%H:%M:%S")

    if args.ids:
        from structure_processing.rcsb import read_pdb_ids

        ids = read_pdb_ids(args.ids)
    else:
        import csv as _csv

        with open(args.csv) as f:
            ids = sorted({r[args.column].strip().upper()
                          for r in _csv.DictReader(f) if r.get(args.column)})

    build_dataset(ids, args.out, args.cif_dir,
                  cdr_annotations=args.cdr_annotations,
                  cluster_file=args.cluster_file,
                  max_chains=args.max_chains, chunk_size=args.chunk_size,
                  backend=args.backend, max_workers=args.max_workers,
                  download=args.download)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
