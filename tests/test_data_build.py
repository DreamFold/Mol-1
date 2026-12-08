"""
Tests for dataprep.build -- assembling a prepared dataset from PDB ids.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from dataprep.build import build_dataset, main, resolve_cifs  # noqa: E402

CIFS = Path("/mnt/shared_storage/datasets/representative_ab/cifs")
PHARMA = Path("/mnt/shared_storage/datasets/pharma_targets_698_pdb_chains.csv")


class TestResolveCifs:
    def test_ids_are_resolved_case_insensitively(self, tmp_path):
        (tmp_path / "1ABC.cif").write_text("x")
        assert resolve_cifs(["1abc"], tmp_path) == [tmp_path / "1ABC.cif"]

    def test_a_missing_cif_raises_before_any_work(self, tmp_path):
        """
        A dataset silently short by a few hundred structures is
        indistinguishable from one meant to be small, so this is loud.
        """
        (tmp_path / "1ABC.cif").write_text("x")
        with pytest.raises(FileNotFoundError, match="2 of 3 CIFs"):
            resolve_cifs(["1abc", "2def", "3ghi"], tmp_path)

    def test_order_is_preserved(self, tmp_path):
        for name in ("1AAA", "2BBB"):
            (tmp_path / f"{name}.cif").write_text("x")
        got = resolve_cifs(["2bbb", "1aaa"], tmp_path)
        assert [p.stem for p in got] == ["2BBB", "1AAA"]


class TestBuildDataset:
    @pytest.mark.skipif(not CIFS.is_dir(), reason="needs the shared CIF store")
    def test_builds_a_folding_set_end_to_end(self, tmp_path):
        """
        Without --cdr-annotations there are no antibody instances, so every
        sample is a plain folding sample -- the prior-preservation case.
        """
        out = build_dataset(["1ADQ", "1AFV"], tmp_path / "ds", CIFS,
                            chunk_size=1, max_workers=2)
        assert (out / "indices.csv").exists()
        assert (out / "list.txt").read_text().split() == ["1ADQ", "1AFV"]

        with open(out / "indices.csv") as f:
            rows = list(csv.DictReader(f))
        assert rows, "no index rows produced"
        assert {r["pdb_id"].upper() for r in rows} <= {"1ADQ", "1AFV"}
        # the pickles the dataset config points at
        assert sorted(p.name for p in (out / "bioassembly").glob("*.pkl.gz"))

    @pytest.mark.skipif(not CIFS.is_dir(), reason="needs the shared CIF store")
    def test_a_rerun_reuses_finished_chunks(self, tmp_path):
        """run_chunks writes .done markers; a rerun must not redo the work."""
        out = build_dataset(["1ADQ"], tmp_path / "ds", CIFS, chunk_size=1,
                            max_workers=1)
        markers = sorted((out / "chunks").glob("*.done"))
        assert markers
        stamps = {m: m.stat().st_mtime_ns for m in markers}

        build_dataset(["1ADQ"], tmp_path / "ds", CIFS, chunk_size=1, max_workers=1)
        assert {m: m.stat().st_mtime_ns for m in markers} == stamps

    def test_a_missing_cif_fails_before_building_anything(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            build_dataset(["ZZZZ"], tmp_path / "ds", tmp_path)
        assert not (tmp_path / "ds" / "chunks").exists()


class TestCli:
    @pytest.mark.skipif(not PHARMA.exists(), reason="needs the pharma targets csv")
    def test_csv_column_is_read(self, tmp_path, monkeypatch):
        """--csv/--column is the pharma-targets path; stop before building."""
        seen = {}

        def fake(ids, out, cif_dir, **kw):
            seen.update(ids=ids, out=out, kw=kw)
            return Path(out)

        monkeypatch.setattr("dataprep.build.build_dataset", fake)
        main(["--csv", str(PHARMA), "--column", "pdb_id",
              "--out", str(tmp_path / "ds"), "--cif-dir", str(CIFS)])
        assert len(seen["ids"]) == 685              # unique ids, not 698 rows
        assert seen["kw"]["cdr_annotations"] is None   # a folding set by default
