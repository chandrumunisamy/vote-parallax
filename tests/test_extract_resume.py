"""Kill-and-resume gives the same arrays as an uninterrupted run; time guard and size guard stop cleanly."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from tests._extract_common import need_torch, write_items

need_torch()

from ladder.extract import run_extraction, schema                # noqa: E402

N_ITEMS, CHUNK = 10, 4                                           # 3 chunks: 4 + 4 + 2


def run(out: Path, items_dir: Path, *extra: str) -> int:
    return run_extraction.main(["--model", "tiny", "--jobs", "mnli_A", "--out", str(out), "--items-dir", str(items_dir),
                                "--chunk-size", str(CHUNK), *extra])


@pytest.fixture(scope="module")
def items_dir(tmp_path_factory) -> Path:
    return write_items(tmp_path_factory.mktemp("items"), N_ITEMS)


@pytest.fixture(scope="module")
def reference(tmp_path_factory, items_dir) -> Path:
    out = tmp_path_factory.mktemp("uninterrupted")
    assert run(out, items_dir) == 0
    return out


def job(out: Path) -> Path:
    return out / "tiny" / "mnli_A"


def assert_same_job(a: Path, b: Path) -> None:
    fa, fb = schema.chunk_files(str(a)), schema.chunk_files(str(b))
    assert [Path(x).name for x in fa] == [Path(x).name for x in fb] == ["chunk_000.npz", "chunk_001.npz", "chunk_002.npz"]
    for x, y in zip(fa, fb):
        with np.load(x) as zx, np.load(y) as zy:
            assert sorted(zx.files) == sorted(zy.files)
            for key in zx.files:
                assert np.array_equal(zx[key], zy[key]), f"{Path(x).name}:{key} differs"


def test_uninterrupted_run_is_complete(reference: Path) -> None:
    done = json.loads((job(reference) / "DONE.json").read_text())
    assert done["n_items"] == N_ITEMS and done["n_chunks"] == 3 and done["chunk_size"] == CHUNK
    data = schema.load_job(str(job(reference)))
    assert len(data["uid"]) == N_ITEMS and list(data["uid"]) == sorted(data["uid"])


def test_kill_after_chunk_one_then_resume_in_same_folder(reference: Path, items_dir: Path, tmp_path: Path, capsys) -> None:
    assert run(tmp_path, items_dir, "--max-chunks", "1") == 0
    assert [Path(p).name for p in schema.chunk_files(str(job(tmp_path)))] == ["chunk_000.npz"]
    assert not (job(tmp_path) / "DONE.json").exists()                        # unfinished jobs carry no DONE marker
    capsys.readouterr()
    assert run(tmp_path, items_dir) == 0
    log = capsys.readouterr().out
    assert "chunk 000 already in output, skipped" in log and "chunk 001/2" in log
    assert (job(tmp_path) / "DONE.json").exists()
    assert_same_job(job(reference), job(tmp_path))


def test_resume_from_previous_output_copies_finished_chunks(reference: Path, items_dir: Path, tmp_path: Path, capsys) -> None:
    first, second = tmp_path / "v1", tmp_path / "v2"
    assert run(first, items_dir, "--max-chunks", "2") == 0
    capsys.readouterr()
    assert run(second, items_dir, "--resume-from", str(first)) == 0
    log = capsys.readouterr().out
    assert log.count("copied forward") == 2 and "chunk 002/2" in log
    assert (second / "tiny" / "unembed.npz").exists()
    assert_same_job(job(reference), job(second))


def test_damaged_chunk_is_recomputed_and_stray_temp_file_ignored(reference: Path, items_dir: Path, tmp_path: Path) -> None:
    assert run(tmp_path, items_dir) == 0
    good = job(tmp_path) / "chunk_001.npz"
    good.write_bytes(good.read_bytes()[:200])                                # truncated file
    (job(tmp_path) / "chunk_002.tmp.npz").write_bytes(b"half written")       # leftover of a killed write
    assert [Path(p).name for p in schema.chunk_files(str(job(tmp_path)))] == ["chunk_000.npz", "chunk_001.npz", "chunk_002.npz"]
    assert run(tmp_path, items_dir) == 0
    assert_same_job(job(reference), job(tmp_path))


def test_chunk_with_other_uids_is_not_reused(items_dir: Path, tmp_path: Path) -> None:
    assert run(tmp_path, items_dir) == 0
    other = write_items(tmp_path / "other_items", 11)                        # different item list, same chunk files on disk
    assert run(tmp_path, other) == 0
    assert len(schema.load_job(str(job(tmp_path)))["uid"]) == 11


def test_time_guard_stops_cleanly_with_exit_3(items_dir: Path, tmp_path: Path) -> None:
    assert run(tmp_path, items_dir, "--max-hours", "0") == 3
    assert schema.chunk_files(str(job(tmp_path))) == []
    assert not (job(tmp_path) / "DONE.json").exists()


def test_projected_size_guard_refuses_before_writing(items_dir: Path, tmp_path: Path) -> None:
    assert run(tmp_path, items_dir, "--max-gb", "0.000001") == 2
    assert not (tmp_path / "tiny" / "model_meta.json").exists()
    assert not (tmp_path / "tiny" / "unembed.npz").exists()


def test_skip_unembed_flag(items_dir: Path, tmp_path: Path) -> None:
    assert run(tmp_path, items_dir, "--skip-unembed", "--limit", "4") == 0
    assert (tmp_path / "tiny" / "model_meta.json").exists() and not (tmp_path / "tiny" / "unembed.npz").exists()
