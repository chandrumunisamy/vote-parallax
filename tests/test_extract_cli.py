"""Command line, schema, stored generations, gate G0, size projection, upload folders, label hygiene."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest

from ladder import paths
from ladder.extract import gate, items as items_mod, make_upload, models, prompts, schema
from tests._extract_common import LEGACY, need_torch, write_items

REPO = Path(__file__).resolve().parent.parent


# ------------------------------------------------------------------------------ schema (numpy only)
def _fake_arrays(n: int = 3, L: int = 2, d: int = 8, V: int = 70) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(0)
    out = {}
    for key, spec in schema.SCHEMA.items():
        shape = spec.shape(n, L, d, V)
        if spec.dtype == "str":
            out[key] = np.array([f"{key}{i}" for i in range(n)])
        elif spec.dtype == "bool":
            out[key] = np.ones(shape, dtype=bool)
        elif spec.dtype.startswith("int"):
            out[key] = np.zeros(shape, dtype=spec.dtype)
        else:
            out[key] = rng.normal(size=shape).astype(spec.dtype)
    return out


def test_schema_accepts_matching_arrays_and_rejects_each_kind_of_error() -> None:
    arrs = _fake_arrays()
    assert schema.validate_arrays(arrs, 2, 8, 70) == 3
    for mutate, why in [
        (lambda a: a.pop("next_logp"), "missing key"),
        (lambda a: a.update(next_logp=a["next_logp"].astype(np.float32)), "wrong dtype"),
        (lambda a: a.update(h_all_answer_pos=a["h_all_answer_pos"][:, :2]), "wrong shape"),
        (lambda a: a.update(tf_logp=np.full((3, 3), np.nan, dtype=np.float32)), "NaN"),
        (lambda a: a.update(extra=np.zeros(3)), "unexpected key"),
    ]:
        bad = dict(arrs)
        mutate(bad)
        with pytest.raises(schema.SchemaError):
            schema.validate_arrays(bad, 2, 8, 70)


def test_schema_has_the_spec_keys() -> None:
    spec_keys = {"uid", "gen_text", "parse_ok", "header_found", "label_idx", "tf_logp", "tf_raw", "tf_ntok", "next_logp",
                 "next_top_ids", "next_entropy", "h_all_answer_pos", "positions", "prefix_sha1", "overflow"}
    assert spec_keys <= set(schema.SCHEMA)
    assert [k for k in schema.SCHEMA if k.startswith("h_") and k != "h_all_answer_pos"] == [
        f"h_{layer}_{region}" for layer in ("last", "mid") for region in
        ("answer_pos", "last_tok", "item_mean", "rationale_mean")]
    assert schema.mid_layer(28) == 19 and schema.mid_layer(32) == 21 and schema.mid_layer(40) == 27


def test_projected_size_matches_the_spec_table() -> None:
    """Spec section 4: Qwen 569 KB per item-pass, 3.5 GB features; Gemma about 880 KB if L=42, V=256000."""
    per = models.projected_bytes(28, 3584, 152064, 1, per_item_extra=0) - 2 * 152064 * 3584
    assert round(per / 1000) == 569
    gem = models.projected_bytes(42, 3584, 256000, 1, per_item_extra=0) - 2 * 256000 * 3584
    assert round(gem / 1000, -1) == 880
    total_qwen = models.projected_bytes(28, 3584, 152064, 6226) / 1e9
    assert 4.5 < total_qwen < 4.8                                              # spec: 3.5 GB features + unembedding = 4.6 GB


def test_model_paths(tmp_path: Path, monkeypatch) -> None:
    with pytest.raises(FileNotFoundError):
        models.resolve_model_path("qwen", str(tmp_path / "missing"))
    folder = tmp_path / "w"
    folder.mkdir()
    assert models.resolve_model_path("qwen", str(folder)) == str(folder)
    monkeypatch.setenv("CT_GEMMA", str(folder))
    assert models.resolve_model_path("gemma") == str(folder)


# ------------------------------------------------------------------------------------- items
def test_item_loader_sorts_strips_and_refuses_label_fields(tmp_path: Path) -> None:
    d = write_items(tmp_path, 6)
    its = items_mod.load_items("mnli", str(d))
    assert [i["uid"] for i in its] == sorted(i["uid"] for i in its)
    with open(d / "items_mnli.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(dict(uid="zzz", premise=" p ", hypothesis="h", premise_id="x", label_counter={"e": 3})) + "\n")
    with pytest.raises(ValueError, match="label-free"):
        items_mod.load_items("mnli", str(d))


def test_select_by_uid_and_limit(tmp_path: Path) -> None:
    its = items_mod.load_items("mnli", str(write_items(tmp_path, 8)))
    pick = [its[5]["uid"], its[1]["uid"]]
    assert [i["uid"] for i in items_mod.select(its, pick)] == sorted(pick)
    assert len(items_mod.select(its, limit=3)) == 3
    with pytest.raises(KeyError):
        items_mod.select(its, ["nope"])


def test_stored_generation_loader_handles_browser_style_names_and_case(tmp_path: Path) -> None:
    folder = tmp_path / "gen" / "Qwen_C"
    folder.mkdir(parents=True)
    (folder / "chunk_001 (4).jsonl").write_text(json.dumps(dict(uid="b", gen="two")) + "\n", encoding="utf-8")
    (folder / "chunk_000 (4).jsonl").write_text(json.dumps(dict(uid="a", gen="one")) + "\n", encoding="utf-8")
    assert items_mod.load_stored_gen(str(tmp_path / "gen"), "qwen", "C") == {"a": "one", "b": "two"}
    with pytest.raises(FileNotFoundError):
        items_mod.load_stored_gen(str(tmp_path / "gen"), "gemma", "C")


# ----------------------------------------------------------------------------------- gate G0
def _g0_arrays(n: int = 48, d: int = 16, seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    p = rng.dirichlet([1, 1, 1], size=n)
    return {"uid": np.array([f"u{i:03d}" for i in range(n)]), "tf_logp": np.log(p).astype(np.float32),
            "label_idx": p.argmax(1).astype(np.int64),
            "h_last_answer_pos": rng.normal(size=(n, d)).astype(np.float16),
            "h_mid_answer_pos": rng.normal(size=(n, d)).astype(np.float16)}


def test_g0_pass_identical_features() -> None:
    a = _g0_arrays()
    res = gate.compute_g0(a, {k: v.copy() for k, v in a.items()})
    assert res["overall"] == "PASS" and res["metrics"]["min_cosine"] > 0.9999 and res["metrics"]["label_agreement"] == 1.0


@pytest.mark.parametrize("n_flip,expected", [(1, "PASS"), (2, "SOFT-FAIL"), (3, "SOFT-FAIL"), (4, "HARD-FAIL")])
def test_g0_label_agreement_thresholds(n_flip: int, expected: str) -> None:
    a = _g0_arrays()
    leg = {k: v.copy() for k, v in a.items()}
    leg["label_idx"][:n_flip] = (leg["label_idx"][:n_flip] + 1) % 3
    assert gate.compute_g0(a, leg)["verdicts"]["label_agreement"] == expected               # 47/48 pass, 45/48 soft


@pytest.mark.parametrize("shift,expected", [(0.01, "PASS"), (0.03, "SOFT-FAIL"), (0.2, "HARD-FAIL")])
def test_g0_probability_difference_thresholds(shift: float, expected: str) -> None:
    a = _g0_arrays()
    leg = {k: v.copy() for k, v in a.items()}
    p = np.exp(a["tf_logp"].astype(np.float64))
    q = p.copy()
    q[:, 0] = np.clip(q[:, 0] + shift, 0, 1)
    q /= q.sum(1, keepdims=True)
    leg["tf_logp"] = np.log(q).astype(np.float32)
    res = gate.compute_g0(a, leg)
    assert res["verdicts"]["p95_max_abs_prob_diff"] == expected, res["metrics"]


def test_g0_cosine_thresholds_and_overall_is_the_worst() -> None:
    a = _g0_arrays(d=64)
    leg = {k: v.copy() for k, v in a.items()}
    rng = np.random.default_rng(5)
    noise = rng.normal(size=a["h_mid_answer_pos"].shape).astype(np.float16)
    leg["h_mid_answer_pos"] = (a["h_mid_answer_pos"].astype(np.float32) + 0.3 * noise).astype(np.float16)
    res = gate.compute_g0(a, leg)
    assert res["verdicts"]["min_cosine"] in ("SOFT-FAIL", "HARD-FAIL") and res["overall"] == res["verdicts"]["min_cosine"]
    with pytest.raises(KeyError):
        gate.compute_g0(a, {k: v[:10] for k, v in leg.items()})


@pytest.mark.skipif(not (LEGACY / "ctv2" / "vec" / "qwen_A").is_dir(), reason="legacy cache not available")
def test_g0_loader_reads_the_real_legacy_cache_format() -> None:
    keys = ["uid", "tf_logp", "label_idx", "h_last_answer_pos", "h_mid_answer_pos"]
    legacy = gate.load_legacy_cache(str(LEGACY / "ctv2" / "vec" / "qwen_A"), keys)
    assert len(legacy["uid"]) == 1599 and legacy["h_last_answer_pos"].dtype == np.float16
    sub = {k: v[:48] for k, v in legacy.items()}
    res = gate.compute_g0(sub, legacy)                                   # a model compared with itself must pass
    assert res["overall"] == "PASS" and res["n_items"] == 48


# ------------------------------------------------------------------- end to end with the tiny model
@pytest.fixture(scope="module")
def tiny_run(tmp_path_factory):
    need_torch()
    from ladder.extract import run_extraction

    out = tmp_path_factory.mktemp("acceptance")
    items = write_items(tmp_path_factory.mktemp("acc_items"), 8)
    assert run_extraction.main(["--model", "tiny", "--jobs", "mnli_A", "--limit", "8", "--out", str(out),
                                "--items-dir", str(items)]) == 0
    return out


def test_acceptance_command_output_validates_against_schema(tiny_run: Path) -> None:
    meta = json.loads((tiny_run / "tiny" / "model_meta.json").read_text())
    L, d, V = meta["L"], meta["d"], meta["V"]
    assert (L, d) == (2, 32) and V >= 64
    data = schema.load_job(str(tiny_run / "tiny" / "mnli_A"))
    assert schema.validate_arrays(data, L, d, V) == 8
    for key in ("chat_template_sha1", "versions", "sha256", "label_token_ids", "dtype", "layers"):
        assert key in meta
    assert set(meta["label_token_ids"]) == set(prompts.LABELS)
    with np.load(tiny_run / "tiny" / "unembed.npz") as z:
        assert z["W_U"].shape == (V, d) and z["W_U"].dtype == np.float16
        assert str(z["norm_class"]) == "LlamaRMSNorm" and z["norm.weight"].shape == (d,)


def test_gate_g0_flow_writes_json(tiny_run: Path, tmp_path: Path) -> None:
    """Fake 'legacy cache' = the run itself, in the legacy chunk format; G0 must read, compare and write."""
    from ladder.extract import run_extraction

    data = schema.load_job(str(tiny_run / "tiny" / "mnli_A"))
    vec = tmp_path / "vec" / "tiny_A"
    vec.mkdir(parents=True)
    np.savez(vec / "chunk_000.npz", **{k: data[k] for k in ("uid", "tf_logp", "label_idx", "h_last_answer_pos", "h_mid_answer_pos")})
    out = tmp_path / "pilot"
    items = write_items(tmp_path / "items", 8)
    assert run_extraction.main(["--model", "tiny", "--jobs", "mnli_A", "--limit", "8", "--out", str(out), "--items-dir", str(items),
                                "--g0-legacy-vec", str(tmp_path / "vec")]) == 0
    doc = json.loads((out / "gate_g0_tiny.json").read_text())
    assert doc["overall"] == "PASS" and doc["n_items"] == 8 and doc["model"] == "tiny"
    assert doc["sec_per_item_A"] is not None


def test_stored_generations_are_teacher_forced_and_missing_ones_refused(tmp_path: Path) -> None:
    need_torch()
    from ladder.extract import run_extraction

    items_dir = write_items(tmp_path / "items", 6)
    its = items_mod.load_items("mnli", str(items_dir))
    gen_dir = tmp_path / "gen" / "tiny_C"
    gen_dir.mkdir(parents=True)
    stored = {it["uid"]: f"REASONING: Reason number {i} about the cat.\n\nINITIAL_LABEL: {prompts.LABELS[i % 3]}\nignored tail"
              for i, it in enumerate(its)}
    with open(gen_dir / "chunk_000 (4).jsonl", "w", encoding="utf-8") as fh:
        for uid, g in stored.items():
            fh.write(json.dumps(dict(uid=uid, gen=g)) + "\n")
    out = tmp_path / "out"

    def args_for(target: Path) -> list[str]:
        return ["--model", "tiny", "--jobs", "mnli_C", "--out", str(target), "--items-dir", str(items_dir),
                "--chunk-size", "3", "--reuse-gen", str(tmp_path / "gen")]

    assert run_extraction.main(args_for(out)) == 0
    data = schema.load_job(str(out / "tiny" / "mnli_C"))
    assert data["parse_ok"].all() and data["header_found"].all() and data["has_rationale"].all()
    assert [str(g) for g in data["gen_text"]] == [stored[u] for u in data["uid"]]
    assert [int(x) for x in data["label_idx"]] == [prompts.LABELS.index(stored[u].split("INITIAL_LABEL: ")[1].split("\n")[0])
                                                    for u in data["uid"]]
    assert json.loads((out / "tiny" / "mnli_C" / "DONE.json").read_text())["stored_generations"] is True
    # one generation missing -> refuse, loudly
    with open(gen_dir / "chunk_000 (4).jsonl", "w", encoding="utf-8") as fh:
        for uid, g in list(stored.items())[:-1]:
            fh.write(json.dumps(dict(uid=uid, gen=g)) + "\n")
    with pytest.raises(run_extraction.RefusedError):
        run_extraction.main(args_for(tmp_path / "out2"))
    with pytest.raises(FileNotFoundError):                                          # folder for another model: fails before loading
        run_extraction.main(["--model", "tiny", "--jobs", "mnli_C", "--out", str(tmp_path / "out3"), "--items-dir", str(items_dir),
                             "--reuse-gen", str(tmp_path / "items")])


def test_gate_uid_file_selects_exactly_those_items(tmp_path: Path) -> None:
    need_torch()
    from ladder.extract import run_extraction

    items_dir = write_items(tmp_path / "items", 9)
    its = items_mod.load_items("mnli", str(items_dir))
    pick = [its[2]["uid"], its[7]["uid"], its[4]["uid"]]
    (tmp_path / "uids.txt").write_text("# pilot\n" + "\n".join(pick) + "\n\n", encoding="utf-8")
    out = tmp_path / "out"
    assert run_extraction.main(["--model", "tiny", "--jobs", "mnli_A", "--out", str(out), "--items-dir", str(items_dir),
                                "--gate-uids", str(tmp_path / "uids.txt")]) == 0
    assert list(schema.load_job(str(out / "tiny" / "mnli_A"), ["uid"])["uid"]) == sorted(pick)


# ---------------------------------------------------------------------- upload folders and hygiene
def test_make_upload_builds_label_free_folders(tmp_path: Path) -> None:
    inputs = tmp_path / "inputs"
    write_items(inputs, 70, "mnli")
    write_items(inputs, 5, "snli")
    uids = [i["uid"] for i in items_mod.load_items("mnli", str(inputs))]
    roles = {u: {"role": "dev_pool" if k % 2 == 0 else "test", "legacy_split": "x"} for k, u in enumerate(uids)}
    (inputs / "split_roles_mnli.json").write_text(json.dumps(roles), encoding="utf-8")
    gen = tmp_path / "gen" / "Qwen_C"
    gen.mkdir(parents=True)
    (gen / "chunk_000 (4).jsonl").write_text(json.dumps(dict(uid="a", gen="g")) + "\n", encoding="utf-8")
    manifest = make_upload.build(tmp_path / "up", inputs, tmp_path / "gen")
    pilot = (tmp_path / "up" / "ladder-inputs" / "gate_uids_g0.txt").read_text().split()
    dev = sorted(u for u, r in roles.items() if r["role"] == "dev_pool")
    assert pilot == dev[:min(48, len(dev))] and manifest["generation_files"] == 1
    assert (tmp_path / "up" / "ladder-inputs" / "gen" / "qwen_C" / "chunk_000.jsonl").is_file()
    assert (tmp_path / "up" / "ladder-code" / "ladder" / "extract" / "run_extraction.py").is_file()
    assert (tmp_path / "up" / "ladder-code" / "ladder" / "extract" / "icl_exemplars.json").is_file()
    assert not (tmp_path / "up" / "ladder-code" / "ladder" / "guard.py").exists()          # the lock never goes to Kaggle
    with open(inputs / "items_snli.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(dict(uid="x", premise="p", hypothesis="h", label_dist=[1, 0, 0])) + "\n")
    with pytest.raises(ValueError):
        make_upload.build(tmp_path / "up2", inputs, None)


def test_pilot_uids_exist_in_real_inputs() -> None:
    if not paths.split_roles_json().is_file():
        pytest.skip("inputs not built")
    uids = make_upload.pilot_uids(paths.inputs_dir())
    assert len(uids) == 48 and uids == sorted(uids)
    test_ids = {u for u, r in json.loads(paths.split_roles_json().read_text()).items() if r["role"] == "test"}
    assert not (set(uids) & test_ids)


def test_no_label_vocabulary_in_extraction_code() -> None:
    """Acceptance test 5: the legacy label fields are not mentioned anywhere under ladder/extract or kaggle."""
    pattern = re.compile("label_" + "counter|label_" + "dist|majority_" + "label")
    hits = []
    for root in (REPO / "ladder" / "extract", REPO / "kaggle"):
        for f in root.rglob("*"):
            if f.is_file() and f.suffix in (".py", ".ipynb", ".md", ".json", ".txt") and "__pycache__" not in f.parts:
                if pattern.search(f.read_text(encoding="utf-8", errors="ignore")):
                    hits.append(str(f))
    assert hits == []


def test_extraction_code_cannot_reach_labels_or_the_lock() -> None:
    """No import of the guard, the sealed vault or the label tables from the extraction package."""
    forbidden = re.compile(r"guard|vault|labels_dev|final_eval|build_inputs")
    for f in (REPO / "ladder" / "extract").glob("*.py"):
        text = f.read_text(encoding="utf-8")
        code_lines = [ln for ln in text.splitlines() if ln.strip().startswith(("import ", "from "))]
        assert not [ln for ln in code_lines if forbidden.search(ln)], f.name


# ------------------------------------------------------------------------------------ notebook
def _notebook_cells() -> list[str]:
    nb = json.loads((REPO / "kaggle" / "ext_template.ipynb").read_text(encoding="utf-8"))
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def test_notebook_code_cells_compile_and_the_file_is_current() -> None:
    import importlib.util

    for i, src in enumerate(_notebook_cells()):
        compile(src, f"cell{i}", "exec")
    spec = importlib.util.spec_from_file_location("build_notebook", REPO / "kaggle" / "build_notebook.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    on_disk = json.loads((REPO / "kaggle" / "ext_template.ipynb").read_text(encoding="utf-8"))
    assert on_disk == mod.build(), "kaggle/ext_template.ipynb is stale: run python kaggle/build_notebook.py"


def test_notebook_finds_inputs_in_the_kaggle_layout(tmp_path: Path) -> None:
    """Run the discovery cell against a fake /kaggle/input built from the real upload folders."""
    root = tmp_path / "input"
    inputs = write_items(root / "ladder-inputs", 3, "mnli")
    write_items(inputs, 3, "snli")
    (inputs / "gen").mkdir()
    code = root / "ladder-code" / "ladder" / "extract"
    code.mkdir(parents=True)
    (code / "run_extraction.py").write_text("# stub", encoding="utf-8")
    (root / "ctv2-complete-artifacts" / "kaggle" / "working" / "ctv2" / "vec" / "Qwen_A").mkdir(parents=True)
    prev = root / "ext-qwen-output" / "extraction" / "qwen"
    (prev / "mnli_A").mkdir(parents=True)
    (prev / "model_meta.json").write_text("{}", encoding="utf-8")
    (prev / "mnli_A" / "chunk_000.npz").write_bytes(b"x")
    cell = _notebook_cells()[2]
    assert "/kaggle/input" in cell
    ns: dict = {"MODEL": "qwen", "MODE": "full", "RESUME": True, "os": __import__("os")}
    exec(cell.replace('"/kaggle/input"', repr(str(root).replace("\\", "/"))).replace("/kaggle/input", str(root).replace("\\", "/")), ns)
    norm = lambda p: str(p).replace("\\", "/")                                                  # noqa: E731
    assert norm(ns["CODE_ROOT"]) == norm(root / "ladder-code")
    assert norm(ns["INPUTS"]) == norm(inputs) and norm(ns["GEN_DIR"]) == norm(inputs / "gen")
    assert norm(ns["RESUME_DIR"]) == norm(root / "ext-qwen-output" / "extraction")
    assert norm(ns["LEGACY_VEC"]).endswith("ctv2/vec")
