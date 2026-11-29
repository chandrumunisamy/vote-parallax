"""Tests added after the independent review of T01 (docs/reviews/T01_review_report.md).

Each test names the review finding it closes. Mutation results in the report show which legacy rules
were not pinned before: prompt-A prefix, the hidden-state row, the rationale retry, the query-item
search, Gemma settings, the next_logp clip, and crash-time file handling.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from ladder.extract import chatdate, gate, items as items_mod, make_upload, models, prompts, runner as runner_mod, schema
from ladder.extract.run_extraction import TimeGuard, process_item
from tests._extract_common import load_legacy_modules, need_torch, write_items


# ------------------------------------------------------------------------- no torch needed -----
class Clock:
    def __init__(self, now: float = 0.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


def test_time_guard_stops_before_a_chunk_that_would_not_finish() -> None:
    """Finding 2: the estimate decides, not only whether the deadline has passed."""
    clk = Clock(0.0)
    g = TimeGuard(1000.0, clock=clk)
    assert not g.allows("mnli_A", 160)                         # no data: 30 min fallback x 1.5 = 2700 s > 1000 s
    g.record("mnli_A", 2.0)                                    # 320 s per chunk, x1.5 = 480 s
    assert g.allows("mnli_A", 160)
    clk.now = 600.0
    assert not g.allows("mnli_A", 160)                         # 600 + 480 > 1000 although the deadline has not passed
    assert g.allows("mnli_A", 10)                              # a short chunk still fits
    g.record("mnli_A", 1.0)                                    # the slowest rate is kept
    assert g.estimate("mnli_A", 160) == 320.0
    assert g.estimate("mnli_C", 160) == 4.0 * 2.0 * 160        # first chunk of a new job: 4x the slowest earlier rate
    assert TimeGuard(None).allows("x", 10 ** 6)


def test_g0_decode_check_uses_the_output_scaling() -> None:
    """Finding 4: a missing Granite scale or Gemma softcap shows up as a large deviation."""
    rng = np.random.default_rng(0)
    d, V = 16, 200
    W = rng.normal(size=(V, d)).astype(np.float16)
    h = rng.normal(size=d).astype(np.float16)
    raw = W.astype(np.float32) @ h.astype(np.float32)

    def logp_of(logits: np.ndarray) -> np.ndarray:
        m = logits.max()
        return logits - (m + np.log(np.exp(logits - m).sum()))

    nan = float("nan")
    cases = [((1.0, nan), (16.0, nan)),        # (true setting, wrongly assumed setting)
             ((16.0, nan), (1.0, nan)),        # Granite: logits divided by 16
             ((1.0, 5.0), (1.0, nan))]         # Gemma-2: soft cap
    for (scale, cap), (wrong_scale, wrong_cap) in cases:
        logits = raw / scale
        if np.isfinite(cap):
            logits = cap * np.tanh(logits / cap)
        stored = logp_of(logits).astype(np.float16)
        top = np.argsort(-stored.astype(np.float32))[:64].astype(np.int32)
        good = {"W_U": W, "logit_scale": np.array(scale), "softcap": np.array(cap)}
        bad = {"W_U": W, "logit_scale": np.array(wrong_scale), "softcap": np.array(wrong_cap)}
        assert gate.decode_check(good, h, stored, top)["max_dev_top64"] < 0.05
        assert gate.decode_check(bad, h, stored, top)["max_dev_top64"] > 0.5, (scale, cap, wrong_scale, wrong_cap)


def test_store_logp_clips_and_stays_finite() -> None:
    """Finding 11 (M20): values below -6e4 are clipped to it; ordinary values are not touched."""
    row = np.array([-0.5, -20.0, -50.0, -1e5, -np.inf], dtype=np.float32)
    out = runner_mod.store_logp(row)
    assert out.dtype == np.float16 and np.all(np.isfinite(out))
    assert out[2] == np.float16(-50.0) and out[3] == np.float16(-6e4) and out[4] == np.float16(-6e4)
    assert out[1] == np.float16(-20.0)


def test_legacy_settings_are_pinned_to_the_legacy_config(tmp_path: Path) -> None:
    """Finding 11 (M18, M19): precision, attention, batch sizes, decoding and storage equal ct_config.py."""
    legacy = load_legacy_modules(tmp_path)
    assert runner_mod.GEN_KWARGS == legacy.GEN_KWARGS
    assert {k: legacy.GEN_BATCH[k] for k in ("default", "gemma")} == runner_mod.GEN_BATCH and runner_mod.GEN_BATCH["gemma"] == 8
    for name in ("default", "gemma"):
        assert runner_mod.LOAD[name]["dtype"] == legacy.LOAD[name]["dtype"] == "bfloat16"
        assert runner_mod.LOAD[name]["attn"] == legacy.LOAD[name]["attn"]
        assert legacy.LOAD[name]["quant"] is None
    assert runner_mod.LOAD["gemma"]["attn"] == "eager" and runner_mod.LOAD["default"]["attn"] is None
    assert (prompts.TASKS["A"].max_new, prompts.TASKS["C"].max_new) == (legacy.MAX_NEW["A"], legacy.MAX_NEW["C"])
    assert schema.CHUNK_SIZE == legacy.CHUNK and schema.STORE_CLIP == legacy.STORE_CLIP and legacy.STORE_DTYPE == "float16"
    assert schema.REGIONS == legacy.REGIONS


def test_find_legacy_dir_is_case_insensitive(tmp_path: Path) -> None:
    """Finding 8."""
    (tmp_path / "Qwen_A").mkdir()
    assert gate.find_legacy_dir(str(tmp_path), "qwen", "A").endswith("Qwen_A")
    with pytest.raises(FileNotFoundError):
        gate.find_legacy_dir(str(tmp_path), "gemma", "A")


def test_g0_notes_a_pilot_that_is_not_48_items() -> None:
    rng = np.random.default_rng(1)
    p = rng.dirichlet([1, 1, 1], size=10)
    a = {"uid": np.array([f"u{i}" for i in range(10)]), "tf_logp": np.log(p).astype(np.float32),
         "label_idx": p.argmax(1), "h_last_answer_pos": rng.normal(size=(10, 8)).astype(np.float16),
         "h_mid_answer_pos": rng.normal(size=(10, 8)).astype(np.float16)}
    assert "not the 48" in gate.compute_g0(a, {k: v.copy() for k, v in a.items()})["note"]


def test_make_upload_writes_a_slim_legacy_cache_without_vote_shares(tmp_path: Path) -> None:
    """Finding 7: the pilot compares with five arrays only, taken from the legacy cache."""
    vec = tmp_path / "vec"
    for model in ("qwen", "gemma"):
        d = vec / f"{model}_A"
        d.mkdir(parents=True)
        for k in range(2):
            np.savez(d / f"chunk_{k:03d}.npz", uid=np.array([f"{model}{k}a", f"{model}{k}b"]), tf_logp=np.zeros((2, 3), np.float32),
                     label_idx=np.zeros(2, np.int64), h_last_answer_pos=np.zeros((2, 4), np.float16),
                     h_mid_answer_pos=np.zeros((2, 4), np.float16), h_last_last_tok=np.ones((2, 4), np.float16),
                     p_human=np.ones((2, 3), np.float32))
    inputs = tmp_path / "inputs"
    write_items(inputs, 60, "mnli")
    write_items(inputs, 4, "snli")
    uids = [i["uid"] for i in items_mod.load_items("mnli", str(inputs))]
    (inputs / "split_roles_mnli.json").write_text(json.dumps({u: {"role": "dev_pool", "legacy_split": "x"} for u in uids}))
    manifest = make_upload.build(tmp_path / "up", inputs, None, vec)
    assert manifest["legacy_a_models"] == 2
    with np.load(tmp_path / "up" / "ladder-legacy-a" / "vec" / "qwen_A" / "chunk_000.npz") as z:
        assert sorted(z.files) == sorted(make_upload.LEGACY_A_KEYS) and len(z["uid"]) == 4
    assert gate.load_legacy_cache(gate.find_legacy_dir(str(tmp_path / "up" / "ladder-legacy-a" / "vec"), "qwen"),
                                  make_upload.LEGACY_A_KEYS)["uid"].shape == (4,)


# ---------------------------------------------------------------------------- stub runner -------
class FakeRunner:
    """Records what process_item asks of a runner, without any model."""

    name = "fake"

    def __init__(self, tf_logp=(0.0, 0.0, -9.0), span_error_with_rationale: bool = False) -> None:
        self.calls: list[tuple] = []
        self.tf_logp = np.array(tf_logp, dtype=float)
        self.span_error = span_error_with_rationale

    def chat(self, user_text: str) -> str:
        return "<chat>" + user_text[:12] + "</chat>\n"

    def score(self, prefix, item, rationale, chosen):
        self.calls.append((prefix, rationale, chosen))
        if self.span_error and rationale is not None:
            raise runner_mod.SpanError("forced")
        lp = self.tf_logp - np.logaddexp.reduce(self.tf_logp)
        row = np.full(70, -5.0, dtype=np.float32)
        return dict(tf_logp=lp, tf_raw=self.tf_logp, tf_ntok=np.ones(3, int), tf_first_logp=np.array([-5.0, -5.0, -5.0]),
                    tf_first_id=np.array([1, 2, 3]), tf_first_comparable=np.array([True, True, True]), next_row_f32=row,
                    next_entropy=1.0, tag=("rat" if rationale else "norat", chosen))


ITEM = dict(uid="u1", premise="P.", hypothesis="H.")


def test_prompt_a_prefix_is_chat_plus_header_and_ignores_the_generation() -> None:
    """Finding 11 (M5): decision D21 is pinned: the scored prefix never contains the generated text."""
    fake = FakeRunner()
    chat = fake.chat(prompts.prompt_A(ITEM))
    row = process_item(fake, prompts.TASKS["A"], ITEM, chat, "LABEL: NEUTRAL extra words")
    assert [c[0] for c in fake.calls] == [chat + "LABEL:"]
    assert fake.calls[0][1:] == (None, 1) and row["label_idx"] == 1 and row["parse_ok"]


def test_parse_failure_rescored_with_the_argmax_label() -> None:
    """Finding 11 (M8): after a failed parse the label is argmax(tf_logp) and the row of that label supplies the states."""
    fake = FakeRunner(tf_logp=(-3.0, 0.0, -2.0))                 # argmax = 1
    chat = fake.chat(prompts.prompt_A(ITEM))
    row = process_item(fake, prompts.TASKS["A"], ITEM, chat, "no label here")
    assert [c[2] for c in fake.calls] == [0, 1]                  # first pass with chosen=0, then re-scored with the argmax
    assert row["label_idx"] == 1 and not row["parse_ok"] and row["res"]["tag"][1] == 1
    fake0 = FakeRunner(tf_logp=(0.0, -3.0, -2.0))                # argmax = 0: no second pass
    process_item(fake0, prompts.TASKS["A"], ITEM, chat, "no label here")
    assert [c[2] for c in fake0.calls] == [0]


def test_rationale_retry_without_rationale_after_span_error() -> None:
    """Finding 11 (M9): SpanError with the rationale -> scored again without it (legacy run_e2.py)."""
    ex = items_mod.load_exemplars()
    fake = FakeRunner(span_error_with_rationale=True)
    chat = fake.chat(prompts.prompt_C(ITEM, ex))
    gen = "REASONING: Because of reasons.\n\nINITIAL_LABEL: CONTRADICTION"
    row = process_item(fake, prompts.TASKS["C"], ITEM, chat, gen)
    assert [(c[1] is not None, c[2]) for c in fake.calls] == [(True, 2), (False, 2)]
    assert fake.calls[0][0] == fake.calls[1][0] == chat + prompts.split_at_header(gen, "INITIAL_LABEL")
    assert row["res"]["tag"] == ("norat", 2) and row["label_idx"] == 2 and row["parse_ok"]


# ---------------------------------------------------------------------------- torch needed ------
def _tiny(tmp_path: Path, **kw):
    need_torch()
    path = models.build_tiny(str(tmp_path / "tiny"), **kw)
    return path, runner_mod.Runner.load("tiny", path, device_map=None, dtype="float32")


def test_chat_date_is_pinned_and_changes_with_the_option(tmp_path: Path) -> None:
    """Finding 1: a template that writes the date renders the same prompt on every day."""
    need_torch()
    from transformers import AutoTokenizer

    path = models.build_tiny(str(tmp_path / "tiny"))
    tok = AutoTokenizer.from_pretrained(path)
    tok.chat_template = ("{% for m in messages %}{{ '<bos>system\nToday is ' + strftime_now('%B %d, %Y') + '.\n' }}"
                         "{{ 'user\n' + m['content'] + '\n' }}{% endfor %}{% if add_generation_prompt %}{{ 'assistant\n' }}{% endif %}")
    tok.save_pretrained(path)
    default = runner_mod.Runner.load("tiny", path, device_map=None, dtype="float32")
    assert default.chat_uses_date and "Today is September 09, 2026." in default.chat("hi")
    other = runner_mod.Runner.load("tiny", path, device_map=None, dtype="float32", chat_date="2027-03-04")
    assert "Today is March 04, 2027." in other.chat("hi")
    assert default.chat("hi") == default.chat("hi")
    assert default.chat_probe() != other.chat_probe()
    with pytest.raises(ValueError):
        chatdate.parse_iso("09/09/2026")


def test_tiny_template_without_a_date_is_unchanged_by_the_pin(tmp_path: Path) -> None:
    _, rn = _tiny(tmp_path)
    assert not rn.chat_uses_date
    assert rn.chat("hi") == rn._render("hi", "2031-12-31")


def test_weights_must_load_in_the_requested_dtype(tmp_path: Path, monkeypatch) -> None:
    """Finding 10: a silently ignored dtype is refused."""
    need_torch()
    import torch
    from transformers import AutoModelForCausalLM

    path, _ = _tiny(tmp_path)
    real = AutoModelForCausalLM.from_pretrained(path)                      # float32
    monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained", staticmethod(lambda *a, **k: real))
    with pytest.raises(RuntimeError, match="expected torch.bfloat16"):
        runner_mod.Runner.load("tiny", path, device_map=None, dtype="bfloat16")
    assert real.dtype == torch.float32


def test_states_come_from_the_row_of_the_chosen_label(tmp_path: Path) -> None:
    """Finding 11 (M13): after a parse failure with argmax != 0, h_last_last_tok is the last-token state of that label's sequence."""
    import torch

    _, rn = _tiny(tmp_path)
    task = prompts.TASKS["A"]
    found = 0
    for i in range(14):
        it = dict(uid=f"u{i}", premise=f"The cat number {i} sat on the mat.", hypothesis=f"A cat is on a mat {i}.")
        chat = rn.chat(task.build(it, None))
        row = process_item(rn, task, it, chat, "no label")
        lab = row["label_idx"]
        if lab == 0:
            continue
        found += 1
        ids = rn.tok(chat + "LABEL: " + prompts.LABELS[lab], add_special_tokens=False, return_tensors="pt")["input_ids"]
        with torch.no_grad():
            hs = rn.model(input_ids=ids, output_hidden_states=True).hidden_states
        ref = hs[rn.L][0, -1].numpy().astype(np.float16).astype(np.float32)
        got = row["res"]["regions"]["last"]["last_tok"].astype(np.float32)
        assert np.allclose(got, ref, atol=2e-3)
        ids0 = rn.tok(chat + "LABEL: " + prompts.LABELS[0], add_special_tokens=False, return_tensors="pt")["input_ids"]
        with torch.no_grad():
            wrong = rn.model(input_ids=ids0, output_hidden_states=True).hidden_states[rn.L][0, -1].numpy()
        assert not np.allclose(got, wrong, atol=2e-3)                     # the test can tell the rows apart
    assert found >= 2


def test_query_item_is_found_at_its_last_occurrence(tmp_path: Path) -> None:
    """Finding 11 (M17): an exemplar used as the query appears twice in prompt C; item_mean must use the second copy."""
    import torch

    _, rn = _tiny(tmp_path)
    ex = items_mod.load_exemplars()
    item = dict(uid="ex0", premise=ex[0]["premise"], hypothesis=ex[0]["hypothesis"])
    task = prompts.TASKS["C"]
    chat = rn.chat(task.build(item, ex))
    gen = "REASONING: A short reason.\n\nINITIAL_LABEL: NEUTRAL"
    assert chat.count(item["premise"]) >= 2
    row = process_item(rn, task, item, chat, gen)
    full = chat + prompts.split_at_header(gen, "INITIAL_LABEL") + " NEUTRAL"
    enc = rn.tok(full, add_special_tokens=False, return_offsets_mapping=True, return_tensors="pt")
    block = f"Premise:\n{item['premise']}\n\nHypothesis:\n{item['hypothesis']}"
    c0 = full.rfind(block)
    cp = full.find(item["premise"], c0)
    ch = full.find(item["hypothesis"], cp + len(item["premise"]))
    offs = enc["offset_mapping"][0].numpy()
    span = [t for t in range(len(offs)) if offs[t][1] > offs[t][0] and
            ((max(offs[t][0], cp) < min(offs[t][1], cp + len(item["premise"]))) or
             (max(offs[t][0], ch) < min(offs[t][1], ch + len(item["hypothesis"]))))]
    with torch.no_grad():
        hs = rn.model(input_ids=enc["input_ids"], output_hidden_states=True).hidden_states
    ref = hs[rn.L][0, span].mean(0).numpy().astype(np.float16).astype(np.float32)
    assert row["res"]["positions"]["n_item"] == len(span)
    assert np.allclose(row["res"]["regions"]["last"]["item_mean"].astype(np.float32), ref, atol=2e-3)


def _run(out: Path, items_dir: Path, *extra: str) -> int:
    from ladder.extract import run_extraction

    return run_extraction.main(["--model", "tiny", "--jobs", "mnli_A", "--out", str(out), "--items-dir", str(items_dir),
                                "--chunk-size", "4", *extra])


def test_stale_chunks_and_done_file_never_mix_runs(tmp_path: Path) -> None:
    """Finding 6."""
    need_torch()
    items = write_items(tmp_path / "items", 10)
    out = tmp_path / "out"
    assert _run(out, items) == 0
    job = out / "tiny" / "mnli_A"
    assert len(schema.load_job(str(job))["uid"]) == 10
    assert _run(out, items, "--limit", "3") == 0                          # a smaller run into the same folder
    assert [Path(p).name for p in schema.chunk_files(str(job))] == ["chunk_000.npz"]
    assert len(schema.load_job(str(job))["uid"]) == 3
    shutil.copyfile(job / "chunk_000.npz", job / "chunk_001.npz")         # inject a stale chunk after DONE
    with pytest.raises(schema.SchemaError, match="chunks"):
        schema.load_job(str(job))
    (job / "chunk_001.npz").unlink()
    (job / "DONE.json").unlink()
    with pytest.raises(schema.SchemaError, match="DONE.json"):
        schema.load_job(str(job))
    assert len(schema.load_job(str(job), check_done=False)["uid"]) == 3


def test_load_job_detects_uids_that_differ_from_done(tmp_path: Path) -> None:
    need_torch()
    out = tmp_path / "out"
    assert _run(out, write_items(tmp_path / "items", 4)) == 0
    job = out / "tiny" / "mnli_A"
    doc = json.loads((job / "DONE.json").read_text())
    doc["uids_sha1"] = "0" * 40
    (job / "DONE.json").write_text(json.dumps(doc))
    with pytest.raises(schema.SchemaError, match="differ"):
        schema.load_job(str(job))


def test_a_crash_while_writing_a_chunk_leaves_no_chunk_under_the_final_name(tmp_path: Path, monkeypatch) -> None:
    """Finding 11 (M6): write to a temporary name first; a killed write must not look like a finished chunk."""
    need_torch()
    items = write_items(tmp_path / "items", 6)
    out = tmp_path / "out"

    def boom(file, **arrays):
        Path(file).write_bytes(b"partial")
        raise OSError("disk full")

    with monkeypatch.context() as m:
        m.setattr(np, "savez", boom)
        with pytest.raises(OSError):
            _run(out, items, "--skip-unembed")                              # unembed.npz also uses np.savez: keep it out of this test
    job = out / "tiny" / "mnli_A"
    assert (job / "chunk_000.tmp.npz").exists()                           # the partial write is under the temporary name
    assert not (job / "chunk_000.npz").exists() and not (job / "DONE.json").exists()
    assert _run(out, items) == 0
    assert len(schema.load_job(str(job))["uid"]) == 6


def test_resume_refuses_a_session_whose_prompts_differ(tmp_path: Path) -> None:
    """Finding 1 (resume across days): the probe prompt hash must match the earlier session's."""
    need_torch()
    from ladder.extract import run_extraction

    items = write_items(tmp_path / "items", 4)
    first = tmp_path / "v1"
    assert _run(first, items) == 0
    meta = first / "tiny" / "model_meta.json"
    doc = json.loads(meta.read_text())
    assert doc["chat_date"] == chatdate.DEFAULT_CHAT_DATE and "chat_probe" in doc and "config" in doc
    assert doc["config"]["num_hidden_layers"] == 2
    doc["chat_probe_sha1"] = "0" * 40
    meta.write_text(json.dumps(doc))
    with pytest.raises(run_extraction.RefusedError, match="probe prompt differs"):
        _run(tmp_path / "v2", items, "--resume-from", str(first))
    with pytest.raises(run_extraction.RefusedError):                          # same folder, same check
        _run(first, items)


def test_unembed_file_reproduces_next_logp_end_to_end(tmp_path: Path) -> None:
    """Findings 4 and 5: unembed.npz carries scale and softcap, and the run checks it against the stored log-probs."""
    need_torch()
    out = tmp_path / "out"
    assert _run(out, write_items(tmp_path / "items", 4)) == 0
    check = json.loads((out / "tiny" / "unembed_check.json").read_text())
    assert check["max_dev_top64"] < 0.05 and check["logit_scale"] == 1.0 and np.isnan(check["softcap"]) is False or check["softcap"] != check["softcap"]
    with np.load(out / "tiny" / "unembed.npz") as z:
        assert z["W_U"].dtype == np.float16 and float(z["logit_scale"]) == 1.0 and np.isnan(float(z["softcap"]))
    assert _run(tmp_path / "skip", write_items(tmp_path / "items2", 4), "--skip-unembed") == 0
    assert not (tmp_path / "skip" / "tiny" / "unembed_check.json").exists()


def test_unembed_file_stores_granite_scale_and_gemma_softcap(tmp_path: Path) -> None:
    """Finding 4 (N7): the output scaling in the model config is copied into unembed.npz."""
    _, rn = _tiny(tmp_path)
    rn.model.config.logits_scaling = 16.0                                    # Granite-style config entries on the tiny model
    rn.model.config.final_logit_softcapping = 30.0                          # Gemma-style
    target = tmp_path / "u.npz"
    models.write_unembed(rn, str(target))
    with np.load(target) as z:
        assert float(z["logit_scale"]) == 16.0 and float(z["softcap"]) == 30.0
        assert z["W_U"].shape == (rn.V, rn.d) and str(z["norm_class"]) == "LlamaRMSNorm" and float(z["norm_eps"]) > 0
