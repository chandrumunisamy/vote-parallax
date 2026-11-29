"""One GPU pass per model: jobs MNLI-A, SNLI-A, MNLI-C, SNLI-C (task T01, spec ``docs/plan/00_extraction_spec.md``).

Usage (one model per Kaggle notebook)::

    python -m ladder.extract.run_extraction --model qwen --out /kaggle/working/extraction \\
        --items-dir /kaggle/input/ladder-inputs --reuse-gen /kaggle/input/ladder-inputs/gen

Pilot for gate G0 (48 uids, prompt A only, compared with the legacy cache)::

    python -m ladder.extract.run_extraction --model qwen --jobs mnli_A --gate-uids gate_uids_g0.txt \\
        --g0-legacy-vec /kaggle/input/.../ctv2/vec --out /kaggle/working/g0

Resumable: a chunk (160 items, written atomically) that already exists in ``--out`` or in
``--resume-from`` is not recomputed. Stops cleanly after ``--max-hours`` (default 11).
Exit codes: 0 finished, 2 refused (projected size too large, bad input), 3 stopped by the time guard
(rerun to continue), 4 gate G0 hard-fail.

No human label is read by this code: the item files carry only ``uid``, ``premise``, ``hypothesis``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from ladder.extract import chatdate, gate, items as items_mod, models, prompts, schema
from ladder.extract.schema import CHUNK_SIZE

JOBS = {"mnli_A": ("mnli", "A"), "snli_A": ("snli", "A"), "mnli_C": ("mnli", "C"), "snli_C": ("snli", "C")}
DEFAULT_JOBS = "mnli_A,snli_A,mnli_C,snli_C"          # cheapest and most needed first (spec section 1)


class RefusedError(RuntimeError):
    """The run must not start (bad inputs or projected size above the limit)."""


# ------------------------------------------------------------------------------------ one item --
def process_item(runner: Any, task: prompts.Task, item: dict, chat: str, gen: str) -> dict:
    """Prefix, label and captured states of one item. Mirrors legacy ``run_e0.py`` / ``run_e2.py``.

    Prompt A: prefix = chat + "LABEL:" (the generation is *not* part of the prefix).
    Prompt C: prefix = chat + generation cut after "INITIAL_LABEL:"; if scoring with the written
    rationale raises SpanError/BoundaryError it is repeated without the rationale span.
    Label rule: parsed label; if parsing fails, ``argmax(tf_logp)`` (and ``parse_ok = False``).
    """
    if task.cond == "A":
        lab = prompts.parse_label(gen, task.header)
        reasoning = None
        prefix = chat + f"{task.header}:"
    else:
        pc = prompts.parse_C(gen)
        lab = pc["label"]
        reasoning = pc["reasoning"].strip() if (pc["reasoning_ok"] and pc["reasoning"] and pc["reasoning"].strip()) else None
        prefix = chat + prompts.split_at_header(gen, task.header)
    parse_ok = lab is not None
    header_found = re.search(prompts._hdr_core(task.header), gen) is not None

    def score(rat: str | None, chosen: int) -> tuple[dict, str | None]:
        from ladder.extract.runner import BoundaryError, SpanError

        if rat is None:
            return runner.score(prefix, item, None, chosen=chosen), None
        try:
            return runner.score(prefix, item, rat, chosen=chosen), rat
        except (SpanError, BoundaryError):
            return runner.score(prefix, item, None, chosen=chosen), None

    res, reasoning = score(reasoning, lab if lab is not None else 0)
    if lab is None:
        lab = int(np.argmax(res["tf_logp"]))
        if lab != 0:
            res, reasoning = score(reasoning, lab)
    gate.g1_item(item["uid"], res)
    return dict(uid=item["uid"], gen=gen, label_idx=lab, parse_ok=parse_ok, header_found=header_found, res=res)


def rows_to_arrays(rows: list[dict]) -> dict[str, np.ndarray]:
    """Stack per-item results into the arrays of ``schema.SCHEMA``."""
    R = [r["res"] for r in rows]
    arrs: dict[str, np.ndarray] = {
        "uid": np.array([r["uid"] for r in rows]),
        "gen_text": np.array([r["gen"] for r in rows]),
        "parse_ok": np.array([r["parse_ok"] for r in rows], dtype=bool),
        "header_found": np.array([r["header_found"] for r in rows], dtype=bool),
        "label_idx": np.array([r["label_idx"] for r in rows], dtype=np.int64),
        "has_rationale": np.array([x["has_rationale"] for x in R], dtype=bool),
        "tf_logp": np.stack([x["tf_logp"] for x in R]).astype(np.float32),
        "tf_raw": np.stack([x["tf_raw"] for x in R]).astype(np.float32),
        "tf_ntok": np.stack([x["tf_ntok"] for x in R]).astype(np.int8),
        "tf_first_logp": np.stack([x["tf_first_logp"] for x in R]).astype(np.float32),
        "tf_first_id": np.stack([x["tf_first_id"] for x in R]).astype(np.int32),
        "tf_first_comparable": np.stack([x["tf_first_comparable"] for x in R]).astype(bool),
        "next_logp": np.stack([x["next_logp"] for x in R]).astype(np.float16),
        "next_top_ids": np.stack([x["next_top_ids"] for x in R]).astype(np.int32),
        "next_entropy": np.array([x["next_entropy"] for x in R], dtype=np.float32),
        "h_all_answer_pos": np.stack([x["h_all"] for x in R]).astype(np.float16),
        "positions": np.array([json.dumps(x["positions"], sort_keys=True) for x in R]),
        "prefix_sha1": np.array([x["prefix_sha1"] for x in R]),
        "overflow": np.array([x["overflow"] for x in R], dtype=np.int64),
    }
    for layer in schema.LAYERS:
        for region in schema.REGIONS:
            arrs[f"h_{layer}_{region}"] = np.stack([x["regions"][layer][region] for x in R]).astype(np.float16)
    return arrs


# ------------------------------------------------------------------------------------- chunks ---
def _chunk_path(job_dir: str, k: int) -> str:
    return os.path.join(job_dir, f"chunk_{k:03d}.npz")


def _write_chunk(path: str, arrs: dict[str, np.ndarray]) -> None:
    tmp = path[:-4] + ".tmp.npz"
    np.savez(tmp, **arrs)
    os.replace(tmp, path)                               # atomic: a crash never leaves a half chunk under the final name


def _chunk_ok(path: str, uids: list[str], L: int, d: int, V: int) -> bool:
    """A finished chunk file exists, matches the schema and holds exactly these uids."""
    if not os.path.isfile(path):
        return False
    try:
        with np.load(path, allow_pickle=False) as z:
            arrs = {k: z[k] for k in z.files}
        schema.validate_arrays(arrs, L, d, V)
        return [str(u) for u in arrs["uid"]] == uids
    except Exception as exc:                            # damaged or foreign file: recompute it
        print(f"  [resume] {os.path.basename(path)} unusable ({type(exc).__name__}: {exc}); will recompute", flush=True)
        return False


class TimeGuard:
    """Stops *before* a chunk that would not finish by the deadline, not only after the deadline has passed.

    A chunk may start only if ``now + margin * estimate <= deadline``. The estimate is the slowest
    seconds-per-item seen so far in the same job times the chunk size; for the first chunk of a job it
    is four times the slowest rate of any earlier job (prompt C is much slower than A); with no data at
    all it is ``fallback_s`` (30 minutes). Review finding 2 of T01: a fixed one-hour margin is too
    small when a prompt-C chunk takes longer than about 40 minutes.
    """

    def __init__(self, deadline: float | None, margin: float = 1.5, fallback_s: float = 1800.0, clock: Any = time.time) -> None:
        self.deadline, self.margin, self.fallback_s, self.clock = deadline, margin, fallback_s, clock
        self.rates: dict[str, float] = {}

    def record(self, job: str, sec_per_item: float) -> None:
        self.rates[job] = max(self.rates.get(job, 0.0), sec_per_item)

    def estimate(self, job: str, n_items: int) -> float:
        if job in self.rates:
            return self.rates[job] * n_items
        if self.rates:
            return 4.0 * max(self.rates.values()) * n_items
        return self.fallback_s

    def allows(self, job: str, n_items: int) -> bool:
        return self.deadline is None or self.clock() + self.margin * self.estimate(job, n_items) <= self.deadline


def _clean_job_dir(job_dir: str, n_chunks: int) -> None:
    """Remove what an earlier run of a different size left behind: DONE.json, chunks beyond this job, temp files."""
    done = os.path.join(job_dir, "DONE.json")
    if os.path.isfile(done):
        os.remove(done)
    for name in os.listdir(job_dir):
        m = re.match(r"chunk_(\d+)(\.tmp)?\.npz$", name)
        if m and (m.group(2) or int(m.group(1)) >= n_chunks):
            os.remove(os.path.join(job_dir, name))


@dataclass
class JobResult:
    status: str                                         # DONE | TIME | PARTIAL
    n_chunks: int
    n_computed: int
    n_copied: int
    sec_per_item: float | None


def run_job(runner: Any, task: prompts.Task, job: str, items: list[dict], job_dir: str, resume_dir: str | None,
            chunk_size: int, exemplars: dict | None, stored_gen: dict[str, str] | None, guard: "TimeGuard | None",
            max_chunks: int | None = None, log: Any = print, after_chunk: Any = None) -> JobResult:
    """Run (or resume) one job. ``max_chunks`` stops after that many *computed* chunks (test hook for the kill/resume test).

    ``after_chunk(arrs)`` is called with the arrays of every chunk computed in this session (used for the unembedding check).
    """
    os.makedirs(job_dir, exist_ok=True)
    n_chunks = (len(items) + chunk_size - 1) // chunk_size
    _clean_job_dir(job_dir, n_chunks)
    n_computed = n_copied = 0
    sec_first: float | None = None
    for k in range(n_chunks):
        batch = items[k * chunk_size:(k + 1) * chunk_size]
        uids = [it["uid"] for it in batch]
        path = _chunk_path(job_dir, k)
        if _chunk_ok(path, uids, runner.L, runner.d, runner.V):
            log(f"[{runner.name}][{job}] chunk {k:03d} already in output, skipped")
            continue
        if resume_dir and _chunk_ok(_chunk_path(resume_dir, k), uids, runner.L, runner.d, runner.V):
            tmp = path[:-4] + ".tmp.npz"
            shutil.copyfile(_chunk_path(resume_dir, k), tmp)
            os.replace(tmp, path)
            n_copied += 1
            log(f"[{runner.name}][{job}] chunk {k:03d} copied forward from the resume folder")
            continue
        if guard is not None and not guard.allows(job, len(batch)):
            log(f"[{runner.name}][{job}] time guard: chunk {k:03d} would not finish in time "
                f"(estimate {guard.estimate(job, len(batch)) / 60:.0f} min, margin x{guard.margin}); stopping cleanly")
            return JobResult("TIME", n_chunks, n_computed, n_copied, sec_first)
        if max_chunks is not None and n_computed >= max_chunks:
            return JobResult("PARTIAL", n_chunks, n_computed, n_copied, sec_first)
        t0 = time.time()
        chats = [runner.chat(task.build(it, exemplars)) for it in batch]
        if stored_gen is not None:
            miss = [it["uid"] for it in batch if it["uid"] not in stored_gen]
            if miss:
                raise RefusedError(f"{job}: {len(miss)} stored generations missing, e.g. {miss[:3]}")
            gens = [stored_gen[it["uid"]] for it in batch]
        else:
            gens = runner.generate(chats, task.max_new)
        t_gen = time.time() - t0
        rows = [process_item(runner, task, it, ch, g) for it, ch, g in zip(batch, chats, gens)]
        arrs = rows_to_arrays(rows)
        schema.validate_arrays(arrs, runner.L, runner.d, runner.V)
        g1 = gate.check_g1_chunk(arrs, runner.L)
        _write_chunk(path, arrs)
        n_computed += 1
        dt = time.time() - t0
        if guard is not None:
            guard.record(job, dt / len(batch))
        if after_chunk is not None:
            after_chunk(arrs)
        if sec_first is None:
            sec_first = dt / len(batch)
            log(f"[{runner.name}][{job}] first chunk: {sec_first:.2f} s/item (generation {t_gen / len(batch):.2f} s/item)")
        log(f"[{runner.name}][{job}] chunk {k:03d}/{n_chunks - 1} {len(batch)} items in {dt:.1f}s | "
            f"parse_ok {arrs['parse_ok'].mean() * 100:.1f}% | header {arrs['header_found'].mean() * 100:.1f}% | "
            f"rationale {arrs['has_rationale'].mean() * 100:.1f}% | overflow {int(arrs['overflow'].sum())} | "
            f"G1 max dev {g1['max_first_token_dev']:.4f}")
    done = all(_chunk_ok(_chunk_path(job_dir, k), [it["uid"] for it in items[k * chunk_size:(k + 1) * chunk_size]],
                         runner.L, runner.d, runner.V) for k in range(n_chunks))
    if not done:
        return JobResult("PARTIAL", n_chunks, n_computed, n_copied, sec_first)
    models.write_json(os.path.join(job_dir, "DONE.json"), {
        "job": job, "model": runner.name, "n_items": len(items), "n_chunks": n_chunks, "chunk_size": chunk_size,
        "uids_sha1": hashlib.sha1("\n".join(it["uid"] for it in items).encode()).hexdigest(),
        "stored_generations": stored_gen is not None, "sec_per_item_first_chunk_this_session": sec_first,
        "finished_unix": time.time()})
    return JobResult("DONE", n_chunks, n_computed, n_copied, sec_first)


# --------------------------------------------------------------------------------------- main ---
def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="v3 extraction: one model, up to four jobs.")
    p.add_argument("--model", required=True, help="qwen | gemma | olmo | mistral | granite | tiny (tests only)")
    p.add_argument("--jobs", default=DEFAULT_JOBS, help=f"comma list from {sorted(JOBS)}")
    p.add_argument("--out", required=True, help="output folder; files go to OUT/MODEL/JOB/chunk_NNN.npz")
    p.add_argument("--items-dir", default=None, help="folder with items_mnli.jsonl and items_snli.jsonl")
    p.add_argument("--limit", type=int, default=None, help="first N items (in uid order) of every job")
    p.add_argument("--gate-uids", default=None, help="text file of uids: run only these items")
    p.add_argument("--resume-from", default=None, help="earlier output folder to copy finished chunks from")
    p.add_argument("--reuse-gen", default=None, help="folder with stored generations (legacy gen/ layout)")
    p.add_argument("--reuse-gen-jobs", default="mnli_C", help="jobs whose generation is taken from --reuse-gen")
    p.add_argument("--g0-legacy-vec", default=None, help="legacy ctv2/vec folder: compute gate G0 after mnli_A")
    p.add_argument("--model-path", default=None, help="folder with the weights (default: Kaggle paths of the legacy config)")
    p.add_argument("--chunk-size", type=int, default=CHUNK_SIZE)
    p.add_argument("--max-hours", type=float, default=11.0)
    p.add_argument("--max-gb", type=float, default=18.0, help="refuse to start if the projected output is larger")
    p.add_argument("--max-chunks", type=int, default=None, help="test hook: stop after N computed chunks per job")
    p.add_argument("--skip-unembed", action="store_true", help="do not write unembed.npz (the G0 pilot does not need it)")
    p.add_argument("--chat-date", default=chatdate.DEFAULT_CHAT_DATE,
                   help="date (YYYY-MM-DD) written by chat templates that insert one (Granite); pinned so that every session renders the same prompt")
    return p.parse_args(argv)


def _resolve_resume(resume_from: str | None, model: str) -> str | None:
    if not resume_from:
        return None
    for cand in (os.path.join(resume_from, model), resume_from):
        if os.path.isdir(cand) and (os.path.isfile(os.path.join(cand, "model_meta.json")) or
                                    any(os.path.isdir(os.path.join(cand, j)) for j in JOBS)):
            return cand
    print(f"[resume] nothing usable under {resume_from}; starting from scratch", flush=True)
    return None


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    t_start = time.time()
    job_names = [j.strip() for j in args.jobs.split(",") if j.strip()]
    bad = [j for j in job_names if j not in JOBS]
    if bad:
        print(f"unknown jobs {bad}; choose from {sorted(JOBS)}")
        return 2
    items_dir = args.items_dir or items_mod.default_items_dir()
    gate_uids = items_mod.load_uid_file(args.gate_uids) if args.gate_uids else None
    reuse_jobs = {j.strip() for j in args.reuse_gen_jobs.split(",") if j.strip()} if args.reuse_gen else set()
    chatdate.parse_iso(args.chat_date)
    legacy_a_dir = gate.find_legacy_dir(args.g0_legacy_vec, args.model, "A") if args.g0_legacy_vec else None
    print("library versions:", json.dumps(models.library_versions()), flush=True)

    job_items: dict[str, list[dict]] = {}
    for j in job_names:
        dataset, _ = JOBS[j]
        job_items[j] = items_mod.select(items_mod.load_items(dataset, items_dir), gate_uids, args.limit)
        print(f"job {j}: {len(job_items[j])} items", flush=True)
    exemplars = items_mod.load_exemplars()
    stored_gens: dict[str, dict[str, str]] = {}                  # read before the model loads: a bad path fails in seconds
    for j in job_names:
        if j in reuse_jobs:
            stored_gens[j] = items_mod.load_stored_gen(args.reuse_gen, args.model, JOBS[j][1])
            print(f"job {j}: {len(stored_gens[j])} stored generations from {args.reuse_gen}", flush=True)

    from ladder.extract.runner import Runner

    out_model = os.path.join(args.out, args.model)
    os.makedirs(out_model, exist_ok=True)
    if args.model == "tiny":
        model_path = models.build_tiny(os.path.join(args.out, "_tiny_model"))
        runner = Runner.load("tiny", model_path, device_map=None, dtype="float32", chat_date=args.chat_date)
    else:
        model_path = models.resolve_model_path(args.model, args.model_path)
        print(f"loading {args.model} from {model_path}", flush=True)
        runner = Runner.load(args.model, model_path, chat_date=args.chat_date)
    L, d, V = runner.L, runner.d, runner.V
    probe_sha1 = hashlib.sha1(runner.chat_probe().encode("utf-8")).hexdigest()
    print(f"[{args.model}] chat template uses a date: {runner.chat_uses_date}; pinned to {runner.chat_date}; "
          f"probe prompt sha1 {probe_sha1[:12]}", flush=True)
    n_passes = sum(len(v) for v in job_items.values())
    proj = models.projected_bytes(L, d, V, n_passes)
    print(f"[{args.model}] L={L} d={d} V={V} layers={runner.layers}; projected output "
          f"{proj / 1e9:.2f} GB for {n_passes} item-passes (limit {args.max_gb} GB)", flush=True)
    if proj > args.max_gb * 1e9:
        print("projected size above the limit; nothing was written")
        return 2

    resume_dir = _resolve_resume(args.resume_from, args.model)
    meta_path = os.path.join(out_model, "model_meta.json")
    for earlier in (meta_path, os.path.join(resume_dir, "model_meta.json") if resume_dir else None):
        if earlier and os.path.isfile(earlier):                  # sessions must render identical prompts
            with open(earlier, "r", encoding="utf-8") as fh:
                old = json.load(fh).get("chat_probe_sha1")
            if old is not None and old != probe_sha1:
                raise RefusedError(f"{earlier}: the probe prompt differs from this session's (template, date or tokenizer "
                                   f"changed); finished chunks and new chunks would not be comparable")
    if not os.path.isfile(meta_path):
        models.write_json(meta_path, models.model_meta(runner, model_path, prompts.LABELS))
    unembed_path = os.path.join(out_model, "unembed.npz")
    if not os.path.isfile(unembed_path) and not args.skip_unembed:
        if resume_dir and os.path.isfile(os.path.join(resume_dir, "unembed.npz")):
            shutil.copyfile(os.path.join(resume_dir, "unembed.npz"), unembed_path)
        else:
            print(f"unembed.npz written ({models.write_unembed(runner, unembed_path) / 1e9:.2f} GB)", flush=True)

    guard = TimeGuard(t_start + args.max_hours * 3600)
    results: dict[str, JobResult] = {}
    stopped = False
    checked = {"done": False}

    def unembed_check(arrs: dict[str, np.ndarray]) -> None:
        """Once per session, when unembed.npz exists: does it reproduce the stored next-token log-probs?"""
        if checked["done"] or not os.path.isfile(unembed_path):
            return
        checked["done"] = True
        with np.load(unembed_path, allow_pickle=False) as z:
            unembed = {k: z[k] for k in z.files}
        devs = [gate.decode_check(unembed, arrs["h_all_answer_pos"][i, L], arrs["next_logp"][i], arrs["next_top_ids"][i])
                for i in range(min(3, len(arrs["uid"])))]
        res = {"max_dev_top64": max(x["max_dev_top64"] for x in devs), "max_dev_all": max(x["max_dev_all"] for x in devs),
               "logit_scale": float(unembed["logit_scale"]), "softcap": float(unembed["softcap"]), "n_items": len(devs)}
        models.write_json(os.path.join(out_model, "unembed_check.json"), res)
        flag = "OK" if res["max_dev_top64"] <= 0.5 else "WARNING: unembed.npz does not reproduce next_logp (output scaling?)"
        print(f"[{args.model}] unembed check: max |dev| on top-64 tokens {res['max_dev_top64']:.3f} {flag}", flush=True)

    for j in job_names:
        dataset, cond = JOBS[j]
        stored = stored_gens.get(j)
        res = run_job(runner, prompts.TASKS[cond], j, job_items[j], os.path.join(out_model, j),
                      os.path.join(resume_dir, j) if resume_dir else None, args.chunk_size, exemplars, stored,
                      guard, args.max_chunks, after_chunk=unembed_check)
        results[j] = res
        print(f"[{args.model}][{j}] {res.status}: {res.n_computed} chunks computed, {res.n_copied} copied", flush=True)
        if res.status == "TIME":
            stopped = True
            break

    code = 0
    if args.g0_legacy_vec and results.get("mnli_A") and results["mnli_A"].status == "DONE":
        new = schema.load_job(os.path.join(out_model, "mnli_A"))
        legacy = gate.load_legacy_cache(legacy_a_dir, ["uid", "tf_logp", "label_idx", "h_last_answer_pos", "h_mid_answer_pos"])
        g0 = gate.compute_g0(new, legacy)
        gate.write_g0(os.path.join(args.out, f"gate_g0_{args.model}.json"), args.model, g0, {
            "sec_per_item_A": results["mnli_A"].sec_per_item, "versions": models.library_versions(), "gpus": models.gpu_names(),
            "chat_date": runner.chat_date, "chat_template_uses_date": runner.chat_uses_date})
        print(f"[{args.model}] gate G0: {g0['overall']}  {json.dumps(g0['metrics'])}", flush=True)
        if g0["overall"] == "HARD-FAIL":
            code = 4
    if stopped:
        print("stopped by the time guard; attach this output as --resume-from and run again", flush=True)
        return 3
    return code


if __name__ == "__main__":
    sys.exit(main())
