"""Writes ``kaggle/ext_template.ipynb`` (run: ``python kaggle/build_notebook.py``).

The notebook is a thin wrapper: it finds the uploaded folders, prints versions and GPUs, runs
``python -m ladder.extract.run_extraction`` and lists what was written. All logic lives in the package,
where it is tested; the notebook has no logic worth testing.
"""
import json
from pathlib import Path

CELLS = [
    ("markdown", """# Extraction pass (task T01): one model per notebook

Read `README_kaggle.md` first. Edit **only** the next cell. Accelerator: GPU T4 x2. Use *Save & Run All* so that the output is kept.

* `MODE = "g0"`: pilot on 48 development items (prompt A scored against the legacy cache, prompt C timed). Writes `gate_g0_<model>.json`.
* `MODE = "full"`: the whole pass (MNLI-A, SNLI-A, MNLI-C, SNLI-C). Resumable."""),
    ("code", """# ---- the only cell you edit ----
MODEL = "qwen"        # qwen | gemma | olmo | mistral | granite
MODE = "g0"           # "g0" (pilot) or "full"
RESUME = True         # full mode: copy finished chunks from an attached earlier output of this notebook
MAX_HOURS = 11        # the program stops cleanly after this many hours (Kaggle stops a session at 12)"""),
    ("code", """# ---- environment: print everything that can change the numbers ----
import json, os, subprocess, sys, shutil, time
print("python", sys.version.split()[0])
subprocess.run(["nvidia-smi"], check=False)
import torch, transformers, numpy
print("torch", torch.__version__, "| transformers", transformers.__version__, "| numpy", numpy.__version__)
print("GPUs:", [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
assert torch.cuda.is_available(), "No GPU: Settings -> Accelerator -> GPU T4 x2"
du = shutil.disk_usage("/kaggle/working")
print(f"free disk in /kaggle/working: {du.free / 1e9:.1f} GB (output limit 20 GB)")"""),
    ("code", """# ---- find the uploaded folders (no names to edit) ----
def walk_find(predicate, root="/kaggle/input"):
    for r, dirs, files in os.walk(root):
        hit = predicate(r, dirs, files)
        if hit:
            return hit
    return None

CODE_ROOT = walk_find(lambda r, d, f: os.path.dirname(os.path.dirname(r))
                      if os.path.basename(r) == "extract" and os.path.basename(os.path.dirname(r)) == "ladder" and "run_extraction.py" in f else None)
INPUTS = walk_find(lambda r, d, f: r if "items_mnli.jsonl" in f and "items_snli.jsonl" in f else None)
GEN_DIR = os.path.join(INPUTS, "gen") if INPUTS else None
LEGACY_VEC = walk_find(lambda r, d, f: r if os.path.basename(r) == "vec" and any(x.lower() == f"{MODEL}_a" for x in d) else None)
RESUME_DIR = None
if RESUME and MODE == "full":
    cands = []
    for r, d, f in os.walk("/kaggle/input"):
        if "model_meta.json" in f and os.path.basename(r) == MODEL:
            cands.append((sum(1 for _, _, ff in os.walk(r) for x in ff if x.endswith(".npz")), os.path.dirname(r)))
    if cands:
        RESUME_DIR = max(cands)[1]
print("code      :", CODE_ROOT)
print("inputs    :", INPUTS)
print("stored gen:", GEN_DIR)
print("legacy vec:", LEGACY_VEC)
print("resume    :", RESUME_DIR)
assert CODE_ROOT and INPUTS, "Add the datasets ladder-code and ladder-inputs as inputs (README step 2)"
assert os.path.isdir(os.path.join(INPUTS, "gen")), "ladder-inputs has no gen folder"
if MODE == "g0":
    assert LEGACY_VEC, "Add the dataset ladder-legacy-a as an input (it holds the legacy prompt-A cache for gate G0)\""""),
    ("code", """# ---- run ----
OUT = "/kaggle/working/g0" if MODE == "g0" else "/kaggle/working/extraction"
cmd = [sys.executable, "-m", "ladder.extract.run_extraction", "--model", MODEL, "--out", OUT, "--items-dir", INPUTS,
       "--max-hours", str(MAX_HOURS)]
if MODE == "g0":
    cmd += ["--jobs", "mnli_A,mnli_C", "--gate-uids", os.path.join(INPUTS, "gate_uids_g0.txt"),
            "--g0-legacy-vec", LEGACY_VEC, "--skip-unembed"]            # prompt C is regenerated here on purpose: it is the timing test
else:
    cmd += ["--jobs", "mnli_A,snli_A,mnli_C,snli_C", "--reuse-gen", GEN_DIR, "--reuse-gen-jobs", "mnli_C"]
    if RESUME_DIR:
        cmd += ["--resume-from", RESUME_DIR]
print(" ".join(cmd), flush=True)
env = dict(os.environ, PYTHONPATH=CODE_ROOT + os.pathsep + os.environ.get("PYTHONPATH", ""), PYTHONUNBUFFERED="1")
t0 = time.time()
proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in proc.stdout:
    print(line, end="")
rc = proc.wait()
print(f"\\nexit code {rc} after {(time.time() - t0) / 3600:.2f} h")
MESSAGES = {0: "finished", 2: "refused to start (see message above; nothing was written)",
            3: "stopped by the time guard: attach this notebook's output as an input and run again",
            4: "gate G0 HARD-FAIL: do not run the full pass; send gate_g0 json to the supervisor"}
print(MESSAGES.get(rc, "unexpected error: copy the traceback above to the supervisor"))"""),
    ("code", """# ---- what was written ----
total = 0
for r, d, f in os.walk(OUT):
    for x in sorted(f):
        p = os.path.join(r, x); total += os.path.getsize(p)
print(f"total written: {total / 1e9:.2f} GB (the 20 GB limit applies to all of /kaggle/working)")
for r, d, f in os.walk(OUT):
    if "DONE.json" in f:
        done = json.load(open(os.path.join(r, "DONE.json")))
        print(os.path.relpath(r, OUT), "DONE", done["n_items"], "items", "| s/item (first chunk this session):", done["sec_per_item_first_chunk_this_session"])
g0 = os.path.join(OUT, f"gate_g0_{MODEL}.json")
if os.path.isfile(g0):
    shutil.copyfile(g0, f"/kaggle/working/gate_g0_{MODEL}.json")
    print(open(g0).read())
assert rc in (0, 3), f"run ended with exit code {rc}\""""),
]


def build() -> dict:
    cells = []
    for kind, src in CELLS:
        cell = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True)}
        if kind == "code":
            cell.update({"execution_count": None, "outputs": []})
        cells.append(cell)
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                         "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


if __name__ == "__main__":
    out = Path(__file__).resolve().parent / "ext_template.ipynb"
    out.write_text(json.dumps(build(), indent=1), encoding="utf-8")
    print("wrote", out)
