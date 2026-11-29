"""Where the five panel models live on Kaggle, what is recorded about each, and a tiny test model.

* ``resolve_model_path``: the candidate folders are copied from the legacy ``ct_config.PANEL`` (same
  Kaggle inputs, spec M4). An explicit ``--model-path`` always wins.
* ``write_model_meta`` / ``write_unembed``: the once-per-model files of spec section 1.
* ``build_tiny``: a random 2-layer model with a tokenizer trained on the prompt text. It exists only
  so the unit tests and the acceptance command ``--model tiny`` can run on a laptop without weights.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from typing import Any

import numpy as np

PANEL_ORDER = ["qwen", "gemma", "olmo", "mistral", "granite"]

# Legacy ct_config.PANEL candidate lists (first existing folder wins; then a search below /kaggle/input).
CANDIDATES: dict[str, list[str]] = {
    "qwen": ["/kaggle/input/models/qwen-lm/qwen2.5/transformers/7b-instruct/1",
             "/kaggle/input/qwen2.5/transformers/7b-instruct/1"],
    "gemma": ["/kaggle/input/models/google/gemma-2/transformers/gemma-2-9b-it/2",
              "/kaggle/input/gemma-2/transformers/gemma-2-9b-it/2"],
    "olmo": ["/kaggle/input/models/allenai/olmo-2/transformers/1124-7b-instruct/1",
             "/kaggle/input/models/allenai/olmo-2/transformers/olmo-2-1124-7b-instruct/1",
             "/kaggle/input/olmo-2/transformers/1124-7b-instruct/1"],
    "mistral": ["/kaggle/input/datasets/flyingsinclair/consensustrap-extra-models/mistral-7b-instruct-v0.3",
                "/kaggle/input/consensustrap-extra-models/mistral-7b-instruct-v0.3",
                "/kaggle/input/models/mistralai/mistral-7b-instruct-v0.3/transformers/mistral-7b-instruct-v0.3/1"],
    "granite": ["/kaggle/input/datasets/flyingsinclair/consensustrap-extra-models/granite-3.3-8b-instruct",
                "/kaggle/input/consensustrap-extra-models/granite-3.3-8b-instruct",
                "/kaggle/input/models/ibm/granite-3.3-8b-instruct/transformers/granite-3.3-8b-instruct/1"],
}
ENV_VARS = {m: f"CT_{m.upper()}" for m in PANEL_ORDER}      # same variable names as the legacy config


def resolve_model_path(name: str, override: str | None = None) -> str:
    """Folder holding the weights of ``name``. Raises FileNotFoundError listing what was tried."""
    tried: list[str] = []
    for cand in [override, os.environ.get(ENV_VARS.get(name, "")), *CANDIDATES.get(name, [])]:
        if cand:
            tried.append(cand)
            if os.path.isdir(cand):
                return cand
    base_names = {os.path.basename(c.rstrip("/\\")) for c in tried}
    if os.path.isdir("/kaggle/input"):
        for root, dirs, _ in os.walk("/kaggle/input"):
            for b in base_names:
                if b in dirs and os.path.isfile(os.path.join(root, b, "config.json")):
                    return os.path.join(root, b)
    raise FileNotFoundError(f"no folder with weights for {name!r}; tried {tried}")


# ------------------------------------------------------------------------------ recorded facts --
def _sha256(path: str) -> str | None:
    if not os.path.isfile(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def label_token_ids(tok: Any, labels: list[str]) -> dict[str, list[int]]:
    """Token ids that spell each label after ``LABEL:`` (informational; the scoring never uses this)."""
    base = tok("LABEL:", add_special_tokens=False)["input_ids"]
    out: dict[str, list[int]] = {}
    for y in labels:
        full = tok("LABEL: " + y, add_special_tokens=False)["input_ids"]
        out[y] = full[len(base):] if full[:len(base)] == base else full
    return out


def library_versions() -> dict[str, str]:
    """Versions of the libraries that decide numerics; printed at the start of every run."""
    out = {"python": sys.version.split()[0], "numpy": np.__version__}
    for mod in ("torch", "transformers", "tokenizers", "accelerate", "safetensors"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:                                  # missing library: record as such
            out[mod] = "not installed"
    return out


def gpu_names() -> list[str]:
    try:
        import torch

        return [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    except Exception:
        return []


def model_meta(runner: Any, model_path: str, labels: list[str]) -> dict[str, Any]:
    """Content of ``model_meta.json``."""
    tmpl = runner.tok.chat_template or ""
    files = {n: _sha256(os.path.join(model_path, n)) for n in
             ("config.json", "tokenizer.json", "tokenizer_config.json", "tokenizer.model", "special_tokens_map.json")}
    dev_map = getattr(runner.model, "hf_device_map", None)
    probe = runner.chat_probe()
    return {
        "name": runner.name, "L": runner.L, "d": runner.d, "V": runner.V,
        "dtype": str(next(runner.model.parameters()).dtype),
        "device_map": {str(k): str(v) for k, v in dev_map.items()} if dev_map else None,
        "gpus": gpu_names(), "versions": library_versions(), "model_path": model_path,
        "sha256": {k: v for k, v in files.items() if v is not None},
        "chat_template_sha1": hashlib.sha1(tmpl.encode("utf-8")).hexdigest(),
        "label_token_ids": label_token_ids(runner.tok, labels),
        "layers": runner.layers, "gen_batch": runner.gen_batch,
        "config": json.loads(runner.model.config.to_json_string()),     # includes logits_scaling / final_logit_softcapping
        "chat_date": runner.chat_date, "chat_template_uses_date": runner.chat_uses_date,
        "chat_probe": probe, "chat_probe_sha1": hashlib.sha1(probe.encode("utf-8")).hexdigest(),
    }


def write_unembed(runner: Any, path: str) -> int:
    """Save the unembedding matrix (float16) and the final-norm parameters. Returns bytes written."""
    import torch

    out_emb = runner.model.get_output_embeddings()
    # convert on the way to the CPU, never as a float32 copy on the GPU (Gemma: V x d is several GB)
    arrays: dict[str, np.ndarray] = {"W_U": out_emb.weight.detach().to(device="cpu", dtype=torch.float16).numpy()}
    if getattr(out_emb, "bias", None) is not None:
        arrays["b_U"] = out_emb.bias.detach().to(device="cpu", dtype=torch.float32).numpy()
    cfg = runner.model.config
    arrays["logit_scale"] = np.array(float(getattr(cfg, "logits_scaling", None) or 1.0))        # Granite divides logits by this
    cap = getattr(cfg, "final_logit_softcapping", None)
    arrays["softcap"] = np.array(float(cap) if cap else float("nan"))                            # Gemma-2: cap * tanh(x / cap)
    norm = getattr(getattr(runner.model, "model", None), "norm", None)
    if norm is not None:
        for pname, p in norm.named_parameters():
            arrays[f"norm.{pname}"] = p.detach().to(device="cpu", dtype=torch.float32).numpy()
        arrays["norm_class"] = np.array(type(norm).__name__)
        eps = getattr(norm, "variance_epsilon", getattr(norm, "eps", None))
        arrays["norm_eps"] = np.array(float(eps) if eps is not None else float("nan"))
    tmp = path + ".tmp.npz"
    np.savez(tmp, **arrays)
    os.replace(tmp, path)
    return os.path.getsize(path)


def projected_bytes(L: int, d: int, V: int, n_item_passes: int, per_item_extra: int = 2048) -> int:
    """Bytes the features will take: 2 x [(L+1)d + V + 8d] per item-pass, plus the unembedding and some text."""
    per_item = 2 * ((L + 1) * d + V + 8 * d) + per_item_extra
    return per_item * n_item_passes + 2 * V * d


# ---------------------------------------------------------------------------------- tiny model --
def _tiny_corpus() -> list[str]:
    from ladder.extract import prompts

    ex = {0: dict(premise="A man sleeps.", hypothesis="Someone is asleep."),
          1: dict(premise="A dog runs.", hypothesis="The dog is hungry."),
          2: dict(premise="It is night.", hypothesis="It is bright noon.")}
    it = dict(premise="The cat sat on the mat.", hypothesis="A cat is on a mat.")
    texts = [prompts.prompt_A(it), prompts.prompt_C(it, ex)]
    for y in prompts.LABELS:
        texts += [f"LABEL: {y}", f"INITIAL_LABEL: {y}", f" {y}", y]
    texts += ["REASONING: The premise says the cat sat; the hypothesis restates it. 2 3 4 5 6 7 8 9 0"] * 3
    return texts * 3


def build_tiny(out_dir: str, seed: int = 0, trim_offsets: bool = True, max_positions: int = 8192,
               vocab_size: int = 420) -> str:
    """Create a random 2-layer Llama-style model and a small byte-level BPE tokenizer in ``out_dir``.

    ``vocab_size`` 420 learns the label words as single tokens; about 300 leaves them in several pieces,
    which the alignment tests need. ``trim_offsets`` switches whether a leading space belongs to a token span.
    """
    import torch
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    os.makedirs(out_dir, exist_ok=True)
    tk = Tokenizer(models.BPE())
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    tk.post_processor = processors.ByteLevel(trim_offsets=trim_offsets)
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, special_tokens=["<pad>", "<eos>", "<bos>"],
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    tk.train_from_iterator(_tiny_corpus(), trainer)
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, pad_token="<pad>", eos_token="<eos>", bos_token="<bos>")
    tok.chat_template = ("{% for m in messages %}{{ '<bos>user\n' + m['content'] + '\n' }}{% endfor %}"
                         "{% if add_generation_prompt %}{{ 'assistant\n' }}{% endif %}")
    tok.save_pretrained(out_dir)
    cfg = LlamaConfig(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=max_positions,
                      pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id, bos_token_id=tok.bos_token_id)
    torch.manual_seed(seed)
    LlamaForCausalLM(cfg).save_pretrained(out_dir)
    return out_dir


def write_json(path: str, doc: dict[str, Any]) -> None:
    """Atomic JSON write."""
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=2, sort_keys=True)
    os.replace(tmp, path)
