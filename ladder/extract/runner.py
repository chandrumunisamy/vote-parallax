"""Model loading, generation, label scoring and state capture (task T01).

``Runner.score`` re-implements ``tf_and_states`` from the legacy ``ct_infer.py`` (lines 84-138) with
exactly these additions and nothing else:

* the answer-position hidden state of *every* layer 0..L (``h_all``);
* the log-softmax over the whole vocabulary at the answer position, stored as float16, with its
  entropy and top-64 ids computed first in float32;
* per-label raw log-probs, token counts and first-token log-probs (inputs of gate G1);
* only the needed logit rows are converted to float32 (legacy converted the whole tensor; the values
  are identical, only the memory differs).

Everything else (batch of three label continuations, right padding, interval-overlap token spans,
the answer position ``t* = first_label_token_index - 1``, clipping at +-6e4) follows the legacy code.
"""
from __future__ import annotations

import hashlib
from typing import Any

import numpy as np

from ladder.extract import chatdate, prompts
from ladder.extract.schema import STORE_CLIP, TOP_K, mid_layer

LABELS = prompts.LABELS

# Legacy ct_config.LOAD / GEN_KWARGS / GEN_BATCH (spec section 2).
LOAD = {
    "default": dict(dtype="bfloat16", attn=None),
    "gemma": dict(dtype="bfloat16", attn="eager"),     # Gemma-2 soft-capping needs eager attention
}
GEN_KWARGS = dict(do_sample=False, num_beams=1, repetition_penalty=1.0, temperature=None, top_p=None, top_k=None)
GEN_BATCH = {"default": 16, "gemma": 8}                 # memory only; greedy decoding


def store_logp(row_f32: np.ndarray) -> np.ndarray:
    """Next-token log-probabilities as stored: clipped to [-6e4, 0], float16 (finite for any float32 input)."""
    return np.clip(row_f32, -STORE_CLIP, 0.0).astype(np.float16)


class BoundaryError(RuntimeError):
    """The label continuation does not start where the prefix ends."""


class SpanError(RuntimeError):
    """A text span (query item or rationale) could not be located among the tokens."""


class Runner:
    """One frozen causal language model plus its tokenizer."""

    def __init__(self, name: str, tok: Any, model: Any, gen_batch: int | None = None,
                 chat_date: str = chatdate.DEFAULT_CHAT_DATE) -> None:
        import torch

        self.torch = torch
        self.name = name
        self.tok = tok
        assert self.tok.is_fast, f"{name}: fast tokenizer required for offset mapping"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = model.eval()
        self.dev = next(self.model.parameters()).device
        self.L = int(self.model.config.num_hidden_layers)
        self.d = int(self.model.config.hidden_size)
        self.V = int(self.model.get_output_embeddings().weight.shape[0])
        self.layers = {"last": self.L, "mid": mid_layer(self.L)}
        self.gen_batch = gen_batch or GEN_BATCH.get(name, GEN_BATCH["default"])
        if self.V < TOP_K:
            raise ValueError(f"{name}: vocabulary {self.V} is smaller than {TOP_K}")
        self.chat_date = chat_date
        self.chat_uses_date = chatdate.verify_pin(self._render_probe, self.tok)

    @classmethod
    def load(cls, name: str, path: str, device_map: str | None = "auto", dtype: str | None = None,
             chat_date: str = chatdate.DEFAULT_CHAT_DATE) -> "Runner":
        """Load from a local directory: bfloat16, no quantisation, legacy settings (spec section 2).

        ``dtype`` overrides the legacy dtype; only the CPU unit tests use it (float32 for the tiny model).
        """
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        cfg = LOAD.get(name, LOAD["default"])
        tok = AutoTokenizer.from_pretrained(path)
        kw: dict[str, Any] = {}
        if device_map:
            kw["device_map"] = device_map
        if cfg["attn"]:
            kw["attn_implementation"] = cfg["attn"]
        torch_dtype = getattr(torch, dtype or cfg["dtype"])
        try:                                           # newer transformers call it ``dtype``
            model = AutoModelForCausalLM.from_pretrained(path, dtype=torch_dtype, **kw)
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch_dtype, **kw)
        got = next(model.parameters()).dtype
        if got != torch_dtype:                         # a silently ignored dtype would load 7B weights in float32
            raise RuntimeError(f"{name}: weights loaded as {got}, expected {torch_dtype}")
        return cls(name, tok, model, chat_date=chat_date)

    # ------------------------------------------------------------------ text -------------------
    def chat(self, user_text: str) -> str:
        """One user message through the model's chat template (legacy ct_infer.py:63-64).

        The date that some templates insert is pinned to ``self.chat_date`` (see ``chatdate``).
        """
        return self._render(user_text, self.chat_date)

    def _render(self, user_text: str, iso_date: str) -> str:
        with chatdate.pinned_date(iso_date):
            return self.tok.apply_chat_template(
                [{"role": "user", "content": user_text}], tokenize=False, add_generation_prompt=True)

    def _render_probe(self, iso_date: str) -> str:
        return self._render("PROBE", iso_date)

    def chat_probe(self) -> str:
        """Rendered chat of a fixed probe message; compared across sessions to detect template or date drift."""
        return self.chat("PROBE")

    def generate(self, chat_texts: list[str], max_new: int) -> list[str]:
        """Greedy generation, left padding, batches of ``gen_batch`` in the given order."""
        torch = self.torch
        self.tok.padding_side = "left"
        outs: list[str] = []
        with torch.no_grad():
            for i in range(0, len(chat_texts), self.gen_batch):
                b = chat_texts[i:i + self.gen_batch]
                enc = self.tok(b, return_tensors="pt", padding=True, add_special_tokens=False).to(self.dev)
                g = self.model.generate(**enc, max_new_tokens=max_new, pad_token_id=self.tok.pad_token_id, **GEN_KWARGS)
                outs += self.tok.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        return outs

    @staticmethod
    def _tokens_in(offs, valid, c0: int, c1: int, name: str = "") -> list[int]:
        """Tokens whose character span overlaps [c0, c1) (legacy interval-overlap matching)."""
        toks = [t for t in range(len(offs))
                if valid[t] and offs[t][1] > offs[t][0] and max(offs[t][0], c0) < min(offs[t][1], c1)]
        if not toks:
            raise SpanError(f"{name}: empty token span for chars [{c0},{c1})")
        return toks

    # ----------------------------------------------------------------- scoring -----------------
    def score(self, prefix_text: str, item: dict, rationale_text: str | None = None, chosen: int = 0) -> dict:
        """Teacher-force the three label strings after ``prefix_text`` and capture everything.

        ``item``: dict with ``premise`` and ``hypothesis``. ``chosen``: label index whose sequence
        supplies the hidden states (legacy rule; the answer position itself precedes the label).
        """
        torch = self.torch
        assert prefix_text.rstrip().endswith(":"), "prefix must end with the answer header ':'"
        self.tok.padding_side = "right"
        texts = [prefix_text + " " + y for y in LABELS]
        enc = self.tok(texts, return_tensors="pt", padding=True, add_special_tokens=False, return_offsets_mapping=True)
        offs = enc.pop("offset_mapping").numpy()
        am = enc["attention_mask"].bool().numpy()
        enc = enc.to(self.dev)
        with torch.no_grad():
            out = self.model(**enc, output_hidden_states=True)
            logits = out.logits                                   # (3, T, V); rows are sliced below
            ids = enc["input_ids"].to(logits.device)
            P = len(prefix_text)

            tf_raw = np.zeros(3)
            tf_ntok = np.zeros(3, dtype=np.int64)
            first_lp = np.zeros(3)
            first_id = np.zeros(3, dtype=np.int64)
            cont_all: list[list[int]] = []
            first_lab: list[int] = []
            for k in range(3):
                o, valid = offs[k], am[k]
                cont = [t for t in range(len(o)) if valid[t] and o[t][1] > o[t][0] and o[t][0] >= P]
                lab = [t for t in cont if o[t][1] > P + 1]
                if not cont or not lab or o[cont[0]][0] > P + 1:
                    raise BoundaryError(f"{self.name}: label continuation does not start at prefix end (P={P}) offs={o[-6:]}")
                if self.tok.decode(ids[k, cont]).strip() != LABELS[k]:
                    raise BoundaryError(f"{self.name}: continuation decodes to {self.tok.decode(ids[k, cont])!r} != {LABELS[k]}")
                pos = torch.tensor([t - 1 for t in cont], device=logits.device)
                lp = torch.log_softmax(logits[k, pos].float(), -1)            # only these rows become float32
                tok_lp = lp[torch.arange(len(cont), device=lp.device), ids[k, cont]]
                tf_raw[k] = tok_lp.sum().item()
                tf_ntok[k] = len(cont)
                j = cont.index(lab[0])
                first_lp[k] = tok_lp[j].item()
                first_id[k] = int(ids[k, lab[0]].item())
                cont_all.append(cont)
                first_lab.append(lab[0])
            tf_logp = tf_raw - np.logaddexp.reduce(tf_raw)                    # sum over labels of p = 1, stable
            assert np.all(np.isfinite(tf_logp))

            o, valid = offs[chosen], am[chosen]
            full = texts[chosen]
            t_star = first_lab[chosen] - 1                                    # this position emits the first label token
            assert t_star >= 0, f"{self.name}: negative answer position index"
            assert o[t_star][1] <= P + 1 and valid[t_star], "answer position is not at the end of the prefix"
            t_end = cont_all[chosen][-1]

            # label k shares the scored prefix with the hidden-state row iff the token ids up to t* agree
            same = [bool(first_lab[k] == first_lab[chosen] and torch.equal(ids[k, :t_star + 1], ids[chosen, :t_star + 1]))
                    for k in range(3)]

            c_item = full.rfind(f"Premise:\n{item['premise']}\n\nHypothesis:\n{item['hypothesis']}")
            if c_item < 0:
                raise SpanError(f"{self.name}: query item block not found in sequence")
            cp = full.find(item["premise"], c_item)
            ch = full.find(item["hypothesis"], cp + len(item["premise"]))
            item_span = (self._tokens_in(o, valid, cp, cp + len(item["premise"]), self.name)
                         + self._tokens_in(o, valid, ch, ch + len(item["hypothesis"]), self.name))
            rat_span: list[int] = []
            if rationale_text:
                c0 = full.rfind(rationale_text, 0, P)
                if c0 < 0:
                    raise SpanError(f"{self.name}: rationale text not found inside prefix")
                rat_span = self._tokens_in(o, valid, c0, c0 + len(rationale_text), self.name)
                assert min(rat_span) > max(item_span), "rationale span must follow the item span"

            # ---- next-token distribution at the answer position (rung 3) ----
            row = torch.log_softmax(logits[chosen, t_star].float(), -1)       # float32, whole vocabulary
            entropy = float(-(row.exp() * row).sum().item())
            top_ids = torch.topk(row, TOP_K).indices.cpu().numpy().astype(np.int32)
            next_row_f32 = row.cpu().numpy()                                  # float32 copy for gate G1
            next_logp = store_logp(next_row_f32)

            # ---- hidden states ----
            hs = out.hidden_states
            if len(hs) != self.L + 1:
                raise RuntimeError(f"{self.name}: expected {self.L + 1} hidden-state tensors, got {len(hs)}")
            overflow = 0
            regions: dict[str, dict[str, np.ndarray]] = {}
            for lname, li in self.layers.items():
                H = hs[li][chosen].float()                                    # (T, d)
                reg = dict(answer_pos=H[t_star], last_tok=H[t_end], item_mean=H[item_span].mean(0),
                           rationale_mean=(H[rat_span].mean(0) if rat_span else torch.zeros(self.d, device=H.device)))
                regions[lname] = {}
                for r, v in reg.items():
                    v = v.cpu().numpy()
                    overflow += int((np.abs(v) > STORE_CLIP).sum())
                    regions[lname][r] = np.clip(v, -STORE_CLIP, STORE_CLIP).astype(np.float16)
            h_all = torch.stack([hs[li][chosen, t_star].float().cpu() for li in range(self.L + 1)]).numpy()
            overflow += int((np.abs(h_all) > STORE_CLIP).sum())
            h_all = np.clip(h_all, -STORE_CLIP, STORE_CLIP).astype(np.float16)

        return dict(
            tf_logp=tf_logp, tf_raw=tf_raw, tf_ntok=tf_ntok,
            tf_first_logp=first_lp, tf_first_id=first_id, tf_first_comparable=np.array(same),
            next_logp=next_logp, next_top_ids=top_ids, next_entropy=entropy, next_row_f32=next_row_f32,
            h_all=h_all, regions=regions, has_rationale=bool(rat_span), overflow=overflow,
            prefix_sha1=hashlib.sha1(prefix_text.encode("utf-8")).hexdigest(),
            positions=dict(t_star=int(t_star), t_end=int(t_end), n_item=len(item_span), n_rat=len(rat_span), T=int(valid.sum())))

    def free(self) -> None:
        """Release the model (GPU memory)."""
        del self.model
        if self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()
