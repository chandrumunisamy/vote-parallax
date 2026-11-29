"""Answer position, captured states and gate G1, on a random 2-layer model with a small tokenizer.

Four tokenizer variants cover: labels that are one token, labels split into pieces of different length
(including a bare-space token before the label), and tokenizers whose offsets do or do not include
the leading space.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pytest

from tests._extract_common import need_torch

need_torch()

import torch                                                    # noqa: E402

from ladder.extract import gate, items as items_mod, models, prompts, runner as runner_mod, schema  # noqa: E402
from ladder.extract.run_extraction import process_item, rows_to_arrays  # noqa: E402

VARIANTS = [(420, True), (300, True), (300, False), (275, True)]      # (vocab size, trim_offsets)
ITEM = dict(uid="u1", premise="The cat sat on the mat.", hypothesis="A cat is on a mat.")


@pytest.fixture(scope="module", params=VARIANTS, ids=[f"v{v}-trim{t}" for v, t in VARIANTS])
def tiny(request, tmp_path_factory):
    vocab, trim = request.param
    path = models.build_tiny(str(tmp_path_factory.mktemp(f"tiny_{vocab}_{trim}")), vocab_size=vocab, trim_offsets=trim)
    return runner_mod.Runner.load("tiny", path, device_map=None, dtype="float32")


def independent_t_star(tok, prefix: str, label: str) -> int:
    """First token that ends after the space following the prefix, minus one (written without the runner)."""
    enc = tok(prefix + " " + label, add_special_tokens=False, return_offsets_mapping=True)
    first = next(i for i, (_, end) in enumerate(enc["offset_mapping"]) if end > len(prefix) + 1)
    return first - 1


def test_answer_position_is_token_before_first_label_token(tiny) -> None:
    prefix = tiny.chat(prompts.prompt_A(ITEM)) + "LABEL:"
    for k, y in enumerate(prompts.LABELS):
        res = tiny.score(prefix, ITEM, None, chosen=k)
        t_star = res["positions"]["t_star"]
        assert t_star == independent_t_star(tiny.tok, prefix, y)
        ids = tiny.tok(prefix + " " + y, add_special_tokens=False)["input_ids"]
        # everything after t* spells the label; everything up to and including t* is the prefix
        assert tiny.tok.decode(ids[t_star + 1:]).strip() == y
        assert tiny.tok.decode(ids[:t_star + 1]).rstrip().endswith("LABEL:")


def test_states_equal_a_prefix_only_forward_pass(tiny) -> None:
    """Causality: the state at t* of the full sequence equals the last state of the prefix alone."""
    prefix = tiny.chat(prompts.prompt_A(ITEM)) + "LABEL:"
    for chosen in range(3):
        res = tiny.score(prefix, ITEM, None, chosen=chosen)
        t_star = res["positions"]["t_star"]
        ids = tiny.tok(prefix + " " + prompts.LABELS[chosen], add_special_tokens=False,
                       return_tensors="pt")["input_ids"][:, :t_star + 1]
        with torch.no_grad():
            out = tiny.model(input_ids=ids, output_hidden_states=True)
        ref = torch.stack([h[0, -1] for h in out.hidden_states]).numpy().astype(np.float16)
        assert res["h_all"].shape == (tiny.L + 1, tiny.d)
        assert np.allclose(res["h_all"].astype(np.float32), ref.astype(np.float32), atol=2e-3)
        ref_lp = torch.log_softmax(out.logits[0, -1].float(), -1).numpy()
        assert np.allclose(res["next_row_f32"], ref_lp, atol=1e-4)
        assert np.allclose(res["next_logp"].astype(np.float32), ref_lp, atol=1e-2 + 2.0 ** -11 * np.abs(ref_lp).max())
        p = np.exp(ref_lp)
        assert res["next_entropy"] == pytest.approx(float(-(p * ref_lp).sum()), abs=1e-4)
        assert set(res["next_top_ids"].tolist()) == set(np.argsort(-ref_lp)[:schema.TOP_K].tolist())


def test_label_scores_are_the_legacy_definition(tiny) -> None:
    """tf_logp = normalised sum of token log-probs of ' LABEL'; recomputed here token by token."""
    prefix = tiny.chat(prompts.prompt_A(ITEM)) + "LABEL:"
    res = tiny.score(prefix, ITEM, None, chosen=0)
    raws = []
    for y in prompts.LABELS:
        enc = tiny.tok(prefix + " " + y, add_special_tokens=False, return_offsets_mapping=True, return_tensors="pt")
        offs = enc["offset_mapping"][0].numpy()
        cont = [t for t in range(len(offs)) if offs[t][1] > offs[t][0] and offs[t][0] >= len(prefix)]
        with torch.no_grad():
            lp = torch.log_softmax(tiny.model(input_ids=enc["input_ids"]).logits[0].float(), -1)
        raws.append(sum(lp[t - 1, enc["input_ids"][0, t]].item() for t in cont))
    raws = np.array(raws)
    assert np.allclose(res["tf_raw"], raws, atol=1e-4)
    assert np.allclose(res["tf_logp"], raws - np.logaddexp.reduce(raws), atol=1e-4)
    assert np.exp(res["tf_logp"]).sum() == pytest.approx(1.0)
    assert res["tf_ntok"].min() >= 1


def test_g1_holds_on_a_built_chunk_and_detects_corruption(tiny) -> None:
    ex = items_mod.load_exemplars()
    its = [dict(uid=f"u{i}", premise=f"The cat number {i} sat on the mat.", hypothesis=f"A cat is on a mat {i}.")
           for i in range(4)]
    task = prompts.TASKS["A"]
    rows = []
    for it in its:
        chat = tiny.chat(task.build(it, ex))
        rows.append(process_item(tiny, task, it, chat, "unparseable" if it["uid"] == "u2" else "LABEL: NEUTRAL"))
    arrs = rows_to_arrays(rows)
    schema.validate_arrays(arrs, tiny.L, tiny.d, tiny.V)
    stats = gate.check_g1_chunk(arrs, tiny.L)
    assert stats["n_compared"] >= 4
    assert arrs["parse_ok"].tolist() == [True, True, False, True]
    assert arrs["label_idx"][[0, 1, 3]].tolist() == [1, 1, 1]
    assert arrs["label_idx"][2] == int(np.argmax(arrs["tf_logp"][2]))             # legacy fallback
    mid = schema.mid_layer(tiny.L)
    assert np.array_equal(arrs["h_all_answer_pos"][:, tiny.L], arrs["h_last_answer_pos"])
    assert np.array_equal(arrs["h_all_answer_pos"][:, mid], arrs["h_mid_answer_pos"])
    bad = {k: v.copy() for k, v in arrs.items()}
    bad["h_all_answer_pos"][0, tiny.L, 0] += np.float16(1.0)
    with pytest.raises(gate.G1Error):
        gate.check_g1_chunk(bad, tiny.L)
    bad = {k: v.copy() for k, v in arrs.items()}
    bad["next_logp"][1, bad["tf_first_id"][1, 0]] -= np.float16(0.5)
    with pytest.raises(gate.G1Error):
        gate.check_g1_chunk(bad, tiny.L)


def test_condition_c_prefix_cut_and_rationale_span(tiny) -> None:
    """With a stored generation the prefix ends at INITIAL_LABEL: and the rationale span is found."""
    ex = items_mod.load_exemplars()
    task = prompts.TASKS["C"]
    gen = "REASONING: The cat is on the mat in both sentences.\n\nINITIAL_LABEL: ENTAILMENT and some trailing text"
    chat = tiny.chat(task.build(ITEM, ex))
    row = process_item(tiny, task, ITEM, chat, gen)
    res = row["res"]
    assert row["parse_ok"] and row["header_found"] and row["label_idx"] == 0
    assert res["has_rationale"] and res["positions"]["n_rat"] > 0
    expected = hashlib.sha1((chat + prompts.split_at_header(gen, "INITIAL_LABEL")).encode()).hexdigest()
    assert res["prefix_sha1"] == expected
    assert np.abs(res["regions"]["last"]["rationale_mean"].astype(np.float32)).sum() > 0
    row2 = process_item(tiny, task, ITEM, chat, "no header at all")                # whole text kept, header appended
    assert not row2["header_found"] and not row2["parse_ok"]


def test_rejects_prefix_without_colon(tiny) -> None:
    with pytest.raises(AssertionError):
        tiny.score("no header here", ITEM, None, 0)
