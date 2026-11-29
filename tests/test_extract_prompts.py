"""Prompts and parsers are byte-identical to the legacy ``ct_prompts.py``; exemplars match the legacy file."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ladder import paths
from ladder.extract import items as items_mod
from ladder.extract import prompts
from tests._extract_common import LEGACY, load_legacy_modules

PROMPT_A_HASH = "e64fca36d5cc26f8683b2a8b46a5d3e9"           # recorded in docs/T00_report.md


@pytest.fixture(scope="module")
def legacy(tmp_path_factory):
    return load_legacy_modules(tmp_path_factory.mktemp("legacy"))


def test_prompt_a_hash_equals_legacy(legacy) -> None:
    assert prompts.prompt_A_hash() == legacy.prompt_A_hash() == PROMPT_A_HASH


def test_exemplars_match_legacy_file() -> None:
    legacy_file = LEGACY / "data" / "icl_exemplars.json"
    if not legacy_file.is_file():
        pytest.skip("legacy exemplar file not available")
    with open(legacy_file, "r", encoding="utf-8") as fh:
        raw = json.load(fh)
    ex = items_mod.load_exemplars()
    for i, y in enumerate(prompts.LABELS):
        assert (ex[i]["uid"], ex[i]["premise"], ex[i]["hypothesis"]) == (raw[y]["uid"], raw[y]["premise"], raw[y]["hypothesis"])
    with open(items_mod._EXEMPLARS, "r", encoding="utf-8") as fh:
        assert all(set(v) == {"uid", "premise", "hypothesis"} for v in json.load(fh).values())     # no vote shares copied


@pytest.mark.skipif(not paths.items_jsonl("mnli").is_file(), reason="label-free items not built")
def test_prompts_a_and_c_byte_identical_to_legacy(legacy) -> None:
    ex = items_mod.load_exemplars()
    its = items_mod.load_items("mnli", str(paths.inputs_dir()))[:25]
    assert len(its) == 25
    for it in its:
        assert prompts.prompt_A(it) == legacy.prompt_A(it)
        assert prompts.prompt_C(it, ex) == legacy.prompt_C(it, ex)
    assert prompts.icl_block(ex) == legacy.icl_block(ex)


def test_task_builders() -> None:
    it = dict(premise="P.", hypothesis="H.")
    ex = items_mod.load_exemplars()
    assert prompts.TASKS["A"].build(it, None) == prompts.prompt_A(it)
    assert prompts.TASKS["C"].build(it, ex) == prompts.prompt_C(it, ex)
    assert (prompts.TASKS["A"].max_new, prompts.TASKS["C"].max_new) == (16, 256)
    with pytest.raises(ValueError):
        prompts.TASKS["C"].build(it, None)


GEN_ROOT = paths.artifacts() / "legacy_recovered" / "gen"


@pytest.mark.skipif(not GEN_ROOT.is_dir(), reason="recovered generations not available")
@pytest.mark.parametrize("cond,header", [("A", "LABEL"), ("C", "INITIAL_LABEL")])
def test_parsers_match_legacy_on_all_stored_generations(legacy, cond: str, header: str) -> None:
    """Every stored generation of every model: same label, same rationale, same cut point as the legacy code."""
    n = 0
    for model in ("qwen", "gemma", "olmo", "mistral", "granite"):
        try:
            stored = items_mod.load_stored_gen(str(GEN_ROOT), model, cond)
        except FileNotFoundError:
            pytest.skip(f"no stored {model}_{cond} generations")
        assert len(stored) == 1599
        for uid, g in stored.items():
            assert prompts.parse_label(g, header) == legacy.parse_label(g, header)
            assert prompts.split_at_header(g, header) == legacy.split_at_header(g, header)
            if cond == "C":
                assert prompts.parse_C(g) == legacy.parse_C(g)
            n += 1
    assert n == 5 * 1599


def test_verbatim_block_is_a_copy_of_legacy_source() -> None:
    """The text between the markers contains each legacy segment character for character."""
    legacy_src = LEGACY / "ct_prompts.py"
    if not legacy_src.is_file():
        pytest.skip("legacy folder not available")
    src = legacy_src.read_text(encoding="utf-8")
    mine = Path(prompts.__file__).read_text(encoding="utf-8")

    def cut(a: str, b: str) -> str:
        i = src.index(a)
        return src[i:src.index(b, i)].rstrip() + "\n"

    for a, b in [("LABEL_CHOICE =", "def prompt_B"), ("C_FORMAT =", "R2_FORMAT ="),
                 ("# " + "-" * 63 + " parsing ---", "def parse_R2"),
                 ("def split_at_header", "# ===================== Condition V")]:
        assert cut(a, b) in mine, f"segment starting {a!r} is not verbatim"
