"""Pin the date that some chat templates write into the prompt.

The Granite-3.3 template adds a default system message containing today's date
(``strftime_now('%B %d, %Y')``). Without a pin, two sessions on different days, or one session that
crosses midnight, produce different prompts for the same item (review finding 1 of T01).

The legacy run date of each model is not recorded. The only date the recovered notebook shows is the
``nvidia-smi`` stamp ``Wed Sep  9 05:30:59 2026``, so that day is the default; it is a recorded guess,
not a verified fact, and it is written to ``model_meta.json``.

How: transformers' template environment calls ``datetime.now()`` of its own module at render time.
Replacing that module attribute for the duration of one render fixes the date whether or not the
template was compiled earlier. If the installed transformers has no such attribute while the template
uses the date, ``verify_pin`` raises instead of silently running unpinned.
"""
from __future__ import annotations

import contextlib
import datetime as _dt
from typing import Any, Iterator

DEFAULT_CHAT_DATE = "2026-09-09"


def parse_iso(value: str) -> _dt.date:
    """``YYYY-MM-DD`` to a date (raises ValueError with a clear message)."""
    try:
        return _dt.date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"--chat-date must look like 2026-09-09, got {value!r}") from exc


@contextlib.contextmanager
def pinned_date(iso: str) -> Iterator[None]:
    """Inside the block, ``strftime_now`` in chat templates returns ``iso`` (noon, local-naive)."""
    day = parse_iso(iso)
    try:
        from transformers.utils import chat_template_utils as ctu
    except Exception:                                   # transformers without that module: nothing to patch
        yield
        return
    real = getattr(ctu, "datetime", None)
    if real is None:
        yield
        return

    class _Fixed(real):                                 # type: ignore[misc, valid-type]
        @classmethod
        def now(cls, tz=None):
            return real(day.year, day.month, day.day, 12, 0, 0)

    ctu.datetime = _Fixed
    try:
        yield
    finally:
        ctu.datetime = real


def template_uses_date(tok: Any) -> bool:
    """Whether the tokenizer's chat template calls ``strftime_now``."""
    tmpl = getattr(tok, "chat_template", None)
    if isinstance(tmpl, dict):
        tmpl = "\n".join(str(v) for v in tmpl.values())
    return bool(tmpl) and "strftime_now" in str(tmpl)


def verify_pin(render: Any, tok: Any) -> bool:
    """Prove the pin works: rendering under two different dates must differ iff the template uses a date.

    ``render(iso)`` returns the chat text of a probe message under that date. Returns ``uses_date``.
    Raises RuntimeError if the template uses a date but the pin has no effect.
    """
    uses = template_uses_date(tok)
    a, b = render("2026-01-02"), render("2027-03-04")
    if uses and a == b:
        raise RuntimeError("the chat template writes the date into the prompt but the date pin has no effect "
                           "with this transformers version; refusing to run unpinned")
    return uses
