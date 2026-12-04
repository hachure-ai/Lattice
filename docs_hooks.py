"""Rewrite reStructuredText math roles that leak into the rendered API reference.

Several NumPy-style docstrings use the RST role ``:math:`...```. mkdocstrings copies
that fragment verbatim, so the API page would show ``:math:`|z| > \\text{threshold}```
as literal text. This hook rewrites each role as inline code with the LaTeX reduced to
plain symbols, which keeps the reference readable without adding a math renderer.

Some docstrings contain ``"\\text"`` inside a non-raw string, so a real tab reaches the
renderer, and Markdown expands that tab to spaces before this hook runs. The patterns
below therefore match both ``\\text{`` and the tab-corrupted ``ext{``, and treat a bare
``au`` token as the ``\\tau`` it was meant to be.
"""

from __future__ import annotations

import re

_ROLE = re.compile(r":math:`([^`]*)`")
_ROLE_TAG = re.compile(r":math:<code>([^<]*)</code>")
_TEXT = re.compile(r"(?:\\?t)?ext\{([^{}]*)\}")
_SUBSCRIPT = re.compile(r"_\{([^{}]*)\}")
_SUPERSCRIPT = re.compile(r"\^\{([^{}]*)\}")
_TAU = re.compile(r"(?<![A-Za-z])au(?![A-Za-z])")


def _plain(expression: str) -> str:
    text = re.sub(r"\s+", " ", expression).strip()
    text = _TEXT.sub(r"\1", text)
    text = text.replace(r"\_", "_")
    text = _SUBSCRIPT.sub(r"_\1", text)
    text = _SUPERSCRIPT.sub(r"^\1", text)
    for latex, symbol in (
        (r"\tau", "τ"),
        (r"\alpha", "α"),
        (r"\cdot", "·"),
        (r"\max", "max"),
        (r"\log", "log"),
    ):
        text = text.replace(latex, symbol)
    text = _TAU.sub("τ", text)
    text = text.replace("\\ ", " ").replace("\\", "")
    return re.sub(r"\s+", " ", text).strip()


def on_page_content(html: str, page, config, files) -> str:
    html = _ROLE_TAG.sub(lambda match: f"<code>{_plain(match.group(1))}</code>", html)
    return _ROLE.sub(lambda match: f"<code>{_plain(match.group(1))}</code>", html)
