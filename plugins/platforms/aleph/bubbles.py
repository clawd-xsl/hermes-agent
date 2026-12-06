"""One reply as a few bubbles (protocol "Replies", "Bubbles"): the agent writes ``<message_break/>``
between the parts, and each part becomes a message of its own. Inside a fenced code block or an
inline code span the marker is text."""

from __future__ import annotations

import re
from typing import Optional

MARKER = "<message_break/>"
_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})")


Fence = tuple[str, str]  # an open fenced code block: its marker run and its opening line


def _after(fence: Optional[Fence], line: str) -> Optional[Fence]:
    """The fenced code block open after ``line``, given the one open before it."""
    opened = _FENCE.match(line)
    if fence is None:
        return (opened.group(1), line.strip()) if opened else None
    closes = opened is not None and opened.group(1)[0] == fence[0][0] and len(opened.group(1)) >= len(fence[0]) \
        and not line[opened.end():].strip()
    return None if closes else fence


def _open_fence(text: str) -> Optional[Fence]:
    fence = None
    for line in text.split("\n"):
        fence = _after(fence, line)
    return fence


def _marker_offsets(text: str) -> list[int]:
    """Where the markers that break the text start: not inside a fence or a code span."""
    offsets, fence, start = [], None, 0
    for line in text.split("\n"):
        if fence is None and not _FENCE.match(line):
            offsets += [start + i for i in _line_markers(line)]
        fence = _after(fence, line)
        start += len(line) + 1
    return offsets


def _line_markers(line: str) -> list[int]:
    found, i, span = [], 0, 0  # span: the backtick run that opened the code span we are in
    while i < len(line):
        if line[i] == "`":
            run = len(line[i:]) - len(line[i:].lstrip("`"))
            span = 0 if span == run else (run if span == 0 else span)
            i += run
        elif span == 0 and line.startswith(MARKER, i):
            found.append(i)
            i += len(MARKER)
        else:
            i += 1
    return found


def _trim(part: str) -> str:
    """A part without the blank lines around it (indentation inside is kept)."""
    lines = part.split("\n")
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    return "\n".join(lines).rstrip()


def _segments(text: str) -> list[str]:
    pieces, last = [], 0
    for offset in _marker_offsets(text):
        pieces.append(text[last:offset])
        last = offset + len(MARKER)
    pieces.append(text[last:])
    return pieces


def split(text: str) -> list[str]:
    """The parts of a finished reply, empty ones dropped."""
    return [part for part in map(_trim, _segments(text)) if part]


def split_streaming(text: str) -> tuple[list[str], str]:
    """A reply being written: the parts a marker has already closed (empty ones dropped), and the
    part still being written, without the start of a marker it may end in."""
    *closed, tail = _segments(text)
    for cut in range(min(len(MARKER) - 1, len(tail)), 0, -1):
        if MARKER.startswith(tail[-cut:]):
            tail = tail[:-cut]
            break
    return [part for part in map(_trim, closed) if part], _trim(tail)


def cut(parts: list[str], cuts: list[tuple[int, str]]) -> list[str]:
    """``parts`` cut where the person wrote while the reply streamed: each ``(part, shown)`` is a part
    whose text so far, ``shown``, became a message of its own, above theirs. A cut inside a code
    block closes the block there and the rest reopens it. A part that no longer starts with what was
    shown (its run started its answer over) keeps that message as it was, and goes on whole after it.
    The last piece of a part is empty when nothing was written after its cut."""
    pieces = []
    for index, part in enumerate(parts):
        start, reopen = 0, ""
        for shown in [shown for at, shown in cuts if at == index]:
            source = part if part.startswith(shown) else shown
            pieces.append(_piece(source, start, len(shown), reopen, cut=True))
            fence = _open_fence(shown)
            start, reopen = (len(shown) if source is part else 0), fence[1] if fence else ""
        pieces.append(_piece(part, start, len(part), reopen, cut=False))
    return pieces


def _piece(text: str, start: int, end: int, reopen: str, *, cut: bool) -> str:
    """``text[start:end]`` as a message: a code block left open where it was ``cut`` closes, and one
    the previous piece left open (its opening line, ``reopen``) opens again."""
    body = text[start:end]
    body = (body.lstrip("\n") if reopen else body.lstrip() if start else body).rstrip()
    if not body:
        return ""
    fence = _open_fence(text[:end]) if cut else None
    return (f"{reopen}\n{body}" if reopen else body) + (f"\n{fence[0]}" if fence else "")
