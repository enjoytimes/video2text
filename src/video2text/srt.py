"""Read existing SRT files (from any tool) into cues."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from pathlib import Path

from .asr import Word
from .segment import KANA, Cue

_TIME = re.compile(
    r"^\s*(\d+):(\d{1,2}):(\d{1,2})[,.](\d{1,3})\s*-->\s*(\d+):(\d{1,2}):(\d{1,2})[,.](\d{1,3})"
)
_BR = re.compile(r"<br\s*/?>|\\N", re.I)  # line breaks inside a cue
_TAGS = re.compile(r"<[^>]+>|\{\\[^}]*\}")  # <i>, <font ...>, {\an8}
_CJK = re.compile(r"[㐀-䶿一-鿿豈-﫿]")
# "talk.en.srt" -> "talk": strip a trailing language tag from the stem.
_LANG_SUFFIX = re.compile(r"\.(en|eng|english|zh|zho|chi|chs|cht|cn|zh-cn|zh-hans|zh-hant|zh-tw|ja|jpn|jp|japanese)$",
                          re.I)


def _decode(raw: bytes, path: Path) -> str:
    """Decode with BOM sniffing, then the first encoding whose text actually
    contains SRT timestamps (any byte string 'decodes' as UTF-16, so success
    alone proves nothing)."""
    if raw.startswith(b"\xef\xbb\xbf"):
        candidates = ["utf-8-sig"]
    elif raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        candidates = ["utf-16"]
    else:
        candidates = ["utf-8", "gb18030", "cp1252"]
        # BOM-less UTF-16: every other byte of ASCII text is NUL.
        if raw[1::2].count(0) > len(raw) // 4:
            candidates.insert(0, "utf-16-le")
        elif raw[0::2].count(0) > len(raw) // 4:
            candidates.insert(0, "utf-16-be")
    for enc in candidates:
        try:
            text = raw.decode(enc)
        except UnicodeDecodeError:
            continue
        if "\x00" not in text and any(_TIME.match(l) for l in text.splitlines()):
            return text
    raise ValueError(f"{path}: not a readable SRT file (tried {', '.join(candidates)})")


def _sec(h: str, m: str, s: str, ms: str) -> float:
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms.ljust(3, "0")) / 1000


def read_srt(path: Path) -> list[Cue]:
    """Parse cues by their timestamp lines rather than by blank lines, so files
    with a missing blank line between cues still parse correctly."""
    text = _decode(path.read_bytes(), path).replace("\r\n", "\n").replace("\r", "\n")
    lines = text.split("\n")

    blocks: list[tuple[int, re.Match, list[str]]] = []  # (line no, timestamp, body)
    numbered, last_index = True, 0  # does the file number its cues? (decided at the first timestamp)
    for no, line in enumerate(lines, 1):
        m = _TIME.match(line)
        if m:
            # The cue number sits on the line just before its timestamp. In a
            # numbered file it is the number on its own line after a blank line
            # (or the next number in sequence, when blank lines are missing); a
            # file without numbering keeps a trailing "1801" or "2" as text.
            if blocks:
                body = blocks[-1][2]
                while body and not body[-1].strip():
                    body.pop()
                last = body[-1].strip() if body else ""
                if numbered and last.isdigit() and (
                        len(body) == 1 or not body[-2].strip() or last == str(last_index + 1)):
                    last_index = int(last)
                    body.pop()
            else:
                numbered = no >= 2 and lines[no - 2].strip().isdigit()
                last_index = int(lines[no - 2].strip()) if numbered else 0
            blocks.append((no, m, []))
        elif blocks:
            blocks[-1][2].append(line)

    cues: list[Cue] = []
    for no, m, body in blocks:
        g = m.groups()
        if max(int(g[1]), int(g[2]), int(g[5]), int(g[6])) > 59:
            raise ValueError(f"{path}:{no}: invalid timestamp {m.group(0).strip()!r}")
        start, end = _sec(*g[:4]), _sec(*g[4:])
        if end < start:
            raise ValueError(f"{path}:{no}: cue ends before it starts ({m.group(0).strip()!r})")
        parts = [_TAGS.sub("", p).strip() for l in body for p in _BR.split(l)]
        parts = [p for p in parts if p]
        if parts:
            cues.append(Cue(len(cues) + 1, start, end, _join_lines(parts)))
    if not cues:
        raise ValueError(f"no subtitle cues found in {path}")
    cues.sort(key=lambda c: c.start)
    for i, c in enumerate(cues, 1):
        c.index = i
    return cues


def _wide(ch: str) -> bool:
    """CJK characters and full-width punctuation (，。！) — no space around them."""
    return bool(ch) and unicodedata.east_asian_width(ch) in "WF"


def _join_lines(lines: list[str]) -> str:
    out = lines[0]
    for line in lines[1:]:
        out += line if _wide(out[-1:]) or _wide(line[:1]) else " " + line
    return out


def detect_language(cues: list[Cue]) -> str:
    """'zh' if Chinese characters dominate the text ('ja' if it is written with
    kana, which Chinese never uses), else 'en'. A file that is
    substantially both (a bilingual subtitle file) is refused: guessing would
    either translate Chinese as English or skip the English entirely."""
    # Bilingual = most cues carry a Chinese sentence AND an English one. Chinese
    # with English terms mixed in (中英夹杂) has few cues with 3+ English words.
    def bilingual(text: str) -> bool:
        if KANA.search(text):  # Japanese with English terms ("最新のWeb API SDK CLIを紹介")
            return False
        cjk, latin = len(_CJK.findall(text)), len(re.findall(r"[A-Za-z]+", text))
        return cjk >= 4 and latin >= max(4, cjk / 2.5)  # a whole English sentence, not a few terms

    both = sum(bilingual(c.text) for c in cues)
    if cues and both / len(cues) > 0.5:
        raise ValueError("this looks like a bilingual (Chinese + English) subtitle file; "
                         "pass the single-language .srt, or set --language")
    text = " ".join(c.text for c in cues)
    cjk, kana = len(_CJK.findall(text)), len(KANA.findall(text))
    latin_words = len(re.findall(r"[A-Za-z]+", text))
    if cjk + kana <= latin_words:
        return "en"
    return "ja" if kana >= 0.1 * (cjk + kana) else "zh"


def source_digest(texts: list[str]) -> str:
    """Stable hash of the source text, ignoring spacing and punctuation, so a
    saved report can prove a Markdown sibling came from the same run."""
    canonical = "".join(ch for text in texts for ch in text if ch.isalnum())
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def srt_stem(path: Path) -> str:
    return _LANG_SUFFIX.sub("", path.stem) or path.stem


def _units(text: str, lang: str) -> list[str]:
    return [c for c in text if not c.isspace()] if lang in ("zh", "ja") else text.split()


def _repeated_prefix(prev: list[str], cur: list[str], lang: str) -> int:
    """Length of the longest tail of `prev` that `cur` starts with.

    Requires 2+ words (4+ Chinese characters), or the whole previous cue, so an
    ordinary "that that" across a cue boundary is not mistaken for a roll-up."""
    floor = 4 if lang in ("zh", "ja") else 2
    for k in range(min(len(prev), len(cur)), 0, -1):
        if prev[-k:] == cur[:k] and (k >= floor or k == len(prev)):
            return k
    return 0


# A roll-up cue repeats text the viewer saw a moment ago; the same words a
# while later ("No!" ... "No!") are a real repetition and are kept.
ROLLUP_MAX_GAP_SEC = 1.0


def _close(a: Cue, b: Cue, whole: bool = False) -> bool:
    """Close enough in time for a repeat to be a roll-up. Repeating a whole cue
    ("No!" / "No!") only counts when the two touch or overlap."""
    return b.start - a.end <= (0.0 if whole else ROLLUP_MAX_GAP_SEC)


def _rollup_len(a: Cue, b: Cue, lang: str) -> int:
    prev, cur = _units(a.text, lang), _units(b.text, lang)
    k = _repeated_prefix(prev, cur, lang)
    return k if k and _close(a, b, whole=k == len(prev)) else 0


def rolling_stats(cues: list[Cue], lang: str) -> tuple[float, float]:
    """(share of cues overlapping the next, share repeating the previous cue's tail)."""
    n = max(1, len(cues) - 1)
    overlaps = sum(a.end > b.start for a, b in zip(cues, cues[1:])) / n
    repeats = sum(_rollup_len(a, b, lang) > 0 for a, b in zip(cues, cues[1:])) / n
    return overlaps, repeats


def looks_rolling(cues: list[Cue], lang: str) -> bool:
    """True for YouTube-style auto-captions: most cues overlap the next one in
    time, or repeat the previous cue's text (roll-up). Professional subtitles
    do neither, however their sentences are broken across cues."""
    if len(cues) < 3:
        return False
    overlaps, repeats = rolling_stats(cues, lang)
    return overlaps > 0.5 or repeats > 0.5


def dedupe_rolling(cues: list[Cue], lang: str) -> tuple[list[Cue], int]:
    """Drop text a roll-up cue repeats from the previous cue
    ("We are" / "We are building" -> "We are" / "building"). Returns the
    surviving cues and how many were changed."""
    out: list[Cue] = []
    changed = 0
    prev: Cue | None = None
    for c in cues:
        units = _units(c.text, lang)
        k = _rollup_len(prev, c, lang) if prev else 0
        prev = Cue(c.index, c.start, c.end, c.text)  # compare with the original text
        if k:
            changed += 1
            rest = units[k:]
            if not rest:
                continue
            if lang in ("zh", "ja"):
                # Slice the original text after the k-th repeated character, so
                # spaces inside the rest ("machine learning") survive.
                cut = [i for i, ch in enumerate(c.text) if not ch.isspace()][k]
                c.text = c.text[cut:]
            else:
                c.text = " ".join(rest)
        out.append(c)
    for i, c in enumerate(out, 1):
        c.index = i
    return out, changed


def remove_overlaps(cues: list[Cue], gap: float = 0.04) -> int:
    """Shorten each cue so it ends before the next starts (never lengthen).

    Only for rolling auto-captions, which overlap by ~2 s so a player would show
    two subtitles at once. Returns how many cues were trimmed."""
    trimmed = 0
    for cur, nxt in zip(cues, cues[1:]):
        if cur.end > nxt.start:
            cur.end = max(cur.start, nxt.start - gap)
            trimmed += 1
    return trimmed


def cues_to_words(cues: list[Cue]) -> list[Word]:
    """Spread each cue's time across its words in proportion to their length,
    so the video pipeline's sentence-first cue builder can re-cut them."""
    words: list[Word] = []
    for c in cues:
        tokens = c.text.split()
        weights = [len(t) + 1 for t in tokens if t != ">>"]
        total = sum(weights) or 1
        t, k, brk = c.start, 0, False
        for tok in tokens:
            if tok == ">>":
                brk = True
                continue
            dur = (c.end - c.start) * weights[k] / total
            words.append(Word(tok, t, t + dur, space_before=True, break_before=brk))
            t, k, brk = t + dur, k + 1, False
    return words
