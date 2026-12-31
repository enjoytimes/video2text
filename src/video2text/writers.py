"""SRT and Markdown output."""

from __future__ import annotations

from pathlib import Path

import re

from .segment import KANA, Cue, wrap
from .srt import _join_lines

PARA_GAP_SEC = 1.5
PARA_MAX_CHARS = {"en": 700, "zh": 350, "ja": 400}


def srt_time(sec: float) -> str:
    ms = int(round(sec * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def hms(sec: float) -> str:
    m, s = divmod(int(sec), 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


_CJK = re.compile(r"[\u3040-\u30ff\u3400-\u9fff]")  # kana too, so Japanese counts


def _lang_of(text: str, default: str) -> str:
    """Wrap Chinese speech in an English video (and vice versa) by its own rules;
    any kana marks Japanese, wherever it appears."""
    cjk = len(_CJK.findall(text))
    latin = len(re.findall(r"[A-Za-z]+", text))
    if cjk and cjk >= 2 * latin:
        return "ja" if default == "ja" or KANA.search(text) else "zh"
    return "en" if latin and not cjk else default


def cue_body(text: str, lang: str) -> str:
    """Wrapped cue text with no blank lines: a blank line ends an SRT cue, so the
    rest would be shown as garbage or dropped."""
    parts = [l.strip() for l in text.splitlines() if l.strip()]
    if not parts:
        return ""
    flat = _join_lines(parts)
    lines = [l for l in wrap(flat, _lang_of(flat, lang)).split("\n") if l.strip()]
    return "\n".join(lines)


def _blocks(cues: list[Cue], body) -> str:
    blocks = []
    for c in cues:
        text = body(c)
        if text:  # an empty cue would also break the file
            blocks.append(f"{len(blocks) + 1}\n{srt_time(c.start)} --> {srt_time(c.end)}\n{text}\n")
    return "\n".join(blocks)


def write_srt(path: Path, cues: list[Cue], lang: str, translated: bool = False) -> None:
    path.write_text(_blocks(cues, lambda c: cue_body(c.translation if translated else c.text, lang)),
                    encoding="utf-8")


def write_bilingual_srt(path: Path, cues: list[Cue], src: str = "en") -> None:
    """Chinese above the source (English or Japanese) in each cue, each wrapped
    to its own reading limits. A cue spoken in Chinese is written once."""
    def body(c: Cue) -> str:
        zh, orig = cue_body(c.translation, "zh"), cue_body(c.text, src)
        # Written once only when the speech itself was Chinese. Japanese always
        # gets both lines (even kanji-only, which reads the same), so a cue the
        # translator left untranslated is visible and fixable without touching
        # the Japanese line above/below it.
        same = src == "en" and _lang_of(orig, "en") == "zh"
        return zh if zh == orig and same else "\n".join(t for t in (zh, orig) if t)
    path.write_text(_blocks(cues, body), encoding="utf-8")


def paragraphs(cues: list[Cue], lang: str) -> list[list[Cue]]:
    """Group cues into paragraphs at long pauses (or when a paragraph gets long
    and a sentence ends). Computed once so en.md and zh.md share the same breaks."""
    paras: list[list[Cue]] = []
    cur: list[Cue] = []
    size = 0
    for c in cues:
        if cur and (c.start - cur[-1].end > PARA_GAP_SEC or
                    (size > PARA_MAX_CHARS[lang] and cur[-1].text.rstrip()[-1:] in ".?!。？！")):
            paras.append(cur)
            cur, size = [], 0
        cur.append(c)
        size += len(c.text)
    if cur:
        paras.append(cur)
    return paras


def _join(texts: list[str], lang: str) -> str:
    """Join cue texts into a paragraph. Chinese and Japanese need no spaces, except
    between two Latin words or numbers (an English name, or a cue left untranslated)."""
    parts = [" ".join(t.split()) for t in texts if t.strip()]
    if lang == "en":
        return " ".join(parts)
    out = ""
    for t in parts:
        latin = lambda ch: ch.isascii() and ch.isalnum()  # noqa: E731
        sep = " " if out and (latin(out[-1]) or out[-1] in ",.;:!?") and latin(t[0]) else ""
        out += sep + t
    return out


def write_md(path: Path, title: str, meta: str, paras: list[list[Cue]], lang: str,
             translated: bool = False) -> None:
    lines = [f"# {title}", "", f"> {meta}", ""]
    for p in paras:
        texts = [c.translation if translated else c.text for c in p]
        lines += [f"### [{hms(p[0].start)}]", "", _join(texts, lang), ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def write_bilingual_md(path: Path, title: str, meta: str, paras: list[list[Cue]], src: str = "en") -> None:
    lines = [f"# {title}", "", f"> {meta}", ""]
    for p in paras:
        lines += [
            f"### [{hms(p[0].start)}]", "",
            _join([c.text for c in p], src), "",
            _join([c.translation for c in p], "zh"), "",
        ]
    path.write_text("\n".join(lines), encoding="utf-8")
