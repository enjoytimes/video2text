"""Turn aligned words into readable subtitle cues."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache

from .asr import KANA, Word

_SENT_END = set(".?!。？！…")
_CLAUSE = set(",;:，；：、—")
_CLOSERS = set("”’\"')）》」』]】")
# Opening punctuation belongs with the text after it: a line must not end with one.
_NO_LINE_END = set("「『（【〈《“‘([{")
# "Dr." / "U.S." end in a period but rarely end a sentence.
_ABBREV = re.compile(r"(?:[A-Za-z]\.){2,}|(?:Mr|Mrs|Ms|Dr|Prof|St|Jr|Sr|vs)\.", re.I)
# "No. 5", "Fig. 3": abbreviations only when a number follows; "No." alone is an answer.
_NUM_ABBREV = re.compile(r"(?:No|Fig|Vol)\.", re.I)

# Per-language reading limits (Netflix-style): chars per line, lines per cue.
LINE_LIMIT = {"zh": 16, "ja": 13, "en": 42}
MAX_LINES = 2
MAX_CUE_SEC = 7.0
MIN_CUE_SEC = 1.0
GAP_BREAK_SEC = 1.0
MIN_GAP_SEC = 0.08
LINGER_SEC = 0.3


@dataclass
class Cue:
    index: int
    start: float
    end: float
    text: str
    translation: str = ""
    word_count: int = 1  # words behind the cue, for timing decisions; SRT cues default to 1


def _last_mark(text: str) -> str:
    t = text.rstrip()
    while t and t[-1] in _CLOSERS:
        t = t[:-1]
    return t[-1:] if t else ""


def _ends_sentence(text: str, next_text: str = "") -> bool:
    if _last_mark(text) not in _SENT_END:
        return False
    core = text.strip().strip("".join(_CLOSERS)).lstrip("\"'(“‘")
    if _NUM_ABBREV.fullmatch(core):
        return not next_text.lstrip("#").lstrip()[:1].isdigit()
    return not _ABBREV.fullmatch(core)


def join_words(words: list[Word]) -> str:
    out = ""
    for w in words:
        out += (" " if out and w.space_before else "") + w.text
    return out


# English words a line should not end on ("... by a local language | model.").
_WEAK_EN = {"a", "an", "the", "of", "to", "in", "on", "at", "by", "for", "with", "from", "and",
            "or", "but", "that", "this", "my", "your", "our", "their", "his", "her", "its", "is",
            "are", "was", "were", "be", "will", "would", "can", "could", "should", "not", "very"}


def build_cues(words: list[Word], lang: str, duration: float | None = None) -> list[Cue]:
    """Group words into cues: first whole sentences (also broken at long pauses),
    then any sentence that is too long or too slow to read is split into
    balanced pieces at the best boundary — so no orphan fragments like "model."."""
    words = _monotonic(words)
    # Where each word ends in the joined text, and where a Japanese prefix ends,
    # so a pause after お/ご never breaks it from the word it belongs to.
    text_ends: list[int] = []
    prefix_ends: frozenset[int] = frozenset()
    if lang == "ja" and words:
        pos = 0
        for w in words:
            pos += (1 if text_ends and w.space_before else 0) + len(w.text)
            text_ends.append(pos)
        prefix_ends = _ja_bounds(join_words(words))[2]
    groups: list[list[Word]] = []
    cur: list[Word] = []
    for i, w in enumerate(words):
        paused = cur and w.start - cur[-1].end > GAP_BREAK_SEC
        after_prefix = lang == "ja" and paused and text_ends[i - 1] in prefix_ends
        if cur and (w.break_before or (paused and not after_prefix)):
            groups.append(cur)
            cur = []
        cur.append(w)
        if _ends_sentence(w.text, words[i + 1].text if i + 1 < len(words) else ""):
            groups.append(cur)
            cur = []
    if cur:
        groups.append(cur)

    pieces = [p for g in groups for p in _split_to_fit(g, _piece_lang(g, lang))]
    cues = [Cue(i + 1, p[0].start, p[-1].end, join_words(p), word_count=len(p))
            for i, p in enumerate(pieces)]
    _fix_timing(cues, duration)
    return merge_flash_cues(cues)


def _monotonic(words: list[Word]) -> list[Word]:
    """Words from different chunks (or a re-recognised tail) can overlap slightly;
    keep times non-decreasing so cues never overlap or run backwards."""
    out: list[Word] = []
    for w in words:
        if out and w.start < out[-1].end:
            w.start = out[-1].end
        if w.end < w.start:
            w.end = w.start
        out.append(w)
    return out


def _piece_lang(ws: list[Word], default: str) -> str:
    """Chinese speech inside an English video is cut by Chinese reading limits;
    Japanese speech (any kana) by Japanese ones."""
    text = join_words(ws)
    cjk = sum(1 for ch in text if unicodedata.east_asian_width(ch) in "WF")
    latin = len(re.findall(r"[A-Za-z]+", text))
    wide = default if default != "en" else "zh"
    if cjk and cjk >= 2 * latin:
        return "ja" if KANA.search(text) else wide
    return "en" if latin and not cjk else default


def width(text: str, lang: str) -> float:
    """Reading width: for Chinese, Latin letters/digits/spaces count as half a character."""
    if lang == "en":
        return len(text)
    return sum(1.0 if unicodedata.east_asian_width(ch) in "WF" else 0.5 for ch in text)


def _fits(ws: list[Word], lang: str) -> bool:
    text = join_words(ws)
    if width(text, lang) > LINE_LIMIT[lang] * MAX_LINES or ws[-1].end - ws[0].start > MAX_CUE_SEC:
        return False
    if lang != "ja":
        return True
    # Japanese lines are short and break only between words, so a cue that is
    # short enough may still not wrap into two lines that each fit.
    lines = wrap(text, lang).split("\n")
    return len(lines) <= MAX_LINES and all(width(l, lang) <= LINE_LIMIT[lang] for l in lines)


def _split_to_fit(ws: list[Word], lang: str) -> list[list[Word]]:
    if len(ws) < 2 or _fits(ws, lang):
        return [ws]
    text = join_words(ws)
    total = width(text, lang)
    # Where each candidate cut falls in the text (as join_words lays it out), and
    # the reading width before it; both cumulative, so long groups stay linear.
    ends, lefts = [0], [0.0]
    for i, w in enumerate(ws[:-1]):
        piece = (" " if i and w.space_before else "") + w.text
        ends.append(ends[-1] + len(piece))
        lefts.append(lefts[-1] + width(piece, lang))
    cuts = range(1, len(ws))
    if lang == "ja":
        phrase_ends, word_ends, after_prefix = _ja_bounds(text)
        # Between words by nagisa's reading of the whole group; failing that, at
        # the aligner's own token boundaries (nagisa can tag the joined text
        # differently: コン|ピューター), which keeps a long group's timing instead of
        # one cue capped at MAX_CUE_SEC; but never after a prefix ("お|越し").
        cuts = ([k for k in cuts if ends[k] in word_ends]
                or [k for k in cuts if ends[k] not in after_prefix])
        if not cuts:
            return [ws]
    best_k, best = 1, None
    for k in cuts:
        left = lefts[k]
        score = abs(left - (total - left)) / max(1, total)  # balance, 0..1
        mark = _last_mark(ws[k - 1].text)
        if mark in _CLAUSE:
            score -= 0.35
        elif mark in _SENT_END:
            score -= 0.5
        score -= min(ws[k].start - ws[k - 1].end, 0.6)  # a pause is a natural cut
        if lang == "en" and ws[k - 1].text.lower() in _WEAK_EN:
            score += 0.3
        if lang == "ja" and ends[k] not in phrase_ends:  # before a particle or ending
            score += 0.3
        if best is None or score < best:
            best_k, best = k, score
    return _split_to_fit(ws[:best_k], lang) + _split_to_fit(ws[best_k:], lang)


def _fix_timing(cues: list[Cue], duration: float | None = None) -> None:
    """Let short cues linger a little, but never past the next cue, the end of
    the audio, or the maximum cue length; and pull back any cue that overlaps
    the next one."""
    for i, c in enumerate(cues):
        limit = cues[i + 1].start - MIN_GAP_SEC if i + 1 < len(cues) else c.end + 2.0
        if duration is not None:
            limit = min(limit, duration)
        want = min(max(c.end + LINGER_SEC, c.start + MIN_CUE_SEC), max(c.end, c.start + MAX_CUE_SEC))
        c.end = max(c.end, min(want, limit))
        if i + 1 < len(cues) and c.end > cues[i + 1].start:
            c.end = max(c.start, cues[i + 1].start)
        if duration is not None and c.end > duration:
            c.end = max(c.start, duration)
        # A single word the aligner stretched over a pause is capped; a multi-word
        # cue that could not be split (a prefix with the word after it) must keep
        # its full span, or the later word would fall outside the subtitle.
        if c.word_count == 1 and c.end - c.start > MAX_CUE_SEC:
            c.end = c.start + MAX_CUE_SEC


FLASH_SEC = 0.05


MERGE_GAP_SEC = 1.0


def merge_flash_cues(cues: list[Cue]) -> list[Cue]:
    """A cue with (almost) no duration is invisible, and a start == end cue is
    invalid in some players. Give it time from the silence before it if there
    is any (a lone last word at the end of the audio); otherwise fold it into
    the neighbour it touches. Never dropped, never moved across a long pause."""
    for i, c in enumerate(cues):
        if c.end - c.start < FLASH_SEC:
            floor = cues[i - 1].end + MIN_GAP_SEC if i else 0.0
            c.start = max(floor, min(c.start, c.end - MIN_CUE_SEC))
    out: list[Cue] = []
    for c in cues:
        prev = out[-1] if out else None
        flash = c.end - c.start < FLASH_SEC or (prev and prev.end - prev.start < FLASH_SEC)
        if prev and flash and c.start - prev.end <= MERGE_GAP_SEC:
            prev.text = _join_text(prev.text, c.text)
            prev.translation = _join_text(prev.translation, c.translation)
            prev.end = max(prev.end, c.end)
            prev.word_count += c.word_count
            continue
        out.append(c)
    for i, c in enumerate(out, 1):
        c.index = i
    return out


def _join_text(a: str, b: str) -> str:
    if not a or not b:
        return a or b
    wide = lambda ch: unicodedata.east_asian_width(ch) in "WF"  # noqa: E731
    return a + b if wide(a[-1]) or wide(b[0]) else f"{a} {b}"


def wrap(text: str, lang: str) -> str:
    """Wrap a cue into at most two balanced lines (more only if unavoidable)."""
    limit = LINE_LIMIT[lang]
    if lang == "en" and len(text) <= limit:
        return text
    if lang == "en":
        words = text.split(" ")
        best, best_score = None, None
        for k in range(1, len(words)):
            a, b = " ".join(words[:k]), " ".join(words[k:])
            score = abs(len(a) - len(b)) + (0 if _last_mark(a) in _CLAUSE | _SENT_END else 6)
            if len(a) <= limit and len(b) <= limit and (best_score is None or score < best_score):
                best, best_score = (a, b), score
        if best:
            return "\n".join(best)
        return _greedy(words, limit, " ", "en")
    # Chinese / Japanese: break after punctuation near the middle, else at a word boundary.
    total = width(text, lang)
    if total <= limit:
        return text
    if total <= limit * MAX_LINES:
        punct = {i + 1 for i, ch in enumerate(text[:-1]) if ch in _CLAUSE | _SENT_END | {" "}}
        # Japanese: between phrases if possible, else between any two words.
        for bounds in (_ja_bounds(text)[:2] if lang == "ja" else (_zh_word_bounds(text),)):
            best, best_score = None, None
            for i in punct | bounds:
                if text[i - 1] in _NO_LINE_END:
                    continue  # never leave 「 at the end of a line
                a, b = text[:i].rstrip(), text[i:].lstrip()
                if not a or not b or width(a, lang) > limit or width(b, lang) > limit:
                    continue
                score = abs(width(a, lang) - width(b, lang)) - (3 if i in punct else 0)
                if best_score is None or score < best_score:
                    best, best_score = (a, b), score
            if best:
                return "\n".join(best)
    return _greedy(_ja_words(text, limit) if lang == "ja" else _zh_words(text), limit, "", lang)


def _zh_words(text: str) -> list[str]:
    import logging

    import jieba

    jieba.setLogLevel(logging.WARNING)
    return list(jieba.cut(text))


def _zh_word_bounds(text: str) -> set[int]:
    bounds, pos = set(), 0
    for tok in _zh_words(text):
        pos += len(tok)
        bounds.add(pos)
    return bounds


# Japanese parts of speech that belong with the word before them; a prefix
# (お, ご) belongs with the word after it.
_JA_ATTACHED = {"助詞", "助動詞", "接尾辞", "補助記号"}


@lru_cache(maxsize=4096)
def _ja_bounds(text: str) -> tuple[frozenset[int], frozenset[int], frozenset[int]]:
    """Where a Japanese line may break: (between phrases, between any two words),
    plus where it must not (right after a prefix). A phrase (bunsetsu, roughly)
    is a word with the particles, auxiliaries and suffixes after it, so
    "京都まで|お越し|いただいて" never splits "お|越し"."""
    morphemes = _ja_morphemes(text)
    if morphemes is None:
        cuts = frozenset(_script_bounds(text))
        return cuts, cuts, frozenset()
    phrase, word, prefix = set(), set(), set()
    for (_, end, tag), (_, _, nxt) in zip(morphemes, morphemes[1:]):
        if tag == "接頭辞":
            prefix.add(end)
            continue
        word.add(end)
        if nxt not in _JA_ATTACHED:
            phrase.add(end)
    return frozenset(phrase), frozenset(word), frozenset(prefix)


def _ja_morphemes(text: str) -> list[tuple[int, int, str]] | None:
    """(start, end, part of speech) of each word, by nagisa (the aligner's own
    Japanese tokenizer); None if its words cannot be mapped back onto the text."""
    import nagisa

    tagged = nagisa.tagging(text)
    out, pos = [], 0
    for w, tag in zip(tagged.words, tagged.postags):
        if tag == "空白":  # nagisa turns spaces into "\u3000"
            while pos < len(text) and text[pos].isspace():
                pos += 1
            continue
        end = _consume(text, pos, w)
        if end is None:
            return None
        out.append((pos, end, tag))
        pos = end
    return out if not text[pos:].strip() else None


def _consume(text: str, pos: int, token: str) -> int | None:
    """End of `token` in `text` from `pos`. nagisa normalises what it returns
    (ＡＩ -> AI, （ -> (, ｶﾞｲﾄﾞ -> ガイド), so compare under NFKC."""
    want = unicodedata.normalize("NFKC", token)
    for end in range(pos + 1, min(len(text), pos + 2 * len(token)) + 1):
        got = unicodedata.normalize("NFKC", text[pos:end])
        if got == want:
            return end
        if not want.startswith(got[:-1]):
            return None
    return None


def _script(ch: str) -> str:
    if "\u3040" <= ch <= "\u309f":
        return "hira"
    if "\u30a0" <= ch <= "\u30ff":
        return "kata"
    if "\u3400" <= ch <= "\u9fff" or ch in "々〆":
        return "kanji"
    return "latin" if ch.isascii() and ch.isalnum() else "other"


def _script_bounds(text: str) -> set[int]:
    """Fallback phrase boundaries by change of script: a phrase ends in hiragana
    and the next starts with kanji, katakana or Latin ("発展を|支えた")."""
    bounds = set()
    for i in range(1, len(text)):
        a, b = _script(text[i - 1]), _script(text[i])
        if (a == "hira" and b in ("kanji", "kata", "latin")) or {a, b} == {"kanji", "kata"}:
            bounds.add(i)
    return bounds


def _ja_words(text: str, limit: int) -> list[str]:
    """Pieces for greedy wrapping: phrases, with a phrase longer than a line
    cut at its word boundaries, and a word longer than a line between characters."""
    phrase, word, _ = _ja_bounds(text)
    # Opening punctuation stays with the next phrase.
    cuts = [0] + sorted(i for i in phrase if text[i - 1] not in _NO_LINE_END) + [len(text)]
    out = []
    for a, b in zip(cuts, cuts[1:]):
        if width(text[a:b], "ja") <= limit:
            out.append(text[a:b])
            continue
        inner = [a] + sorted(i for i in word if a < i < b and text[i - 1] not in _NO_LINE_END) + [b]
        for x, y in zip(inner, inner[1:]):
            out += _split_chars(text[x:y], limit)
    return out


# Characters a Japanese line must not start with (kinsoku): small kana, the
# long-vowel mark and closing punctuation.
_NO_LINE_START = set("ーゝゞヽヾぁぃぅぇぉっゃゅょゎァィゥェォッャュョヮヵヶ、。，．・：；？！)）」』】〕〉》”’")


def _split_chars(word: str, limit: int) -> list[str]:
    """A word wider than a line, cut between characters as Japanese allows."""
    out = []
    while width(word, "ja") > limit:
        k = 1
        while k < len(word) and width(word[:k + 1], "ja") <= limit:
            k += 1
        fit = k
        while k > 1 and (word[k] in _NO_LINE_START or word[k - 1] in _NO_LINE_END):
            k -= 1
        if k == 1 and word[1] in _NO_LINE_START:  # a run of ー: no break is allowed, so break anyway
            k = fit
        out.append(word[:k])
        word = word[k:]
    return out + [word] if word else out


def _greedy(words: list[str], limit: int, sep: str, lang: str) -> str:
    lines, cur = [], ""
    for w in words:
        if cur and width(cur + sep + w.rstrip(), lang) > limit:
            # An opening bracket moves to the next line with the word after it.
            carry = ""
            while cur and cur[-1] in _NO_LINE_END:
                carry, cur = cur[-1] + carry, cur[:-1]
            if cur.strip():
                lines.append(cur.rstrip())
            cur = carry + w.strip()
        else:
            cur = f"{cur}{sep}{w}" if cur else w.strip()
    if cur.strip():
        lines.append(cur.rstrip())
    return "\n".join(lines)
