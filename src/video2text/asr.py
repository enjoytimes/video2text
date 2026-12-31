"""Speech recognition (Qwen3-ASR) + word-level forced alignment (Qwen3-ForcedAligner)."""

from __future__ import annotations

import gc
import inspect
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from difflib import SequenceMatcher

import numpy as np

from .audio import Chunk, slice_audio

DEFAULT_ASR_MODEL = "Qwen/Qwen3-ASR-1.7B"
DEFAULT_ALIGNER_MODEL = "Qwen/Qwen3-ForcedAligner-0.6B"

_OPENERS = set("“‘\"'(（《「『[【")
_SENT_END = set(".?!。？！…")
_CLOSERS = set("”’\"')）》」』]】")

# Kana (incl. half-width katakana) are Japanese only; the ・ Chinese also uses in
# names is left out. Defined here (not in segment) so asr never imports segment,
# which already imports Word from this module.
KANA = re.compile(r"[\u3040-\u309f\u30a0-\u30fa\u30fc-\u30ff\uff66-\uff9f]")
_HIRAGANA = re.compile(r"[\u3041-\u309f]")
_HIRAGANA_RUN = re.compile(r"[\u3041-\u309f]{2,}")
_HIRAGANA_LONG_RUN = re.compile(r"[\u3041-\u309f]{3,}")
_QUOTED_SPAN = re.compile(r"\u300c[^\u300d\n]*\u300d|\u300e[^\u300f\n]*\u300f|\u201c[^\u201d\n]*\u201d|\"[^\"\n]*\"")
_CJK = re.compile(r"[\u3400-\u9fff]")


@dataclass
class Word:
    text: str  # display text, including attached punctuation
    start: float
    end: float
    space_before: bool = False
    break_before: bool = False  # e.g. a ">>" speaker-change marker in captions
    chunk_start: bool = False  # first word of a recognition chunk; numbers never merge across it


@dataclass
class ChunkResult:
    chunk: Chunk
    language: str
    text: str
    words: list[Word] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)
    raw_text: str = ""  # recogniser output before loop collapsing, kept for review


@dataclass
class Transcript:
    language: str  # canonical name from Qwen, e.g. "English", "Chinese"
    chunks: list[ChunkResult]

    @property
    def words(self) -> list[Word]:
        return [w for c in self.chunks for w in c.words]


def is_zh(language: str) -> bool:
    return language in ("Chinese", "Cantonese")


def is_ja(language: str) -> bool:
    return language == "Japanese"


def lang_code(language: str) -> str:
    """Output branch for a recognised language: "zh", "ja", or "en" for anything
    else (translated to Chinese like English)."""
    return "zh" if is_zh(language) else "ja" if is_ja(language) else "en"


def unspaced(language: str) -> bool:
    """Written without spaces between words, so counted and split per character."""
    return is_zh(language) or is_ja(language)


def _kept(ch: str) -> bool:
    # Same rule the aligner uses to clean tokens: letters, numbers, apostrophe.
    if ch == "'":
        return True
    cat = unicodedata.category(ch)
    return cat.startswith("L") or cat.startswith("N")


def _key(token: str) -> str:
    return "".join(ch for ch in token if _kept(ch)).lower()


def collapse_repeats(text: str, zh: bool, max_n: int = 15) -> tuple[str, bool]:
    """Collapse decoder loops ("the the the the ...") — a classic ASR hallucination.

    An n-gram (n<=15 words or characters) repeated 4+ times in a row is reduced
    to one copy; single tokens need 8+ repeats so real emphasis ("no, no, no")
    survives. Case and punctuation are ignored when comparing ("You got to pay
    me back. You got to pay me back, you got to..."). Only called when the
    decoder itself stopped on repetition or ran out of tokens.
    """
    tokens = list(text) if zh else text.split(" ")
    keys = [_key(t) for t in tokens]
    out: list[str] = []
    i, changed = 0, False
    while i < len(tokens):
        for n in range(max_n, 0, -1):
            gram = keys[i:i + n]
            if len(gram) < n or not any(gram):
                continue
            reps = 1
            while keys[i + reps * n: i + (reps + 1) * n] == gram:
                reps += 1
            if reps >= (8 if n == 1 else 4):
                out.extend(tokens[i:i + n])
                i += reps * n
                changed = True
                break
        else:
            out.append(tokens[i])
            i += 1
    return ("".join(out) if zh else " ".join(out)), changed


def _match_token(text: str, p: int, token: str) -> int | None:
    """End position if `token` (aligner-cleaned) matches `text` from `p`, skipping
    punctuation. Compared under NFKC too: the Japanese tokenizer hands the aligner
    ＡＩ as AI and ｶﾞｲﾄﾞ as ガイド."""
    n, i = len(text), 0
    while i < len(token):
        while p < n and not _kept(text[p]):
            p += 1
        if p >= n:
            return None
        if text[p] == token[i]:
            i, p = i + 1, p + 1
            continue
        for j in (p + 1, p + 2):  # one source character, or two (ｶ + ﾞ -> ガ)
            norm = unicodedata.normalize("NFKC", text[p:j])
            if norm and token.startswith(norm, i):
                i, p = i + len(norm), j
                break
        else:
            return None
    return p


def attach_display_text(text: str, aligned: list, offset: float) -> list[Word]:
    """Map the aligner's cleaned tokens back onto the original punctuated text.

    The aligner strips punctuation ("U.S.," -> "US"), so each token is matched
    character by character against the transcript and the surrounding
    punctuation is re-attached, keeping the ASR's own punctuation intact. If a
    token does not match where expected, the text is searched a little further
    ahead so one odd token does not shift every later word.
    """
    words: list[Word] = []
    pos = 0
    n = len(text)
    for item in aligned:
        token = item.text
        start_pos = pos
        p = _match_token(text, pos, token)
        if p is None:
            # Resync: the next place this token matches, within a short window.
            for q in range(pos + 1, min(n, pos + 60)):
                if _kept(text[q]) and (q == 0 or not _kept(text[q - 1])):
                    p = _match_token(text, q, token)
                    if p is not None:
                        break
        if p is None:
            words.append(Word(token, item.start_time + offset, item.end_time + offset, True))
            continue
        # Trailing punctuation belongs to this word, up to whitespace or an opener.
        while p < n and not _kept(text[p]) and not text[p].isspace():
            # A straight quote right before a space/end closes this word; otherwise
            # an opener belongs to the next word.
            closes = text[p] in "\"'" and (p + 1 >= n or not _kept(text[p + 1]))
            if text[p] in _OPENERS and not closes:
                break
            p += 1
        raw = text[start_pos:p]
        words.append(Word(raw.strip(), item.start_time + offset, item.end_time + offset,
                          space_before=raw[:1].isspace()))
        pos = p
    rest = text[pos:].strip()
    if words and rest:
        if any(_kept(ch) for ch in rest):  # words the aligner never returned
            last = words[-1]
            words.append(Word(rest, last.end, last.end, space_before=text[pos:pos + 1].isspace()))
        else:  # just closing punctuation
            words[-1].text += rest
    # Chunks are transcribed separately, so the first word has no leading space in
    # its own text; without this, "but" + "Here's" across two chunks becomes "butHere's".
    first = next((ch for ch in words[0].text if _kept(ch)), "") if words else ""
    if first and not unicodedata.east_asian_width(first) in "WF":
        words[0].space_before = True
    # The aligner is monotonic but can emit zero-length or overlapping items.
    for prev, cur in zip(words, words[1:]):
        if cur.start < prev.end:
            cur.start = prev.end
        if cur.end < cur.start:
            cur.end = cur.start
    return words


# Typical speaking rates (words, or characters for zh/ja), used to estimate how
# long unaligned text lasts; flagged as implausible above the density limit.
WORDS_PER_SEC = {"en": 2.7, "zh": 4.5, "ja": 5.0}
DENSITY_LIMIT = {"en": 4.5, "zh": 9.0, "ja": 11.0}


def even_words(text: str, start: float, end: float, lang: str) -> list[Word]:
    """Fallback when the aligner returns nothing: spread the text from the chunk
    start at a typical speaking rate (not over the whole chunk, so a recogniser
    that stopped early still leaves a visible gap to recover)."""
    chars = lang != "en"
    if chars:
        tokens = re.findall(r"[^\s]\W*", text.strip())
    else:
        tokens = text.split()
    end = min(end, start + len(tokens) / WORDS_PER_SEC[lang])
    weights = [sum(1 for ch in t if _kept(ch)) + 1 for t in tokens]
    total = sum(weights) or 1
    words, t = [], start
    for tok, w in zip(tokens, weights):
        dur = (end - start) * w / total
        words.append(Word(tok, t, t + dur, space_before=not chars))
        t += dur
    return words


def _flag_density(text: str, duration: float, lang: str) -> str | None:
    if duration <= 0:
        return None
    chars = lang != "en"
    rate = sum(1 for c in text if _kept(c)) / duration if chars else len(text.split()) / duration
    if rate > DENSITY_LIMIT[lang]:
        unit = "chars" if chars else "words"
        return f"implausibly dense speech ({rate:.1f} {unit}/s) — possible hallucination"
    return None


# mlx-qwen3-asr (ported from the official Qwen repo) stops decoding as soon as a
# 2-10 token pattern repeats 20 // length times in a row. For a 7-10 token
# phrase that is just twice, and speakers repeat themselves all the time ("You
# got to pay me back. You got to pay me back"), so the rest of the chunk was
# silently dropped. We require 4 repeats; real loops are still stopped, then
# cleaned by collapse_repeats.
MIN_PATTERN_REPEATS = 4


def detect_repetition(tokens: list[int], threshold: int = 20) -> bool:
    """The library's detector with a higher floor for multi-token patterns."""
    if len(tokens) < threshold:
        return False
    count = 1
    for i in range(len(tokens) - 1, 0, -1):
        if tokens[i] != tokens[i - 1]:
            break
        count += 1
        if count >= threshold:
            return True
    for n in range(2, min(11, len(tokens) // 2 + 1)):
        pattern, reps, pos = tokens[-n:], 1, len(tokens) - 2 * n
        while pos >= 0 and tokens[pos:pos + n] == pattern:
            reps, pos = reps + 1, pos - n
        if reps >= max(MIN_PATTERN_REPEATS, threshold // n):
            return True
    return False


detect_repetition._video2text = True  # type: ignore[attr-defined]


def install_repetition_guard(log=print) -> bool:
    """Swap the library's detector for ours (idempotent). Every decode path in
    mlx_qwen3_asr.generate looks the function up as a module global, so
    replacing the attribute covers all of them. Refuses loudly if the library
    no longer has a function of the expected shape."""
    try:
        import mlx_qwen3_asr.generate as gen
    except ImportError:
        return False
    current = getattr(gen, "_detect_repetition", None)
    if getattr(current, "_video2text", False):
        return True
    params = list(inspect.signature(current).parameters) if callable(current) else []
    if params[:2] != ["tokens", "threshold"]:
        log("  warning: mlx-qwen3-asr's repetition detector has changed; not patching it. "
            "A phrase said twice in a row may cut a chunk short (check report flags).")
        return False
    gen._detect_repetition = detect_repetition
    return True


def _hira_next_to_cjk(text: str) -> bool:
    for i, ch in enumerate(text):
        if _HIRAGANA.match(ch):
            before = text[i - 1] if i else ""
            after = text[i + 1] if i + 1 < len(text) else ""
            if (before and _CJK.match(before)) or (after and _CJK.match(after)):
                return True
    return False


def _japanese_text(text: str) -> bool:
    """Hiragana decides Japanese: a real run or a large share. A Chinese
    explanation around a quoted Japanese phrase ignores the quote; a fully
    quoted or quoted-with-Japanese-particle sentence keeps it."""
    outside = _QUOTED_SPAN.sub("", text)
    if _CJK.search(outside) and not _HIRAGANA.search(outside):
        text = outside  # Chinese prose around a Japanese quote
    hira = len(_HIRAGANA.findall(text))
    cjk = len(_CJK.findall(text))
    if not hira:
        return False
    if _HIRAGANA_RUN.search(text) and hira >= 0.3 * (cjk + hira):
        return True
    if _HIRAGANA_LONG_RUN.search(text) and hira >= 0.2 * (cjk + hira):
        return True
    return hira >= 0.5 * (cjk + hira) and _hira_next_to_cjk(text)


def _chunk_language(text: str, reported: str) -> str:
    """The chunk's language from its own text when the text is decisive.
    Hiragana is Japanese, and a chunk with Latin words but no CJK or kana is
    English even when a language was forced. Kanji-only text keeps the
    recogniser's label: it could be either language."""
    if _japanese_text(text):
        return "Japanese"
    if (not _CJK.search(text) and not KANA.search(text)
            and len(re.findall(r"[A-Za-z][A-Za-z'’-]*", text)) >= 3):
        return "English"  # a short "OK" in Japanese speech must not move the vote
    return reported or "unknown"


def _recognise(session, audio: np.ndarray, chunk: Chunk, language: str | None, context: str) -> ChunkResult:
    res = session.transcribe(slice_audio(audio, chunk), language=language, context=context,
                             return_chunks=True)
    raw = res.text.strip()
    lang = _chunk_language(raw, res.language or "unknown")
    code = lang_code(lang if lang != "unknown" else (language or "English"))
    zh = code != "en"  # loops are collapsed per character
    # The library splits long audio internally; each piece has its own stop
    # reason, and only a piece that stopped on a loop gets its loop collapsed.
    segs = res.chunks or [{"start": 0.0, "end": chunk.duration, "finish_reason": res.finish_reason, "text": raw}]
    pieces = [(float(c.get("start", 0.0)), float(c.get("end", chunk.duration)), c.get("finish_reason"))
              for c in segs]
    looped = False
    texts = []
    for c in segs:
        t = str(c.get("text", "")).strip()
        if c.get("finish_reason") in ("repetition", "length"):
            t, changed = collapse_repeats(t, zh)
            looped |= changed
        texts.append(t)
    text = _join_parts(texts, lang) if looped else raw
    cr = ChunkResult(chunk, lang, text, raw_text=raw)
    if looped:
        cr.flags.append("repeated phrase collapsed (decoder loop); see raw_text")
    for a, b, reason in pieces:
        at = f"{_ts(chunk.start + a)}-{_ts(chunk.start + b)}"
        if reason == "length":
            cr.flags.append(f"decoder used its whole token budget at {at}: text may be cut off or repeated")
        elif reason == "repetition":
            cr.flags.append(f"decoder stopped on a repeated phrase at {at}: text may be cut off")
    if (f := _flag_density(text, chunk.duration, code)):
        cr.flags.append(f)
    if not text and chunk.duration >= 2.0 and chunk.speech_between(chunk.start, chunk.end) >= 1.0:
        cr.flags.append(f"no text recognised for {chunk.duration:.1f}s of detected speech (music or applause?)")
    return cr


def _join_parts(texts: list[str], lang: str) -> str:
    try:
        from mlx_qwen3_asr.transcribe import join_text_parts

        return join_text_parts(texts, lang)
    except (ImportError, TypeError):
        return ("" if unspaced(lang) else " ").join(t for t in texts if t)


def _should_simplify(lang: str, main_lang: str, text: str) -> bool:
    """Traditional -> Simplified only for Chinese text in a non-Japanese
    transcript. Never convert text with kana: a chunk mislabelled Chinese must
    not turn 動く into 动く. Kanji-only text labelled Chinese is inherently
    ambiguous (開発 could be either language); `-l ja` avoids that case."""
    return is_zh(lang) and lang_code(main_lang) != "ja" and not KANA.search(text)


def _align(aligner, audio: np.ndarray, cr: ChunkResult, main_lang: str) -> None:
    if not any(_kept(ch) for ch in cr.text):
        cr.words = []
        return
    lang = cr.language if cr.language not in ("unknown", "") else main_lang
    aligned = aligner.align(slice_audio(audio, cr.chunk), cr.text, lang)
    words = attach_display_text(cr.text, aligned, cr.chunk.start) if aligned else []
    if not words:
        words = even_words(cr.text, cr.chunk.start, cr.chunk.end, lang_code(lang))
        cr.flags.append("aligner returned no timestamps; word timing spread evenly over the chunk")
    for w in words:  # never outside the audio the words came from
        w.start = min(max(w.start, cr.chunk.start), cr.chunk.end)
        w.end = min(max(w.end, w.start), cr.chunk.end)
    words[0].chunk_start = True
    cr.words = words
    if _should_simplify(lang, main_lang, cr.text):
        _to_simplified(cr)


# The recogniser can still end a chunk early (a phrase said 4+ times, or a
# model quirk). A chunk whose last word ends this long before the chunk does,
# with VAD speech in that gap, is recognised again from the start of the
# sentence it stopped in, and the overlapping words are replaced.
TAIL_GAP_SEC = 2.0
TAIL_MIN_SPEECH_SEC = 1.0
TAIL_BACKOFF_SEC = 8.0
TAIL_ROUNDS = 3


def untranscribed_tail(cr: ChunkResult, min_gap: float = TAIL_GAP_SEC,
                       min_speech: float = TAIL_MIN_SPEECH_SEC) -> float | None:
    """Where untranscribed speech starts after the last aligned word, or None.
    Chunks with no text at all are left alone: that is usually music or noise,
    and retrying invites hallucination."""
    if not cr.words:
        return None
    last = cr.words[-1].end
    if cr.chunk.end - last <= min_gap or cr.chunk.speech_between(last, cr.chunk.end) < min_speech:
        return None
    return last


def _ends_sentence(text: str, next_text: str = "") -> bool:
    t = text.rstrip()
    while t and t[-1] in _CLOSERS:
        t = t[:-1]
    if re.fullmatch(r"(?:Mr|Mrs|Ms|Dr|St)\.", t, re.I):
        return False  # "Dr. Smith"
    if re.fullmatch(r"(?:No|Fig|Vol)\.", t, re.I) and next_text[:1].isdigit():
        return False  # "No. 5"; "No." alone is an answer
    return t[-1:] in _SENT_END


def retry_from(words: list[Word], backoff: float = TAIL_BACKOFF_SEC) -> int:
    """Index of the word a retry starts at: the start of the sentence the
    recogniser stopped in (so it has context and the seam is a sentence
    boundary), at most `backoff` seconds back. The last word is always redone,
    since it may be cut ("Got" for "Got to give me a draw")."""
    k = len(words) - 1
    while (k > 0 and not _ends_sentence(words[k - 1].text, words[k].text)
           and words[-1].end - words[k - 1].start <= backoff):
        k -= 1
    return k


def _norm_words(words: list[Word]) -> list[str]:
    return [k for w in words if (k := _key(w.text))]


def merge_retry(parent: ChunkResult, k: int, retry: ChunkResult, min_progress: float = 1.0) -> str | None:
    """Replace parent.words[k:] with the retry's words. Returns why the retry was
    rejected, or None if merged: it must reach further than the first pass and
    agree with the words it re-heard (else it is probably hallucinating)."""
    if not retry.words:
        return "the retry recognised nothing"
    old_end = parent.words[-1].end
    if retry.words[-1].end < old_end + min_progress:
        return "the retry got no further"
    old = _norm_words(parent.words[k:])
    new = _norm_words([w for w in retry.words if w.start < old_end])
    if old and SequenceMatcher(None, old, new[:len(old) + 2]).ratio() < 0.5:
        return "the retry disagrees with the first pass on the overlap"
    retry.words[0].space_before = parent.words[k].space_before
    retry.words[0].chunk_start = parent.words[k].chunk_start
    parent.words = parent.words[:k] + retry.words
    parent.text = _join_words(parent.words)
    parent.flags += [f for f in retry.flags if f not in parent.flags]
    return None


def _join_words(words: list[Word]) -> str:
    out = ""
    for w in words:
        out += (" " if out and w.space_before else "") + w.text
    return out


def _speech_seconds(chunk: Chunk) -> float:
    """VAD speech inside a chunk, not its wall-clock span: a 20 s chunk with one
    second of speech must not outvote 3 s of real Japanese."""
    return sum(max(0.0, e - s) for s, e in chunk.speech) or chunk.duration


def _language_votes(results: list[ChunkResult]) -> Counter[str]:
    votes: Counter[str] = Counter()
    for cr in results:
        if cr.text:
            votes[cr.language] += _speech_seconds(cr.chunk)
    return votes


def _pick_main_language(voted: str, results: list[ChunkResult]) -> str:
    """The language most of the speech is in, with a kana safety net: if the
    vote says Chinese but the transcript is meaningfully written with kana, it
    is Japanese (Chinese never uses hiragana)."""
    if is_zh(voted):
        # Join with a newline so a hiragana run cannot be manufactured across
        # two chunks that each end/start with a quoted の.
        text = "\n".join(cr.text for cr in results)
        if _japanese_text(text):
            return "Japanese"
    return voted


def transcribe_chunks(
    audio: np.ndarray,
    chunks: list[Chunk],
    *,
    language: str | None = None,
    context: str = "",
    asr_model: str = DEFAULT_ASR_MODEL,
    aligner_model: str = DEFAULT_ALIGNER_MODEL,
    log=print,
) -> Transcript:
    install_repetition_guard(log)

    log(f"Loading ASR model {asr_model} ...")

    def recognise_all(session) -> list[ChunkResult]:
        out = []
        for i, chunk in enumerate(chunks):
            cr = _recognise(session, audio, chunk, language, context)
            out.append(cr)
            log(f"  [{i + 1}/{len(chunks)}] {_ts(chunk.start)} {cr.language}: {cr.text[:70]}")
        return out

    results = _using(asr_model, "asr", recognise_all)

    # Majority language by speech duration decides the output branch.
    votes = _language_votes(results)
    voted = votes.most_common(1)[0][0] if votes else "English"
    main_lang = language or _pick_main_language(voted, results)
    if language is None and main_lang != voted:
        log(f"  note: language vote was {voted}, but the transcript contains kana; "
            f"treating it as {main_lang}")
        first = next((cr for cr in results if cr.text), None)
        if first:
            first.flags.append(f"language vote was {voted} but the transcript contains kana; "
                               f"treated as {main_lang} — check the output language")
    total = sum(votes.values()) or 1.0
    for lang, dur in votes.items():
        if lang != main_lang and dur / total > 0.2:
            log(f"  note: {lang} makes up {dur / total:.0%} of speech (mixed-language video)")

    log(f"Loading forced aligner {aligner_model} ...")
    _using(aligner_model, "aligner", lambda aligner: [_align(aligner, audio, cr, main_lang) for cr in results])

    _recover_tails(audio, results, language, main_lang, context, asr_model, aligner_model, log)
    return Transcript(main_lang, results)


def _recover_tails(audio, results, language, main_lang, context, asr_model, aligner_model, log) -> None:
    """Re-recognise speech the recogniser skipped at the end of a chunk. Only one
    model fits next to the translator later, so each round loads the recogniser
    and then the aligner; rounds are rare and short."""
    pending = list(results)
    for _ in range(TAIL_ROUNDS):
        todo = []
        for cr in pending:
            if untranscribed_tail(cr) is not None:
                k = retry_from(cr.words)
                todo.append((cr, k, Chunk(cr.words[k].start, cr.chunk.end,
                                          [(max(s, cr.words[k].start), e) for s, e in cr.chunk.speech
                                           if e > cr.words[k].start])))
        if not todo:
            return
        log(f"  {len(todo)} chunk(s) ended early; re-recognising from the last sentence start ...")
        def lang_of(cr):
            return language or (cr.language if cr.language not in ("unknown", "") else main_lang)

        retries = _using(asr_model, "asr", lambda session: [
            (cr, k, _recognise(session, audio, window, lang_of(cr), context)) for cr, k, window in todo])
        _using(aligner_model, "aligner",
               lambda aligner: [_align(aligner, audio, retry, main_lang) for _, _, retry in retries])
        pending = []
        for cr, k, retry in retries:
            gap = cr.chunk.end - cr.words[-1].end
            why = merge_retry(cr, k, retry)
            if why:
                cr.flags.append(f"speech after {_ts(cr.words[-1].end)} ({gap:.1f}s) has no subtitles: "
                                f"the recogniser stopped early and {why}; check by ear")
                log(f"    {_ts(retry.chunk.start)}: not merged ({why})")
            else:
                cr.flags.append(f"recogniser stopped {gap:.1f}s early; re-recognised from "
                                f"{_ts(retry.chunk.start)}, check this passage")
                log(f"    {_ts(retry.chunk.start)}-{_ts(retry.chunk.end)}: {retry.text[:70]}")
                pending.append(cr)
    for cr in pending:
        if (start := untranscribed_tail(cr)) is not None:
            cr.flags.append(f"speech after {_ts(start)} ({cr.chunk.end - start:.1f}s) has no subtitles: "
                            f"still missing after {TAIL_ROUNDS} retries; check by ear")


def _using(model_id: str, kind: str, work):
    """Load a recogniser or aligner, run work(model) and always free it, even on
    an exception, so the next model (or the translator) has the memory. The
    model is only ever referenced inside `work`'s frame, which has ended by the
    time it is freed; a `with ... as model:` would keep it alive in the caller."""
    import mlx.core as mx
    from mlx_qwen3_asr import ForcedAligner, Session

    model = (Session if kind == "asr" else ForcedAligner)(model_id, dtype=mx.bfloat16)
    try:
        return work(model)
    finally:
        del model
        _free_asr_models()


def _free_asr_models() -> None:
    """Really release the ASR/aligner weights. mlx-qwen3-asr keeps loaded models
    in a process-wide LRU cache, so `del session` alone frees nothing and the
    35B translator can then run out of GPU memory."""
    import mlx.core as mx

    try:
        from mlx_qwen3_asr.load_models import _ModelHolder

        _ModelHolder.clear()
    except (ImportError, AttributeError):  # private API; tolerate upstream changes
        pass
    gc.collect()
    mx.clear_cache()


def _to_simplified(cr: ChunkResult) -> None:
    """Traditional -> Simplified on the whole chunk, so phrase-dependent
    characters convert in context (乾隆 stays 乾隆; per character it becomes 干隆),
    then map the result back onto the words by length."""
    from opencc import OpenCC

    cc = OpenCC("t2s")
    cr.text = cc.convert(cr.text)
    joined = "".join(w.text for w in cr.words)
    conv = cc.convert(joined)
    if len(conv) == len(joined):
        pos = 0
        for w in cr.words:
            w.text, pos = conv[pos:pos + len(w.text)], pos + len(w.text)
    else:  # conversion changed lengths; fall back to word by word
        for w in cr.words:
            w.text = cc.convert(w.text)


def _ts(sec: float) -> str:
    m, s = divmod(int(sec), 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"

