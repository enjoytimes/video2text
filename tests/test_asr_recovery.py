"""Recognition robustness: repetition guard, stop reasons, alignment fallback, tail recovery."""
from types import SimpleNamespace as N

import numpy as np
import pytest

from video2text import asr
from video2text.asr import (ChunkResult, Word, attach_display_text, collapse_repeats, detect_repetition,
                            even_words, merge_retry, retry_from, untranscribed_tail)
from video2text.audio import Chunk


def test_phrase_said_twice_does_not_stop_decoding():
    phrase = list(range(100, 108))  # "You got to pay me back." ~8 tokens
    assert not detect_repetition(list(range(30)) + phrase * 2)
    assert not detect_repetition(list(range(30)) + phrase * 3)
    assert detect_repetition(list(range(30)) + phrase * 4)
    assert detect_repetition([7] * 20)  # single-token runs: library threshold kept


def test_guard_replaces_library_detector_once():
    gen = pytest.importorskip("mlx_qwen3_asr.generate")
    assert asr.install_repetition_guard(log=lambda m: None)
    assert gen._detect_repetition is detect_repetition
    assert asr.install_repetition_guard(log=lambda m: None)  # idempotent


def test_guard_refuses_unknown_detector(monkeypatch):
    gen = pytest.importorskip("mlx_qwen3_asr.generate")
    monkeypatch.setattr(gen, "_detect_repetition", lambda ids: False)
    msgs = []
    assert not asr.install_repetition_guard(log=msgs.append)
    assert "changed" in msgs[0]


class _Session:
    """reasons: (start, end, finish_reason[, text]) per internal segment."""

    def __init__(self, text, reasons):
        self.text, self.reasons = text, reasons

    def transcribe(self, clip, **kw):
        assert kw["return_chunks"]
        chunks = [{"start": r[0], "end": r[1], "finish_reason": r[2],
                   "text": r[3] if len(r) > 3 else (self.text if i == 0 else "")}
                  for i, r in enumerate(self.reasons)]
        return N(text=self.text, language="English", chunks=chunks, finish_reason="mixed", truncated=False)


def _audio(sec=60):
    return np.zeros(int(sec * 16000), dtype=np.float32)


def test_stop_reasons_are_flagged_per_internal_segment():
    s = _Session("a b c", [(0.0, 20.0, "eos"), (20.0, 39.0, "repetition")])
    cr = asr._recognise(s, _audio(), Chunk(100.0, 139.0, [(100.0, 139.0)]), None, "")
    assert cr.flags == ["decoder stopped on a repeated phrase at 00:02:00-00:02:19: text may be cut off"]


def test_loops_collapse_only_when_the_decoder_suspected_one():
    loop = "pay me back " * 5 + "okay"
    eos = asr._recognise(_Session(loop, [(0, 10, "eos")]), _audio(), Chunk(0, 10), None, "")
    assert eos.text == loop.strip() and not eos.flags
    rep = asr._recognise(_Session(loop, [(0, 10, "repetition")]), _audio(), Chunk(0, 10), None, "")
    assert rep.text == "pay me back okay" and rep.raw_text == loop.strip()


def test_only_the_looping_segment_is_collapsed():
    real = "say it again " * 4 + "and again."
    loop = "loop " * 10 + "end"
    s = _Session(real + " " + loop, [(0, 20, "eos", real), (20, 39, "length", loop)])
    cr = asr._recognise(s, _audio(), Chunk(0, 39), None, "")
    assert cr.text.startswith(real.strip()) and cr.text.endswith("loop end")


def test_collapse_ignores_case_and_punctuation_and_long_phrases():
    t = "You got to pay me back. " * 3 + "you got to pay me back, and that's it."
    assert collapse_repeats(t.strip(), False)[0] == "You got to pay me back. and that's it."
    nine = "one two three four five six seven eight nine "
    assert collapse_repeats((nine * 4 + "end").strip(), False) == (nine.strip() + " end", True)


def test_alignment_resyncs_after_an_odd_token_and_keeps_leftover_words():
    al = [N(text=t, start_time=i, end_time=i + 0.5) for i, t in enumerate(["hello", "X", "world"])]
    assert [w.text for w in attach_display_text("hello world", al, 0)] == ["hello", "X", "world"]
    al = [N(text="Thanks", start_time=0, end_time=0.5)]
    ws = attach_display_text("Thanks for watching.", al, 0)
    assert [w.text for w in ws] == ["Thanks", "for watching."] and ws[1].space_before


def test_empty_alignment_falls_back_to_even_timing():
    cr = ChunkResult(Chunk(10.0, 14.0), "English", "Thanks for watching.")
    asr._align(N(align=lambda *a: []), _audio(), cr, "English")
    assert [w.text for w in cr.words] == ["Thanks", "for", "watching."]
    # spread at a speaking rate, not over the whole chunk, so a cut-off tail stays visible
    assert cr.words[0].start == 10.0 and abs(cr.words[-1].end - (10 + 3 / 2.7)) < 1e-6 and cr.words[0].chunk_start
    assert asr.untranscribed_tail(cr) is not None
    assert "aligner returned no timestamps" in cr.flags[0]
    assert [w.text for w in even_words("你好，世界。", 0, 1, "zh")] == ["你", "好，", "世", "界。"]


def test_simplified_conversion_keeps_phrase_context():
    cr = ChunkResult(Chunk(0, 2), "Chinese", "乾隆皇帝。",
                     [Word("乾", 0, .2), Word("隆", .2, .4), Word("皇", .4, .6), Word("帝。", .6, .8)])
    asr._to_simplified(cr)
    assert "".join(w.text for w in cr.words) == "乾隆皇帝。"


def _cr(words, end, speech=None):
    ws = [Word(t, s, e, True) for t, s, e in words]
    return ChunkResult(Chunk(0.0, end, speech if speech is not None else [(0.0, end)]), "English",
                       " ".join(t for t, _, _ in words), ws)


def test_tail_needs_vad_speech_after_the_last_word():
    assert untranscribed_tail(_cr([("Hi.", 0, 1)], 10)) == 1
    assert untranscribed_tail(_cr([("Hi.", 0, 1)], 2.5)) is None  # short pause
    assert untranscribed_tail(_cr([("Hi.", 0, 1)], 10, speech=[(0, 1.2)])) is None  # only silence
    assert untranscribed_tail(ChunkResult(Chunk(0, 10), "English", "")) is None  # music


def test_retry_starts_at_the_sentence_the_recogniser_stopped_in():
    words = [Word(t, i, i + 0.8) for i, t in enumerate("It's impossible. And if I can't see".split())]
    assert words[retry_from(words)].text == "And"


def test_merge_replaces_the_overlap_instead_of_gluing():
    parent = _cr([("It's", 0, .5), ("impossible.", .5, 1), ("If", 1, 1.3), ("I", 1.3, 1.4),
                  ("can't", 1.4, 1.7), ("see", 1.7, 2)], 10)
    retry = _cr([("If", 1, 1.3), ("I", 1.3, 1.4), ("can't", 1.4, 1.7), ("see", 1.7, 2), ("the", 2, 2.2),
                 ("ball.", 2.2, 3)], 10)
    assert merge_retry(parent, 2, retry) is None
    assert parent.text == "It's impossible. If I can't see the ball."


def test_one_word_overlap_still_has_to_agree():
    parent = _cr([("No.", 0, 1)], 10)
    retry = _cr([("Yes.", 0, 1), ("Buy", 1, 2), ("now.", 2, 4)], 10)
    assert "disagrees" in merge_retry(parent, 0, retry) and parent.text == "No."


def test_merge_rejects_no_progress_and_disagreement():
    parent = _cr([("Hello.", 0, 0)], 10)
    assert merge_retry(parent, 0, _cr([("Hello.", 0, 0)], 10)) == "the retry got no further"
    parent = _cr([("We", 0, .5), ("sell", .5, 1), ("houses", 1, 1.5)], 10)
    other = _cr([("She's", 0, .5), ("fifteen", .5, 1), ("years", 1, 1.5), ("old.", 1.5, 5)], 10)
    assert "disagrees" in merge_retry(parent, 0, other)


def test_recovery_flags_unrecovered_speech_and_never_duplicates(monkeypatch):
    monkeypatch.setattr(asr, "_using", lambda model_id, kind, work: work(None))
    calls = []

    def fake_recognise(session, audio, chunk, language, context):
        calls.append(language)
        return _cr([("Hello.", chunk.start, chunk.start)], chunk.end)

    monkeypatch.setattr(asr, "_recognise", fake_recognise)
    monkeypatch.setattr(asr, "_align", lambda *a: None)
    cr = _cr([("Hello.", 0, 0)], 10)
    cr.language = "Chinese"
    results = [cr]
    asr._recover_tails(_audio(), results, None, "English", "", "m", "a", log=lambda m: None)
    assert len(results) == 1 and cr.text == "Hello."
    assert calls == ["Chinese"]  # the chunk's own language, not the video's majority
    assert "has no subtitles" in cr.flags[-1]
