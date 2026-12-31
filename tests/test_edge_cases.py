"""Edge cases found in review: timing, numbers, SRT parsing, translation checks, output files."""
import json
from pathlib import Path

import pytest

from video2text.asr import Word
from video2text.itn import normalise_numbers
from video2text.segment import Cue, build_cues
from video2text.srt import dedupe_rolling, detect_language, looks_rolling, read_srt
from video2text.translate import Translator, _valid, _valid_item, clean_zh, glossary_terms
from video2text.writers import write_bilingual_srt, write_md, write_srt


def _words(text, step=0.4, **at):
    return [Word(t, i * step, i * step + 0.3, True) for i, t in enumerate(text.split())]


def _itn(ws):
    return " ".join(w.text for w in normalise_numbers(ws))


# --- cues ---------------------------------------------------------------

def test_no_as_an_answer_ends_a_sentence():
    assert [c.text for c in build_cues(_words("Are you coming? No. I left."), "en")] == \
        ["Are you coming?", "No.", "I left."]
    assert [c.text for c in build_cues(_words("Look at No. 5 here."), "en")] == ["Look at No. 5 here."]


def test_last_cue_never_runs_past_the_audio():
    cues = build_cues([Word("Thanks.", 9.8, 10.0, True)], "en", duration=10.0)
    assert cues[-1].end <= 10.0


def test_cues_never_overlap_or_vanish():
    ws = [Word("One.", 0, 1, True), Word("Two.", 0.9, 0.9, True), Word("Three.", 0.9, 2, True)]
    cues = build_cues(ws, "en", duration=3)
    for a, b in zip(cues, cues[1:]):
        assert a.end <= b.start
    assert all(c.end - c.start >= 0.05 for c in cues)
    assert "Two." in " ".join(c.text for c in cues)  # merged, not dropped


# --- numbers --------------------------------------------------------------

def test_numbers_do_not_merge_across_pauses_speakers_or_chunks():
    ws = [Word("twenty", 0, 1, True), Word("five.", 12, 13, True)]
    assert _itn(ws) == "20 five."
    ws = [Word("twenty", 0, 1, True), Word("five.", 1.1, 1.5, True, break_before=True)]
    assert _itn(ws) == "20 five."
    ws = [Word("twenty", 0, 1, True), Word("five.", 1.1, 1.5, True, chunk_start=True)]
    assert _itn(ws) == "20 five."


def test_ranges_and_ordinals_stay_words():
    assert _itn(_words("seventeen twenty minutes")) == "seventeen twenty minutes"
    assert _itn(_words("the twenty first century")) == "the twenty first century"
    assert _itn(_words("in nineteen twenty-one we")) == "in 1921 we"


# --- SRT input ------------------------------------------------------------

def test_numeric_cue_survives_a_file_without_numbering(tmp_path):
    p = tmp_path / "a.srt"
    p.write_text("00:00:01,000 --> 00:00:02,000\nThe year\n1801\n"
                 "00:00:03,000 --> 00:00:04,000\n1801\n00:00:05,000 --> 00:00:06,000\nend\n")
    assert [c.text for c in read_srt(p)] == ["The year 1801", "1801", "end"]


def test_far_apart_repeats_are_not_rollups():
    cues = [Cue(1, 0, 1, "No!"), Cue(2, 10, 11, "No!"), Cue(3, 20, 21, "No!")]
    assert not looks_rolling(cues, "en")
    assert len(dedupe_rolling(cues, "en")[0]) == 3


def test_bilingual_file_is_not_guessed_but_mixed_chinese_is_fine():
    with pytest.raises(ValueError, match="bilingual"):
        detect_language([Cue(1, 0, 1, "你好世界我们开始吧。Hello world, we start."),
                         Cue(2, 1, 2, "今天天气很好。The weather is nice today.")])
    zh = [Cue(i, i, i + 1, "我们用 Kubernetes 和 etcd 部署 API 服务") for i in range(5)]
    assert detect_language(zh) == "zh"


# --- translation checks ------------------------------------------------------

def test_translation_must_be_real_chinese():
    assert not _valid("Go to it.", "。")
    assert not _valid("100", "。")
    assert not _valid("We are ready.", "We are ready.")  # ordinary English, not a name
    assert _valid("Kanye.", "Kanye。")
    assert not _valid("We will ship it tomorrow morning.", "We will ship it tomorrow morning. 好")
    assert not _valid("It costs 100 dollars.", "它很贵。")  # the number vanished
    assert _valid("It costs 100 dollars.", "它要一百美元。")


def test_echo_cannot_flip_a_negation_or_number():
    zh = "我们不应该卖掉它。"
    assert _valid_item("We should not sell it.", {"en": "We should not sell it", "zh": zh})
    assert not _valid_item("We should not sell it.", {"en": "We should sell it.", "zh": zh})
    assert not _valid_item("It costs 100 dollars.", {"en": "It costs 900 dollars.", "zh": "它要100美元。"})


def test_model_line_breaks_never_reach_the_subtitle():
    assert clean_zh("你好。\n\n我们开始。") == "你好。我们开始。"
    assert clean_zh("Stearns\nLending 是") == "Stearns Lending 是"


def test_glossary_terms_match_whole_words():
    assert glossary_terms({"terms": [{"en": "AI", "zh": "人工智能"}]}, "i said no thanks.", {}) == {}
    assert glossary_terms({"terms": [{"en": "AI", "zh": "人工智能"}]}, "AI is here.", {}) == {"AI": "人工智能"}


def test_neighbour_swap_is_caught():
    from video2text.translate import _echoes_other
    src = {"1": "This is the first part of the story.", "2": "This is the second part of the story."}
    assert _echoes_other("1", {"en": src["2"], "zh": "这是故事的第二部分。"}, src)
    assert not _echoes_other("1", {"en": src["1"], "zh": "这是故事的第一部分。"}, src)
    assert not _valid("We will ship.", "We will ship. 好")


def test_malformed_glossary_is_skipped_not_fatal():
    assert glossary_terms({"terms": None}, "text", {}) == {}
    assert glossary_terms({"terms": 1}, "text", {}) == {}
    assert glossary_terms({"terms": [{"en": "Kanye", "zh": "坎耶"}, {"en": "Mars", "zh": "火星"},
                                     {"en": 3, "zh": "三"}, {"en": "x", "zh": " "}]},
                          "he works for Kanye", {}) == {"Kanye": "坎耶"}


def test_chinese_speech_is_not_sent_to_the_translator():
    t = Translator.__new__(Translator)
    t.failed, t.log = [], lambda m: None
    t.chat = lambda *a, **k: pytest.fail("translator called")
    cues = [Cue(1, 0, 1, "我们开始吧。")]
    t.translate(cues, {})
    assert cues[0].translation == "我们开始吧。"


def test_failed_cue_is_not_shortened():
    t = Translator.__new__(Translator)
    t.log = lambda m: None
    long = "This is a very long English sentence that the translator could not handle at all, really."
    t._translate_batch = lambda batch, *a, **k: {str(c.index): c.text for c in batch}
    t.failed = [1]
    t._shorten = lambda c: pytest.fail("shortened a failed cue")
    t.translate([Cue(1, 0, 1, long)], {})


# --- output files -------------------------------------------------------------

def test_srt_never_contains_a_blank_line_inside_a_cue(tmp_path):
    p = tmp_path / "x.srt"
    write_srt(p, [Cue(1, 0, 2, "Hi.", "你好。\n\n我们开始。"), Cue(2, 3, 4, "Bye.", "  ")], "zh", translated=True)
    blocks = p.read_text().strip().split("\n\n")
    assert len(blocks) == 1 and "你好。我们开始。" in blocks[0]


def test_bilingual_srt_writes_chinese_speech_once(tmp_path):
    p = tmp_path / "x.en-zh.srt"
    write_bilingual_srt(p, [Cue(1, 0, 1, "我们开始。", "我们开始。")])
    assert p.read_text().count("我们开始") == 1


def test_chinese_markdown_keeps_spaces_between_english_words(tmp_path):
    p = tmp_path / "x.md"
    c = [Cue(1, 0, 1, "a", "这是 an English"), Cue(2, 1, 2, "b", "sentence continues.")]
    write_md(p, "t", "m", [c], "zh", translated=True)
    assert "an English sentence continues." in p.read_text()


# --- second review round -------------------------------------------------------

def test_srt_numbering_may_start_anywhere_and_unnumbered_bodies_keep_digits(tmp_path):
    p = tmp_path / "a.srt"
    p.write_text("10\n00:00:01,000 --> 00:00:02,000\nFirst.\n\n11\n00:00:03,000 --> 00:00:04,000\nSecond.\n")
    assert [c.text for c in read_srt(p)] == ["First.", "Second."]
    p.write_text("00:00:01,000 --> 00:00:02,000\nCount\n2\n00:00:03,000 --> 00:00:04,000\nnext\n")
    assert [c.text for c in read_srt(p)] == ["Count 2", "next"]


def test_whole_cue_repeats_need_to_touch_to_be_rollups():
    cues = [Cue(1, 0, 1, "No!"), Cue(2, 1.2, 2, "No!"), Cue(3, 2.2, 3, "No!")]
    assert len(dedupe_rolling(cues, "en")[0]) == 3


def test_flash_cue_is_retimed_not_moved_across_silence():
    from video2text.segment import merge_flash_cues
    out = merge_flash_cues([Cue(1, 0, 1, "Old."), Cue(2, 10, 10, "New.")])
    assert [c.text for c in out] == ["Old.", "New."] and out[1].end - out[1].start >= 0.05 and out[1].start > 1


def test_a_stretched_single_word_is_capped():
    assert build_cues([Word("Hmm.", 0, 10, True)], "en", 12)[0].end == 7.0


def test_year_needs_context():
    assert _itn(_words("seventeen twenty tons")) == "seventeen twenty tons"
    assert _itn(_words("we shipped seventeen twenty tons")) == "we shipped seventeen twenty tons"
    assert _itn(_words("Nineteen twenty-one was big.")) == "1921 was big."


def test_second_round_translation_checks():
    from video2text.translate import _unwrap_reply, is_chinese
    assert _valid("I use Rust, Python, Django and Docker.", "我用 Rust、Python、Django 和 Docker。")
    assert not _valid_item("Give the patient drug A.", {"en": "Give the patient drug B.", "zh": "给病人服用药物A。"})
    assert _valid_item("Okay, we should not sell it.", {"en": "we should not sell it", "zh": "我们不应该卖。"})
    assert _unwrap_reply('{"zh": "你好。"}') == "你好。" and _unwrap_reply("Translation: 你好") == "你好"
    assert not is_chinese("请不要按这个按钮。 It will explode.")
    assert is_chinese("我们用 Kubernetes 部署")


def test_a_number_only_translation_is_valid():
    assert _valid("40 percent.", "40%。")
    assert not _valid("40 percent.", "50%。")
    assert not _valid("Go to it.", "!!!")


def test_untranslated_cue_keeps_both_lines_in_bilingual_srt(tmp_path):
    p = tmp_path / "x.en-zh.srt"
    write_bilingual_srt(p, [Cue(1, 0, 1, "40 percent.", "40 percent.")])
    assert p.read_text().count("40 percent.") == 2
