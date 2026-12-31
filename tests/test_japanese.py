"""Japanese speech: only bilingual ja-zh files, Japanese reading limits, and no
Japanese passed off as Chinese."""
import json

import pytest

from video2text import pipeline
from video2text.asr import (ChunkResult, Transcript, Word, _chunk_language, _pick_main_language,
                            _should_simplify)
from video2text.audio import Chunk
from video2text.segment import LINE_LIMIT, Cue, build_cues, wrap
from video2text.srt import detect_language, srt_stem
from video2text.translate import (Translator, _valid, _valid_item, clean_zh, glossary_terms,
                                  is_chinese)
from video2text.writers import write_bilingual_md, write_bilingual_srt, paragraphs

from test_pipeline_files import FakeTranslator, _fake_media


def _japanese():
    toks = ["宮本", "茂", "さん", "が", "文化", "勲章", "を", "受章", "しました。"]
    words = [Word(t, 1 + i * 0.3, 1.25 + i * 0.3) for i, t in enumerate(toks)]
    words[0].chunk_start = True
    text = "".join(toks)
    return Transcript("Japanese", [ChunkResult(Chunk(0, 10), "Japanese", text, words)])


def test_japanese_video_writes_only_bilingual_files(tmp_path, monkeypatch):
    _fake_media(monkeypatch, _japanese())
    monkeypatch.setattr(pipeline, "Translator", FakeTranslator)
    FakeTranslator.fail = False
    video = tmp_path / "news.mp4"
    video.write_bytes(b"x")
    files = pipeline.transcribe_video(video, log=lambda m: None)
    assert FakeTranslator.src == "ja"
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "news.ja-zh.md", "news.ja-zh.srt", "news.mp4", "news.report.json"]
    srt = files["ja-zh.srt"].read_text()
    assert srt.index("你好。") < srt.index("宮本茂さん")  # Chinese above Japanese
    md = files["ja-zh.md"].read_text()
    assert "宮本茂さんが文化勲章を受章しました。" in md and "你好。" in md
    report = json.loads(files["report"].read_text())
    assert report["status"] == "complete" and report["src"] == "ja" and "pending_cues" not in report
    assert report["outputs"] == ["report.json", "ja-zh.srt", "ja-zh.md"]


def test_japanese_translation_failure_resumes_without_recognising(tmp_path, monkeypatch):
    _fake_media(monkeypatch, _japanese())
    monkeypatch.setattr(pipeline, "Translator", FakeTranslator)
    video = tmp_path / "news.mp4"
    video.write_bytes(b"x")
    FakeTranslator.fail = True
    with pytest.raises(RuntimeError, match="Japanese captions are saved"):
        pipeline.transcribe_video(video, log=lambda m: None)
    report = json.loads((tmp_path / "news.report.json").read_text())
    assert report["status"] == "recognised" and report["pending_cues"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["news.mp4", "news.report.json"]

    FakeTranslator.fail = False
    monkeypatch.setattr(pipeline, "transcribe_chunks", lambda *a, **k: pytest.fail("recognised again"))
    files = pipeline.transcribe_video(video, log=lambda m: None)
    assert "宮本茂さん" in files["ja-zh.srt"].read_text()
    assert json.loads(files["report"].read_text())["status"] == "complete"


def test_japanese_srt_input_gets_bilingual_files_only(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "Translator", FakeTranslator)
    FakeTranslator.fail = False
    src = tmp_path / "news.ja.srt"
    src.write_text("1\n00:00:01,000 --> 00:00:03,000\nゲームの発展を支えました。\n", encoding="utf-8")
    files = pipeline.translate_srt(src, log=lambda m: None)
    assert sorted(files) == ["ja-zh.md", "ja-zh.srt", "report"]
    assert srt_stem(src) == "news"
    with pytest.raises(ValueError, match="bilingual"):
        pipeline.translate_srt(files["ja-zh.srt"], log=lambda m: None)


def test_language_detection_tells_japanese_from_chinese():
    assert detect_language([Cue(1, 0, 1, "任天堂の宮本茂さんが文化勲章を受章しました。")]) == "ja"
    assert detect_language([Cue(1, 0, 1, "任天堂的宫本茂获得了文化勋章。")]) == "zh"
    assert detect_language([Cue(1, 0, 1, "Miyamoto received the Order of Culture.")]) == "en"


def test_japanese_cues_and_lines_follow_japanese_limits():
    toks = ["ゲーム", "黎明", "期", "から", "発展", "を", "支え", "た", "任天堂", "の", "宮本", "茂", "さん", "が",
            "文化", "勲章", "を", "受章", "し", "まし", "た。"]
    ws = [Word(t, i * 0.25, i * 0.25 + 0.2) for i, t in enumerate(toks)]
    cues = build_cues(ws, "ja")
    assert "".join(c.text for c in cues) == "".join(toks)
    for c in cues:
        lines = wrap(c.text, "ja").split("\n")
        assert len(lines) <= 2 and all(len(l) <= LINE_LIMIT["ja"] for l in lines)
    # A line breaks where a phrase ends in kana and the next starts with kanji.
    assert wrap("ゲーム黎明期から発展を支えた任天堂", "ja") == "ゲーム黎明期から\n発展を支えた任天堂"


def test_japanese_left_in_the_chinese_track_is_not_a_translation():
    assert not _valid("発展を支えました。", "発展を支えました。", "ja")
    assert not _valid("発展を支えました。", "支持了发展ました。", "ja")
    assert _valid("文化勲章", "文化勲章", "ja")  # all kanji: reads the same in Chinese
    assert _valid("宮本茂さん", "宫本茂先生", "ja")
    assert _valid("サッカー・ワールドカップ", "足球世界杯", "ja")
    assert _valid("ルーカス・ジョージ", "卢卡斯・乔治", "ja")  # the dot in names is not Japanese


def test_japanese_echo_is_checked_character_by_character():
    src = "宮本茂さんが受章しました。"
    assert _valid_item(src, {"ja": "宮本茂さんが受章しました", "zh": "宫本茂获得了勋章。"}, "ja")
    assert not _valid_item(src, {"ja": "宮本茂さんが受章しませんでした", "zh": "宫本茂没有获得勋章。"}, "ja")
    assert not _valid_item(src, {"ja": "任天堂の新作です", "zh": "这是任天堂的新作。"}, "ja")


def test_kanji_only_japanese_is_still_translated():
    t = Translator.__new__(Translator)
    t.src, t.name, t.failed, t.log = "ja", "Japanese", [], lambda m: None
    sent = []
    t._translate_batch = lambda batch, *a, **k: sent.extend(batch) or {str(c.index): "文化勋章" for c in batch}
    t.translate([Cue(1, 0, 1, "文化勲章")], {})
    assert [c.text for c in sent] == ["文化勲章"]


def test_bilingual_files_keep_a_failed_japanese_cue_visible(tmp_path):
    cues = [Cue(1, 0, 2, "文化勲章", "文化勲章"), Cue(2, 3, 4, "受章しました。", "受章しました。")]
    srt = tmp_path / "x.ja-zh.srt"
    write_bilingual_srt(srt, cues, "ja")
    blocks = srt.read_text().strip().split("\n\n")
    # Two lines even when the text reads the same, so the untranslated Chinese
    # slot can be fixed without touching the Japanese one.
    assert blocks[0].splitlines()[2:] == ["文化勲章", "文化勲章"]
    assert blocks[1].splitlines()[2:] == ["受章しました。", "受章しました。"]  # untranslated: both
    md = tmp_path / "x.ja-zh.md"
    write_bilingual_md(md, "x", "meta", paragraphs(cues, "ja"), "ja")
    assert "文化勲章受章しました。" in md.read_text()  # Japanese joined without spaces


def test_japanese_lines_never_split_a_prefix_from_its_word():
    assert wrap("よろしければ構造にご使用ください。", "ja") == "よろしければ構造に\nご使用ください。"
    toks = ["今日", "は", "京都", "まで", "お", "越し", "いただい", "て", "ありがとう", "ござい", "ます", "。"]
    cues = build_cues([Word(t, i * 0.3, i * 0.3 + 0.25) for i, t in enumerate(toks)], "ja")
    for c in cues:
        assert wrap(c.text, "ja").count("\n") < 2
    assert not any(c.text.endswith("お") for c in cues)


# --- regression tests ---

def test_older_reports_without_a_japanese_branch_are_not_resumed():
    assert pipeline.RECOGNITION_VERSION >= 3


def test_japanese_copied_or_turned_into_english_is_not_a_translation():
    assert not _valid("買う", "買う", "ja")  # one kana is enough
    assert not _valid("ありがとう。", "Thank you.", "ja")
    assert _valid("スイッチ", "Switch", "ja")  # a name may stay in Latin letters
    assert _valid("２０１９年", "2019", "ja")


def test_japanese_echo_must_be_exact():
    assert not _valid_item("使用不可です。", {"ja": "使用可です。", "zh": "可以使用。"}, "ja")
    assert _valid_item("ＡＩを使う。", {"ja": "AIを使う", "zh": "使用AI。"}, "ja")  # width only


def test_full_width_text_maps_back_onto_the_original():
    from video2text.asr import attach_display_text

    class Tok:
        def __init__(self, text, i):
            self.text, self.start_time, self.end_time = text, i, i + 1

    words = attach_display_text("ＡＩを使う。", [Tok(t, i) for i, t in enumerate(["AI", "を", "使う"])], 0)
    assert [w.text for w in words] == ["ＡＩ", "を", "使う。"]
    assert wrap("（よろしければ構造にご使用ください。）", "ja") == "（よろしければ構造に\nご使用ください。）"


def test_a_pause_after_a_prefix_never_splits_it_from_its_word():
    toks = ["今日", "は", "京都", "まで", "お", "越し", "いただい", "て", "ありがとう", "ござい", "ます", "。"]
    ws = [Word(t, i * 0.3, i * 0.3 + 0.25) for i, t in enumerate(toks)]
    for w in ws[5:]:  # a long pause right after お
        w.start, w.end = w.start + 0.6, w.end + 0.6
    assert not any(c.text.endswith("お") for c in build_cues(ws, "ja"))


def test_every_japanese_line_fits_when_it_can_be_split():
    ws = [Word(t, i * 0.3, i * 0.3 + 0.25) for i, t in enumerate(["ええと", "ですね", "ええと", "ですね", "ええと",
                                                                   "ですね", "ええと", "ですね"])]
    for c in build_cues(ws, "ja"):
        assert all(len(l) <= LINE_LIMIT["ja"] for l in wrap(c.text, "ja").split("\n"))


def test_japanese_with_english_terms_is_not_taken_for_a_bilingual_file():
    assert detect_language([Cue(1, 0, 1, "最新のWeb API SDK CLIを紹介します。")] * 3) == "ja"


# --- regression tests ---

def test_japanese_sentences_never_pass_as_names_and_numbers_survive():
    assert not _valid("ありがとう。", "Thank You.", "ja")  # capitalised, still not a name
    assert not _valid("100円です。", "OK", "ja")
    assert _valid("スイッチ", "Switch", "ja")


def test_a_prefix_stays_with_its_word_even_when_the_cue_runs_long():
    assert [c.text for c in build_cues([Word("お", 0, 1), Word("越し", 1.1, 8.1)], "ja")] == ["お越し"]


def test_a_word_wider_than_a_line_is_cut_between_characters():
    lines = wrap("ResponsibleAIDevelopmentFrameworkGuidelines", "ja").split("\n")
    assert len(lines) == 2 and all(len(l) <= 2 * LINE_LIMIT["ja"] for l in lines)  # Latin is half width
    from video2text.segment import _split_chars
    assert _split_chars("スーパーマリオブラザーズーー", 13) == ["スーパーマリオブラザー", "ズーー"]  # no line starts with ー


# --- regression tests ---

def test_kanji_only_or_full_width_english_replies_are_not_translations():
    assert not _valid("購入方法", "How to buy", "ja")
    assert not _valid("ありがとう", "Ｔｈａｎｋ Ｙｏｕ", "ja")
    assert _valid("購入方法", "购买方法", "ja")
    assert _valid("We are ready.", "我们准备好了。")  # English unchanged


def test_a_run_of_long_vowel_marks_is_not_cut_into_one_character_lines():
    from video2text.segment import _split_chars
    assert _split_chars("スーーーーーーーーーーーーーーーーーーー", 13) == ["スーーーーーーーーーーーー", "ーーーーーーー"]


def test_a_long_group_nagisa_reads_as_one_word_keeps_its_timing():
    # Each piece fits in MAX_CUE_SEC; one cue for both would be capped at 7 s.
    cues = build_cues([Word("コン", 0, 4.9), Word("ピューター", 5, 9.9)], "ja")
    assert "".join(c.text for c in cues) == "コンピューター" and cues[-1].end > 9.8


def test_japanese_must_become_chinese_not_another_language():
    assert not _valid("ありがとう", "감사합니다", "ja")
    assert not _valid("ありがとう", "Спасибо", "ja")
    assert not _valid("100人です。", "100명입니다", "ja")  # matching digits do not make it a number
    assert not _valid("スイッチ", "Switch 스위치", "ja")
    assert _valid("100人です。", "100人。", "ja") and _valid("２０１９年", "2019", "ja")
    assert _valid("１２３ percent.", "１２３%。", "en")  # full width on both sides


def test_japanese_roll_up_keeps_spaces_inside_english_terms():
    from video2text.srt import dedupe_rolling
    cues = [Cue(1, 0, 2, "今日は"), Cue(2, 1, 3, "今日はmachine learningを学びます。")]
    assert [c.text for c in dedupe_rolling(cues, "ja")[0]] == ["今日は", "machine learningを学びます。"]


# --- regression tests ---

def test_a_whole_sentence_is_never_translated_as_just_its_number():
    assert not _valid("2024年に東京で開催されました。", "2024", "ja")
    assert _valid("２０１９年", "2019", "ja")  # the source itself is a number


def test_a_changed_number_is_not_a_translation():
    assert not _valid("100人です。", "300人。", "ja")
    assert _valid("100人です。", "100人。", "ja")


def test_a_long_pause_after_a_prefix_never_splits_it_from_its_word():
    toks = ["今日", "は", "京都", "まで", "お", "越し", "いただい", "て", "ありがとう", "ござい", "ます", "。"]
    ws = [Word(t, i * 0.3, i * 0.3 + 0.25) for i, t in enumerate(toks)]
    for w in ws[5:]:  # a pause well past GAP_BREAK_SEC right after お
        w.start, w.end = w.start + 1.5, w.end + 1.5
    assert not any(c.text.endswith("お") for c in build_cues(ws, "ja"))


def test_a_japanese_sentence_in_an_english_video_is_not_taken_for_chinese():
    assert not is_chinese("これは日本語です。")
    assert is_chinese("我们用中文说。")


def test_japanese_in_an_english_video_is_wrapped_by_japanese_rules():
    from video2text.segment import _piece_lang
    from video2text.writers import _lang_of

    assert _piece_lang([Word("これは", 0, 1), Word("日本語です", 1, 2)], "en") == "ja"
    assert _lang_of("これは日本語です。", "en") == "ja"


def test_a_line_never_ends_with_an_opening_bracket():
    lines = wrap("これは「あこんにちはです重要」", "ja").split("\n")
    assert len(lines) == 2
    assert not any(line.endswith("「") for line in lines)


def test_an_english_translation_may_quote_japanese():
    assert _valid("He said こんにちは。", "他说“こんにちは”。")
    assert not _valid("ありがとう。", "Thank you.", "ja")


def test_japanese_glossary_skips_a_single_character_term():
    data = {"terms": [{"ja": "東", "zh": "东"}, {"ja": "東京", "zh": "东京"}]}
    assert glossary_terms(data, "東京都へ行く", {}, key="ja") == {"東京": "东京"}


# --- regression tests ---

def test_number_units_compare_by_value():
    assert _valid("1万人です。", "10000人。", "ja")
    assert _valid("1.5万人です。", "15000人。", "ja")
    assert _valid("3億人", "300000000人", "ja")
    assert _valid("1,000人", "1000人", "ja")
    assert _valid("100人です。", "一百人。", "ja")
    assert _valid("50%です。", "百分之五十。", "ja")
    assert _valid("50%です。", "50%。", "ja")
    assert not _valid("50%です。", "50。", "ja")  # the percent sign is part of the fact
    assert not _valid("1万人です。", "1人。", "ja")
    assert not _valid("100人です。", "三百人。", "ja")
    assert not _valid("100円", "100", "ja")  # the counter is part of the fact


def test_a_multi_word_prefix_cue_keeps_the_last_words_time():
    cues = build_cues([Word("お", 0, 1), Word("越し", 8, 9)], "ja", 10)
    assert [(c.text, c.start, c.end) for c in cues] == [("お越し", 0, 9)]


def test_language_is_decided_by_the_text_when_it_is_decisive():
    assert _chunk_language("これは日本語です。", "Chinese") == "Japanese"
    assert _chunk_language("This is English.", "Japanese") == "English"
    assert _chunk_language("OK", "Japanese") == "Japanese"  # too short to move the vote
    assert _chunk_language("文化勲章", "Chinese") == "Chinese"  # ambiguous kanji keeps the label


def test_a_kana_transcript_is_not_routed_to_chinese():
    kana = ChunkResult(Chunk(0, 5), "Chinese", "ゲームです。")
    assert _pick_main_language("Chinese", [kana]) == "Japanese"
    kanji = ChunkResult(Chunk(0, 5), "Chinese", "任天堂")
    assert _pick_main_language("Chinese", [kanji]) == "Chinese"


def test_japanese_text_is_never_converted_to_simplified_chinese():
    assert not _should_simplify("Chinese", "Japanese", "開発を進める。")
    assert not _should_simplify("Chinese", "Chinese", "開発を進める。")  # kana: clearly Japanese
    assert _should_simplify("Chinese", "Chinese", "這個問題")
    assert _should_simplify("Chinese", "English", "這個問題")


def test_quoted_japanese_is_allowed_but_untranslated_japanese_is_not():
    assert _valid("これは「こんにちは」という言葉です。", "这是“こんにちは”这个词。", "ja")
    assert not _valid("ありがとう。", "「ありがとう」", "ja")  # nothing was translated
    assert not _valid("ありがとう。", "谢谢“こんにちは”。", "ja")  # quote not in the source


def test_one_hanzi_cannot_hide_another_script():
    assert not _valid("ありがとう。", "谢谢 감사합니다。", "ja")


def test_kana_in_an_english_translation_needs_the_source_to_have_it():
    assert not _valid("Hello there.", "他说こんにちは。")
    assert not _valid("He said こんにちは。", "他说ありがとう。")  # invented Japanese
    assert _valid("He said こんにちは。", "他说“こんにちは”。")


def test_japanese_glossary_skips_honorifics_and_function_words():
    data = {"terms": [{"ja": "さん", "zh": "先生"}, {"ja": "これ", "zh": "这个"},
                      {"ja": "東京", "zh": "东京"}]}
    assert glossary_terms(data, "東京のさんとこれ", {}, key="ja") == {"東京": "东京"}


def test_rejected_attempts_are_counted_for_the_report():
    t = Translator.__new__(Translator)
    t.src, t.name, t.failed, t.log, t.retries = "ja", "Japanese", [], lambda m: None, 0
    t.chat = lambda *a, **k: "これはコピーです。"
    out = t._translate_one(Cue(1, 0, 1, "ありがとう。"), [], [], {})
    assert out == "ありがとう。" and t.retries == 2 and t.failed == [1]


def test_translation_retry_count_reaches_the_report(tmp_path, monkeypatch):
    _fake_media(monkeypatch, _japanese())

    class RetryingTranslator(FakeTranslator):
        retries = 3

    monkeypatch.setattr(pipeline, "Translator", RetryingTranslator)
    RetryingTranslator.fail = False
    video = tmp_path / "news.mp4"
    video.write_bytes(b"x")
    files = pipeline.transcribe_video(video, log=lambda m: None)
    assert json.loads(files["report"].read_text())["translation_retries"] == 3


# --- regression tests ---

def test_number_quantities_cannot_be_dropped_or_invented():
    assert not _valid("100人です。", "一个人。", "ja")
    assert not _valid("100人です。", "一百人和两百人。", "ja")
    assert not _valid("100から200人です。", "二百人。", "ja")
    assert _valid("100から200人です。", "100到200人。", "ja")
    assert _valid("百から二百人です。", "100到200人。", "ja")


def test_lexical_numerals_are_weak_not_strong():
    assert _valid("1人です。", "一个人。", "ja")
    assert not _valid("100人です。", "一个人。", "ja")
    assert _valid("100人です。", "100人参加了一场比赛。", "ja")
    assert not _valid("一度です。", "2度。", "ja")
    assert not _valid("十分間です。", "20分钟。", "ja")
    assert _valid("十分です。", "够了。", "ja")


def test_malformed_or_changed_numbers_are_rejected():
    assert not _valid("1万億円です。", "100010000円。", "ja")
    assert not _valid("1.5万億人です。", "2人。", "ja")
    assert not _valid("1000000000人です。", "1000000001人。", "ja")
    assert not _valid("-5度です。", "5度。", "ja")
    assert not _valid("100人です。", "100%。", "ja")


def test_proportional_bare_and_zero_numbers_are_understood():
    assert _valid("3割です。", "30%。", "ja")  # 3割 = 30%
    assert _valid("50%です。", "一半。", "ja")  # a paraphrase, not a dropped unit
    assert _valid("百", "100", "ja")
    assert _valid("0人です。", "〇人。", "ja")
    assert _valid("1000000000000人です。", "兆人。", "ja")
    assert not _valid("50%です。", "五十。", "ja")  # bare number drops the percent
    assert not _valid("100円", "一百", "ja")  # bare numeral drops the counter
    assert not _valid("100人です。", "百分之百。", "ja")  # invents a percentage


def test_english_numbers_get_the_same_protection():
    assert not _valid("100 people.", "300人。", "en")
    assert not _valid("100 people.", "一个人。", "en")
    assert not _valid("50 percent.", "50。", "en")
    assert _valid("100 people.", "100人。", "en")
    assert _valid("1 person.", "一个人。", "en")


def test_an_english_source_cannot_copy_a_japanese_sentence():
    assert not _valid("これは日本語です。", "これは日本語です。", "en")
    assert not _valid_item("これは日本語です。",
                           {"en": "これは日本語です。", "zh": "これは日本語です。"}, "en")


def test_foreign_letters_from_the_source_are_allowed():
    assert _valid("He uses μm.", "他使用μm。", "en")
    assert _valid("α版です。", "这是α版。", "ja")
    assert not _valid("ありがとう。", "谢谢 감사합니다。", "ja")


def test_quoting_the_whole_source_is_not_a_translation():
    assert not _valid("ありがとう。", "原文「ありがとう。」", "ja")
    assert not _valid("ありがとう。", "「ありがとう」", "ja")
    assert _valid("これは「こんにちは」という言葉です。", "这是“こんにちは”这个词。", "ja")


def test_clean_zh_keeps_a_quote_that_opens_a_phrase():
    assert clean_zh("“こんにちは”这个词") == "“こんにちは”这个词"
    assert _valid_item("これは「こんにちは」という言葉です。",
                       {"ja": "これは「こんにちは」という言葉です。",
                        "zh": clean_zh("这是“こんにちは”这个词")}, "ja")


def test_language_relabel_needs_more_than_one_hiragana():
    assert _chunk_language("中文「の」表示所属，这是中文视频。", "Chinese") == "Chinese"
    assert _chunk_language("中文「の」和「は」都是助词。", "Chinese") == "Chinese"
    assert _chunk_language("ゲームです。", "Chinese") == "Japanese"


def test_language_votes_use_speech_not_chunk_span():
    from video2text.asr import _language_votes

    sparse = ChunkResult(Chunk(0, 20, [(0, 1)]), "English", "OK, I see.")
    jp = ChunkResult(Chunk(20, 23, [(20, 23)]), "Japanese", "ゲームです。")
    votes = _language_votes([sparse, jp])
    assert votes["Japanese"] == 3 and votes["English"] == 1


def test_a_rejected_shortening_is_counted_as_a_retry():
    t = Translator.__new__(Translator)
    t.src, t.name, t.failed, t.log, t.retries = "ja", "Japanese", [], lambda m: None, 0
    t.chat = lambda *a, **k: "ありがとう。"
    c = Cue(1, 0, 1, "ありがとう。", "这是一个需要缩短的非常长的中文翻译句子。")
    assert t._shorten(c) == c.translation and t.retries == 1


# --- regression tests ---

def test_a_causal_kara_does_not_turn_issho_into_a_number():
    assert _valid("一緒に来たから100人です。", "因为一起来了，所以有100人。", "ja")
    assert _valid("百から二百人です。", "100到200人。", "ja")
    assert not _valid("100から200人です。", "二百人。", "ja")


def test_a_minus_sign_after_a_japanese_character_is_negative():
    assert not _valid("気温は-5度です。", "气温为5度。", "ja")
    assert _valid("気温は-5度です。", "气温为-5度。", "ja")
    assert _valid("気温は-5度です。", "-5度。", "ja")
    assert _valid("A-10型です。", "A-10型。", "ja")  # a model number, not negative
    assert _valid("5-10度です。", "5到10度。", "ja")


def test_proportion_words_must_match_the_source():
    assert _valid("50%です。", "一半。", "ja")
    assert _valid("100%です。", "全部。", "ja")
    assert _valid("60%です。", "六成。", "ja")
    assert _valid("半分です。", "50%。", "ja")
    assert not _valid("60%です。", "一半。", "ja")
    assert not _valid("100人です。", "一半。", "ja")
    assert not _valid("60%です。", "五成。", "ja")
    assert not _valid("100人です。", "全部。", "ja")


def test_a_quote_may_not_cover_most_of_the_source():
    assert not _valid("ありがとう。", "原文「ありがと」", "ja")
    assert _valid("これは「こんにちは」という言葉です。", "这是“こんにちは”这个词。", "ja")


def test_clean_zh_does_not_strip_separate_quotes():
    value = clean_zh("“こんにちは”和“こんばんは”")
    assert value == "“こんにちは”和“こんばんは”"
    src = "「こんにちは」と「こんばんは」という挨拶です。"
    assert _valid_item(src, {"ja": src, "zh": value}, "ja")


def test_language_relabel_uses_a_hiragana_share():
    assert _chunk_language("中文「です」表示敬语，这是中文视频。", "Chinese") == "Chinese"
    assert _chunk_language("中文「です」表示敬语。", "Chinese") == "Chinese"
    assert _chunk_language("何を？", "Chinese") == "Japanese"
    assert _chunk_language("ゲームです。", "Chinese") == "Japanese"


def test_cross_chunk_kana_does_not_create_a_japanese_run():
    a = ChunkResult(Chunk(0, 3), "Chinese", "这叫の")
    b = ChunkResult(Chunk(3, 6), "Chinese", "の代表所属")
    assert _pick_main_language("Chinese", [a, b]) == "Chinese"


def test_english_bare_numbers_do_not_drop_a_unit():
    assert not _valid("100 dollars.", "一百。", "en")
    assert not _valid("100 dollars.", "100。", "en")
    assert _valid("100 dollars.", "一百美元。", "en")
    assert _valid("in 2019.", "2019。", "en")
    assert _valid("2019", "2019", "en")


# --- regression tests ---

def test_range_modifiers_and_causal_kara():
    assert not _valid("百から最大二百です。", "一百人。", "ja")
    assert _valid("百から最大二百です。", "100到200人。", "ja")
    assert _valid("100人来たから一緒に行こう。", "来了100人，一起走吧。", "ja")
    assert not _valid("百までです。", "二百人。", "ja")
    assert _valid("百までです。", "100人。", "ja")


def test_cjk_range_and_negative_prefixes():
    assert _valid("五-十度です。", "5到10度。", "ja")
    assert _valid("気温はマイナス5度です。", "气温为负5度。", "ja")
    assert not _valid("気温はマイナス5度です。", "气温为5度。", "ja")


def test_proportions_need_a_proportion_source():
    assert not _valid("50人です。", "一半。", "ja")
    assert not _valid("60人です。", "六成。", "ja")
    assert not _valid("半分です。", "60%。", "ja")
    assert _valid("半分です。", "50%。", "ja")
    assert not _valid("50%です。", "50%，也就是六成。", "ja")
    assert _valid("50%です。", "一半，另有一个。", "ja")


def test_clean_zh_ascii_quotes():
    assert clean_zh('"你好"') == "你好"
    assert clean_zh('"A"和"B"') == '"A"和"B"'


def test_language_consistency_and_adjacency():
    assert _chunk_language("「の」和「は」。", "Chinese") == "Chinese"
    assert _chunk_language("何を？", "Chinese") == "Japanese"
    cr = ChunkResult(Chunk(0, 5), "Chinese", "中文「です」表示敬语。")
    assert _pick_main_language("Chinese", [cr]) == "Chinese"


def test_quote_meta_text_and_real_frames():
    assert not _valid("これです。", "原文「これで」", "ja")
    assert not _valid("これはとても長い文章です。", "原文「これはとても長い」文「文章です」", "ja")
    assert _valid("「本日はお忙しい中お集まりいただきありがとうございます」と言う。",
                  "说“本日はお忙しい中お集まりいただきありがとうございます”。", "ja")


# --- regression tests ---

def test_range_endpoint_may_omit_a_counter():
    assert _valid("百人から二百です。", "100到200人。", "ja")
    assert not _valid("百人から二百です。", "100人。", "ja")


def test_a_wrong_strong_number_is_not_masked():
    assert not _valid("50%です。", "60%，一半。", "ja")
    assert not _valid("1人です。", "2人，一个人。", "ja")
    assert not _valid("50 percent.", "60%，一半。", "en")
    assert not _valid("1 person.", "2人，一个人。", "en")


def test_split_quotes_are_counted_together():
    assert not _valid("東京都内大学院研究科では毎日勉強しています。",
                      "这「東京都内大学院研究科」「では」「毎日勉強」「しています」", "ja")


def test_long_hiragana_run_catches_kanji_heavy_japanese():
    assert _chunk_language("明日は東京都内大学院研究科見学に行きます。", "Chinese") == "Japanese"
    assert _chunk_language("中文「です」表示敬语。", "Chinese") == "Chinese"
    assert _chunk_language("中文「しています」表示进行时的用法。", "Chinese") == "Chinese"


# --- regression tests ---

def test_range_hyphen_after_counter_and_lexical_issai():
    assert _valid("百人-二百です。", "100到200人。", "ja")
    assert not _valid("百人-二百です。", "100到负200人。", "ja")
    assert _valid("百人から一斉に質問が来ました。", "100人同时发来了问题。", "ja")


def test_all_kanji_split_quotes_and_repeated_names():
    assert not _valid("東京都内大学院研究科共同研究開発環境整備計画報告書を確認しました。",
                      "这「東京都内大学院研究科」「共同研究開発環境整備計画報告書」「確認」", "ja")
    assert _valid("「東京都内大学院研究科共同研究開発室」では「こんにちは」と挨拶します。そこを訪問しました。",
                  "在「東京都内大学院研究科共同研究開発室」用「こんにちは」打招呼。我参观了「東京都内大学院研究科共同研究開発室」。", "ja")


def test_fully_quoted_japanese_is_still_japanese():
    assert _chunk_language("「これは日本語です。」", "Chinese") == "Japanese"
    assert _chunk_language("「ありがとう」！", "Chinese") == "Japanese"
    assert _chunk_language("東京都内大学院研究科では「勉強しています」。", "Chinese") == "Japanese"
    assert _chunk_language("中文「です」表示敬语。", "Chinese") == "Chinese"


def test_cross_chunk_quote_does_not_swallow_japanese():
    a = ChunkResult(Chunk(0, 3), "Chinese", "引用从这里开始「")
    b = ChunkResult(Chunk(3, 6), "Japanese", "これは日本語です。")
    c = ChunkResult(Chunk(6, 9), "Chinese", "」引用在这里结束。")
    assert _pick_main_language("Chinese", [a, b, c]) == "Japanese"
