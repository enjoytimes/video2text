from video2text.translate import _numbers, _valid, _valid_item


def test_short_name_may_stay_verbatim():
    assert _valid("Rust.", "Rust。")
    assert _valid("OK", "OK")


def test_full_english_sentence_is_not_a_translation():
    s = "We are going to build a brand new framework today."
    assert not _valid(s, s)
    assert not _valid_item(s, {"en": s, "zh": s})


def test_punctuation_only_or_empty_is_invalid():
    assert not _valid("states.", "。")
    assert not _valid("Hello there", "")


def test_echo_must_match_own_cue():
    assert _valid_item("I prefer a different term.", {"en": "I prefer a different term.", "zh": "我更喜欢另一个说法。"})
    assert not _valid_item("I prefer a different term.", {"en": "AI psychosis.", "zh": "人工智能精神病。"})


def test_numbers_extracted_for_shorten_guard():
    assert _numbers("1801 年到 1,840 年，3.5%") == ["1,840", "1801", "3.5"]
