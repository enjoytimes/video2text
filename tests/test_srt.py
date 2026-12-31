from pathlib import Path

import pytest

from video2text.segment import Cue
from video2text.srt import (dedupe_rolling, looks_rolling, read_srt, remove_overlaps,
                            srt_stem)


def write(tmp_path: Path, text: str, name="t.srt", enc="utf-8") -> Path:
    p = tmp_path / name
    p.write_bytes(text.encode(enc))
    return p


def test_missing_blank_line_and_br(tmp_path):
    p = write(tmp_path, "1\n00:00:01,000 --> 00:00:02,000\nHello<br>world\n"
                        "2\n00:00:02,000 --> 00:00:03,000\nSecond cue.\n")
    assert [c.text for c in read_srt(p)] == ["Hello world", "Second cue."]


def test_number_only_cue_is_kept(tmp_path):
    p = write(tmp_path, "1\n00:00:01,000 --> 00:00:02,000\n1801\n\n2\n00:00:02,000 --> 00:00:03,000\nYes.\n")
    assert [c.text for c in read_srt(p)] == ["1801", "Yes."]


def test_cjk_line_join_has_no_space_before_fullwidth_punctuation(tmp_path):
    p = write(tmp_path, "1\n00:00:01,000 --> 00:00:02,000\n人工智能\n，以及 Rails\n")
    assert read_srt(p)[0].text == "人工智能，以及 Rails"


@pytest.mark.parametrize("enc,bom", [("utf-8", b"\xef\xbb\xbf"), ("utf-16-le", b""), ("gb18030", b""),
                                     ("cp1252", b"")])
def test_encodings(tmp_path, enc, bom):
    body = "大家好。" if enc in ("gb18030",) else "It’s “quoted”."
    p = tmp_path / "e.srt"
    p.write_bytes(bom + f"1\n00:00:01,000 --> 00:00:02,000\n{body}\n".encode(enc))
    assert read_srt(p)[0].text == body


def test_invalid_timestamps_name_the_line(tmp_path):
    p = write(tmp_path, "1\n00:00:05,000 --> 00:00:02,000\nBackwards.\n")
    with pytest.raises(ValueError, match=r":2: cue ends before it starts"):
        read_srt(p)
    p = write(tmp_path, "1\n00:99:01,000 --> 00:99:02,000\nBad minute.\n")
    with pytest.raises(ValueError, match="invalid timestamp"):
        read_srt(p)


def test_remove_overlaps_only_shortens():
    cues = [Cue(1, 1.0, 3.0, "a"), Cue(2, 1.1, 4.0, "b"), Cue(3, 5.0, 5.2, "c"), Cue(4, 5.1, 6.0, "d")]
    remove_overlaps(cues)
    for cur, nxt in zip(cues, cues[1:]):
        assert cur.end <= nxt.start
        assert cur.end >= cur.start
    assert cues[2].end <= 5.2  # never lengthened


def test_rollup_captions_are_deduplicated():
    cues = [Cue(1, 1, 3, "We are"), Cue(2, 2, 4, "We are building a new"),
            Cue(3, 3, 5, "building a new framework today.")]
    assert looks_rolling(cues, "en")
    out, changed = dedupe_rolling(cues, "en")
    assert [c.text for c in out] == ["We are", "building a new", "framework today."]
    assert changed == 2


def test_professional_subtitles_are_not_rolling():
    # Sentences broken across cues, but no overlap and no repetition.
    cues = [Cue(1, 0, 2, "Well, first of all,"), Cue(2, 2.1, 4, "welcome to Austin is what"),
            Cue(3, 4.1, 6, "I would normally say."), Cue(4, 6.2, 8, "That that is fine,"),
            Cue(5, 8.1, 9, "that is all.")]
    assert not looks_rolling(cues, "en")


def test_single_repeated_word_is_not_a_rollup():
    out, changed = dedupe_rolling([Cue(1, 0, 1, "I said that"), Cue(2, 1, 2, "that was wrong.")], "en")
    assert changed == 0 and out[1].text == "that was wrong."


def test_srt_stem():
    assert srt_stem(Path("talk.en.srt")) == srt_stem(Path("talk.zh.srt")) == "talk"
    assert srt_stem(Path("Keynote - DHH.srt")) == "Keynote - DHH"


def test_bilingual_srt_puts_chinese_above_english(tmp_path):
    from video2text.writers import write_bilingual_srt
    path = tmp_path / "x.en-zh.srt"
    write_bilingual_srt(path, [Cue(1, 0.0, 1.5, "Hello there.", "你好。"),
                               Cue(2, 2.0, 3.0, "Forty percent.", "40%。")])
    assert path.read_text(encoding="utf-8") == (
        "1\n00:00:00,000 --> 00:00:01,500\n你好。\nHello there.\n\n"
        "2\n00:00:02,000 --> 00:00:03,000\n40%。\nForty percent.\n")
    assert [c.text for c in read_srt(path)] == ["你好。Hello there.", "40%。Forty percent."]
