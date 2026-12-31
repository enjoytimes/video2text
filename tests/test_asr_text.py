from types import SimpleNamespace as N

from video2text.asr import attach_display_text, collapse_repeats
from video2text.segment import build_cues, join_words


def _align(tokens):
    return [N(text=t, start_time=i * 0.4, end_time=i * 0.4 + 0.3) for i, t in enumerate(tokens)]


def test_punctuation_is_reattached():
    t = 'Hello, Dr. Smith! The U.S. grew 3.5%. "Really?" she asked.'
    ws = attach_display_text(t, _align(["Hello", "Dr", "Smith", "The", "US", "grew", "35", "Really", "she", "asked"]), 0)
    assert [w.text for w in ws] == ["Hello,", "Dr.", "Smith!", "The", "U.S.", "grew", "3.5%.", '"Really?"', "she", "asked."]
    assert [c.text for c in build_cues(ws, "en")][:2] == ["Hello, Dr. Smith!", "The U.S. grew 3.5%."]


def test_chunk_boundary_words_do_not_glue():
    a = attach_display_text("and then but", _align(["and", "then", "but"]), 0)
    b = attach_display_text("“Here's the thing.", _align(["Here's", "the", "thing"]), 10)
    assert join_words(a + b) == "and then but “Here's the thing."
    zh1 = attach_display_text("你好", _align(["你", "好"]), 0)
    zh2 = attach_display_text("世界。", _align(["世", "界"]), 5)
    assert join_words(zh1 + zh2) == "你好世界。"


def test_decoder_loops_collapse():
    assert collapse_repeats("the end the end the end the end is near", False) == ("the end is near", True)
    assert collapse_repeats("no, no, no", False)[1] is False
