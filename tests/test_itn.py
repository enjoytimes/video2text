import pytest

from video2text.asr import Word
from video2text.itn import normalise_numbers
from video2text.segment import join_words


def run(text: str) -> str:
    words = [Word(t, i, i + 0.5, space_before=True) for i, t in enumerate(text.split())]
    return join_words(normalise_numbers(words))


@pytest.mark.parametrize("src,want", [
    ("between one thousand, eight hundred and one and one thousand, eight hundred and forty.",
     "between 1801 and 1840."),
    ("two thousand and twenty-five, we got the", "2025, we got the"),
    ("I wrote one hundred fifty thousand lines of code", "I wrote 150,000 lines of code"),
    ("I put eighty million into it", "I put 80 million into it"),
    ("two hundred million dollars", "200 million dollars"),
    ("one point two billion", "1.2 billion"),
    ("ten thousand hours", "10,000 hours"),
    ("one million two hundred thirty-four thousand", "1,234,000"),
    ("in nineteen twenty-one the", "in 1921 the"),
    ("in nineteen twenty one the", "in 1921 the"),
    ("eighteen hundred and one", "1801"),
    ("about twenty percent", "about 20 percent"),
    ("thirty or a hundred", "30 or a hundred"),
    ("three point five times faster", "3.5 times faster"),
    ("“Twenty-five years,” he said", "“25 years,” he said"),
])
def test_converts_complete_numbers(src, want):
    assert run(src) == want


@pytest.mark.parametrize("src", [
    "tens of thousands of people",
    "a thousand times, yeah.",
    "a hundred x difference",
    "one of the best",
    "three months ago",
    "I spent five hours",
    "hundreds of apps",
    "fifteen twenty minutes",  # a range, not the year 1520
    "and then one",
])
def test_leaves_vague_or_small_numbers(src):
    assert run(src) == src


def test_merged_number_keeps_timing():
    words = [Word(t, i, i + 0.5, space_before=True) for i, t in enumerate("in two thousand and twenty-five we".split())]
    out = normalise_numbers(words)
    assert [w.text for w in out] == ["in", "2025", "we"]
    assert (out[1].start, out[1].end) == (1, 4.5)


def test_sentence_punctuation_stops_a_number():
    assert run("I had twenty. Thirty came later") == "I had 20. 30 came later"
