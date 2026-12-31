"""Conservative inverse text normalisation for English subtitles.

Qwen3-ASR writes numbers as words ("one thousand, eight hundred and one"), which
is hard to read on screen and gets split across cues. This turns *complete,
unambiguous* number phrases into digits and leaves everything else alone:

- "one thousand, eight hundred and one" -> 1801, "two thousand and twenty-five" -> 2025
- "one hundred fifty thousand" -> 150,000, "eighty million" -> 80 million
- "nineteen twenty-one" -> 1921 (17xx-20xx said in pairs), "three point five" -> 3.5
- one to ten stay words ("three months", "one of the best"), as subtitle style guides do
- vague quantities stay words: "tens of thousands", "hundreds", "a thousand times"
"""

from __future__ import annotations

import re

from .asr import Word

UNITS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen "
    "fourteen fifteen sixteen seventeen eighteen nineteen".split())}
TENS = {w: 10 * i for i, w in enumerate("_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()) if i >= 2}
SCALES = {"thousand": 10**3, "million": 10**6, "billion": 10**9}
NUMBER_WORDS = set(UNITS) | set(TENS) | set(SCALES) | {"hundred"}

MIN_DIGITS_VALUE = 11  # 0-10 stay as words
MAX_PHRASE_GAP_SEC = 1.0  # a number phrase never spans a longer pause

# "twenty first" is one ordinal; converting "twenty" alone would give "20 first".
ORDINALS = set(
    "first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth thirteenth "
    "fourteenth fifteenth sixteenth seventeenth eighteenth nineteenth twentieth thirtieth fortieth "
    "fiftieth sixtieth seventieth eightieth ninetieth hundredth thousandth millionth billionth".split())
# After these, "seventeen twenty" is a range ("17 to 20 minutes"), not the year 1720.
# "nineteen twenty-one" is a year only after one of these (or at a sentence
# start); elsewhere ("seventeen twenty tons") it is more likely a range.
YEAR_CONTEXT = {"in", "since", "by", "from", "until", "till", "of", "year", "around", "circa",
                "before", "after", "during", "back", "early", "late", "mid", "summer", "winter",
                "spring", "fall", "autumn", "january", "february", "march", "april", "may", "june",
                "july", "august", "september", "october", "november", "december", "the", "and", "to"}
_VERBS_S = {"was", "has", "does", "goes", "says", "sees", "marks", "means", "changes", "brings", "makes",
            "shows", "starts", "becomes", "looks", "seems", "comes", "gives", "takes", "feels", "remains"}
QUANTITY_NOUNS = set(
    "seconds minutes hours days weeks months years times percent people dollars bucks grand cents "
    "miles feet inches pounds kilos kilometers meters degrees points units pages calls deals "
    "customers clients students employees".split())

_LEAD = re.compile(r"^[\"'“‘(\[]*")
_TRAIL = re.compile(r"[\"'”’)\].,!?;:…%]*$")


def _split(word: str) -> tuple[str, str, str]:
    """('“', 'twenty-five', ',') — leading punctuation, core, trailing punctuation."""
    lead = _LEAD.match(word).group(0)
    rest = word[len(lead):]
    trail = _TRAIL.search(rest).group(0)
    return lead, rest[: len(rest) - len(trail)], trail


def _under_100(tokens: list[str], i: int) -> tuple[int, int] | None:
    """Parse 0-99 starting at tokens[i]: 'seven', 'twenty', 'twenty-five', 'twenty five'."""
    if i >= len(tokens):
        return None
    t = tokens[i]
    if "-" in t:
        a, _, b = t.partition("-")
        if a in TENS and b in UNITS and 0 < UNITS[b] < 10:
            return TENS[a] + UNITS[b], i + 1
        return None
    if t in UNITS:
        return UNITS[t], i + 1
    if t in TENS:
        if i + 1 < len(tokens) and tokens[i + 1] in UNITS and 0 < UNITS[tokens[i + 1]] < 10:
            return TENS[t] + UNITS[tokens[i + 1]], i + 2
        return TENS[t], i + 1
    return None


def _under_1000(tokens: list[str], i: int) -> tuple[int, int] | None:
    """'eight hundred and one', 'eighteen hundred and forty' (=1840), 'forty-two'."""
    head = _under_100(tokens, i)
    if head is None:
        return None
    value, j = head
    if j < len(tokens) and tokens[j] == "hundred" and value > 0:
        value *= 100
        j += 1
        k = j + 1 if j < len(tokens) and tokens[j] == "and" else j
        tail = _under_100(tokens, k)
        if tail and tail[0] > 0:
            value, j = value + tail[0], tail[1]
    return value, j


def parse_cardinal(tokens: list[str], i: int = 0) -> tuple[int, int] | None:
    """Longest cardinal starting at tokens[i]; returns (value, next index)."""
    first = _under_1000(tokens, i)
    if first is None:
        return None
    total, group, j = 0, first[0], first[1]
    last_scale = None
    while j < len(tokens) and tokens[j] in SCALES:
        scale = SCALES[tokens[j]]
        if last_scale is not None and scale >= last_scale:
            break
        total += group * scale
        group, last_scale, j = 0, scale, j + 1
        k = j + 1 if j < len(tokens) and tokens[j] == "and" else j
        nxt = _under_1000(tokens, k)
        if nxt is None:
            break
        group, j = nxt[0], nxt[1]
    return total + group, j


def _year_pair(tokens: list[str], i: int) -> tuple[int, int] | None:
    """'nineteen twenty-one' -> 1921, 'twenty twenty-five' -> 2025.

    Only 17xx-20xx: "fifteen twenty minutes" is a range, not the year 1520."""
    a = _under_100(tokens, i)
    if not a or not 17 <= a[0] <= 20:
        return None
    b = _under_100(tokens, a[1])
    if not b or not 10 <= b[0] <= 99:
        return None
    return a[0] * 100 + b[0], b[1]


def normalise_numbers(words: list[Word]) -> list[Word]:
    """Replace complete number phrases in a word sequence with digits.

    A phrase only spans words without sentence punctuation in between (a comma
    directly after "thousand"/"million" is allowed, as ASR writes "one
    thousand, eight hundred"). The merged word keeps the first word's start and
    the last word's end, so cue timing is unchanged."""
    out: list[Word] = []
    i = 0
    while i < len(words):
        conv = _try_convert(words, i)
        if conv is None:
            out.append(words[i])
            i += 1
            continue
        text, j = conv
        if not text:  # ambiguous run ("fifteen twenty"): keep all of it as words
            out.extend(words[i:j])
            i = j
            continue
        first, last = words[i], words[j - 1]
        lead, _, _ = _split(first.text)
        _, _, trail = _split(last.text)
        out.append(Word(lead + text + trail, first.start, last.end, first.space_before, first.break_before))
        i = j
    return out


def _try_convert(words: list[Word], i: int) -> tuple[str, int] | None:
    # Collect the longest run of number-ish words that are not separated by
    # sentence punctuation; then parse it.
    cores: list[str] = []
    j = i
    while j < len(words):
        lead, core, trail = _split(words[j].text)
        core = core.lower()
        if j > i and (lead or words[j].break_before or words[j].chunk_start
                      or words[j].start - words[j - 1].end > MAX_PHRASE_GAP_SEC):
            break  # never merge across punctuation, a speaker change, a chunk or a pause
        if core not in NUMBER_WORDS and core not in ("and", "point") and not _hyphen_number(core):
            break
        cores.append(core)
        j += 1
        if trail and not (trail == "," and core in SCALES):
            break
    if not cores or cores[0] in ("and", "point", "hundred", *SCALES):
        return None  # "a thousand", "hundred", "thousands" are not converted
    # Plural scales ("thousands") never enter NUMBER_WORDS, so "tens of thousands" is safe.
    prev = _split(words[i - 1].text)[1].lower() if i > 0 else ""
    if prev in ("a", "an"):
        return None  # "a hundred and twenty" reads fine as words; keep it

    after = _split(words[i + len(cores)].text)[1].lower() if i + len(cores) < len(words) else ""
    if after in ORDINALS:
        return "", i + len(cores)  # "twenty first", "one hundred and fiftieth"
    year = _year_pair(cores, 0)
    if year and year[1] == len(cores):
        prev_raw = words[i - 1].text if i > 0 else ""
        sentence_start = not prev_raw or prev_raw.rstrip()[-1:] in ".?!"
        plural = len(after) > 3 and after.endswith("s") and not after.endswith("ss") and after not in _VERBS_S
        if after in QUANTITY_NOUNS or plural or not (sentence_start or _split(prev_raw)[1].lower() in YEAR_CONTEXT):
            year = None  # "seventeen twenty minutes/tons" is a range (kept as words below)
    card = parse_cardinal(cores, 0)
    best = None
    if card:
        value, n = card
        if n < len(cores) and cores[n] == "point":  # decimals: "three point five"
            digits = []
            k = n + 1
            while k < len(cores) and cores[k] in UNITS and UNITS[cores[k]] < 10:
                digits.append(str(UNITS[cores[k]]))
                k += 1
            if digits:
                return f"{value}.{''.join(digits)}", i + k
        best = (value, n)
    if year and (best is None or year[1] > best[1]):
        best = year
    if best is None:
        return None
    value, n = best
    while n > 0 and cores[n - 1] == "and":  # never swallow a trailing "and"
        n -= 1
    if n < len(cores) and (cores[n] in NUMBER_WORDS or _hyphen_number(cores[n])):
        # Two numbers back to back ("fifteen twenty minutes") is a range or a
        # list, not one number; leave the whole run for the reader.
        return "", i + len(cores)
    if n <= 1 and value < MIN_DIGITS_VALUE:
        return None
    if value < MIN_DIGITS_VALUE and not any(c in SCALES or c == "hundred" for c in cores[:n]):
        return None
    return format_number(value), i + n


def format_number(value: int) -> str:
    """How subtitles write numbers: 1801, 2025, 150,000, 80 million, 1.2 billion."""
    for word, scale in (("billion", 10**9), ("million", 10**6)):
        if value >= scale and value % (scale // 10) == 0:
            head = value / scale
            return f"{head:g} {word}" if head < 1000 else f"{value:,}"
    return f"{value:,}" if value >= 10_000 else str(value)


def _hyphen_number(core: str) -> bool:
    a, sep, b = core.partition("-")
    return bool(sep) and a in TENS and b in UNITS
