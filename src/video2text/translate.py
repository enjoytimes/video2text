"""English or Japanese -> Simplified Chinese subtitle translation with a local MLX LLM."""

from __future__ import annotations

import gc
import json
import re
import unicodedata
from difflib import SequenceMatcher
from fractions import Fraction

from .segment import KANA, LINE_LIMIT, MAX_LINES, Cue

DEFAULT_TRANSLATOR_MODEL = "mlx-community/Qwen3.5-35B-A3B-4bit"

BATCH_SIZE = 12
CONTEXT_BEFORE = 3
CONTEXT_AFTER = 3
SHORTEN_OVER = int(LINE_LIMIT["zh"] * MAX_LINES * 1.25)  # only rewrite clearly-too-long lines
BATCH_CALL_BUDGET = 8  # LLM calls one batch may spend on retries/halving before per-cue fallback
MAX_VERBATIM_WORDS = 3  # a source this short may be kept untranslated (names, "OK")

SOURCE_NAMES = {"en": "English", "ja": "Japanese"}


def system_prompt(src: str = "en") -> str:
    return (
        f"You are a professional subtitle translator from {SOURCE_NAMES[src]} into Simplified Chinese (简体中文). "
        "Translate faithfully and naturally, the way a skilled human subtitler would for Chinese viewers. "
        "Never add, drop, or soften facts, names, numbers, negations, or qualifiers. "
        "Keep each subtitle concise (ideally at most 32 Chinese characters). "
        "Use Chinese punctuation. Output only what is asked, with no explanations."
    )


class Translator:
    src = "en"  # "en" or "ja"; also the JSON key the source is echoed under
    name = "English"

    def __init__(self, model_id: str = DEFAULT_TRANSLATOR_MODEL, log=print, src: str = "en"):
        from mlx_lm import load

        log(f"Loading translation model {model_id} ...")
        self.model, self.tokenizer = load(model_id)
        self.log = log
        self.src, self.name = src, SOURCE_NAMES[src]
        self.failed: list[int] = []  # cue indices left untranslated
        self.retries = 0  # generations rejected by validation, for the report

    def close(self) -> None:
        import mlx.core as mx

        del self.model, self.tokenizer
        gc.collect()
        mx.clear_cache()

    def chat(self, user: str, max_tokens: int = 2048) -> str:
        from mlx_lm import generate
        from mlx_lm.sample_utils import make_sampler

        messages = [{"role": "system", "content": system_prompt(self.src)}, {"role": "user", "content": user}]
        try:
            prompt = self.tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=False, enable_thinking=False
            )
        except TypeError:  # templates without a thinking switch
            prompt = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        out = generate(self.model, self.tokenizer, prompt, max_tokens=max_tokens,
                       sampler=make_sampler(temp=0.0), verbose=False)
        return re.sub(r"<think>.*?</think>", "", out, flags=re.S).strip()

    # -- glossary ---------------------------------------------------------
    def build_glossary(self, cues: list[Cue], max_chars: int = 12000) -> dict[str, str]:
        """One pass over the whole transcript to fix names and terms up front,
        so the same term is translated the same way in every batch."""
        text = ("" if self.src == "ja" else " ").join(c.text for c in cues)
        keep = ("normally left untranslated in English" if self.src == "en"
                else "normally written in Latin letters; use the established Chinese names of Japanese "
                     "people, companies and works")
        glossary: dict[str, str] = {}
        for i in range(0, len(text), max_chars):
            part = text[i:i + max_chars]
            reply = self.chat(
                f"From this {self.name} transcript, list proper nouns (people, places, organisations, "
                "products) and domain-specific terms whose Chinese rendering must stay consistent. "
                f"Skip common words. Give the standard Chinese translation; keep brand names that are {keep}. "
                f'Return JSON only: {{"terms": [{{"{self.src}": "...", "zh": "..."}}]}} with at most 40 terms.\n\n'
                f"Transcript:\n{part}",
                max_tokens=1500,
            )
            glossary_terms(_parse_json(reply), part, glossary, key=self.src)
        return glossary

    # -- translation -------------------------------------------------------
    def translate(self, cues: list[Cue], glossary: dict[str, str]) -> None:
        gloss = "\n".join(f"- {term} → {zh}" for term, zh in glossary.items()) or "(none)"
        # Chinese speech inside an English video is already in the target language.
        # (Japanese is written with Chinese characters too, so never in a Japanese one.)
        for c in cues:
            if self.src == "en" and is_chinese(c.text):
                c.translation = c.text
        todo = [c for c in cues if not c.translation]
        total = len(todo)
        for b in range(0, total, BATCH_SIZE):
            batch = todo[b:b + BATCH_SIZE]
            before = todo[max(0, b - CONTEXT_BEFORE):b]
            after = todo[b + BATCH_SIZE:b + BATCH_SIZE + CONTEXT_AFTER]
            result = self._translate_batch(batch, before, after, gloss, budget=[BATCH_CALL_BUDGET])
            for c in batch:
                c.translation = result[str(c.index)]
            self.log(f"  translated {min(b + BATCH_SIZE, total)}/{total}")
        for c in todo:
            # A failed cue holds its source text; shortening "succeeding" on it would
            # leave the failure report wrong.
            if len(c.translation) > SHORTEN_OVER and c.index not in self.failed:
                c.translation = self._shorten(c)

    def _translate_batch(self, batch, before, after, gloss, budget: list[int]) -> dict[str, str]:
        ids = [str(c.index) for c in batch]
        key, name = self.src, self.name
        src = json.dumps({str(c.index): c.text for c in batch}, ensure_ascii=False, indent=0)
        prev = "\n".join(f"[{c.index}] {c.text}\n    → {c.translation}" for c in before) or "(start of video)"
        nxt = "\n".join(f"[{c.index}] {c.text}" for c in after) or "(end of video)"
        prompt = (
            f"Glossary (use these renderings):\n{gloss}\n\n"
            f"Previous subtitles, already translated (context only, do not output):\n{prev}\n\n"
            f"Subtitles to translate, keyed by id:\n{src}\n\n"
            f"Following subtitles (context only, do not output):\n{nxt}\n\n"
            "Rules:\n"
            f"- Return one JSON object with exactly {len(ids)} keys: {', '.join(ids)}. "
            f'Each value is {{"{key}": <that id\'s {name}, copied exactly>, "zh": <Chinese for those words>}}.\n'
            "- One translation per id, in order. Do not merge, split, skip, or add ids, even when an id "
            "holds only a few words.\n"
            f"- Each zh must express what is said in its own {key}, and nothing from the neighbouring ids. "
            "When a sentence spans several ids, read the whole sentence first, then give each id the part "
            "of the Chinese that corresponds to its own words; never pull words forward from a later id "
            "or push them into the next one.\n"
            "- Return JSON only."
        )
        src_by_id = {str(c.index): c.text for c in batch}
        # The whole batch shares one call budget, so a batch the model can never
        # get right costs a bounded number of generations, not dozens.
        for _ in range(2 if budget[0] > 0 else 0):
            budget[0] -= 1
            data = _parse_json(self.chat(prompt, max_tokens=4096))
            bad = [i for i in ids if not isinstance(data, dict) or not _valid_item(src_by_id[i], data.get(i), key)
                   or _echoes_other(i, data.get(i), src_by_id, key)]
            if not bad:
                return {i: clean_zh(data[i]["zh"]) for i in ids}
            self.retries += 1
            prompt += (f"\n\nYour previous reply was invalid: ids {', '.join(bad)} were missing, empty, "
                       f"untranslated, or their {key} did not match that id's {name} (text shifted to another "
                       f"id). Every id must carry its own {key} and the Chinese for it. Return all {len(ids)} ids.")
        if len(batch) > 1 and budget[0] > 0:
            # Halve the batch (each half keeps neighbours as context) rather than
            # dropping straight to context-free line-by-line translation.
            self.log(f"  batch {ids[0]}-{ids[-1]} failed validation; retrying in halves")
            mid = len(batch) // 2
            left = self._translate_batch(batch[:mid], before, batch[mid:] + after, gloss, budget)
            for c in batch[:mid]:
                c.translation = left[str(c.index)]
            right = self._translate_batch(batch[mid:], batch[:mid], after, gloss, budget)
            return {**left, **right}
        return {str(c.index): self._translate_one(c, before, after, gloss) for c in batch}

    def _translate_one(self, c: Cue, before, after, gloss) -> str:
        """Last resort for one cue. The reply is validated like any other; if it
        still fails, the cue keeps its source text and is reported, never left blank."""
        for _ in range(2):
            reply = self.chat(
                f"Glossary:\n{gloss}\n\nContext before: {' '.join(x.text for x in before) or '-'}\n"
                f"Context after: {' '.join(x.text for x in after) or '-'}\n\n"
                "Translate only this subtitle into Simplified Chinese. Reply with the translation only.\n\n"
                f"{c.text}",
                max_tokens=300,
            )
            reply = clean_zh(_unwrap_reply(reply))
            if _valid(c.text, reply, self.src):
                return reply
            self.retries += 1
        self.failed.append(c.index)
        return c.text

    def _shorten(self, c: Cue) -> str:
        reply = self.chat(
            "This Chinese subtitle is too long to read in time. Rewrite it in at most "
            f"{LINE_LIMIT['zh'] * MAX_LINES} Chinese characters, keeping every fact, name and number. "
            "Reply with the subtitle only.\n\n"
            f"{self.name}: {c.text}\nChinese: {c.translation}",
            max_tokens=200,
        )
        reply = clean_zh(reply)
        ok = (_valid(c.text, reply, self.src) and len(reply) < len(c.translation)
              and _same_numbers(_number_values(reply), _number_values(c.translation)))
        if not ok:
            self.retries += 1
        return reply if ok else c.translation


_CJK = re.compile(r"[\u3400-\u9fff]")
_HIRAGANA_KANJI = re.compile(r"[\u3041-\u309f\u3400-\u9fff]")
_ZH_NUMERALS = re.compile(r"[〇零一二两兩三四五六七八九十百千万萬亿億兆]")
_NEGATIONS = {"not", "no", "never", "nothing", "nobody", "none", "neither", "nor", "cannot", "without"}


def is_chinese(text: str) -> bool:
    """Chinese speech inside an English video: Chinese with at most a couple of
    English terms. "请不要按这个按钮。 It will explode." still needs translating.
    Kana means the speech is Japanese, not Chinese, so it must be translated."""
    if KANA.search(text):
        return False
    cjk = len(_CJK.findall(text))
    latin = len(re.findall(r"[A-Za-z]{2,}", text))
    return cjk > 0 and latin <= 2


def clean_zh(text: str) -> str:
    """Model output as one subtitle: no blank lines (a blank line ends an SRT
    cue), no line breaks (the writer wraps), no stray surrounding quotes."""
    lines = [l.strip() for l in str(text).splitlines() if l.strip()]
    out = ""
    for line in lines:
        wide = out and (_CJK.search(out[-1]) or _CJK.search(line[0]) or not out[-1].isalnum())
        out += line if not out or wide else " " + line
    out = out.strip()
    # Strip only when exactly one quote pair surrounds the whole line; two
    # separate quoted phrases (“A”和“B”) must keep their marks.
    pairs = {'"': '"', "“": "”"}
    if len(out) >= 2 and out[0] in pairs and out[-1] == pairs[out[0]]:
        quote = out[0]
        closing = pairs[quote]
        total = out.count(quote) if quote == closing else out.count(quote) + out.count(closing)
        if total == 2:
            out = out[1:-1].strip()
    return out


def _name_like(source: str) -> bool:
    """A short source that may legitimately stay in English: names and brands
    ("Rust.", "Kanye.", "GoPro", "OK"), not ordinary words ("We are ready.")."""
    words = re.findall(r"[A-Za-z][A-Za-z'’.-]*", source)
    return 0 < len(words) <= MAX_VERBATIM_WORDS and all(w[0].isupper() for w in words)


_CJK_DIGITS = {"〇": 0, "零": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
               "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
_SMALL_UNITS = {"十": 10, "百": 100, "千": 1000}
_LARGE_UNITS = {"万": 10**4, "萬": 10**4, "億": 10**8, "亿": 10**8, "兆": 10**12}
_NUM_CHARS = set("0123456789") | set(_CJK_DIGITS) | set(_SMALL_UNITS) | set(_LARGE_UNITS)
# A CJK-only numeral counts as a number only before a counter, so 一緒
# ("together") and 一方 ("on the other hand") are not read as 1.
_COUNTERS = set(
    "人个個円元岁歳年月日时時分秒次回度件台臺册冊枚杯匹头頭羽号號倍割位階級等本つ天周週"
    "场場遍趟顿頓份张張条條只隻把支枝根块塊片群批组組套双雙对對辆輛架艘间間层層页頁行列首篇章节節"
    "颗顆粒滴碗瓶罐箱包袋束捆堆美英欧歐港米克公升%％キメグトドユ")
# Lexical uses of numeral characters that are not quantities (including the
# Chinese "a/an" + counter phrases, which must not look like an extra "1").
_CJK_NUM_STOP = {
    "万一", "万万", "十分", "一度", "一番", "一个",
    "一场", "一次", "一位", "一种", "一名", "一项", "一件", "一条", "一只", "一片",
    "一边", "一面", "一头", "一份", "一家", "一套", "一双", "一对", "一批", "一群",
    "一段", "一节", "一章", "一篇", "一首", "一幅", "一门", "一支", "一阵",
    "一起", "一些", "一点", "一下", "一定", "一直", "一般", "一切", "一同", "一旦",
    "一向", "一时", "一体", "一贯", "一连", "一并", "一手", "一心", "一味", "一样", "一致",
}
# These are never quantities, so they are not even weak number candidates.
_NEVER_NUMBER = {"万一", "万万"}
_THOUSANDS = re.compile(r"(?<=\d)[,，](?=\d{3}(?:[,，]\d{3})*(?!\d))")
_PERCENT_ZH = re.compile(
    r"百分之((?:\d|[〇零一二两三四五六七八九十百千万億亿兆])+(?:[.点](?:\d|[〇零一二两三四五六七八九十])+)?)")
_BARE_NUMBER_UNITS = set("年月日時分秒")
_CN_DIGIT = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
_PROPORTIONS = {"一半": 50, "半分": 50}
_PROPORTION_SOURCE = re.compile(
    r"[%％]|割|パーセント|percent|半分|百分|[一二两三四五六七八九]成", re.I)
_QUOTED = re.compile(r"「([^」]*)」|『([^』]*)』|“([^”]*)”|\"([^\"]*)\"")
_KANA_RUN = re.compile(KANA.pattern + "+")
# Speech/translation frames around a quoted Japanese phrase: "说「…」",
# "这个词「…」". Meta text ("原文「…」") is not a translation.
_QUOTE_FRAME = re.compile(r"说|说道|表示|称为|称作|叫做|叫|意为|意思是|写着|写道|提到|引用|所谓|词")
_JA_GLOSSARY_STOP = {
    "さん", "ちゃん", "くん", "様", "さま", "先生", "先輩", "です", "ます", "でした", "ました",
    "する", "した", "いる", "ある", "こと", "もの", "これ", "それ", "あれ", "ここ", "そこ",
    "そして", "しかし", "でも", "から", "まで", "より", "だけ", "しか", "など", "ため", "よう",
    "そう", "どう", "あの", "この", "その", "えー", "ええと", "あのー", "んー",
}


def _int_value(text: str) -> int | None:
    """Arabic or CJK numeral string -> int. A run of bare digits is positional
    (一九八 -> 198); mixed with 十/百/千/万 it is multiplicative."""
    if not text:
        return 0
    if all(ch.isdigit() or ch in _CJK_DIGITS for ch in text):
        digits = [str(int(ch)) if ch.isdigit() else str(_CJK_DIGITS[ch]) for ch in text]
        return int("".join(digits))
    total = section = num = 0
    last_large = None
    for ch in text:
        if ch.isdigit():
            num = num * 10 + int(ch)
        elif ch in _CJK_DIGITS:
            num = _CJK_DIGITS[ch]
        elif ch in _SMALL_UNITS:
            section += (num or 1) * _SMALL_UNITS[ch]
            num = 0
        elif ch in _LARGE_UNITS:
            scale = _LARGE_UNITS[ch]
            if last_large is not None and scale >= last_large:
                return None  # malformed order: 万億, 億億
            section += num
            total += (section or 1) * scale
            section = num = 0
            last_large = scale
        else:
            return None
    return total + section + num


def _parse_number(text: str) -> float | None:
    text = text.strip()
    if not text:
        return None
    for sep in (".", "点"):
        if sep in text:
            mult = 1
            if text[-1] in _LARGE_UNITS:  # "1.5万" = 1.5 * 10,000
                mult = _LARGE_UNITS[text[-1]]
                text = text[:-1]
            whole, _, frac = text.partition(sep)
            if not frac or not all(ch.isdigit() or ch in _CJK_DIGITS for ch in frac):
                return None
            digits = "".join(str(int(ch)) if ch.isdigit() else str(_CJK_DIGITS[ch]) for ch in frac)
            base = _int_value(whole) if whole else 0
            if base is None:
                return None
            return (base + Fraction(int(digits), 10 ** len(digits))) * mult
    value = _int_value(text)
    return None if value is None else value


_NUMBER_MODIFIERS = ("最大", "最小", "約", "およそ", "以上", "以下", "未満", "超")


def _num_before(head: str) -> bool:
    """A number, possibly followed by a counter ("百人", "100人"), ends `head`."""
    if not head:
        return False
    if head[-1].isdigit() or head[-1] in _NUM_CHARS:
        return True
    return (head[-1] in _COUNTERS and len(head) >= 2
            and (head[-2].isdigit() or head[-2] in _NUM_CHARS))


def _range_before(before_text: str) -> bool:
    """A numeral is a range endpoint only when it follows a range marker that
    itself follows a number ("百から二百", "百人から二百", "五-十");
    "来たから一緒" is causal."""
    if not before_text:
        return False
    if before_text.endswith("から"):
        return _num_before(before_text[:-2])
    if before_text[-1] in "〜～~到至":
        return True
    if before_text[-1] in "-–—":
        return _num_before(before_text[:-1])
    return False


def _range_after(after_text: str) -> bool:
    return bool(after_text) and (
        after_text.startswith(("から", "まで")) or after_text[0] in "〜～~-–—到至")


def _number_values(text: str, allow_bare: bool = False,
                   weak: list[int | Fraction] | None = None) -> list[int | Fraction]:
    """Every strong quantity in the text, parsed by value: 1万 == 10000 == 一万,
    1,000 == 1000, 3.5万 == 35000, 百分之五十 == 50, 3割 == 30. Units and
    counters are not numbers. A CJK numeral without a counter is only strong
    when `allow_bare` (a bare source number or a range); lexical numerals such
    as 一个/一场 are collected in `weak` instead, so an exact copy of the
    source's number still wins over a stray "a/an"."""
    text = _THOUSANDS.sub("", unicodedata.normalize("NFKC", text))
    values: list[int | Fraction] = []
    for m in _PERCENT_ZH.finditer(text):
        value = _parse_number(m.group(1))
        if value is not None:
            values.append(value)
    text = _PERCENT_ZH.sub(" ", text)
    i, n = 0, len(text)
    while i < n:
        if text[i] not in _NUM_CHARS:
            i += 1
            continue
        start = i
        j = i
        while j < n:
            ch = text[j]
            if ch in _NUM_CHARS:
                j += 1
            elif ch in ".点" and j + 1 < n and text[j + 1] in _NUM_CHARS:
                j += 1
            else:
                break
        region, nxt = text[i:j], text[j:j + 1]
        i = j
        has_digit = any(ch.isdigit() for ch in region)
        key = region + nxt
        if not has_digit and key in _CJK_NUM_STOP:
            if weak is not None and key not in _NEVER_NUMBER:
                value = _parse_number(region)
                if value is not None:
                    weak.append(value)
            continue
        before_text = text[:start].rstrip()
        after_text = text[j:].lstrip()
        before_range = _range_before(before_text)
        after_range = _range_after(after_text)
        near_range = before_range or after_range
        modifier_before = before_text.endswith(_NUMBER_MODIFIERS)
        if (not has_digit and before_range and not after_range
                and not (nxt and nxt in _COUNTERS)
                and len(region) == 1 and region in _CJK_DIGITS):
            continue  # 百人から一斉: a bare 一 before a word, not a range endpoint
        if (not has_digit and not allow_bare and not (nxt and nxt in _COUNTERS)
                and not near_range and not modifier_before):
            continue  # a numeral character inside a word (一緒, 一方), not a quantity
        value = _parse_number(region)
        if value is None:
            continue
        if nxt == "割":  # 3割 = 30%
            value *= 10
        prev = text[start - 2] if start >= 2 else ""
        minus = start > 0 and text[start - 1] in "-−"
        if ((minus and not before_range
                and not (prev.isdigit() or prev in _NUM_CHARS
                         or (prev.isascii() and prev.isalpha())))
                or before_text.endswith(("マイナス", "負", "负"))):
            value = -value  # は-5 is negative; 百人-二百 and A-10 are not
        values.append(value)
    return values


def _same_numbers(a: list[int | Fraction], b: list[int | Fraction]) -> bool:
    return len(a) == len(b) and all(x == y for x, y in zip(sorted(a), sorted(b)))


def _is_bare_number(text: str) -> bool:
    """Only digits/numeral characters and punctuation, no words: "50", "五十",
    but not "一半", "一个人" or "百分之五十"."""
    return bool(text) and all(ch in _NUM_CHARS or not ch.isalnum() for ch in text)


def _has_proportion_words(text: str) -> bool:
    return any(word in text for word in _PROPORTIONS) or bool(
        re.search(r"[一二两三四五六七八九]成", text))


def _has_proportion_source(source: str) -> bool:
    return bool(_PROPORTION_SOURCE.search(source))


def _proportion_values(text: str, source: str) -> list[int]:
    """Qualitative proportions as percentage points: 一半/半分 = 50, 六成 = 60,
    and 全部/所有 = 100 only when the source is a percentage. Empty unless the
    source is about a proportion; a headcount is not a percentage."""
    if not _has_proportion_source(source):
        return []
    values = [v for word, v in _PROPORTIONS.items() if word in text]
    values += [_CN_DIGIT[m.group(1)] * 10 for m in re.finditer(r"([一二两三四五六七八九])成", text)]
    if re.search(r"[%％]", source) or "百分之" in source:
        values += [100 for word in ("全部", "所有", "百分百") if word in text]
    return list(dict.fromkeys(values))


def _bare_number_ok(source: str) -> bool:
    """A bare number may stand in for the whole source only when what remains
    after the number is a date/time classifier ("２０１９年" -> "2019"), not a
    currency or counter ("100円" -> "100" loses the yen)."""
    rest = "".join(ch for ch in source
                   if ch.isalnum() and not ch.isdigit()
                   and ch not in _SMALL_UNITS and ch not in _LARGE_UNITS and ch not in _CJK_DIGITS)
    return len(rest) <= 3 and all(ch in _BARE_NUMBER_UNITS for ch in rest)


def _quoted(text: str) -> list[str]:
    return [next(g for g in m.groups() if g is not None) for m in _QUOTED.finditer(text)]


def _unquoted(text: str) -> str:
    return _QUOTED.sub("", text)


def _foreign_script(text: str, source: str) -> bool:
    """True if the text uses letters from a script this project never writes
    (Korean, Cyrillic, Greek, Arabic...). Latin, CJK and kana are allowed, and
    so is any foreign letter the source itself contains (μm, α, a cited name)."""
    for ch in text:
        if ch.isalpha() and not ch.isascii() and not _CJK.match(ch) and not KANA.match(ch):
            if ch in source:
                continue
            if not unicodedata.name(ch, "").startswith(("LATIN", "CJK")):
                return True
    return False


def _valid(source: str, value, src: str = "en") -> bool:
    """A translation must have real content and, if the source has English words,
    contain Chinese. Only a name-like short source may come back unchanged; any
    other English copied into the Chinese track is a failure, not a translation.
    A Japanese source must come back as Chinese, not English ("ありがとう。" ->
    "Thank you."), and kana in its reply is Japanese left untranslated unless it
    is a quote of the same text. An English source may quote Japanese, but only
    kana that appears in the source (no invented Japanese)."""
    if not isinstance(value, str) or not value.strip():
        return False
    if not any(ch.isalnum() for ch in value):
        return False  # "。" or "..." is not a translation
    # Compare both sides normalised: "Ｔｈａｎｋ Ｙｏｕ" is English, "１２３" is 123.
    source, value = unicodedata.normalize("NFKC", source), unicodedata.normalize("NFKC", value)
    if _foreign_script(value, source):
        return False  # "100人です。" -> "100명입니다", "Спасибо"
    numbers_ok = False
    if src == "ja":
        outside, quotes = _unquoted(value), _quoted(value)
        if KANA.search(outside):
            return False  # kana outside a quote is Japanese left untranslated
        source_norm = _norm_echo(source)
        relevant = [q for q in quotes
                    if KANA.search(q) or (_norm_echo(q) and _norm_echo(q) in source_norm)]
        if relevant:
            source_len = sum(1 for ch in source if _CJK.match(ch) or KANA.match(ch))
            if not _CJK.search(outside):
                return False  # only a quote, nothing translated around it
            if re.search(r"原文|原话|原句", outside):
                return False  # meta text around a quote is not a translation
            for q in relevant:
                if KANA.search(q) and _norm_echo(q) not in source_norm:
                    return False  # an invented Japanese phrase
            if not _QUOTE_FRAME.search(outside):
                copied, seen = [], set()
                for q in relevant:
                    key = _norm_echo(q)
                    if key and key not in seen and key in source_norm:
                        seen.add(key)
                        copied.append(q)
                quoted_len = sum(1 for q in copied for ch in q
                                 if _CJK.match(ch) or KANA.match(ch))
                if source_len and quoted_len >= 0.8 * source_len:
                    return False  # near-copy with no translation frame around it
        if (re.search(r"[%％]|パーセント", source)
                and not (re.search(r"[%％]", value) or "百分之" in value)
                and _is_bare_number(value)):
            return False  # "50%" -> "50" drops what the number measures
        if ((re.search(r"[%％]", value) or "百分之" in value)
                and not re.search(r"[%％]|割|パーセント|半分", source)):
            return False  # "100人" -> "100%" invents a percentage
        source_weak: list[int | Fraction] = []
        value_weak: list[int | Fraction] = []
        source_numbers = _number_values(source, allow_bare=_bare_number_ok(source), weak=source_weak)
        value_numbers = _number_values(value, allow_bare=_bare_number_ok(source), weak=value_weak)
        if not source_numbers and re.search(r"\d", source):
            # A malformed source number (1万億) is not parsed; still compare the
            # raw digit strings so a changed number is not waved through.
            if _numbers(value) != _numbers(source):
                return False
        if _has_proportion_words(value) and not _has_proportion_source(source):
            return False  # a headcount is not a percentage
        source_props = _proportion_values(source, source)
        value_props = _proportion_values(value, source)
        expected = source_numbers or source_weak or source_props
        if expected:
            if value_numbers:
                if not _same_numbers(expected, value_numbers):
                    return False  # a wrong strong number is never masked
                if value_props and not set(value_props) <= set(expected):
                    return False  # "50%，六成" adds a contradictory proportion
                numbers_ok = True
            elif value_props and _same_numbers(expected, value_props):
                numbers_ok = True
            elif value_weak and _same_numbers(expected, value_weak):
                numbers_ok = True
            elif value_props or value_weak:
                return False
        if (_is_bare_number(value) and not re.search(r"[%％]", value)
                and "百分之" not in value and not _bare_number_ok(source)):
            return False  # a bare number replaces a source with a counter/unit
    elif KANA.search(value):
        if any(run not in source for run in _KANA_RUN.findall(value)):
            return False  # Japanese the source does not contain
    if src == "en":
        if (re.search(r"[%％]|percent", source, re.I)
                and not (re.search(r"[%％]", value) or "百分之" in value)
                and _is_bare_number(value)):
            return False
        if ((re.search(r"[%％]", value) or "百分之" in value)
                and not re.search(r"[%％]|割|パーセント|percent|半分", source, re.I)):
            return False
        value_weak: list[int | Fraction] = []
        source_numbers = _number_values(source)
        value_numbers = _number_values(value, weak=value_weak)
        if _has_proportion_words(value) and not _has_proportion_source(source):
            return False  # a headcount is not a percentage
        if not source_numbers and re.search(r"\d", source) and _numbers(value) != _numbers(source):
            return False  # an unparseable source number still guards the digits
        source_props = _proportion_values(source, source)
        value_props = _proportion_values(value, source)
        expected = source_numbers or source_props
        if expected:
            if value_numbers:
                if not _same_numbers(expected, value_numbers):
                    return False  # a wrong strong number is never masked
                if value_props and not set(value_props) <= set(expected):
                    return False
                numbers_ok = True
            elif value_props and _same_numbers(expected, value_props):
                numbers_ok = True
            elif value_weak and _same_numbers(expected, value_weak):
                numbers_ok = True
            elif value_props or value_weak:
                return False
        if (_is_bare_number(value) and not re.search(r"[%％]", value)
                and "百分之" not in value):
            # "100 dollars" -> "100" loses the unit; a year may stay bare.
            year = re.search(r"\b(?:1[0-9]{3}|2[0-9]{3})\b", source)
            unit_after = year and re.search(
                rf"\b{year.group(0)}\s+(?:dollars?|euros?|pounds?|yen|people|persons?|"
                rf"percent|meters?|metres?|kilometers?|miles?|kilos?|kilograms?|grams?|tons?|"
                rf"hours?|minutes?|seconds?|days?|weeks?|months?|years?|degrees?|times?|units?)\b",
                source, re.I)
            date_context = year and not unit_after and re.search(
                r"\b(?:in|since|by|from|until|during|year|circa|of|january|february|march|"
                r"april|may|june|july|august|september|october|november|december)\b", source, re.I)
            if not (_is_bare_number(source) or date_context):
                return False
    if (src != "ja" and _norm_echo(value) == _norm_echo(source)
            and (KANA.search(source) or len(_CJK.findall(source)) > 3
                 or len(_norm_echo(source).split()) > MAX_VERBATIM_WORDS)):
        return False  # a Japanese/Chinese sentence copied verbatim into an English track
    if src == "ja" and not _CJK.search(value):
        # Only a name in katakana or Latin letters ("スイッチ" -> "Switch") or a
        # bare number may stay out of Chinese; hiragana or kanji means words
        # that have a Chinese translation ("購入方法" -> "How to buy" is not one).
        if re.search(r"[A-Za-z]", value):
            if _HIRAGANA_KANJI.search(source) or not _name_like(value):
                return False
        elif not re.search(r"\d", value):
            return False
    if re.search(r"[A-Za-z]", source) and not _CJK.search(value):
        if not re.search(r"[A-Za-z]", value):
            # "40 percent." -> "40%。": digits and symbols only, so nothing was copied;
            # the number check below still applies.
            return bool(re.search(r"\d", value)) and _numbers(value) == _numbers(source)
        return _name_like(source) and value.strip().strip("。.!！?？") == source.strip().strip(".!?")
    # Mostly English with a Chinese character tacked on ("We will ship tomorrow. 好").
    # Only ordinary (lowercase) words count: names and terms such as Rust or
    # Docker are rightly kept in English.
    src_words = {w.lower() for w in re.findall(r"[A-Za-z]{3,}", source) if w[0].islower()}
    copied = [w for w in re.findall(r"[A-Za-z]{3,}", value) if w.lower() in src_words]
    if src_words and len(copied) >= 0.6 * len(src_words) and (len(copied) >= 4 or len(_CJK.findall(value)) <= 1):
        return False
    # A number in the source must survive in some form (digits or Chinese numerals),
    # unless the parsed/proportion comparison above already matched it.
    if (re.search(r"\d", source) and not re.search(r"\d", value)
            and not _ZH_NUMERALS.search(value) and not numbers_ok):
        return False
    return True


def _numbers(text: str) -> list[str]:
    return sorted(re.findall(r"\d+(?:[.,]\d+)*", text))


def _norm_echo(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)  # ＡＩ == AI, ｶﾞｲﾄﾞ == ガイド
    return re.sub(r"[^\w']+", " ", text.lower().replace("’", "'")).strip()


def _echo_tokens(text: str) -> list[str]:
    """Words to compare an echo by; text written without spaces (Japanese) is
    compared character by character, Latin words and numbers inside it whole."""
    out: list[str] = []
    for w in _norm_echo(text).split():
        if any(unicodedata.east_asian_width(ch) in "WF" for ch in w):
            out += re.findall(r"[a-z0-9']+|\w", w)
        else:
            out.append(w)
    return out


def _valid_item(source: str, item, key: str = "en") -> bool:
    """The echoed source must be this id's source; that anchors each
    translation to its own cue so content cannot drift to a neighbour. Small
    copying slips are tolerated, but never a changed number or negation
    ("not sell" -> "sell", "100" -> "900")."""
    if not isinstance(item, dict) or not _valid(
            source, clean_zh(item.get("zh", "")) if isinstance(item.get("zh"), str) else None, key):
        return False
    echo, src = _echo_tokens(str(item.get(key, ""))), _echo_tokens(source)
    if echo == src:
        return True
    if key == "ja":
        # One character can be a negation (使用不可 -> 使用可): no slips tolerated.
        return False
    # Tolerate a dropped or added word or two ("the", "okay"), never a changed one
    # ("drug A" -> "drug B"), and never a lost number or negation.
    ops = SequenceMatcher(None, echo, src, autojunk=False).get_opcodes()
    if any(tag == "replace" for tag, *_ in ops):
        return False
    changed = [w for tag, i1, i2, j1, j2 in ops if tag != "equal" for w in echo[i1:i2] + src[j1:j2]]
    return len(changed) <= 2 and not any(
        w in _NEGATIONS or w.endswith("n't") or re.search(r"\d", w) for w in changed)


def _unwrap_reply(reply: str) -> str:
    """A one-line translation request sometimes comes back as JSON or with a
    label ("Translation: ..."); keep only the translation, or nothing."""
    text = reply.strip()
    if "{" in text and "}" in text:
        data = _parse_json(text)
        if isinstance(data, dict):
            for key in ("zh", "translation", "text"):
                if isinstance(data.get(key), str):
                    return data[key]
        return ""
    return re.sub(r"^(?:translation|chinese|中文|翻译|译文)\s*[:：]\s*", "", text, flags=re.I)


def _echoes_other(i: str, item, src_by_id: dict[str, str], key: str = "en") -> bool:
    """The echo is exactly another cue's source (and not this one's): the model
    swapped neighbours, e.g. "the first part" / "the second part" of a story."""
    if not isinstance(item, dict):
        return False
    echo = _norm_echo(str(item.get(key, "")))
    return echo != _norm_echo(src_by_id[i]) and any(
        echo == _norm_echo(s) for j, s in src_by_id.items() if j != i)


def glossary_terms(data, transcript: str, into: dict[str, str], key: str = "en") -> dict[str, str]:
    """Add valid glossary entries from a model reply: a list of {key, "zh"}
    string pairs whose source term actually occurs in the transcript. Anything
    malformed ({"terms": null}, numbers, blanks) is skipped, never fatal."""
    terms = data.get("terms") if isinstance(data, dict) else None
    if not isinstance(terms, list):
        return into
    for t in terms:
        if not isinstance(t, dict):
            continue
        en, zh = t.get(key), t.get("zh")
        if not (isinstance(en, str) and isinstance(zh, str) and en.strip() and clean_zh(zh)):
            continue
        if key == "ja" and len(en.strip()) < 2:
            continue  # a lone kanji (東) matches inside ordinary words (東京都)
        if key == "ja" and en.strip() in _JA_GLOSSARY_STOP:
            continue  # honourifics and function words are not terminology
        # Whole words only: "AI" must not match inside "said".
        if re.search(rf"(?<![A-Za-z0-9]){re.escape(en.strip())}(?![A-Za-z0-9])", transcript, re.I):
            into.setdefault(en.strip(), clean_zh(zh))
    return into


def _parse_json(text: str):
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        return json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None
