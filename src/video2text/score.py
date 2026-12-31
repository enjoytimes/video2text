"""Accuracy check: `video2text-score REFERENCE HYPOTHESIS [--lang en|zh|ja]`.

REFERENCE is your hand-corrected transcript (.txt, .srt or .md); HYPOTHESIS is
the tool's output. Reports WER for English and CER for Chinese or Japanese, after
the same normalisation on both sides (case, punctuation, spacing, filler words
like uh/um/嗯/えーと, gonna/going to, Traditional->Simplified).

A bilingual `name.en-zh.*` hypothesis is scored on its English line. Japanese is
scored from the `.ja-zh.md` sibling: the SRT does not store the source/translation
boundary, and the sibling's source is checked against the SRT body so a stale
Markdown file from another run is rejected.
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from pathlib import Path

_BILINGUAL = re.compile(r"\.(en|ja)-zh\.(srt|md)$", re.I)
_NAMED_LANG = re.compile(r"\.(en|ja|zh)(?:-zh)?\.(?:srt|md|txt)$", re.I)


def _named_language(path: Path) -> str | None:
    """The language in the filename ("talk.ja-zh.md" -> ja), before any guess."""
    match = _NAMED_LANG.search(path.name)
    return match.group(1).lower() if match else None


def _bilingual_md_source(path: Path) -> str:
    """The source paragraph of write_bilingual_md: every non-empty line after a
    ### heading, up to the blank line before the Chinese paragraph."""
    out = []
    lines = path.read_text(encoding="utf-8").splitlines()
    i = 0
    while i < len(lines):
        if not lines[i].startswith("### "):
            i += 1
            continue
        i += 1
        while i < len(lines) and not lines[i].strip():
            i += 1
        para = []
        while i < len(lines) and lines[i].strip() and not lines[i].startswith("### "):
            para.append(lines[i].strip())
            i += 1
        if para:
            out.append(" ".join(para))
    return " ".join(out)


def _english_line(line: str) -> bool:
    """An English source line: no CJK/kana and at least one letter or digit.
    A Chinese translation with a Latin brand ("我们用 Kubernetes 部署") has
    CJK and is not mistaken for the source; a numeric line ("100") is."""
    cjk = len(re.findall(r"[㐀-鿿぀-ヿ]", line))
    return cjk == 0 and bool(re.search(r"[A-Za-z0-9]", line))


def _source_in_srt(source: str, path: Path) -> bool:
    """True when the Markdown source is a subsequence of the SRT body: the two
    files come from the same run, even if the SRT also contains the translation."""
    want = [ch for ch in source if ch.isalnum()]
    if not want:
        return False
    chars = (ch for body in _srt_bodies(path) for line in body for ch in line if ch.isalnum())
    return all(ch in chars for ch in want)


def _report_digest(path: Path) -> str | None:
    """The source hash the pipeline saved for this SRT's run, if any."""
    if not path.name.endswith(".ja-zh.srt"):
        return None
    stem = path.name[: -len(".ja-zh.srt")]
    try:
        data = json.loads((path.with_name(f"{stem}.report.json")).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    digest = data.get("source_sha256") if isinstance(data, dict) else None
    return digest if isinstance(digest, str) else None


def _srt_bodies(path: Path) -> list[list[str]]:
    """Body lines of each cue, with the next cue's number removed (the same
    numbered-file rule as read_srt)."""
    from .srt import _TIME, _decode

    text = _decode(path.read_bytes(), path).replace("\r\n", "\n").replace("\r", "\n")
    lines = text.split("\n")
    blocks: list[list[str]] = []
    numbered, last_index = True, 0
    for no, line in enumerate(lines, 1):
        if _TIME.match(line):
            if blocks:
                body = blocks[-1]
                while body and not body[-1].strip():
                    body.pop()
                last = body[-1].strip() if body else ""
                if numbered and last.isdigit() and (
                        len(body) == 1 or not body[-2].strip() or last == str(last_index + 1)):
                    last_index = int(last)
                    body.pop()
            else:
                numbered = no >= 2 and lines[no - 2].strip().isdigit()
                last_index = int(lines[no - 2].strip()) if numbered else 0
            blocks.append([])
        elif blocks:
            blocks[-1].append(line)
    return [[l.strip() for l in b if l.strip()] for b in blocks]


def _bilingual_srt_source(path: Path, lang: str) -> str:
    """Source lines of a bilingual SRT. Japanese always comes from the fresh
    Markdown sibling: the SRT does not store the source/translation boundary,
    so an all-kanji source cannot be separated safely. English can be split by
    script when no Markdown exists."""
    md = path.with_suffix(".md")
    if md.is_file() and md.stat().st_mtime >= path.stat().st_mtime:
        source = _bilingual_md_source(md)
        expected = _report_digest(path)
        if expected is not None:
            from .srt import source_digest

            if source_digest([source]) != expected:
                raise ValueError(
                    f"{path.name}: the Markdown sibling does not match this run's report; "
                    f"score the .ja-zh.md itself or regenerate it")
        if not _source_in_srt(source, path):
            raise ValueError(
                f"{path.name}: the Markdown sibling does not match this SRT; "
                f"score the .ja-zh.md itself or regenerate it")
        return source
    if lang == "ja":
        raise ValueError(
            f"{path.name}: the SRT does not store the Japanese source/translation split; "
            f"score the .ja-zh.md sibling or pass a single-language Japanese SRT")
    out = []
    for lines in _srt_bodies(path):
        if not lines:
            continue
        if all(_english_line(line) for line in lines):
            raise ValueError(
                f"{path.name}: cannot identify the English source line; "
                f"pass a single-language English SRT")
        candidates = [i for i, l in enumerate(lines)
                      if _english_line(l) and all(_english_line(x) for x in lines[i:])]
        if not candidates:
            raise ValueError(
                f"{path.name}: cannot identify the English source line; "
                f"pass a single-language English SRT")
        # Start at the first English line with a letter: a digits-only line
        # before it belongs to the translation ("这是版本 / 100 / Version 100").
        with_letter = [i for i in candidates if re.search(r"[A-Za-z]", lines[i])]
        k = with_letter[0] if with_letter else candidates[0]
        # A digits-only line just before the source belongs to the source unless
        # the source repeats those digits ("100 people arrived" vs "Version 100").
        while k > 0 and _english_line(lines[k - 1]) and not re.search(r"[A-Za-z]", lines[k - 1]):
            prev_digits = re.sub(r"\D", "", lines[k - 1])
            if (prev_digits and prev_digits not in re.sub(r"\D", "", lines[k])
                    and lines[k][:1].islower()):
                k -= 1
            else:
                break
        out.append(" ".join(lines[k:]))
    return " ".join(out)


def read_text(path: Path) -> str:
    bilingual = _BILINGUAL.search(path.name)
    if bilingual:
        lang, ext = bilingual.group(1).lower(), bilingual.group(2).lower()
        return _bilingual_md_source(path) if ext == "md" else _bilingual_srt_source(path, lang)
    if path.suffix.lower() == ".srt":
        from .srt import read_srt

        return " ".join(c.text for c in read_srt(path))
    raw = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".md":
        lines = [l for l in raw.splitlines() if l.strip() and not l.lstrip().startswith(("#", ">"))]
        return " ".join(lines)
    return raw


# Hesitations: verbatim captions keep them, edited subtitles drop them, and they
# carry no meaning, so they are removed from both sides before scoring.
FILLERS_EN = {"uh", "um", "umm", "uhm", "erm", "er", "ah", "mhm", "mm", "hmm", "hm"}
FILLERS_ZH = set("嗯呃")
FILLERS_JA = re.compile(r"えーと|えーっと|ええと|えっと|ええっと|んー+|あのー+|そのー+|(?<!まあ)まあ(?=\s|$)")
# Informal spellings of the same words (ASR and human subtitlers pick either).
CONTRACTIONS_EN = {"gonna": "going to", "gotta": "got to", "wanna": "want to", "kinda": "kind of",
                   "sorta": "sort of", "'cause": "because", "cuz": "because"}


def normalise(text: str, lang: str) -> list[str]:
    text = unicodedata.normalize("NFKC", text).lower().replace("’", "'")
    text = text.replace(">>", " ")
    text = "".join(" " if unicodedata.category(c)[0] in "PSZC" and c != "'" else c for c in text)
    if lang == "ja":
        return [c for c in FILLERS_JA.sub("", text) if not c.isspace()]
    if lang == "zh":
        from opencc import OpenCC

        text = OpenCC("t2s").convert(text)
        return [c for c in text if not c.isspace() and c not in FILLERS_ZH]
    words = [CONTRACTIONS_EN.get(w, w) for w in text.split() if w not in FILLERS_EN]
    return " ".join(words).split()


def edit_ops(ref: list[str], hyp: list[str]) -> tuple[int, int, int]:
    """Levenshtein alignment -> (substitutions, deletions, insertions)."""
    from rapidfuzz.distance import Levenshtein

    ops = [op for op, _, _ in Levenshtein.editops(ref, hyp)]
    return ops.count("replace"), ops.count("delete"), ops.count("insert")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="video2text-score", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("reference")
    p.add_argument("hypothesis")
    p.add_argument("--lang", choices=["en", "zh", "ja"], help="default: guessed from the reference")
    args = p.parse_args(argv)

    ref_path, hyp_path = Path(args.reference), Path(args.hypothesis)
    try:
        ref_text = read_text(ref_path)
        hyp_text = read_text(hyp_path)
    except (OSError, ValueError) as e:
        print(f"error: {e}")
        return 1
    if args.lang:
        lang = args.lang
    else:
        # The output filename knows its language even when the text is all
        # kanji; fall back to hiragana (not katakana: Chinese uses katakana too).
        lang = _named_language(hyp_path) or _named_language(ref_path)
        if lang is None:
            lang = "ja" if re.search(r"[ぁ-ゟ]", ref_text) else (
                "zh" if re.search(r"[一-鿿]", ref_text) else "en")
    ref, hyp = normalise(ref_text, lang), normalise(hyp_text, lang)
    sub, dele, ins = edit_ops(ref, hyp)
    unit = "CER" if lang in ("zh", "ja") else "WER"
    rate = (sub + dele + ins) / max(1, len(ref))
    print(f"{unit}: {rate:.2%}  (ref {len(ref)} {'chars' if lang in ('zh', 'ja') else 'words'}; "
          f"sub {sub}, del {dele}, ins {ins})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
