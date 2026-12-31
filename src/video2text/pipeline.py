"""End-to-end: video -> captions -> (translation) -> SRT + Markdown."""

from __future__ import annotations

import json
import os
import shlex
import time
from pathlib import Path

from .asr import DEFAULT_ALIGNER_MODEL, DEFAULT_ASR_MODEL, lang_code, transcribe_chunks
from .audio import SAMPLE_RATE, extract_audio, vad_chunks
from .segment import Cue, build_cues, merge_flash_cues
from .srt import source_digest
from .translate import DEFAULT_TRANSLATOR_MODEL, Translator
from .writers import hms, paragraphs, write_bilingual_md, write_bilingual_srt, write_md, write_srt

LANGUAGE_ARG = {"auto": None, "en": "English", "zh": "Chinese", "ja": "Japanese"}
LANGUAGE_NAME = {"en": "English", "zh": "Chinese", "ja": "Japanese"}

# Bump when recognition output changes meaningfully, so a saved recognition
# from older code is redone instead of resumed.
RECOGNITION_VERSION = 3  # 3: Japanese gets its own branch (older reports call it "en")

# Every file a run may write, so a re-run can clear what an earlier run left.
OUTPUT_KINDS = ("en.srt", "en.md", "zh.srt", "zh.md", "en-zh.srt", "en-zh.md", "ja-zh.srt", "ja-zh.md",
                "report.json")


def _publish(path: Path, write, *args) -> Path:
    """Write via a temporary file and rename, so a crash never leaves a
    half-written file that looks finished."""
    tmp = path.with_name(f".{path.name}.part")
    try:
        write(tmp, *args)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


def _write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _guard_outputs(inputs: list[Path], outputs: list[Path]) -> None:
    for o in outputs:
        if any(o.resolve() == i.resolve() for i in inputs):
            raise ValueError(f"output {o.name} would overwrite the input; use -o or rename the input")


def _clear_stale(out: Path, stem: str, keep: set[str], inputs: list[Path]) -> None:
    """Remove files an earlier run wrote that this run will not rewrite, so new
    English is never shipped next to old Chinese. Only files that run's report
    lists as its own outputs are touched, never the user's own subtitles."""
    try:
        old = json.loads((out / f"{stem}.report.json").read_text(encoding="utf-8")).get("outputs", [])
    except (OSError, ValueError, AttributeError):
        return
    for kind in old if isinstance(old, list) else []:
        path = out / f"{stem}.{kind}"
        if kind in OUTPUT_KINDS and kind not in keep and all(path.resolve() != i.resolve() for i in inputs):
            path.unlink(missing_ok=True)


def _mark_started(report_path: Path) -> None:
    """Before a re-run touches any published file, drop the old "complete" mark
    (keeping its list of outputs for _clear_stale), so a crash halfway is never
    taken for a finished run."""
    try:
        old = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    outputs = old.get("outputs", []) if isinstance(old, dict) else []
    _publish(report_path, _write_json, {"status": "started", "outputs": outputs})


def _input_id(path: Path) -> dict:
    st = path.stat()
    return {"path": str(path), "size": st.st_size, "mtime_ns": st.st_mtime_ns}


def _retry_hint(args: list[str]) -> str:
    return shlex.join(["video2text", *args])


def _option_args(**opts) -> list[str]:
    """CLI flags reproducing these settings (defaults omitted), for the
    "run this again" hint: a resumed run must use the same settings."""
    flag = {"language": "-l", "context": "-c", "asr_model": "--asr-model", "aligner_model": "--aligner-model",
            "translator_model": "--translator-model", "max_chunk_sec": "--max-chunk"}
    defaults = {"language": "auto", "context": "", "asr_model": DEFAULT_ASR_MODEL,
                "aligner_model": DEFAULT_ALIGNER_MODEL, "translator_model": DEFAULT_TRANSLATOR_MODEL,
                "max_chunk_sec": 40.0}
    args: list[str] = []
    for key, value in opts.items():
        if key in flag and value != defaults[key]:
            args += [flag[key], str(value)]
    switches = {"bilingual_md": "--bilingual-md", "keep_audio": "--keep-audio", "no_itn": "--no-itn",
                "keep_cues": "--keep-cues"}
    args += [switches[k] for k, v in opts.items() if k in switches and v]
    return args


def transcribe_video(
    video: str | Path,
    out_dir: str | Path | None = None,
    *,
    language: str = "auto",
    context: str = "",
    asr_model: str = DEFAULT_ASR_MODEL,
    aligner_model: str = DEFAULT_ALIGNER_MODEL,
    translator_model: str = DEFAULT_TRANSLATOR_MODEL,
    max_chunk_sec: float = 40.0,
    bilingual_md: bool = False,
    keep_audio: bool = False,
    itn: bool = True,
    resume: bool = True,
    log=print,
) -> dict[str, Path]:
    """Caption a video and write SRT + Markdown files.

    English source -> <stem>.en.srt/.en.md, <stem>.zh.srt/.zh.md (translated) and <stem>.en-zh.srt (both).
    Japanese source -> <stem>.ja-zh.srt and <stem>.ja-zh.md (Japanese with Chinese) only.
    Chinese source -> <stem>.zh.srt/.zh.md only.
    <stem>.report.json says "status": "recognised" once the speech is recognised
    (English: the source-language files are written; Japanese: its cues are kept
    in the report) and "complete" when everything is. With `resume`, a run whose
    report is "recognised" for the same input and settings continues with the
    translation instead of recognising the speech again.
    Returns a mapping of output kind to file path.
    """
    from .srt import read_srt

    t0 = time.time()
    video = Path(video).expanduser().resolve()
    if not video.is_file():
        raise FileNotFoundError(video)
    out = Path(out_dir).expanduser().resolve() if out_dir else video.parent
    out.mkdir(parents=True, exist_ok=True)
    stem = video.stem
    files: dict[str, Path] = {}
    report_path = out / f"{stem}.report.json"
    wav = out / f"{stem}.16k.wav" if keep_audio else None
    _guard_outputs([video], [out / f"{stem}.{k}" for k in OUTPUT_KINDS] + ([wav] if wav else []))

    settings = {"recognition_version": RECOGNITION_VERSION, "asr": asr_model, "aligner": aligner_model, "language": language,
                "context": context, "itn": itn, "max_chunk_sec": max_chunk_sec}
    asr_name = asr_model.split("/")[-1]
    saved = _resumable(report_path, video, settings) if resume else None

    if saved:
        src = saved["src"]
        duration, speech = saved["duration_sec"], saved["speech_sec"]
        lang_name, review_flags = saved["language"], saved["review_flags"]
        log(f"Resuming: {LANGUAGE_NAME[src]} captions for {video.name} are already saved; translating them")
        if src == "ja":
            cues = [Cue(i, start, end, text) for i, (start, end, text) in enumerate(saved["pending_cues"], 1)]
        else:
            cues = read_srt(out / f"{stem}.{src}.srt")
            files[f"{src}.srt"], files[f"{src}.md"] = out / f"{stem}.{src}.srt", out / f"{stem}.{src}.md"
        if wav:  # the audio export does not depend on recognition; honour it
            extract_audio(video, wav)
            files["audio"] = wav
    else:
        log(f"Extracting audio from {video.name} ...")
        audio = extract_audio(video, wav)
        if wav:
            files["audio"] = wav
        duration = len(audio) / SAMPLE_RATE

        chunks = vad_chunks(audio, max_chunk_sec=max_chunk_sec)
        speech = sum(c.duration for c in chunks)
        log(f"Audio {hms(duration)}, {len(chunks)} speech chunks ({speech:.0f}s of speech)")
        if not chunks:
            raise RuntimeError("no speech detected in the audio track")

        transcript = transcribe_chunks(
            audio, chunks, language=LANGUAGE_ARG[language], context=context,
            asr_model=asr_model, aligner_model=aligner_model, log=log,
        )
        lang_name = transcript.language
        src = lang_code(lang_name)
        if src == "en" and lang_name != "English":
            log(f"  warning: detected {lang_name}; treating it as the source and translating to Chinese")
        review_flags = [
            {"start": hms(c.chunk.start), "end": hms(c.chunk.end), "language": c.language,
             "flags": c.flags, "text": c.text, **({"raw_text": c.raw_text} if c.raw_text != c.text else {})}
            for c in transcript.chunks if c.flags
        ]

        words = transcript.words
        if not words:
            # Nothing to publish; an empty subtitle file reported as success hides the problem.
            raise RuntimeError(f"no speech could be recognised in {video.name} "
                               f"({speech:.0f}s detected as speech; music or noise?)")
        if src == "en" and itn:
            from .itn import normalise_numbers

            words = normalise_numbers(words)
        cues = build_cues(words, src, duration)
        log(f"Built {len(cues)} subtitle cues ({lang_name})")

        _mark_started(report_path)
        _clear_stale(out, stem, keep={*_source_kinds(src), "report.json"}, inputs=[video])

    meta = f"Source: {video.name} · Language: {lang_name} · Duration: {hms(duration)} · ASR: {asr_name}"
    paras = paragraphs(cues, src)
    if _source_kinds(src):
        if not saved:
            files[f"{src}.srt"] = _publish(out / f"{stem}.{src}.srt", write_srt, cues, src)
        if not saved or not files[f"{src}.md"].is_file():  # on resume, rebuilt from the saved captions
            files[f"{src}.md"] = _publish(out / f"{stem}.{src}.md", write_md, stem, meta, paras, src)
    report = {
        "status": "recognised",
        "video": str(video),
        "input": _input_id(video),
        "settings": settings,
        "src": src,
        "language": lang_name,
        "duration_sec": round(duration, 2),
        "speech_sec": round(speech, 2),
        "cues": len(cues),
        "models": {"asr": asr_model, "aligner": aligner_model,
                   "translator": None if src == "zh" else translator_model},
        "glossary": {},
        "translation_failures": [],
        "translation_retries": 0,
        "review_flags": review_flags,
        "outputs": _source_kinds(src) + ["report.json"],
    }
    if src == "ja":
        report["source_sha256"] = source_digest([c.text for c in cues])
        report["pending_cues"] = [[round(c.start, 3), round(c.end, 3), c.text] for c in cues]
    files["report"] = _publish(report_path, _write_json, report)
    if review_flags:
        log(f"  {len(review_flags)} chunk(s) flagged for review — see {report_path.name}")

    if src != "zh":
        retry = [str(video), "-o", str(out)] + _option_args(
            language=language, context=context, asr_model=asr_model, aligner_model=aligner_model,
            translator_model=translator_model, max_chunk_sec=max_chunk_sec, no_itn=not itn,
            bilingual_md=bilingual_md, keep_audio=keep_audio)
        # List the translation files before writing them, so a crash midway
        # leaves them to be cleared by the next run.
        planned = _translation_kinds(src, bilingual_md)
        _publish(report_path, _write_json, {**report, "outputs": report["outputs"] + planned})
        glossary, failures, retries = _translate(cues, translator_model, log, src, retry_hint=(
            f"The {LANGUAGE_NAME[src]} captions are saved; run the same command again to translate them "
            f"without re-recognising: {_retry_hint(retry)}"))
        zh_meta = f"{meta} · Translation: {translator_model.split('/')[-1]} (machine translation)"
        files.update(_write_translation(out, stem, cues, paras, zh_meta, bilingual_md, src))
        report["glossary"], report["translation_failures"] = glossary, failures
        report["translation_retries"] = retries
        report["outputs"] += [k for k in planned if k in files]

    report.pop("pending_cues", None)
    report["status"] = "complete"
    report["elapsed_sec"] = round(time.time() - t0, 1)
    _publish(report_path, _write_json, report)
    log(f"Done in {report['elapsed_sec']}s")
    return files


def _resumable(report_path: Path, video: Path, settings: dict) -> dict | None:
    """The saved report, if it is a finished recognition of this exact input
    with these settings whose captions are still on disk."""
    try:
        saved = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if (not isinstance(saved, dict) or saved.get("status") != "recognised"
            or saved.get("input") != _input_id(video) or saved.get("settings") != settings
            or saved.get("src") not in ("en", "ja")):
        return None
    if saved["src"] == "ja":
        return saved if isinstance(saved.get("pending_cues"), list) and saved["pending_cues"] else None
    stem = report_path.name[: -len(".report.json")]
    if not (report_path.parent / f"{stem}.en.srt").is_file():
        return None
    return saved


def _source_kinds(src: str) -> list[str]:
    """Source-language files published once the speech is recognised. Japanese is
    only published side by side with its Chinese, so until then its cues live in
    the report."""
    return [] if src == "ja" else [f"{src}.srt", f"{src}.md"]


def _translation_kinds(src: str, bilingual_md: bool) -> list[str]:
    if src == "ja":
        return ["ja-zh.srt", "ja-zh.md"]
    return ["zh.srt", "zh.md", "en-zh.srt"] + (["en-zh.md"] if bilingual_md else [])


def _translate(cues, translator_model: str, log, src: str, retry_hint: str) -> tuple[dict, list[dict], int]:
    translator = None
    try:
        translator = Translator(translator_model, log=log, src=src)
        try:
            log("Building glossary ...")
            glossary = translator.build_glossary(cues)
            log(f"  {len(glossary)} glossary terms")
            log("Translating ...")
            translator.translate(cues, glossary)
        finally:
            translator.close()
    except Exception as e:
        retries = getattr(translator, "retries", 0)
        raise RuntimeError(f"translation failed ({e}; {retries} validation retries). {retry_hint}") from e
    return glossary, _report_failures(translator, cues, log), getattr(translator, "retries", 0)


def _write_translation(out: Path, stem: str, cues, paras, zh_meta: str, bilingual_md: bool,
                       src: str = "en") -> dict[str, Path]:
    if src == "ja":  # Japanese is only ever published with its Chinese
        return {
            "ja-zh.srt": _publish(out / f"{stem}.ja-zh.srt", write_bilingual_srt, cues, "ja"),
            "ja-zh.md": _publish(out / f"{stem}.ja-zh.md", write_bilingual_md, stem, zh_meta, paras, "ja"),
        }
    files = {
        "zh.srt": _publish(out / f"{stem}.zh.srt", write_srt, cues, "zh", True),
        "zh.md": _publish(out / f"{stem}.zh.md", write_md, stem, zh_meta, paras, "zh", True),
        "en-zh.srt": _publish(out / f"{stem}.en-zh.srt", write_bilingual_srt, cues),
    }
    if bilingual_md:
        files["en-zh.md"] = _publish(out / f"{stem}.en-zh.md", write_bilingual_md, stem, zh_meta, paras)
    return files


def translate_srt(
    srt_path: str | Path,
    out_dir: str | Path | None = None,
    *,
    language: str = "auto",
    translator_model: str = DEFAULT_TRANSLATOR_MODEL,
    bilingual_md: bool = False,
    resegment: bool = True,
    log=print,
) -> dict[str, Path]:
    """Turn an existing SRT into Markdown (and a Chinese translation for English or Japanese).

    English SRT -> <stem>.en.md, <stem>.zh.srt, <stem>.zh.md, <stem>.en-zh.srt.
    Japanese SRT -> <stem>.ja-zh.srt, <stem>.ja-zh.md. Original cues are kept
    1:1, unless they are rolling auto-captions (overlapping or roll-up) and
    `resegment` is on: then repeats are removed, overlaps trimmed and English is
    re-cut into sentence-based cues before translation.
    Chinese SRT -> <stem>.zh.md (normalised to Simplified Chinese).
    Both also write <stem>.report.json ("status": "complete" when done).
    """
    from opencc import OpenCC

    from .srt import (cues_to_words, dedupe_rolling, detect_language, looks_rolling, read_srt,
                      remove_overlaps, rolling_stats, srt_stem)

    t0 = time.time()
    srt_path = Path(srt_path).expanduser().resolve()
    if not srt_path.is_file():
        raise FileNotFoundError(srt_path)
    if srt_path.name.lower().endswith((".en-zh.srt", ".ja-zh.srt")):
        raise ValueError(f"{srt_path.name} is a bilingual subtitle file; pass the single-language .srt instead")
    out = Path(out_dir).expanduser().resolve() if out_dir else srt_path.parent
    out.mkdir(parents=True, exist_ok=True)
    stem = srt_stem(srt_path)

    cues = read_srt(srt_path)
    detected = detect_language(cues) if language == "auto" else language
    src = detected
    if src == "zh":
        kinds = ["zh.md"]
    else:
        kinds = (["en.md"] if src == "en" else []) + _translation_kinds(src, bilingual_md)
    _guard_outputs([srt_path], [out / f"{stem}.{k}" for k in kinds + ["report.json"]])

    if not resegment:
        log("  --keep-cues: cues kept exactly as in the file")
    elif looks_rolling(cues, src):
        overlaps, repeats = rolling_stats(cues, src)
        log(f"  rolling auto-captions detected ({overlaps:.0%} of cues overlap, {repeats:.0%} repeat the previous one)")
        cues, n = dedupe_rolling(cues, src)
        if n:
            log(f"  removed repeated text from {n} roll-up cues")
        if (n := remove_overlaps(cues)):
            log(f"  trimmed {n} overlapping cues so only one shows at a time")
        cues = merge_flash_cues(cues)  # a trimmed cue can end where it starts
        if src == "en":
            before = len(cues)
            cues = build_cues(cues_to_words(cues), "en", cues[-1].end)
            log(f"  re-cut {before} fragments into {len(cues)} sentence-based cues")
    else:
        log("  regular subtitles: cues kept 1:1")
    duration = cues[-1].end
    log(f"Read {len(cues)} cues from {srt_path.name} ({LANGUAGE_NAME[src]}, {hms(duration)})")
    meta = f"Source: {srt_path.name} · Language: {LANGUAGE_NAME[src]} · Duration: {hms(duration)}"
    paras = paragraphs(cues, src)
    files: dict[str, Path] = {}
    report = {"status": "recognised", "srt": str(srt_path), "input": _input_id(srt_path), "src": src,
              "cues": len(cues), "translation_failures": [], "translation_retries": 0,
              "outputs": kinds + ["report.json"]}
    if src == "ja":
        report["source_sha256"] = source_digest([c.text for c in cues])
    _mark_started(out / f"{stem}.report.json")
    # Old Chinese is cleared before translating, so a failed re-run never leaves
    # it next to the new English under a "complete" report.
    _clear_stale(out, stem, keep={"report.json"} | ({kinds[0]} if src != "ja" else set()), inputs=[srt_path])

    if src == "zh":
        cc = OpenCC("t2s")
        for c in cues:
            c.text = cc.convert(c.text)
        files["zh.md"] = _publish(out / f"{stem}.zh.md", write_md, stem, meta, paras, "zh")
    else:
        if src == "en":
            files["en.md"] = _publish(out / f"{stem}.en.md", write_md, stem, meta, paras, "en")
        _publish(out / f"{stem}.report.json", _write_json, report)  # outputs lists the planned files
        retry = [str(srt_path), "-o", str(out)] + _option_args(
            language=language, translator_model=translator_model, bilingual_md=bilingual_md,
            keep_cues=not resegment)
        _, report["translation_failures"], report["translation_retries"] = _translate(
            cues, translator_model, log, src, retry_hint=f"Run again to retry: {_retry_hint(retry)}")
        zh_meta = f"{meta} · Translation: {translator_model.split('/')[-1]} (machine translation)"
        files.update(_write_translation(out, stem, cues, paras, zh_meta, bilingual_md, src))
    report["status"] = "complete"
    files["report"] = _publish(out / f"{stem}.report.json", _write_json, report)
    log(f"Done in {time.time() - t0:.1f}s")
    return files


def _report_failures(translator: Translator, cues, log) -> list[dict]:
    """Cues the translator could not translate are left in the source language;
    say so loudly instead of shipping them silently."""
    by_index = {c.index: c for c in cues}
    failed = [{"cue": i, "start": hms(by_index[i].start), "text": by_index[i].text}
              for i in translator.failed if i in by_index]
    if failed:
        log(f"  WARNING: {len(failed)} cue(s) could not be translated and were left in the source language:")
        for f in failed[:20]:
            log(f"    #{f['cue']} [{f['start']}] {f['text']}")
    return failed
