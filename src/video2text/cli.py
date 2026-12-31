"""Command line entry point: `video2text VIDEO [options]`."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .asr import DEFAULT_ALIGNER_MODEL, DEFAULT_ASR_MODEL
from .translate import DEFAULT_TRANSLATOR_MODEL


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="video2text",
        description="Caption a video (English, Japanese or Chinese) and translate English and Japanese to "
                    "Chinese, fully local. Video: English -> en/zh .srt + .md + bilingual en-zh.srt; "
                    "Japanese -> bilingual ja-zh.srt + ja-zh.md only; Chinese -> zh .srt + .md. "
                    "Existing .srt: English -> en.md + zh.srt + zh.md + en-zh.srt; Japanese -> ja-zh.srt + ja-zh.md; "
                    "Chinese -> zh.md.",
    )
    p.add_argument("videos", nargs="+", metavar="FILE", help="video/audio file(s), or existing .srt subtitle file(s)")
    p.add_argument("-o", "--out-dir", help="output directory (default: next to each video)")
    p.add_argument("-l", "--language", choices=["auto", "en", "zh", "ja"], default="auto",
                   help="source language (default: auto-detect)")
    p.add_argument("-c", "--context", default="",
                   help="hint text for the recogniser: names, jargon, topic (improves rare-word accuracy)")
    p.add_argument("--bilingual-md", action="store_true",
                   help="also write <name>.en-zh.md with English and Chinese paragraphs together (English source; "
                        "Japanese always gets <name>.ja-zh.md)")
    p.add_argument("--keep-cues", action="store_true",
                   help="SRT input: never re-cut auto-caption fragments into sentences; translate cue by cue")
    p.add_argument("--no-itn", action="store_true",
                   help="video mode: keep English numbers as the recogniser wrote them (\"one thousand\") "
                        "instead of digits")
    p.add_argument("--keep-audio", action="store_true", help="keep the extracted audio as <name>.16k.wav")
    p.add_argument("--max-chunk", type=float, default=40.0, metavar="SEC",
                   help="max seconds of audio per recognition chunk (default: 40)")
    p.add_argument("--no-resume", action="store_true",
                   help="video mode: recognise again even if a saved recognition of this file exists")
    p.add_argument("--asr-model", default=DEFAULT_ASR_MODEL)
    p.add_argument("--aligner-model", default=DEFAULT_ALIGNER_MODEL)
    p.add_argument("--translator-model", default=DEFAULT_TRANSLATOR_MODEL,
                   help="any mlx-lm chat model (smaller/faster: mlx-community/Qwen3.5-9B-MLX-4bit)")
    args = p.parse_args(argv)

    from .pipeline import transcribe_video, translate_srt
    from .srt import srt_stem

    # Outputs are named <out-dir>/<stem>.<lang>.<ext>; two inputs with the same
    # stem (talk.en.srt + talk.zh.srt, or talk.mp4 + talk.en.srt) would overwrite
    # each other, so refuse before any model is loaded.
    seen: dict[tuple[Path, str], str] = {}
    for f in args.videos:
        path = Path(f).expanduser().resolve()
        key = (Path(args.out_dir).expanduser().resolve() if args.out_dir else path.parent,
               srt_stem(path) if path.suffix.lower() == ".srt" else path.stem)
        if key in seen:
            p.error(f"{seen[key]} and {f} would write the same output files ({key[1]}.*); "
                    "process them separately with different -o directories")
        seen[key] = f

    failed = 0
    for video in args.videos:
        log = lambda m: print(m, file=sys.stderr, flush=True)  # noqa: E731
        try:
            if video.lower().endswith(".srt"):
                files = translate_srt(
                    video, args.out_dir, language=args.language,
                    translator_model=args.translator_model, bilingual_md=args.bilingual_md,
                    resegment=not args.keep_cues, log=log,
                )
            else:
                files = transcribe_video(
                    video, args.out_dir,
                    language=args.language, context=args.context,
                    asr_model=args.asr_model, aligner_model=args.aligner_model,
                    translator_model=args.translator_model, max_chunk_sec=args.max_chunk,
                    bilingual_md=args.bilingual_md, keep_audio=args.keep_audio,
                    itn=not args.no_itn, resume=not args.no_resume, log=log,
                )
        except Exception as e:  # keep going with the next file in a batch
            failed += 1
            print(f"error: {video}: {e}", file=sys.stderr)
            continue
        for path in files.values():
            print(path)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
