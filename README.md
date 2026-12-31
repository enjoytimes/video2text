# video2text

Caption a video **fully locally** on Apple Silicon and get SRT + Markdown files.

| Source speech | Output |
|---|---|
| English | `name.en.srt`, `name.en.md`, `name.zh.srt`, `name.zh.md` (Chinese is machine-translated), `name.en-zh.srt` (Chinese above English in each cue) |
| Japanese | `name.ja-zh.srt` (Chinese above Japanese in each cue), `name.ja-zh.md` (Japanese paragraph, then its Chinese); no single-language files |
| Chinese | `name.zh.srt`, `name.zh.md` |

Already have subtitles? Pass an `.srt` instead of a video (no speech recognition, original timing kept). Rolling YouTube-style auto-captions (overlapping or repeating the previous cue) are detected automatically: repeats are removed, overlaps trimmed and English is re-cut into sentences before translation. Regular subtitles are translated cue by cue; `--keep-cues` forces that for any file. Cues the translator cannot handle are kept in the source language (English or Japanese) and listed as a warning, never left blank.

| SRT language | Output |
|---|---|
| English | `name.en.md`, `name.zh.srt`, `name.zh.md`, `name.en-zh.srt` |
| Japanese | `name.ja-zh.srt`, `name.ja-zh.md` |
| Chinese | `name.zh.md` (normalised to Simplified Chinese) |

Every run also writes `name.report.json`: `"status"` (`recognised` once the source-language files are
written, `complete` when everything is), detected language, models used, the translation glossary, cues
left untranslated, how many translation attempts validation rejected (`translation_retries`) and any
audio flagged for human review (possible hallucination, cut-off or missing text). Files are written atomically, so a crash never leaves a half-written file. If translation fails,
running the same command again resumes from the saved English captions, or for Japanese the cues kept in
the report until it is complete (`--no-resume` to recognise again).

## Install

Requires macOS on Apple Silicon, [uv](https://docs.astral.sh/uv/) and ffmpeg (`brew install ffmpeg uv`).

```bash
uv sync                     # creates .venv with Python 3.12
uv tool install -e .        # optional: puts `video2text` on your PATH
```

Models download from Hugging Face on first use (~6 GB for speech, ~20 GB for the translator).

## Use

```bash
video2text talk.mp4                         # outputs next to the video
video2text talk.mp4 -o out/ --bilingual-md  # + name.en-zh.md for proofreading
video2text *.mp4 -o out/                    # batch
video2text subs.en.srt -o out/              # existing SRT -> Markdown (+ Chinese translation if English)
video2text lecture.mp4 -c "Kubernetes, etcd, Dr. Chen"   # hint rare names/terms
video2text clip.mp4 -l zh                   # force language instead of auto-detect
video2text clip.mp4 -l ja                   # known Japanese: avoids kanji-only ambiguity
video2text talk.mp4 --translator-model mlx-community/Qwen3.5-9B-MLX-4bit  # faster, lighter
```

Without `uv tool install`, prefix commands with `uv run` (e.g. `uv run video2text talk.mp4`).

From Python:

```python
from video2text import transcribe_video, translate_srt
files = transcribe_video("talk.mp4", "out/")   # {"en.srt": Path(...), ...}
files = translate_srt("subs.en.srt", "out/")   # {"en.md": ..., "zh.srt": ..., "zh.md": ...}
```

## How it works

1. **ffmpeg** decodes the audio once to 16 kHz mono.
2. **Silero VAD** finds speech and cuts ≤40 s chunks at pauses; silence and music are never sent to the recogniser (the main source of hallucinated text).
3. **Qwen3-ASR-1.7B** (MLX, bf16) transcribes each chunk with punctuation and detects the language; the majority language by speech time picks the output branch. The library's repetition guard is made stricter (it stopped decoding when a phrase was said just twice, dropping the rest of the chunk); every stop on repetition or the token limit is flagged, and decoder loops are collapsed.
4. **Qwen3-ForcedAligner-0.6B** gives per-word / per-character timestamps. If a chunk still ends early with VAD speech after its last word, that speech is recognised again from the start of the sentence and merged in; anything still missing is flagged.
5. Words become cues at sentence ends and pauses, within reading limits (≤42 chars/line English, ≤16 chars/line Chinese, ≤13 chars/line Japanese, 2 lines, ≤7 s). Chinese is normalised to Simplified (OpenCC) and wrapped at word boundaries (jieba); Japanese is aligned word by word (nagisa) and wrapped where a phrase ending in kana meets kanji or katakana.
6. **English and Japanese:** a local LLM (default `Qwen3.5-35B-A3B-4bit` via mlx-lm) builds a glossary of names/terms from the whole transcript, then translates 12 cues at a time with surrounding context, returning JSON keyed by cue id (validated; falls back line-by-line). Over-long lines get a shortening pass.

The transcript itself is never "corrected" by an LLM — that tends to invent the expected word.

## Japanese notes

- Auto-detection is text-aware (hiragana outside quotes, speech-time weighting), but kanji-only
  speech has no language signal. For a known Japanese video, pass `-l ja`.
- Quoted Japanese is accepted only when the quote appears in the source and the surrounding line is
  actually translated. Validation is conservative; `translation_retries` in the report shows how
  often a translation was rejected.
- A Japanese run writes `source_sha256` into the report. `video2text-score` uses it to check that the
  `.ja-zh.md` came from the same run; without it, a weaker content check is used.
- Numeric and proportion checks are heuristic: they compare quantities (万/億, commas, percentages,
  Chinese numerals), but unusual ranges or lexical numerals may need a manual look.
- Forced `-l` chooses the output branch; a chunk whose recogniser label differs may still be aligned
  under its own label.
- If translation fails hard, the retry count appears in the error message but not in the saved report.

## Check accuracy on your own videos

Hand-correct a 2–3 minute sample, then:

```bash
video2text-score reference.txt out/name.en.srt      # English → WER
video2text-score reference.txt out/name.zh.srt      # Chinese → CER
video2text-score reference.txt out/name.ja-zh.md    # Japanese → CER (source line only)
```

Both sides are normalised the same way (case, punctuation, spacing, Traditional→Simplified for Chinese,
hesitations). A bilingual `en-zh` hypothesis is scored on its English line. Japanese must be scored from
the `.ja-zh.md` sibling: the SRT does not store the source/translation boundary, so the scorer refuses
rather than report a silently wrong number. The Markdown source is also checked against the SRT body, so a
stale sibling from an older run is rejected instead of scored.

## Batch folder helper

`scripts/caption.sh` moves each input video or `.srt` into its own subfolder, skips already-completed runs, and writes bilingual Markdown alongside subtitles:

```sh
./scripts/caption.sh talk1.mp4 talk2.mp4
```

## License

MIT License — see [LICENSE](LICENSE).
