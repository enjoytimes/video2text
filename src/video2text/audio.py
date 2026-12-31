"""Audio extraction and voice-activity-based chunking."""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000


def extract_audio(video: Path, wav_out: Path | None = None) -> np.ndarray:
    """Decode the first audio stream of `video` to 16 kHz mono float32.

    Decodes once, straight from the source, so there is no intermediate lossy
    re-encode. If `wav_out` is given, a lossless PCM copy is kept for review.
    """
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg not found on PATH (brew install ffmpeg)")
    cmd = [
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
        "-i", str(video), "-map", "0:a:0", "-vn",
        "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "f32le", "-",
    ]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {proc.stderr.decode(errors='replace').strip()}")
    audio = np.frombuffer(proc.stdout, dtype=np.float32).copy()
    if audio.size == 0:
        raise RuntimeError(f"no audio stream found in {video}")
    if wav_out is not None:
        _write_wav(wav_out, audio)
    return audio


def _write_wav(path: Path, audio: np.ndarray) -> None:
    import wave

    pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(pcm.tobytes())


@dataclass
class Chunk:
    start: float  # seconds, absolute
    end: float
    speech: list[tuple[float, float]] = field(default_factory=list)  # VAD speech regions inside

    @property
    def duration(self) -> float:
        return self.end - self.start

    def speech_between(self, start: float, end: float) -> float:
        """Seconds of VAD-detected speech in [start, end]; the whole span if unknown."""
        if not self.speech:
            return max(0.0, end - start)
        return sum(max(0.0, min(e, end) - max(s, start)) for s, e in self.speech)


def vad_chunks(
    audio: np.ndarray,
    max_chunk_sec: float = 40.0,
    max_gap_sec: float = 2.0,
    pad_sec: float = 0.25,
) -> list[Chunk]:
    """Cut audio into speech chunks at pauses using Silero VAD.

    Speech regions are merged while the chunk stays under `max_chunk_sec` and the
    pause between regions is under `max_gap_sec`; long pauses and non-speech
    (music, silence) are left out entirely, so the ASR never sees them and cannot
    hallucinate text over them. The aligner limit is 5 min, so 40 s is safe.
    """
    import torch
    from silero_vad import get_speech_timestamps, load_silero_vad

    model = load_silero_vad()
    regions = get_speech_timestamps(
        torch.from_numpy(audio),
        model,
        sampling_rate=SAMPLE_RATE,
        threshold=0.5,
        min_speech_duration_ms=250,
        min_silence_duration_ms=300,
        max_speech_duration_s=max_chunk_sec,
        speech_pad_ms=int(pad_sec * 1000),
        return_seconds=True,
    )
    total = len(audio) / SAMPLE_RATE
    chunks: list[Chunk] = []
    for r in regions:
        start, end = max(0.0, float(r["start"])), min(total, float(r["end"]))
        if chunks and start - chunks[-1].end <= max_gap_sec and end - chunks[-1].start <= max_chunk_sec:
            chunks[-1].end = end
            chunks[-1].speech.append((start, end))
        else:
            chunks.append(Chunk(start, end, [(start, end)]))
    return chunks


def slice_audio(audio: np.ndarray, chunk: Chunk) -> np.ndarray:
    return audio[int(chunk.start * SAMPLE_RATE): int(chunk.end * SAMPLE_RATE)]
