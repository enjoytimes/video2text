"""Pipeline file handling: inputs never overwritten, honest status, resume, wrapper batches."""
import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from video2text import pipeline
from video2text.asr import ChunkResult, Transcript, Word
from video2text.audio import Chunk

REPO = Path(__file__).resolve().parents[1]
CAPTION = REPO / "scripts/caption.sh"
SRT = "1\n00:00:01,000 --> 00:00:03,000\n{}\n\n2\n00:00:04,000 --> 00:00:06,000\n{}\n"


def _fake_media(monkeypatch, transcript):
    monkeypatch.setattr(pipeline, "extract_audio", lambda video, wav=None: np.zeros(16000 * 10, np.float32))
    monkeypatch.setattr(pipeline, "vad_chunks", lambda audio, **k: [Chunk(0, 10, [(0, 10)])])
    monkeypatch.setattr(pipeline, "transcribe_chunks", lambda *a, **k: transcript)


class FakeTranslator:
    fail = False

    def __init__(self, model, log=print, src="en"):
        self.failed = []
        FakeTranslator.src = src

    def build_glossary(self, cues):
        return {}

    def translate(self, cues, glossary):
        if FakeTranslator.fail:
            raise MemoryError("out of memory")
        for c in cues:
            c.translation = "你好。"

    def close(self):
        pass


def _english():
    words = [Word("Hello", 1, 1.5, True, chunk_start=True), Word("there.", 1.5, 2, True)]
    return Transcript("English", [ChunkResult(Chunk(0, 10), "English", "Hello there.", words)])


def test_keep_audio_never_overwrites_a_wav_input(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(pipeline, "extract_audio", lambda v, wav=None: seen.setdefault("wav", wav) and 1 / 0)
    clip = tmp_path / "clip.wav"
    clip.write_bytes(b"RIFF")
    with pytest.raises(ZeroDivisionError):
        pipeline.transcribe_video(clip, keep_audio=True, log=lambda m: None)
    assert seen["wav"].name == "clip.16k.wav" and clip.read_bytes() == b"RIFF"


def test_nothing_recognised_is_an_error_not_an_empty_success(tmp_path, monkeypatch):
    _fake_media(monkeypatch, Transcript("English", [ChunkResult(Chunk(0, 10), "English", "")]))
    video = tmp_path / "v.mp4"
    video.write_bytes(b"x")
    with pytest.raises(RuntimeError, match="no speech could be recognised"):
        pipeline.transcribe_video(video, log=lambda m: None)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["v.mp4"]


def test_failed_translation_leaves_a_resumable_run(tmp_path, monkeypatch):
    _fake_media(monkeypatch, _english())
    monkeypatch.setattr(pipeline, "Translator", FakeTranslator)
    video = tmp_path / "my talk $(x).mp4"
    video.write_bytes(b"x")
    FakeTranslator.fail = True
    with pytest.raises(RuntimeError) as e:
        pipeline.transcribe_video(video, log=lambda m: None)
    assert "'" + str(video) + "'" in str(e.value)  # quoted, safe to paste into a shell
    report = json.loads((tmp_path / "my talk $(x).report.json").read_text())
    assert report["status"] == "recognised"
    assert not (tmp_path / "my talk $(x).zh.srt").exists()

    FakeTranslator.fail = False
    monkeypatch.setattr(pipeline, "transcribe_chunks", lambda *a, **k: pytest.fail("recognised again"))
    files = pipeline.transcribe_video(video, log=lambda m: None)
    assert json.loads(files["report"].read_text())["status"] == "complete"
    assert "你好" in files["zh.srt"].read_text()
    assert not any(p.name.endswith(".part") for p in tmp_path.iterdir())


def test_rerun_clears_its_own_stale_translation_only(tmp_path, monkeypatch):
    _fake_media(monkeypatch, _english())
    monkeypatch.setattr(pipeline, "Translator", FakeTranslator)
    FakeTranslator.fail = False
    video = tmp_path / "t.mp4"
    video.write_bytes(b"x")
    pipeline.transcribe_video(video, bilingual_md=True, log=lambda m: None)
    mine = tmp_path / "t.zh.srt"
    assert mine.exists()
    FakeTranslator.fail = True
    with pytest.raises(RuntimeError):
        pipeline.transcribe_video(video, resume=False, log=lambda m: None)
    assert not mine.exists() and not (tmp_path / "t.en-zh.md").exists()  # no old Chinese next to new English


def test_chinese_srt_input_is_accepted_and_untouched(tmp_path):
    src = tmp_path / "talk.zh.srt"
    src.write_text(SRT.format("你好，世界。", "我們開始吧。"), encoding="utf-8")
    before = src.read_bytes()
    files = pipeline.translate_srt(src, log=lambda m: None)
    assert src.read_bytes() == before
    assert "我们开始吧" in files["zh.md"].read_text()
    assert json.loads(files["report"].read_text())["status"] == "complete"


def test_bilingual_srt_is_refused_as_input(tmp_path):
    src = tmp_path / "talk.en-zh.srt"
    src.write_text(SRT.format("你好。\nHello.", "再见。\nBye."), encoding="utf-8")
    with pytest.raises(ValueError, match="bilingual"):
        pipeline.translate_srt(src, log=lambda m: None)


# --- caption.sh -------------------------------------------------------------

def _run(*args, cwd):
    return subprocess.run(["bash", str(CAPTION), *args], cwd=cwd, capture_output=True, text=True, timeout=120)


def _complete_report(folder: Path, stem: str, base: str, src: Path | None = None):
    """A finished report for folder/base; `src` is the file before it is moved in."""
    folder.mkdir(exist_ok=True)
    st = (src or folder / base).stat()
    (folder / f"{stem}.zh.md").write_text("x")
    (folder / f"{stem}.report.json").write_text(json.dumps({
        "status": "complete", "video": str(folder / base), "outputs": ["zh.md", "report.json"],
        "input": {"path": str(folder / base), "size": st.st_size, "mtime_ns": st.st_mtime_ns}}))


@pytest.mark.skipif(not shutil.which("uv"), reason="needs uv")
def test_wrapper_moves_and_skips_finished_files_even_with_a_leading_dash(tmp_path):
    (tmp_path / "-clip.mp4").write_bytes(b"x")
    _complete_report(tmp_path / "-clip", "-clip", "-clip.mp4", tmp_path / "-clip.mp4")
    r = _run("-clip.mp4", cwd=tmp_path)
    assert (tmp_path / "-clip" / "-clip.mp4").exists()
    assert r.stdout.strip() == f"RESULT\tskipped\t{tmp_path.resolve()}/-clip"


@pytest.mark.skipif(not shutil.which("uv"), reason="needs uv")
def test_wrapper_refuses_two_inputs_with_one_stem_before_moving_anything(tmp_path):
    for name in ("talk.mp4", "talk.mov"):
        (tmp_path / name).write_bytes(b"x")
    r = _run("talk.mp4", "talk.mov", "--", "missing.mp4", cwd=tmp_path)
    assert r.returncode == 1
    lines = r.stdout.strip().splitlines()
    assert [l.split("\t")[1] for l in lines] == ["conflict", "conflict", "missing"]
    assert (tmp_path / "talk.mp4").exists() and (tmp_path / "talk.mov").exists()  # neither was moved


@pytest.mark.skipif(not shutil.which("uv"), reason="needs uv")
def test_wrapper_uses_the_same_stem_as_video2text(tmp_path):
    (tmp_path / "talk.english.SRT").write_text("x")
    _complete_report(tmp_path / "talk", "talk", "talk.english.SRT", tmp_path / "talk.english.SRT")
    r = _run("talk.english.SRT", cwd=tmp_path)
    assert r.stdout.strip().endswith("\tskipped\t" + str(tmp_path.resolve() / "talk"))


@pytest.mark.skipif(not shutil.which("uv"), reason="needs uv")
def test_wrapper_redoes_a_changed_input_or_missing_outputs(tmp_path):
    folder = tmp_path / "v"
    folder.mkdir()
    (folder / "v.mp4").write_bytes(b"x")
    _complete_report(folder, "v", "v.mp4")
    (folder / "v.mp4").write_bytes(b"different")  # replaced after captioning
    r = _run(str(folder / "v.mp4"), cwd=tmp_path)
    assert "\tskipped\t" not in r.stdout  # it ran (and failed on the fake video)
    _complete_report(folder, "v", "v.mp4")
    (folder / "v.zh.md").unlink()
    r = _run(str(folder / "v.mp4"), cwd=tmp_path)
    assert "\tskipped\t" not in r.stdout


def test_rerun_marks_the_old_report_unfinished_before_touching_files(tmp_path, monkeypatch):
    _fake_media(monkeypatch, _english())
    monkeypatch.setattr(pipeline, "Translator", FakeTranslator)
    FakeTranslator.fail = False
    video = tmp_path / "t.mp4"
    video.write_bytes(b"x")
    pipeline.transcribe_video(video, log=lambda m: None)
    seen = []
    real = pipeline._clear_stale
    monkeypatch.setattr(pipeline, "_clear_stale", lambda out, stem, **k: (
        seen.append(json.loads((out / f"{stem}.report.json").read_text())["status"]), real(out, stem, **k)))
    pipeline.transcribe_video(video, resume=False, log=lambda m: None)
    assert seen == ["started"]


def test_retry_hint_keeps_every_setting(tmp_path, monkeypatch):
    _fake_media(monkeypatch, _english())
    monkeypatch.setattr(pipeline, "Translator", FakeTranslator)
    FakeTranslator.fail = True
    video = tmp_path / "t.mp4"
    video.write_bytes(b"x")
    with pytest.raises(RuntimeError) as e:
        pipeline.transcribe_video(video, context="Grant Cardone", language="en", itn=False,
                                  max_chunk_sec=30.0, log=lambda m: None)
    for part in ("-c 'Grant Cardone'", "-l en", "--no-itn", "--max-chunk 30.0"):
        assert part in str(e.value)
    FakeTranslator.fail = False


def test_resume_rebuilds_missing_markdown_and_exports_audio(tmp_path, monkeypatch):
    _fake_media(monkeypatch, _english())
    monkeypatch.setattr(pipeline, "Translator", FakeTranslator)
    video = tmp_path / "t.mp4"
    video.write_bytes(b"x")
    FakeTranslator.fail = True
    with pytest.raises(RuntimeError):
        pipeline.transcribe_video(video, keep_audio=True, log=lambda m: None)
    FakeTranslator.fail = False
    (tmp_path / "t.en.md").unlink()
    exported = []
    monkeypatch.setattr(pipeline, "extract_audio", lambda v, wav=None: exported.append(wav))
    monkeypatch.setattr(pipeline, "transcribe_chunks", lambda *a, **k: pytest.fail("recognised again"))
    files = pipeline.transcribe_video(video, keep_audio=True, log=lambda m: None)
    assert (tmp_path / "t.en.md").is_file() and exported == [tmp_path / "t.16k.wav"] and "audio" in files
