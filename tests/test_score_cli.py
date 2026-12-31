import pytest

from video2text.cli import main
from video2text.score import edit_ops, normalise


def test_normalise_fillers_and_contractions():
    assert normalise("Um, we're gonna ship it, uh, today.", "en") == ["we're", "going", "to", "ship", "it", "today"]
    assert normalise("嗯，我們開始", "zh") == list("我们开始")


def test_edit_ops():
    assert edit_ops("a b c".split(), "a x c d".split()) == (1, 0, 1)


def test_cli_refuses_colliding_outputs(tmp_path, capsys):
    for name in ("talk.en.srt", "talk.zh.srt"):
        (tmp_path / name).write_text("1\n00:00:01,000 --> 00:00:02,000\nHi.\n")
    with pytest.raises(SystemExit):
        main([str(tmp_path / "talk.en.srt"), str(tmp_path / "talk.zh.srt")])
    assert "would write the same output files" in capsys.readouterr().err


def test_japanese_normalise_and_bilingual_source_extraction(tmp_path):
    from video2text.score import read_text

    assert normalise("えーと、今日は", "ja") == list("今日は")
    assert normalise("開発を進める。動く。", "ja") == list("開発を進める動く")
    md = tmp_path / "x.ja-zh.md"
    md.write_text("# x\n\n> meta\n\n### [00:00:01]\n\n今日はいい天気です。\n\n今天天气很好。\n",
                  encoding="utf-8")
    assert read_text(md) == "今日はいい天気です。"
    srt = tmp_path / "x.ja-zh.srt"
    srt.write_text("1\n00:00:01,000 --> 00:00:02,000\n今天天气很好。\n今日はいい天気です。\n",
                   encoding="utf-8")
    import os

    os.utime(md, None)  # the Markdown sibling is fresh
    assert read_text(srt) == "今日はいい天気です。"  # the Markdown sibling is preferred
    md.unlink()
    with pytest.raises(ValueError, match="does not store the Japanese source"):
        read_text(srt)  # the SRT alone cannot separate the source from the translation


def test_srt_cue_numbers_do_not_leak_into_the_source(tmp_path):
    from video2text.score import _srt_bodies

    srt = tmp_path / "x.ja-zh.srt"
    srt.write_text(
        "1\n00:00:01,000 --> 00:00:02,000\n你好。\nこんにちは。\n\n"
        "2\n00:00:03,000 --> 00:00:04,000\n再见。\nさようなら。\n", encoding="utf-8")
    assert _srt_bodies(srt) == [["你好。", "こんにちは。"], ["再见。", "さようなら。"]]


def test_english_srt_cue_numbers_do_not_leak_into_the_source(tmp_path):
    from video2text.score import read_text

    srt = tmp_path / "x.en-zh.srt"
    srt.write_text(
        "1\n00:00:01,000 --> 00:00:02,000\n你好。\nHello.\n\n"
        "2\n00:00:03,000 --> 00:00:04,000\n再见。\nGoodbye.\n", encoding="utf-8")
    assert read_text(srt) == "Hello. Goodbye."


def test_bilingual_markdown_keeps_a_wrapped_source_paragraph(tmp_path):
    from video2text.score import read_text

    md = tmp_path / "x.ja-zh.md"
    md.write_text("# x\n\n### [00:00:01]\n\n今日は\nいい天気です。\n\n今天天气很好。\n",
                  encoding="utf-8")
    assert read_text(md) == "今日は いい天気です。"


def test_language_comes_from_the_filename_before_the_text(tmp_path, capsys):
    from video2text.score import main as score_main

    ref = tmp_path / "ref.txt"
    ref.write_text("開発\n", encoding="utf-8")
    hyp = tmp_path / "x.ja-zh.md"
    hyp.write_text("# x\n\n### [00:00:01]\n\n开発\n\n开发。\n", encoding="utf-8")
    assert score_main([str(ref), str(hyp)]) == 0
    assert "CER: 50.00%" in capsys.readouterr().out


def test_japanese_fillers_but_not_maamaa():
    assert normalise("えーっと、今日は", "ja") == list("今日は")
    assert normalise("まあまあです", "ja") == list("まあまあです")


def test_bilingual_srt_without_md_refuses_an_ambiguous_source(tmp_path):
    from video2text.score import read_text

    srt = tmp_path / "x.ja-zh.srt"
    srt.write_text("1\n00:00:01,000 --> 00:00:02,000\n你好。\n開発。\n", encoding="utf-8")
    with pytest.raises(ValueError, match="does not store the Japanese source"):
        read_text(srt)


def test_english_source_is_not_confused_with_a_chinese_line_containing_latin(tmp_path):
    from video2text.score import read_text

    srt = tmp_path / "x.en-zh.srt"
    srt.write_text(
        "1\n00:00:01,000 --> 00:00:02,000\n我们用 Kubernetes 部署。\nWe deploy with Kubernetes.\n",
        encoding="utf-8")
    assert read_text(srt) == "We deploy with Kubernetes."


def test_maamaa_survives_normalisation():
    assert normalise("まあまあ。", "ja") == list("まあまあ")
    assert normalise("まあ、いい", "ja") == list("いい")


def test_english_srt_accepts_numeric_and_brand_source_lines(tmp_path):
    from video2text.score import read_text

    numeric = tmp_path / "a.en-zh.srt"
    numeric.write_text("1\n00:00:01,000 --> 00:00:02,000\n一百。\n100\n", encoding="utf-8")
    assert read_text(numeric) == "100"
    model = tmp_path / "b.en-zh.srt"
    model.write_text("1\n00:00:01,000 --> 00:00:02,000\n版本。\nVersion\n100\n", encoding="utf-8")
    assert read_text(model) == "Version 100"
    duplicate = tmp_path / "c.en-zh.srt"
    duplicate.write_text("1\n00:00:01,000 --> 00:00:02,000\nKubernetes.\nKubernetes.\n",
                         encoding="utf-8")
    with pytest.raises(ValueError, match="cannot identify"):
        read_text(duplicate)


def test_a_stale_markdown_sibling_is_rejected(tmp_path):
    import os

    from video2text.score import read_text

    srt = tmp_path / "x.ja-zh.srt"
    srt.write_text("1\n00:00:01,000 --> 00:00:02,000\n購入。\n購入。\n", encoding="utf-8")
    md = tmp_path / "x.ja-zh.md"
    md.write_text("# x\n\n### [00:00:01]\n\n開発\n\n开发。\n", encoding="utf-8")
    os.utime(md, None)  # fresh mtime, but the content is from another run
    with pytest.raises(ValueError, match="does not match this SRT"):
        read_text(srt)


def test_english_multiline_source_skips_translation_digits(tmp_path):
    from video2text.score import read_text

    srt = tmp_path / "x.en-zh.srt"
    srt.write_text("1\n00:00:01,000 --> 00:00:02,000\n这是版本\n100\nVersion 100\n",
                   encoding="utf-8")
    assert read_text(srt) == "Version 100"


def test_report_hash_binds_the_markdown_to_the_run(tmp_path):
    import json

    from video2text.score import read_text
    from video2text.srt import source_digest

    srt = tmp_path / "x.ja-zh.srt"
    srt.write_text("1\n00:00:01,000 --> 00:00:02,000\n没有购买。\n購入しなかった。\n",
                   encoding="utf-8")
    md = tmp_path / "x.ja-zh.md"
    md.write_text("# x\n\n### [00:00:01]\n\n購入した。\n\n买了。\n", encoding="utf-8")
    (tmp_path / "x.report.json").write_text(json.dumps(
        {"source_sha256": source_digest(["購入しなかった。"])}), encoding="utf-8")
    md.touch()
    with pytest.raises(ValueError, match="does not match this run"):
        read_text(srt)  # the report says 購入しなかった, the MD says 購入した

    (tmp_path / "x.report.json").write_text(json.dumps(
        {"source_sha256": source_digest(["購入した。"])}), encoding="utf-8")
    assert read_text(srt) == "購入した。"


def test_english_source_may_start_with_a_numeric_line(tmp_path):
    from video2text.score import read_text

    srt = tmp_path / "x.en-zh.srt"
    srt.write_text("1\n00:00:01,000 --> 00:00:02,000\n一百人到了。\n100\npeople arrived.\n",
                   encoding="utf-8")
    assert read_text(srt) == "100 people arrived."


def test_hash_match_still_checks_the_srt(tmp_path):
    import json

    from video2text.score import read_text
    from video2text.srt import source_digest

    srt = tmp_path / "x.ja-zh.srt"
    srt.write_text("1\n00:00:01,000 --> 00:00:02,000\n你好。\nこんにちは。\n", encoding="utf-8")
    md = tmp_path / "x.ja-zh.md"
    md.write_text("# x\n\n### [00:00:01]\n\n購入した。\n\n买了。\n", encoding="utf-8")
    (tmp_path / "x.report.json").write_text(json.dumps(
        {"source_sha256": source_digest(["購入した。"])}), encoding="utf-8")
    md.touch()
    with pytest.raises(ValueError, match="does not match this SRT"):
        read_text(srt)


def test_english_spelled_number_is_not_taken_from_the_translation(tmp_path):
    from video2text.score import read_text

    srt = tmp_path / "x.en-zh.srt"
    srt.write_text("1\n00:00:01,000 --> 00:00:02,000\n这是版本\n100\nVersion one hundred.\n",
                   encoding="utf-8")
    assert read_text(srt) == "Version one hundred."
