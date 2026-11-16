import json

from src.pipeline.render import clean_spans, format_ms, highlight_html, load_examples, summary_rows


def test_highlight_escapes_text_and_labels():
    text = "<b>pin</b> & ok"
    out = highlight_html(text, [[0, 10, "BATTERY#POSITIVE"]])
    assert "<b>" not in out
    assert "&lt;b&gt;pin&lt;/b&gt;" in out
    assert "&amp; ok" in out
    assert "BATTERY</span></mark>" in out


def test_highlight_keeps_all_text_in_order():
    text = "pin trâu, màn hình xấu"
    out = highlight_html(text, [[10, 22, "SCREEN#NEGATIVE"], [0, 8, "BATTERY#POSITIVE"]])
    assert out.index("pin trâu") < out.index("</mark>, <mark") < out.index("màn hình xấu")
    assert out.count("<mark") == 2


def test_clean_spans_clips_and_drops_overlaps():
    text = "abcdef"
    assert clean_spans(text, [[4, 99, "A#POSITIVE"], [0, 3, "B#NEGATIVE"], [2, 5, "C#NEUTRAL"], [3, 3, "D#X"]]) == [
        (0, 3, "B#NEGATIVE"), (4, 6, "A#POSITIVE")]


def test_summary_rows():
    text = "pin trâu, màn hình xấu"
    rows = summary_rows(text, [[10, 22, "SCREEN#NEGATIVE"], [0, 8, "BATTERY#POSITIVE"]])
    assert [(r["aspect"], r["polarity"], r["excerpt"]) for r in rows] == [
        ("BATTERY", "POSITIVE", "pin trâu"), ("SCREEN", "NEGATIVE", "màn hình xấu")]


def test_load_examples_covers_labels(tmp_path):
    path = tmp_path / "test.jsonl"
    rows = [
        {"text": "x" * 50, "spans": [[0, 5, "BATTERY#POSITIVE"], [6, 9, "BATTERY#POSITIVE"]]},
        {"text": "y" * 50, "spans": [[0, 5, "CAMERA#NEGATIVE"], [6, 9, "PRICE#NEUTRAL"]]},
        {"text": "short", "spans": [[0, 5, "SCREEN#NEGATIVE"], [0, 1, "SCREEN#NEGATIVE"]]},
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    exs = load_examples(path, k=2)
    assert [e["text"][0] for e in exs] == ["y", "x"]
    assert load_examples(tmp_path / "missing.jsonl") == []


def test_load_examples_considers_a_repeated_text_once(tmp_path):
    path = tmp_path / "test.jsonl"
    row = {"text": "x" * 50, "spans": [[0, 5, "BATTERY#POSITIVE"], [6, 9, "CAMERA#NEGATIVE"]]}
    path.write_text("\n".join(json.dumps(r) for r in [row, row]), encoding="utf-8")
    assert len(load_examples(path, k=2)) == 1


def test_load_examples_skips_a_text_whose_rows_disagree(tmp_path):
    path = tmp_path / "test.jsonl"
    a = {"text": "x" * 50, "spans": [[0, 5, "BATTERY#POSITIVE"], [6, 9, "CAMERA#NEGATIVE"]]}
    b = {"text": "x" * 50, "spans": [[0, 5, "BATTERY#NEGATIVE"], [6, 9, "CAMERA#NEGATIVE"]]}
    path.write_text("\n".join(json.dumps(r) for r in [a, b]), encoding="utf-8")
    assert load_examples(path, k=2) == []


def test_durations_fit_the_metric_box():
    assert [format_ms(ms) for ms in (3.24, 12.4, 999.4, 1779.2)] == ["3.2 ms", "12 ms", "999 ms", "1.8 s"]
    assert [format_ms(ms) for ms in (9.94, 9.97, 999.7)] == ["9.9 ms", "10 ms", "1.0 s"]  # the rounding edges
