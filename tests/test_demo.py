"""The built-in sample: it must work from a plain pip install, with no model and no repo files."""

from __future__ import annotations

import json

import pytest

from adresyze import ElementType
from adresyze.cli import main
from adresyze.demo import DEMO_TARGETS, demo_layout, run_demo


def test_demo_layout_has_every_kind_of_element():
    _, layout = demo_layout()
    kinds = {e.type for e in layout.elements}
    assert {ElementType.LOGO, ElementType.HEADLINE, ElementType.CTA, ElementType.PRODUCT,
            ElementType.PRICE, ElementType.BACKGROUND} <= kinds


def test_demo_boxes_are_inside_the_image():
    _, layout = demo_layout()
    for e in layout.elements:
        assert 0 <= e.bbox.x1 < e.bbox.x2 <= 1
        assert 0 <= e.bbox.y1 < e.bbox.y2 <= 1


def test_run_demo_writes_files(tmp_path):
    lines = run_demo(tmp_path)
    names = {p.name for p in tmp_path.iterdir()}
    assert {"demo_ad.jpg", "demo_ad.json", "demo_sheet.png"} <= names
    for target in DEMO_TARGETS:
        assert f"demo_{target.replace(':', 'x')}.jpg" in names
    assert lines


def test_written_layout_is_valid_input_for_resize(tmp_path):
    run_demo(tmp_path)
    json.loads((tmp_path / "demo_ad.json").read_text())
    out = tmp_path / "again"
    code = main(["resize", str(tmp_path / "demo_ad.jpg"),
                 "--layout", str(tmp_path / "demo_ad.json"), "--to", "1:1", "--out", str(out)])
    assert code == 0
    assert (out / "demo_ad_1x1.jpg").exists()


def test_demo_command(tmp_path, capsys):
    assert main(["demo", "--out", str(tmp_path / "d"), "--to", "1:1"]) == 0
    assert "demo_1x1.jpg" in capsys.readouterr().out


@pytest.mark.parametrize("argv", [["report", "--layouts", "nope"], ["preview", "--images", "nope"]])
def test_missing_samples_give_a_hint_not_a_traceback(argv, capsys):
    with pytest.raises(SystemExit) as exc:
        main(argv)
    assert "adresyze demo" in str(exc.value)
