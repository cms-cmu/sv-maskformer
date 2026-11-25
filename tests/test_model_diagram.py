"""The model diagram of `maskformer.scripts.draw_model_diagram` (torch-free): every config of the repository gives a
scene, and the scene renders to the requested formats.

    PYTHONPATH=src python -m pytest tests/test_model_diagram.py -q
"""

import pathlib
import sys

import pytest
import yaml

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from maskformer.scripts.draw_model_diagram import Box, Label, build_scene, draw  # noqa: E402

CONFIGS = sorted((REPO / "configs").rglob("*.yaml"))


def texts(scene):
    out = []
    for item in scene.items:
        if isinstance(item, Box):
            out += [row.text for row in item.rows]
        elif isinstance(item, Label):
            out.append(item.text)
    return "\n".join(out)


@pytest.mark.parametrize("config", CONFIGS, ids=lambda p: p.stem)
def test_scene_of_every_config(config):
    cfg = yaml.safe_load(config.read_text())
    text = texts(build_scene(cfg, config.name))
    dynamic = "dynamic_queries: true" in config.read_text()
    assert ("Seed head" in text) == dynamic
    assert ("learned queries" in text) == (not dynamic)
    assert "Encoder" in text and "Decoder" in text


def test_names_from_the_command_line():
    cfg = yaml.safe_load((REPO / "configs/sv/gv_tracks_mixed_ttbar.yaml").read_text())
    text = texts(build_scene(cfg, object_name="vertex", class_names=["B", "BtoC", "C", "Other"]))
    assert "Track-to-vertex masks" in text
    assert "BtoC" in text and "no\u00a0vertex" in text  # kept on one line by a no-break space
    assert "true vertices" in text


def test_draw_writes_png_and_pptx(tmp_path):
    pytest.importorskip("matplotlib")
    pptx = pytest.importorskip("pptx")
    written = draw(REPO / "configs/sv/gv_tracks_mixed_ttbar_dynamic_queries.yaml", tmp_path)
    assert [p.suffix for p in written] == [".png", ".pptx"]
    assert all(p.stat().st_size > 0 for p in written)
    slides = pptx.Presentation(str(written[1])).slides
    assert len(slides) == 1
    assert any(shape.has_text_frame and shape.text_frame.text.startswith("Seed head") for shape in slides[0].shapes)
