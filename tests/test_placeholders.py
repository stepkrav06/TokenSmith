"""Unit tests for IMAGE_PLACEHOLDER helpers and preprocessing (Part 0)."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from src.preprocessing import placeholders as ph
from src.preprocessing.extraction import preprocess_extracted_section, _passes_size_filter
from src.preprocessing.siglip_visual_index import (
    invert_placeholder_to_chunk,
    resolve_siglip_model_for_pretrained,
)


def test_find_placeholder_ids_order():
    text = "Intro IMAGE_PLACEHOLDER_2 mid IMAGE_PLACEHOLDER_0 tail IMAGE_PLACEHOLDER_10"
    assert ph.find_placeholder_ids(text) == [2, 0, 10]


def test_format_placeholder():
    assert ph.format_placeholder(42) == "IMAGE_PLACEHOLDER_42"


def test_resolve_siglip_local_vs_hub(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    local = tmp_path / "models" / "siglip2-base-patch16-224"
    local.mkdir(parents=True)
    (local / "config.json").write_text("{}", encoding="utf-8")
    assert resolve_siglip_model_for_pretrained("models/siglip2-base-patch16-224") == str(
        local.resolve()
    )
    assert resolve_siglip_model_for_pretrained("google/siglip2-base-patch16-224") == (
        "google/siglip2-base-patch16-224"
    )


def test_invert_placeholder_to_chunk():
    assert invert_placeholder_to_chunk({10: [0, 1], 20: [2]}) == {
        0: [10],
        1: [10],
        2: [20],
    }
    assert invert_placeholder_to_chunk({97: [62], 98: [62]}) == {62: [97, 98]}


def test_passes_size_filter():
    assert _passes_size_filter(100, 80, None, None) is True
    assert _passes_size_filter(100, 80, 50, 50) is True
    assert _passes_size_filter(40, 80, 50, None) is False
    assert _passes_size_filter(80, 40, None, 50) is False
    assert _passes_size_filter(50, 50, 50, 50) is True


def test_validate_allows_same_placeholder_in_multiple_chunks():
    """Overlap can repeat IMAGE_PLACEHOLDER_* in more than one chunk."""
    ph.validate_placeholder_chunk_map({0: [1, 2], 1: [1]})


def test_validate_expected_ids():
    ph.validate_placeholder_chunk_map({0: [1], 1: [2]}, expected_ids={1, 2})
    with pytest.raises(ValueError, match="not in any chunk"):
        ph.validate_placeholder_chunk_map({0: [1]}, expected_ids={1, 2})


def test_images_manifest_path_convention(tmp_path):
    md = tmp_path / "Book--extracted_markdown.md"
    md.touch()
    assert ph.images_manifest_path_for_markdown(md) == tmp_path / "Book_images.json"


def test_preprocess_preserves_placeholders():
    raw = "Some text\n\nIMAGE_PLACEHOLDER_0\n\nmore **bold**"
    out = preprocess_extracted_section(raw)
    assert "IMAGE_PLACEHOLDER_0" in out
    assert "**" not in out


def test_preprocess_strips_legacy_image_comment():
    raw = "a <!-- image --> b IMAGE_PLACEHOLDER_1"
    out = preprocess_extracted_section(raw)
    assert "<!--" not in out
    assert "IMAGE_PLACEHOLDER_1" in out


def test_chunk_placeholders_json_roundtrip(tmp_path):
    """Sanity check for index_builder JSON shape."""
    data = {"3": [0, 1], "10": [2]}
    p = tmp_path / "chunk_placeholders.json"
    with open(p, "w", encoding="utf-8") as f:
        json.dump(data, f)
    loaded = json.loads(p.read_text(encoding="utf-8"))
    assert loaded["3"] == [0, 1]
