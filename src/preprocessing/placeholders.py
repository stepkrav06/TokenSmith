"""
Shared helpers for IMAGE_PLACEHOLDER_<id> tokens (multimodal Part 0).

Used by extraction → markdown, index_builder → chunk metadata, and tests.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Set

# Single token, no spaces — safe for recursive chunking boundaries.
IMAGE_PLACEHOLDER_PATTERN = re.compile(r"\bIMAGE_PLACEHOLDER_(\d+)\b")


def format_placeholder(placeholder_id: int) -> str:
    return f"IMAGE_PLACEHOLDER_{int(placeholder_id)}"


def find_placeholder_ids(text: str) -> List[int]:
    """All placeholder ids in document order (left to right)."""
    return [int(m.group(1)) for m in IMAGE_PLACEHOLDER_PATTERN.finditer(text)]


def validate_placeholder_chunk_map(
    chunk_id_to_placeholders: Dict[int, List[int]],
    *,
    expected_ids: Set[int] | None = None,
) -> None:
    """
    The same placeholder may appear in multiple chunks (e.g. recursive overlap).

    If ``expected_ids`` is set (e.g. from manifest), every listed id must appear in at
    least one indexed chunk, and chunk-only ids must be in the manifest set.
    """
    all_in_chunks: Set[int] = set()
    for ids in chunk_id_to_placeholders.values():
        all_in_chunks.update(ids)
    if expected_ids is not None:
        missing = expected_ids - all_in_chunks
        if missing:
            raise ValueError(
                f"Placeholders in manifest but not in any chunk: {sorted(missing)}"
            )
        extra = all_in_chunks - expected_ids
        if extra:
            raise ValueError(
                f"Placeholders in chunks but not in manifest: {sorted(extra)}"
            )


def images_manifest_path_for_markdown(markdown_file: str | Path) -> Path:
    """
    Convention: `data/Foo--extracted_markdown.md` pairs with `data/Foo_images.json`.
    For other names, uses stem + `_images.json`.
    """
    p = Path(markdown_file)
    stem = p.stem
    if stem.endswith("--extracted_markdown"):
        base = stem[: -len("--extracted_markdown")]
    else:
        base = stem
    return p.parent / f"{base}_images.json"


def load_images_manifest(path: str | Path) -> Dict[str, Any] | None:
    """Returns None if file is missing."""
    path = Path(path)
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)
