"""
Build a SigLIP / SigLIP2 image embedding FAISS index aligned with text chunks.

Each FAISS row corresponds to one kept figure (manifest placeholder id); metadata maps
row -> placeholder_id, chunk_ids (may be multiple when overlap duplicates a placeholder),
and path for query-time fusion (Method 1).
"""

from __future__ import annotations

import os
import pickle
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import faiss
import numpy as np

from src.preprocessing.placeholders import images_manifest_path_for_markdown

# Default directory for a Hugging Face snapshot (config.json + weights + processor files).
# Not GGUF — PyTorch / safetensors. Populate with:
#   hf download google/siglip2-base-patch16-224 --local-dir models/siglip2-base-patch16-224
DEFAULT_SIGLIP_MODEL_PATH = "models/siglip2-base-patch16-224"

# Hugging Face Hub model id when local snapshot is absent (org/model).
_HUB_MODEL_ID_RE = re.compile(r"^[a-zA-Z0-9_.-]+/[a-zA-Z0-9_.-]+$")

# ----- runtime parallelism (avoid oversubscription with torch) -----
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")


def resolve_siglip_model_for_pretrained(model_ref: str) -> str:
    """
    Prefer a project-local directory containing config.json (offline-friendly).
    If missing, accept a Hub id like ``google/siglip2-base-patch16-224``.
    """
    raw = model_ref.strip()
    p = Path(raw).expanduser()
    if not p.is_absolute():
        p = (Path.cwd() / p).resolve()
    if p.is_dir() and (p / "config.json").is_file():
        print(f"[build_index] SigLIP: loading local snapshot: {p}", flush=True)
        return str(p)
    if _HUB_MODEL_ID_RE.match(raw):
        print(
            f"[build_index] SigLIP: local snapshot not found; using Hugging Face Hub id {raw!r}",
            flush=True,
        )
        return raw
    raise FileNotFoundError(
        f"SigLIP model not found at {p} (expected a directory with config.json).\n"
        "Download a full HF snapshot into the project, e.g.:\n"
        f"  hf download google/siglip2-base-patch16-224 --local-dir {DEFAULT_SIGLIP_MODEL_PATH}\n"
        "Or set siglip_model to a Hub id (org/model)."
    )


def invert_placeholder_to_chunk(
    chunk_id_to_placeholders: Dict[int, List[int]],
) -> Dict[int, List[int]]:
    """
    placeholder_id -> sorted unique chunk ids.

    The same figure may be listed under multiple chunks when chunk overlap repeats text.
    """
    buckets: Dict[int, List[int]] = {}
    for chunk_id, pids in chunk_id_to_placeholders.items():
        for pid in pids:
            buckets.setdefault(pid, []).append(chunk_id)
    return {pid: sorted(set(cids)) for pid, cids in buckets.items()}


def collect_visual_index_rows(
    manifest: Optional[Dict[str, Any]],
    manifest_dir: Path,
    placeholder_to_chunks: Dict[int, List[int]],
) -> Tuple[List[int], List[Path], List[List[int]]]:
    """
    Ordered lists for images that exist on disk and have at least one parent chunk.

    Returns:
        placeholder_ids: manifest ids (same as IMAGE_PLACEHOLDER_* in chunks)
        paths: absolute or resolved paths to PNG files
        chunk_ids_per_row: list of chunk ids per image (usually one; can be several)
    """
    if not manifest or not manifest.get("placeholders"):
        return [], [], []

    ph_entries = manifest["placeholders"]
    # Numeric order 0, 1, 2, ...
    ids_sorted = sorted(int(k) for k in ph_entries.keys())

    placeholder_ids: List[int] = []
    paths: List[Path] = []
    chunk_ids_per_row: List[List[int]] = []

    for pid in ids_sorted:
        meta = ph_entries.get(str(pid)) or ph_entries.get(pid)
        if not meta or not meta.get("path"):
            print(f"Warning: manifest missing path for placeholder {pid}; skipping visual row.")
            continue
        rel = meta["path"]
        abs_path = (manifest_dir / rel.replace("/", os.sep)).resolve()
        if not abs_path.is_file():
            print(f"Warning: image not found for placeholder {pid}: {abs_path}; skipping.")
            continue
        cids = placeholder_to_chunks.get(pid)
        if not cids:
            print(
                f"Warning: placeholder {pid} has no parent chunk in index; skipping visual row."
            )
            continue
        placeholder_ids.append(pid)
        paths.append(abs_path)
        chunk_ids_per_row.append(cids)

    return placeholder_ids, paths, chunk_ids_per_row


def encode_images_siglip(
    image_paths: List[Path],
    resolved_model_ref: str,
    *,
    batch_size: int = 8,
    device: Optional[str] = None,
) -> np.ndarray:
    """
    Encode images to L2-normalized float32 vectors for inner-product / cosine search.

    ``resolved_model_ref`` must be the return value of ``resolve_siglip_model_for_pretrained``.
    """
    import torch
    from PIL import Image
    from transformers import AutoModel, AutoProcessor

    if not image_paths:
        return np.zeros((0, 0), dtype=np.float32)

    if device is None:
        if torch.cuda.is_available():
            device = "cuda"
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"

    print(
        f"[build_index] SigLIP: encoding {len(image_paths)} image(s), "
        f"batch_size={batch_size}, device={device}",
        flush=True,
    )

    processor = AutoProcessor.from_pretrained(resolved_model_ref)
    model = AutoModel.from_pretrained(resolved_model_ref)
    model.eval()
    model.to(device)

    all_vecs: List[np.ndarray] = []
    for start in range(0, len(image_paths), batch_size):
        batch_paths = image_paths[start : start + batch_size]
        images = []
        for p in batch_paths:
            with Image.open(p) as im:
                images.append(im.convert("RGB"))
        inputs = processor(images=images, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            out = model.get_image_features(**inputs)
            # SiglipModel returns BaseModelOutputWithPooling
            emb = out.pooler_output if hasattr(out, "pooler_output") else out[0]
            emb = emb.float()
            emb = emb / emb.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        all_vecs.append(emb.cpu().numpy().astype(np.float32))

    return np.vstack(all_vecs)


def build_visual_faiss_ip(embeddings: np.ndarray) -> faiss.Index:
    """Inner-product index on L2-normalized vectors (= cosine similarity)."""
    if embeddings.size == 0:
        raise ValueError("No embeddings to index.")
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    return index


def write_visual_artifacts(
    artifacts_dir: Path,
    index_prefix: str,
    *,
    faiss_index: faiss.Index,
    rows: List[Dict[str, Any]],
    model_id: str,
) -> None:
    """Persist {prefix}_visual.faiss and {prefix}_visual_meta.pkl."""
    artifacts_dir = Path(artifacts_dir)
    faiss.write_index(faiss_index, str(artifacts_dir / f"{index_prefix}_visual.faiss"))
    meta_payload = {
        "model_id": model_id,
        "num_vectors": faiss_index.ntotal,
        "rows": rows,
    }
    with open(artifacts_dir / f"{index_prefix}_visual_meta.pkl", "wb") as f:
        pickle.dump(meta_payload, f)
    print(
        f"Saved visual index: {index_prefix}_visual.faiss "
        f"({faiss_index.ntotal} vectors), {index_prefix}_visual_meta.pkl"
    )


def run_siglip_visual_indexing(
    *,
    markdown_file: str,
    chunk_id_to_placeholders: Dict[int, List[int]],
    artifacts_dir: os.PathLike,
    index_prefix: str,
    manifest: Optional[Dict[str, Any]],
    siglip_model: str,
    siglip_batch_size: int = 8,
    siglip_device: Optional[str] = None,
) -> bool:
    """
    If manifest has figures with chunk parents, build SigLIP embeddings and visual FAISS.

    Returns True if a visual index was written, False if skipped (no images / no deps).
    """
    manifest_path = Path(images_manifest_path_for_markdown(markdown_file))
    manifest_dir = manifest_path.parent

    placeholder_to_chunks = invert_placeholder_to_chunk(chunk_id_to_placeholders)

    pids, paths, chunk_ids_per_row = collect_visual_index_rows(
        manifest,
        manifest_dir,
        placeholder_to_chunks,
    )
    if not paths:
        print(
            "[build_index] SigLIP: no images linked to indexed chunks; skipping visual index.",
            flush=True,
        )
        return False

    resolved_model = resolve_siglip_model_for_pretrained(siglip_model)

    try:
        embeddings = encode_images_siglip(
            paths,
            resolved_model,
            batch_size=siglip_batch_size,
            device=siglip_device,
        )
    except ImportError as e:
        print(f"SigLIP visual index skipped (missing dependency): {e}", flush=True)
        return False

    faiss_index = build_visual_faiss_ip(embeddings)
    rows: List[Dict[str, Any]] = [
        {"placeholder_id": pid, "chunk_ids": cids, "path": str(p)}
        for pid, p, cids in zip(pids, paths, chunk_ids_per_row)
    ]
    write_visual_artifacts(
        Path(artifacts_dir),
        index_prefix,
        faiss_index=faiss_index,
        rows=rows,
        model_id=resolved_model,
    )
    return True
