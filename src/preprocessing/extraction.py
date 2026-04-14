from pathlib import Path
import re
import json
import os
from typing import List, Dict, Optional, Any, Tuple, Iterable
import sys
import yaml
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption, InputFormat
from docling.backend.docling_parse_v2_backend import DoclingParseV2DocumentBackend
from docling_core.types.doc import PictureItem
from tqdm import tqdm

from src.preprocessing.placeholders import format_placeholder

# HTML-style comment Docling emits for figures in markdown export
_IMAGE_COMMENT_RE = re.compile(r"<!--\s*image\s*-->", re.IGNORECASE)


def extract_sections_from_markdown(
    file_path: str,
    exclusion_keywords: List[str] = None
) -> List[Dict]:
    """
    Chunks a markdown file into sections based on '##' headings.

    Args:
        file_path : The path to the markdown file.
        exclusion_keywords : List of keywords for excluding sections.

    Returns:
        list: A list of dictionaries, where each dictionary represents a
              section with 'heading' and 'content' keys.
    """
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
    except FileNotFoundError:
        print(f"Error: The file '{file_path}' was not found.")
        return []
    except Exception as e:
        print(f"An error occurred: {e}")
        return []

    # The regular expression looks for lines starting with '## '
    # This will act as our delimiter for splitting the text.
    # We use a positive lookahead (?=...) to keep the delimiter (the heading)
    # in the resulting chunks.
    heading_pattern = r'(?=^## \d+(\.\d+)* .*)'
    numbering_pattern = re.compile(r"(\d+(?:\.\d+)*)")
    chunks = re.split(heading_pattern, content, flags=re.MULTILINE)

    sections = []
    
    # The first chunk might be content before the first heading.
    if chunks[0].strip():
        sections.append({
            'heading': 'Introduction',
            'content': chunks[0].strip()
        })

    # Process the rest of the chunks
    for chunk in chunks[1:]:
        if not chunk:
            continue
        if chunk.strip():
            # Split the chunk into the heading and the rest of the content
            parts = chunk.split('\n', 1)
            heading = parts[0].strip()
            heading = heading.lstrip('#').strip()
            heading = f"Section {heading}"

            # Exclude sections based on keywords if provided
            if exclusion_keywords is not None:
                if any(keyword.lower() in heading.lower() for keyword in exclusion_keywords):
                    continue

            section_content = parts[1].strip() if len(parts) > 1 else ''
            
            if section_content == '':
                continue
            else:
                # Clean the section content
                section_content = preprocess_extracted_section(section_content)
            
            # Determine the section level based on numbering
            match = numbering_pattern.search(heading)
            if match:
                assert match.lastindex >= 1, f"No capturing group for section number in heading: {heading}"

                section_number = match.group(1)

                assert isinstance(section_number, str) and section_number.strip(), \
                    f"Invalid section number extracted from heading: {heading}"

                assert all(part.isdigit() for part in section_number.split('.')), \
                    f"Malformed section numbering '{section_number}' in heading: {heading}"

                # Logic: "1.8.1" (2 dots) -> Level 3
                current_level = section_number.count('.') + 1
                try:
                    chapter_num = int(section_number.split('.')[0])
                except ValueError:
                    chapter_num = 0
            else:
                current_level = 1
                chapter_num = 0

            sections.append({
                'heading': heading,
                'content': section_content,
                'level': current_level,
                'chapter': chapter_num
            })

    return sections

def extract_index_with_range_expansion(text_content):
    """
    Extracts keywords and page numbers from the raw text of a book index,
    expands page ranges, and returns the data as a JSON string.
    """
    
    # Pre-process the text: remove source tags and page headers/footers
    text_content = re.sub(r'\\', '', text_content)
    text_content = re.sub(r'--- PAGE \d+ ---', '', text_content)
    text_content = re.sub(r'^\d+\s+Index\s*$', '', text_content, flags=re.MULTILINE)
    text_content = re.sub(r'^Index\s+\d+\s*$', '', text_content, flags=re.MULTILINE)

    # Regex to find a keyword followed by its page numbers.
    pattern = re.compile(r'^(.*?),\s*([\d,\s\-]+?)(?=\n[A-Za-z]|\Z)', re.MULTILINE | re.DOTALL)
    
    index_data = {}
    
    for match in pattern.finditer(text_content):
        # Clean up the keyword and the page number string
        keyword = match.group(1).strip().replace('\n', ' ')
        page_numbers_str = match.group(2).strip().replace('\n', ' ')

        # Skip entries that are clearly not valid keywords
        if keyword.lower() in ["mc", "graw", "hill", "education"]:
            continue

        pages = []
        # Split the string of page numbers by comma
        for part in re.split(r',\s*', page_numbers_str):
            part = part.strip()
            if not part:
                continue
            
            # Check for a page range (e.g., "805-807")
            if '-' in part:
                try:
                    start_str, end_str = part.split('-')
                    start = int(start_str)
                    end = int(end_str)
                    # Add all numbers in the range (inclusive)
                    pages.extend(range(start, end + 1))
                except ValueError:
                    # Handle cases where a part with a hyphen isn't a valid range
                    pass 
            else:
                try:
                    # It's a single page number
                    pages.append(int(part))
                except ValueError:
                    # Handle cases where a part is not a valid number
                    pass
        
        if keyword and pages:
            # Add the parsed pages to the dictionary
            if keyword in index_data:
                index_data[keyword].extend(pages)
            else:
                index_data[keyword] = pages

    # Convert the dictionary to a nicely formatted JSON string
    return json.dumps(index_data, indent=2)


def _gather_picture_items(doc: Any) -> List[Any]:
    """PictureItem instances in document iteration order (matches <!-- image --> order in export)."""
    return [
        element
        for element, _level in doc.iterate_items()
        if isinstance(element, PictureItem)
    ]


def _passes_size_filter(
    width: int,
    height: int,
    min_image_width: Optional[int],
    min_image_height: Optional[int],
) -> bool:
    """If a minimum is set, that dimension must be >= threshold; None means no check."""
    if min_image_width is not None and width < min_image_width:
        return False
    if min_image_height is not None and height < min_image_height:
        return False
    return True


def _save_picture_items_and_replacements(
    doc: Any,
    assets_dir: Path,
    *,
    progress: bool,
    min_image_width: Optional[int],
    min_image_height: Optional[int],
) -> Tuple[Dict[str, Dict[str, Any]], List[str], int]:
    """
    For each PictureItem in order, either save PNG + placeholder token or emit "" for skipped slots.

    Returns:
        placeholders manifest dict (keys are sequential ids among *kept* images only),
        replacements: one string per PictureItem (IMAGE_PLACEHOLDER_n or ""), same length as pictures,
        skipped_small: count of images dropped due to size filter.
    """
    assets_dir.mkdir(parents=True, exist_ok=True)
    placeholders: Dict[str, Dict[str, Any]] = {}
    pictures = _gather_picture_items(doc)
    replacements: List[str] = [""] * len(pictures)
    next_kept_id = 0
    skipped_small = 0
    skipped_none = 0

    pic_iter: Iterable[Tuple[int, Any]] = enumerate(pictures)
    if progress:
        pic_iter = tqdm(
            pic_iter,
            desc="Extracting figure images",
            unit="fig",
            total=len(pictures),
        )

    for pic_index, element in pic_iter:
        img = element.get_image(doc)
        page_no: Optional[int] = None
        if getattr(element, "prov", None) and len(element.prov) > 0:
            page_no = element.prov[0].page_no

        if img is None:
            print(
                f"Warning: PictureItem {pic_index} has no raster (page {page_no}); omitting.",
                file=sys.stderr,
            )
            skipped_none += 1
            replacements[pic_index] = ""
            continue

        w, h = img.size
        if not _passes_size_filter(w, h, min_image_width, min_image_height):
            skipped_small += 1
            replacements[pic_index] = ""
            continue

        filename = f"placeholder_{next_kept_id}.png"
        out_path = assets_dir / filename

        try:
            img.save(out_path, format="PNG")
        except Exception as e:
            print(f"Warning: failed to save {out_path}: {e}", file=sys.stderr)
            replacements[pic_index] = ""
            continue

        rel = os.path.relpath(out_path, start=assets_dir.parent)
        placeholders[str(next_kept_id)] = {
            "path": rel.replace(os.sep, "/"),
            "page": page_no,
            "width": w,
            "height": h,
        }
        replacements[pic_index] = format_placeholder(next_kept_id)
        next_kept_id += 1

    if skipped_small and (min_image_width or min_image_height):
        print(
            f"Skipped {skipped_small} figure(s) smaller than "
            f"min width={min_image_width}, min height={min_image_height} (pixels).",
            flush=True,
        )

    return placeholders, replacements, skipped_small


def _apply_replacements_to_pages(
    doc: Any,
    num_pages: int,
    replacements: List[str],
    *,
    progress: bool,
) -> Tuple[str, int]:
    """
    Replace each <!-- image --> in page order, consuming replacements in parallel order.
    Returns combined markdown and total count of <!-- image --> markers seen.
    """
    cursor = 0
    markers_seen = 0

    def _sub(_m: re.Match) -> str:
        nonlocal cursor, markers_seen
        markers_seen += 1
        if cursor < len(replacements):
            out = replacements[cursor]
            cursor += 1
            return out
        return ""

    final_parts: List[str] = []
    page_iter = range(1, num_pages + 1)
    if progress:
        page_iter = tqdm(page_iter, desc="Rendering markdown pages", unit="page", total=num_pages)

    for i in page_iter:
        page_md = doc.export_to_markdown(page_no=i)
        page_md = _IMAGE_COMMENT_RE.sub(_sub, page_md)
        final_parts.append(page_md)
        if i < num_pages:
            final_parts.append(f"\n\n--- Page {i} ---\n\n")

    return "".join(final_parts), markers_seen


def convert_and_save_with_page_numbers(
    input_file_path: str,
    output_file_path: str,
    *,
    progress: bool = True,
    min_image_width: Optional[int] = None,
    min_image_height: Optional[int] = None,
) -> Optional[Path]:
    """
    Converts a document to Markdown, iterating page by page
    to insert a custom footer with the page number after each page,
    saves figure PNGs and a manifest JSON, and writes IMAGE_PLACEHOLDER_<id>
    tokens where Docling would emit <!-- image -->.

    Args:
        input_file_path: Path to the source PDF.
        output_file_path: Destination .md path.
        progress: If True, show tqdm progress for page export and figure extraction.
        min_image_width: If set, drop figures with pixel width strictly below this (not saved, no placeholder).
        min_image_height: If set, drop figures with pixel height strictly below this.

    Returns:
        Path to the manifest JSON, or None on failure.
    """
    
    source = Path(input_file_path)
    if not source.exists():
        print(f"Error: Input file not found at {input_file_path}", file=sys.stderr)
        return None

    out_path = Path(output_file_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    pipeline_options = PdfPipelineOptions()
    pipeline_options.do_ocr = False
    pipeline_options.do_table_structure = False
    pipeline_options.images_scale = 2.0
    pipeline_options.generate_page_images = True
    pipeline_options.generate_picture_images = True

    converter = DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(
                pipeline_options=pipeline_options,
                backend=DoclingParseV2DocumentBackend,
            )
        }
    )
    
    try:
        if progress:
            print("Converting PDF with Docling...", flush=True)
        result = converter.convert(source)
    except Exception as e:
        print(f"Error during conversion: {e}", file=sys.stderr)
        return None
        
    doc = result.document

    assets_dir = out_path.parent / f"{source.stem}_assets"
    manifest_path = out_path.parent / f"{source.stem}_images.json"

    placeholders, replacements, skipped_small = _save_picture_items_and_replacements(
        doc,
        assets_dir,
        progress=progress,
        min_image_width=min_image_width,
        min_image_height=min_image_height,
    )
    num_pages = len(doc.pages)
    num_pictures = len(replacements)

    final_text, markers_seen = _apply_replacements_to_pages(
        doc,
        num_pages,
        replacements,
        progress=progress,
    )

    if markers_seen != num_pictures:
        print(
            f"Warning: markdown had {markers_seen} <!-- image --> markers but "
            f"document has {num_pictures} PictureItem(s) — ordering may not match.",
            file=sys.stderr,
        )

    try:
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(final_text)
        print(f"Successfully converted and saved to {out_path}")
    except Exception as e:
        print(f"Error writing to file {out_path}: {e}", file=sys.stderr)
        return None

    manifest: Dict[str, Any] = {
        "source_pdf": str(source.resolve()),
        "markdown_out": str(out_path.resolve()),
        "assets_dir": str(assets_dir.resolve()),
        "placeholders": placeholders,
        "min_image_width": min_image_width,
        "min_image_height": min_image_height,
        "skipped_small_count": skipped_small,
    }
    try:
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, ensure_ascii=False)
        print(f"Wrote image manifest: {manifest_path}")
    except Exception as e:
        print(f"Error writing manifest {manifest_path}: {e}", file=sys.stderr)
        return None

    return manifest_path


def _optional_int_from_cfg(value: Any) -> Optional[int]:
    """Positive integer from YAML config value, or None."""
    if value is None:
        return None
    try:
        v = int(value)
        return v if v > 0 else None
    except (TypeError, ValueError):
        return None


def _read_extraction_thresholds_from_config(project_root: Path) -> Tuple[Optional[int], Optional[int]]:
    """
    Read image size filters from config/config.yaml.
    Returns (min_image_width, min_image_height), each Optional[int].
    """
    config_path = project_root / "config" / "config.yaml"
    if not config_path.is_file():
        return None, None
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
    except Exception as e:
        print(f"Warning: failed to read {config_path}: {e}", file=sys.stderr)
        return None, None
    return (
        _optional_int_from_cfg(cfg.get("min_image_width")),
        _optional_int_from_cfg(cfg.get("min_image_height")),
    )


def preprocess_extracted_section(text: str) -> str:
    """
    Cleans a raw textbook section to prepare it for chunking.

    Preserves IMAGE_PLACEHOLDER_<id> tokens for multimodal indexing.
    """
    # Replaces newlines with single spaces
    text = text.replace('\n', ' ')
    # Legacy docling markers (replaced at conversion time when using new pipeline)
    text = text.replace('<!-- image -->', ' ')
    text = re.sub(_IMAGE_COMMENT_RE, ' ', text)

    # Removes bold formatting markers (**)
    text = text.replace('**', '')

    # Normalizes all whitespace to single spaces
    cleaned_text = ' '.join(text.split())

    return cleaned_text


def main(project_root: Optional[Path] = None):
    # Returns all pdf files under data/chapters/
    if project_root is None:
        project_root = Path(__file__).resolve().parent.parent.parent
    chapters_dir = project_root / "data/chapters"
    pdfs = sorted(chapters_dir.glob("*.pdf"))

    # Ensure at least one PDF is found
    if len(pdfs) == 0:
        print("ERROR: No PDFs found in data/chapters/. Please copy a PDF there first.", file=sys.stderr)
        sys.exit(1)

    min_w, min_h = _read_extraction_thresholds_from_config(project_root)

    print(
        f"Image size filters: min_image_width={min_w}, min_image_height={min_h} (config.yaml).",
        flush=True,
    )

    # Convert each PDF to Markdown
    markdown_files = []
    for pdf_path in pdfs:
        pdf_name = pdf_path.stem
        output_md = Path("data") / f"{pdf_name}--extracted_markdown.md"

        print(f"Converting '{pdf_path}' to '{output_md}'...")
        convert_and_save_with_page_numbers(
            str(pdf_path),
            str(output_md),
            progress=True,
            min_image_width=min_w,
            min_image_height=min_h,
        )

        markdown_files.append(output_md)

    # TODO: Add logic to select which markdown file to process
    extracted_sections = extract_sections_from_markdown(markdown_files[0])
    # print(f"Processing markdown file: {markdown_files[0]}")

    if extracted_sections:
        print(f"Successfully extracted {len(extracted_sections)} sections.")
        output_filename = project_root / "data/extracted_sections.json"
        with open(output_filename, 'w', encoding='utf-8') as f:
            json.dump(extracted_sections, f, indent=4, ensure_ascii=False)
        print(f"\nFull extracted content saved to '{output_filename}'")


if __name__ == '__main__':
    main()
