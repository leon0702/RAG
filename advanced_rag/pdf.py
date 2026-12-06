"""Optional local PDF extraction. Page structure, tables and page images retained.

Requires PyMuPDF. No OCR/VLM: scanned pages are flagged, not falsely understood.
Output directory must be new. Multi-column reading order and tables need review.
"""
import json
from pathlib import Path


def extract_pdf(pdf_path, output_dir):
    import pymupdf
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    with pymupdf.open(pdf_path) as document, (output / 'document.md').open('w', encoding='utf-8') as md, \
            (output / 'manifest.jsonl').open('w', encoding='utf-8') as manifest:
        for number, page in enumerate(document, 1):
            page_path = f'page-{number:05d}.png'
            page.get_pixmap(matrix=pymupdf.Matrix(1.5, 1.5)).save(output / page_path)
            md.write(f'\n# Page {number}\n\n')
            tables = page.find_tables()
            events = []
            table_rects = [pymupdf.Rect(t.bbox) for t in tables.tables]
            for table in tables.tables:
                events.append((table.bbox[1], table.bbox[0], table.to_markdown()))
            for block in page.get_text('blocks', sort=True):
                if len(block) > 6 and block[6] != 0:
                    continue
                rect = pymupdf.Rect(block[:4])
                # Exclude only blocks wholly inside tables; partial overlaps are
                # retained to avoid dropping prose (may duplicate table text).
                if not any(t.contains(rect) for t in table_rects):
                    events.append((block[1], block[0], block[4].strip()))
            for _, _, content in sorted(events, key=lambda event: (event[0], event[1])):
                if content:
                    md.write(content + '\n\n')
            md.write(f'![Original page {number}; NOT visually interpreted]({page_path})\n\n')
            warnings = ['reading_order_and_tables_require_review', 'page_image_not_interpreted']
            if not page.get_text().strip():
                warnings.append('no_text_layer: OCR required')
            manifest.write(json.dumps({'page': number, 'source': str(pdf_path),
                'asset': page_path, 'tables': len(tables.tables), 'warnings': warnings}) + '\n')
    return output / 'document.md'
