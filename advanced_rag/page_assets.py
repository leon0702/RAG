"""Build and load a controlled index of locally rendered manual pages."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import struct


def sha(data):
    return hashlib.sha256(data).hexdigest()


def png_dimensions(data):
    if (len(data) < 33 or data[:8] != b'\x89PNG\r\n\x1a\n' or
            data[8:16] != b'\x00\x00\x00\x0dIHDR'):
        raise ValueError('Only renderer-produced PNG page images are supported')
    return struct.unpack('>II', data[16:24])


def build_manifest(root, output):
    root = Path(root).resolve()
    output = Path(output).resolve()
    if output.parent != root:
        raise ValueError('Asset manifest must be stored beside the rendering')
    original = json.loads((root / 'manifest.json').read_text(encoding='utf8'))
    entries = []
    for page in original['pages']:
        number = page['pdf_page']
        name = f'p{number}.png'
        data = (root / name).read_bytes()
        width, height = png_dimensions(data)
        entries.append({
            'image_id': 'img_' + sha(f"{original['sha256']}:page:{number}".encode())[:24],
            'pdf_page': number, 'printed_page': page['printed_page'],
            'kind': 'page_image', 'region': None, 'asset': name,
            'sha256': sha(data), 'width': width, 'height': height,
        })
    with output.open('x', encoding='utf8') as stream:
        json.dump({'format_version': 1, 'source_sha256': original['sha256'],
                   'edition': 'NB-H3203 zh-Hant, pinned Hong Kong download',
                   'markdown': 'document.md',
                   'markdown_sha256': sha((root / 'document.md').read_bytes()),
                   'images': entries}, stream, ensure_ascii=False, indent=2)


class PageAssets:
    def __init__(self, path):
        path = Path(path).resolve()
        self.root = path.parent
        data = json.loads(path.read_text(encoding='utf8'))
        if data['format_version'] != 1 or not re.fullmatch(r'[a-f0-9]{64}', data['source_sha256']):
            raise ValueError('Unsupported asset manifest')
        self.source_sha256, self.edition = data['source_sha256'], data['edition']
        self.markdown = self.local_file(data['markdown'])
        if sha(self.markdown.read_bytes()) != data['markdown_sha256']:
            raise ValueError('Markdown differs from the asset manifest')
        self.by_id, self.by_page = {}, {}
        for entry in data['images']:
            key, page = entry['image_id'], entry['pdf_page']
            if (not re.fullmatch(r'img_[a-f0-9]{24}', key) or key in self.by_id or
                    type(page) is not int or page < 1 or page in self.by_page or
                    entry['kind'] != 'page_image' or entry['region'] is not None):
                raise ValueError('Invalid or duplicate page asset')
            self.local_file(entry['asset'])
            self.by_id[key] = self.by_page[page] = entry

    def local_file(self, name):
        leaf = Path(name)
        target = (self.root / leaf).resolve()
        if leaf.name != name or target.parent != self.root:
            raise ValueError('Asset path must stay inside the manifest directory')
        return target

    def metadata(self, entry):
        return {k: entry[k] for k in ('image_id', 'pdf_page', 'printed_page', 'kind', 'region')} | {
            'source_sha256': self.source_sha256, 'edition': self.edition}

    def link(self, chunk):
        if Path(chunk['source']).resolve() != self.markdown:
            return chunk
        match = re.search(r'\bPDF (\d+)\b', chunk['section'])
        entry = self.by_page.get(int(match[1])) if match else None
        source_type = 'generated_page_marker' if chunk['kind'] == 'image' else 'pdf_text_layer'
        return {**chunk, 'source_type': source_type,
                'page_image': self.metadata(entry) if entry else None}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('render_directory', type=Path)
    args = parser.parse_args()
    build_manifest(args.render_directory, args.render_directory / 'assets.json')
