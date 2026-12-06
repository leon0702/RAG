"""Reproducible extraction profile for the supplied NB-H3203 edition."""
import argparse
import hashlib
import json
from pathlib import Path
import re

SHA256 = '08def0c88a2372fe167196242f530dd616136a107e4cf224c85661fcce9eeb33'
SECTIONS = [
    '目錄', '安全注意事項', '安全注意事項', '安全注意事項', '安全注意事項',
    '重要資訊', '各部件名稱及配件', '控制旋鈕', '旋轉烤叉', '使用前須知', '使用方法',
    *(['食譜'] * 6), '料理要領與發酵', '清潔方法', '疑難排解與規格',
]


def extract(source, output):
    import pymupdf
    if hashlib.sha256(source.read_bytes()).hexdigest() != SHA256:
        raise ValueError('Unexpected PDF edition (SHA-256 mismatch)')
    output.mkdir(parents=True, exist_ok=False)
    manifest = []
    with pymupdf.open(source) as doc, (output / 'document.md').open('x', encoding='utf8') as md:
        for index in [0, *range(43, 63)]:
            page = doc[index]
            label = '封面' if index == 0 else f'TC{index - 41}'
            section = '型號' if index == 0 else SECTIONS[index - 43]
            warnings = []
            clip = page.rect
            if index == 62:
                table = next(t for t in page.find_tables().tables if len(t.rows) >= 10)
                clip = pymupdf.Rect(0, 0, page.rect.width, table.bbox[1] - 10)
            blocks = page.get_text('blocks', clip=clip)
            if index == 0:
                blocks = [b for b in blocks if 'NB-H3203' in b[4]]
            # Use native lines within a block, grouping recipe panels by position.
            blocks = [b for b in blocks if b[6] == 0 and b[4].strip()
                      and b[4].strip() not in {label, '中文（繁體）'}]
            def order(block):
                if 54 <= index <= 59:
                    return (block[1] >= 290, block[0] >= 215, block[1])
                return (False, False, block[1])
            md.write(f'# NB-H3203 香港來源繁中版 {label} PDF {index + 1} {section}\n\n')
            for block in sorted(blocks, key=order):
                text = ' '.join(block[4].split())
                md.write(text + '\n\n')
            if 54 <= index <= 59:
                warnings.append('Recipe panels grouped by coordinates; check split steps and symbols.')
            if index == 49:
                warnings.append('Diagram labels are text; image pixels are unavailable.')
            if index == 62:
                md.write('## 規格表\n\n')
                headers = ['項目', '尺寸項目', '設定或數值', '並排欄標示', '並排欄數值']
                md.write('| ' + ' | '.join(headers) + ' |\n| --- | --- | --- | --- | --- |\n')
                for row in table.extract():
                    md.write('| ' + ' | '.join(' '.join((cell or '').split())
                                               for cell in row) + ' |\n')
                md.write('\n')
                foot = page.get_text(clip=pymupdf.Rect(0, table.bbox[3], page.rect.width,
                                                     page.rect.height - 25))
                md.write(' '.join(foot.split()) + '\n\n')
                warnings.append('Editorial headers identify geometric columns. Read parallel columns separately.')
            md.write(f'![{label} PDF {index+1}; pixels unavailable](p{index+1}.png)\n\n')
            page.get_pixmap(matrix=pymupdf.Matrix(1.4, 1.4)).save(output / f'p{index+1}.png')
            manifest.append(dict(pdf_page=index+1, printed_page=label, section=section,
                                 language='zh-Hant', model='NB-H3203', warnings=warnings))
    (output / 'manifest.json').write_text(json.dumps({
        'sha256': SHA256, 'pymupdf': pymupdf.VersionBind, 'pages': manifest},
        ensure_ascii=False, indent=2), encoding='utf8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pdf', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    extract(args.pdf, args.output)
