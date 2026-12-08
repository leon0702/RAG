"""Reproducible extraction profile for the supplied NB-H3203 edition."""
import argparse
import hashlib
import json
import re
from pathlib import Path

SHA256 = '08def0c88a2372fe167196242f530dd616136a107e4cf224c85661fcce9eeb33'
TC21_SPEC_HEADERS = ("項目", "尺寸項目", "設定或數值", "適用條件")
TC21_POWER_HEADERS = ("功能切換（約）", "功率")
SECTIONS = [
    '目錄', '安全注意事項', '安全注意事項', '安全注意事項', '安全注意事項',
    '重要資訊', '各部件名稱及配件', '控制旋鈕', '旋轉烤叉', '使用前須知', '使用方法',
    *(['食譜'] * 6), '料理要領與發酵', '清潔方法', '疑難排解與規格',
]


def tc21_spec_tables(table):
    """Separate TC21's left specs from its right power panel using the cell layout."""
    raw_rows = table.extract()
    if table.col_count != 5 or any(len(row) != 5 for row in raw_rows):
        raise ValueError('Unexpected TC21 specification table layout')

    def clean(value):
        # The source wraps the word 溫度 across two lines.
        value = re.sub(r'(?<=[\u3400-\u9fff])[ \t]*\n[ \t]*(?=[\u3400-\u9fff])',
                       '', value or '')
        return ' '.join(value.split())

    left, right = [], []
    merged = {}
    for raw, row in zip(raw_rows, table.rows):
        cells = [clean(value) for value in raw]
        top = min(box[1] for box in row.cells if box)
        for column in (0, 3):
            box = row.cells[column]
            if box and cells[column]:
                merged[column] = (box[3], cells[column])
            elif not box and column in merged and top < merged[column][0] - 0.01:
                cells[column] = merged[column][1]
        label, detail, setting, power_label, power = cells
        if not label or not setting:
            raise ValueError('TC21 specification is missing a label or value')
        if label == '( ) 尺寸 約':
            label = '尺寸（約）'
        value, *conditions = re.split(r'設定條件\s*[:：]', setting, maxsplit=1)
        left.append((label, detail, value.strip(), conditions[0].strip() if conditions else ''))
        if power:
            if '功能切換' not in power_label or len(power.split(maxsplit=1)) != 2:
                raise ValueError('TC21 power entry is outside its merged heading')
            right.append(tuple(power.split(maxsplit=1)))
    if len(right) != 3:
        raise ValueError('Expected three TC21 power mode entries')
    return left, right


def write_table(stream, headers, rows):
    for row in (headers, ['---'] * len(headers), *rows):
        stream.write('| ' + ' | '.join(row) + ' |\n')
    stream.write('\n')


def extract(source, output, *, split_tc21=False):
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
                if split_tc21:
                    specs, power = tc21_spec_tables(table)
                    write_table(md, TC21_SPEC_HEADERS, specs)
                    write_table(md, TC21_POWER_HEADERS, power)
                else:
                    headers = ['項目', '尺寸項目', '設定或數值', '並排欄標示', '並排欄數值']
                    write_table(md, headers, [
                        [' '.join((cell or '').split()) for cell in row] for row in table.extract()
                    ])
                foot = page.get_text(clip=pymupdf.Rect(0, table.bbox[3], page.rect.width,
                                                     page.rect.height - 25))
                md.write(' '.join(foot.split()) + '\n\n')
                if not split_tc21:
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
    parser.add_argument('--split-tc21', action='store_true', help='Separate TC21 specifications and mode power')
    args = parser.parse_args()
    extract(args.pdf, args.output, split_tc21=args.split_tc21)
