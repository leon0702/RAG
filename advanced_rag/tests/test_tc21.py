from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from advanced_rag.manual_tc import TC21_POWER_HEADERS, TC21_SPEC_HEADERS, tc21_spec_tables, write_table
from advanced_rag.non_agent import structured_chunks, tc21_row_chunks


class TC21Tests(unittest.TestCase):
    def test_parallel_and_merged_cells_keep_their_own_labels(self):
        values = [
            ['自動溫度調節器', None, '上下管 可調式溫控器', '( 功能切換 約 )', '上下管 1500 W'],
            [None, None, '發酵 固定式溫控器', None, '上管 750 W'],
            ['定時器', None, '120 分鐘/ Stay On', None, '下管 750 W'],
            ['爐心溫度', None, '設定值: 70 ºC 至 230 ºC\n設定條件: 溫\n度需相同', None, None],
        ]

        def cell(top, bottom):
            return (0, top, 1, bottom)

        boxes = [
            [cell(0, 2), None, cell(0, 1), cell(0, 3), cell(0, 1)],
            [None, None, cell(1, 2), None, cell(1, 2)],
            [cell(2, 3), None, cell(2, 3), None, cell(2, 3)],
            [cell(3, 4), None, cell(3, 4), None, None],
        ]
        table = SimpleNamespace(col_count=5, extract=lambda: values,
                                rows=[SimpleNamespace(cells=b) for b in boxes])
        specs, power = tc21_spec_tables(table)
        self.assertEqual(specs[1][0], '自動溫度調節器')
        self.assertEqual(specs[2], ('定時器', '', '120 分鐘/ Stay On', ''))
        self.assertEqual(specs[3][2:], ('設定值: 70 ºC 至 230 ºC', '溫度需相同'))
        self.assertEqual(power[2], ('下管', '750 W'))

    def test_row_index_retains_header_condition_and_provenance(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'manual.md'
            with path.open('w', encoding='utf-8') as stream:
                stream.write('# NB-H3203 TC21 PDF 63 疑難排解與規格\n\n## 規格表\n\n')
                write_table(stream, TC21_SPEC_HEADERS, [
                    ('容積', '', '32 L', ''),
                    ('爐心溫度', '', '70 ºC 至 230 ºC', '上下管同時且同溫'),
                ])
                write_table(stream, TC21_POWER_HEADERS, [('下管', '750 W')])
                stream.write('頁尾原文。\n')
            original = list(structured_chunks(path, len, 800))
            rows = list(tc21_row_chunks(path, len, 800))
            self.assertEqual([c.kind for c in rows], ['table', 'table', 'table', 'text'])
            self.assertEqual(original[-1], rows[-1])
            self.assertEqual(rows[1].source, str(path))
            self.assertIn('TC21 PDF 63', rows[1].section)
            self.assertIn('適用條件', rows[1].text)
            self.assertIn('上下管同時且同溫', rows[1].text)
            self.assertNotIn('32 L', rows[1].text)
            self.assertEqual(rows[1].line_start, 8)