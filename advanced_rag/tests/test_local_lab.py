import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec('streamlit'), 'optional Streamlit dependency')
class LocalLabTests(unittest.TestCase):
    def test_snapshot_answer_uses_same_evidence_without_retrieval(self):
        from advanced_rag import local_lab
        snapshot = {'signature': ('question', 'Hybrid'), 'trace_id': 'search.json',
                    'row': {'question': 'question', 'evidence': {'chunk': {'text': '32 L'}}}}

        def answer(runtime, row):
            self.assertEqual(row, snapshot['row'])
            row['answer'] = '32 L'

        with patch.object(local_lab, 'direct', side_effect=answer) as direct, \
             patch.object(local_lab, 'retrieval') as retrieve:
            self.assertEqual(local_lab.answer_snapshot(None, snapshot, snapshot['signature'])
                             ['search_trace_id'], 'search.json')
            with self.assertRaises(ValueError):
                local_lab.answer_snapshot(None, snapshot, ('changed', 'Hybrid'))
            direct.assert_called_once()
            retrieve.assert_not_called()
        self.assertNotIn('answer', snapshot['row'])

    def test_trace_hides_configured_host_and_credentials(self):
        from advanced_rag.local_lab import safe_trace
        args = SimpleNamespace(endpoint='http://labuser:labsecret@private.test:11434')
        row = {'error': 'failed http://labuser:labsecret@private.test:11434: labsecret',
               'data': ['private.test:11434', '32 L']}
        clean = str(safe_trace(row, args))
        for private_value in ('labuser', 'labsecret', 'private.test'):
            self.assertNotIn(private_value, clean)
        self.assertIn('32 L', clean)

    def test_browser_state_with_fake_search_and_answer(self):
        from streamlit.testing.v1 import AppTest
        from advanced_rag import local_lab
        assets = SimpleNamespace(markdown=Path('mock-manual.md'))
        evidence = {'id': 'chunk', 'text': '32 L'}
        result = {'status': 'ready', 'ranked': [], 'expanded': [], 'evidence': {'chunk': evidence},
                  'omitted_by_budget': [], 'quarantined': [], 'context_chars': 4,
                  'index_setup_seconds': 0, 'retrieval_seconds': 0}
        with patch.object(local_lab, 'tc21_manifest_path', return_value=Path('missing-assets.json')), \
             patch.object(local_lab, 'PageAssets', return_value=assets), \
             patch.object(local_lab, 'ollama_json', side_effect=OSError('offline')), \
             patch.object(local_lab, 'retrieval', return_value=result) as retrieve, \
             patch.object(local_lab, 'direct', side_effect=lambda _, row: row.update(
                 answer='32 L', status='answered', citations=[evidence])) as direct:
            # Inject a runtime locally, so the test exercises widgets without network or disk.
            prefix = """from unittest.mock import patch as lab_patch
from advanced_rag import local_lab as lab
"""
            runner = AppTest.from_string(prefix + """
with lab_patch.object(lab, 'runtime_for', return_value=object()), \\
     lab_patch.object(lab, 'fingerprint', return_value='digest'), \\
     lab_patch.object(lab, 'record', side_effect=lambda kind, *_: kind + '.json'):
    lab.main()
""")
            runner.run()
            self.assertFalse(runner.exception)
            self.assertTrue(runner.button[1].disabled)
            runner.text_area[0].set_value('容量？').run()
            runner.button[0].click().run()
            self.assertFalse(runner.exception)
            self.assertFalse(runner.button[1].disabled)
            runner.button[1].click().run()
            self.assertFalse(runner.exception)
            runner.number_input[0].set_value(4).run()
            self.assertTrue(runner.button[1].disabled)
            self.assertIn('過期', runner.warning[0].value)
            retrieve.assert_called_once()
            direct.assert_called_once()

    def test_corrected_tc21_asset_must_match_source_and_contain_both_tables(self):
        from advanced_rag import local_lab
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'document.md'
            original = SimpleNamespace(source_sha256='same-pdf')
            corrected = SimpleNamespace(markdown=path, source_sha256='other-pdf')
            with patch.object(local_lab, 'PageAssets', return_value=corrected):
                with self.assertRaisesRegex(ValueError, 'same source PDF'):
                    local_lab.corrected_tc21_assets('manifest.json', original)
                corrected.source_sha256 = original.source_sha256
                path.write_text('| 項目 | 尺寸項目 | 設定或數值 | 適用條件 |\n', encoding='utf8')
                with self.assertRaisesRegex(ValueError, 'both corrected tables'):
                    local_lab.corrected_tc21_assets('manifest.json', original)
                with path.open('a', encoding='utf8') as file:
                    file.write('| 功能切換（約） | 功率 |\n')
                self.assertEqual(local_lab.corrected_tc21_assets('manifest.json', original), corrected)
