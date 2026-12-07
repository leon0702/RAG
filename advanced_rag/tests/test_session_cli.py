import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from advanced_rag.ask import main
from advanced_rag.session_cli import categories, evaluate, summarize


class SessionTests(unittest.TestCase):
    def test_paired_runner_only_passes_questions_and_preserves_failures(self):
        runtime = Mock()
        runtime.run.side_effect = [OSError('service unavailable'),
                                   {'status': 'insufficient_evidence'}, {'status': 'answered'},
                                   {'status': 'answered'}]
        cases = [{'id': 'a', 'question': 'First?', 'facts': ['secret reference']},
                 {'id': 'b', 'question': 'Second?', 'expected_tool': 'secret tool'}]
        with TemporaryDirectory() as name:
            output = Path(name) / 'runs.jsonl'
            with contextlib.redirect_stdout(io.StringIO()):
                evaluate(runtime, cases, output)
            rows = [json.loads(line) for line in output.read_text(encoding='utf8').splitlines()]
        self.assertEqual([call.args for call in runtime.run.call_args_list],
                         [('First?', 'baseline'), ('First?', 'agent_m2'),
                          ('Second?', 'agent_m2'), ('Second?', 'baseline')])
        self.assertEqual(len(rows), 4)
        self.assertEqual(rows[0]['result']['stop_reason'], 'runtime_exception')
        self.assertEqual(rows[0]['case']['facts'], ['secret reference'])

    @patch('advanced_rag.ask.Runtime')
    def test_natural_language_profile_and_baseline_capability_isolation(self, runtime_cls):
        runtime_cls.return_value.run.return_value = {
            'status': 'answered', 'user_input': '容積？', 'response': '32 L',
            'configuration': {'mode': 'baseline'}, 'trace': [], 'evidence': []}
        with TemporaryDirectory() as name:
            trace = Path(name) / 'trace.json'
            with contextlib.redirect_stdout(io.StringIO()) as console:
                main(['--profile', 'nb-h3203', '--mode', 'baseline', '容積？', '--trace', str(trace)])
            self.assertEqual(json.loads(trace.read_text(encoding='utf8'))['response'], '32 L')
        runtime_cls.return_value.run.assert_called_once_with('容積？', 'baseline')
        args, paths = runtime_cls.call_args.args
        self.assertIsNone(args.graph_records)
        self.assertIsNone(args.vision_model)
        self.assertEqual(Path(paths[0]).name, 'document.md')
        self.assertIn('答案　32 L', console.getvalue())

    def test_summary_preserves_failure_stages_and_qualified_source(self):
        result = {
            'status': 'execution_error', 'stop_reason': 'evidence_review_quote_not_in_evidence',
            'configuration': {'mode': 'agent_m2'}, 'response': '',
            'evidence': [{'id': 'e', 'section': 'TC21 PDF 63 規格表', 'text': '容量 32 L',
                          'kind': 'text', 'source': 'document.md'}],
            'trace': [{'tool': 'search_graph', 'arguments': {'entity': 'unknown'}, 'error': 'no_graph_result'},
                      {'tool': 'inspect_image', 'arguments': {}, 'error': 'invalid_image_arguments'}]}
        self.assertIn('證據檢查未接受', categories(result))
        self.assertIn('搜尋未命中', categories(result))
        self.assertIn('工具參數無效', categories(result))
        rendered = summarize(result, None)
        self.assertIn('取回樣本', rendered)
        self.assertIn('TC21 / PDF 63', rendered)
        self.assertIn('no_graph_result', rendered)

    def test_legacy_model_error_is_distinct_from_tool_transport(self):
        self.assertEqual(categories({'trace': [{'error': 'ValueError: Incorrect JSON'}]}),
                         ['模型輸出或引用契約'])
        self.assertEqual(categories({'trace': [{'error': 'tool_failure: unavailable'}]}),
                         ['工具或傳輸錯誤'])
