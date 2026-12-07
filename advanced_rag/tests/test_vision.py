import base64
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import Mock, patch

from advanced_rag.agent import plan_turn
from advanced_rag.page_assets import PageAssets, build_manifest
from advanced_rag.reliability import run_reliable
from advanced_rag.vision import ImageInspector, PageTools


PNG = base64.b64decode(
    'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jm3sAAAAASUVORK5CYII='
)


def assistant(payload):
    return {'role': 'assistant', 'content': json.dumps(payload)}


def observed(text='The arrow points left.', status='observed'):
    return {'message': assistant({'status': status, 'observation': text, 'uncertain': []}),
            'done_reason': 'stop', 'eval_count': 10}


class VisionTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.doc = self.root / 'document.md'
        self.doc.write_text('# TC12 PDF 54\n\nInsertion step.', encoding='utf8')
        self.png = self.root / 'p54.png'
        self.png.write_bytes(PNG)
        (self.root / 'manifest.json').write_text(json.dumps({
            'sha256': 'a' * 64,
            'pages': [{'pdf_page': 54, 'printed_page': 'TC12'}],
        }), encoding='utf8')
        self.manifest = self.root / 'assets.json'
        build_manifest(self.root, self.manifest)
        self.assets = PageAssets(self.manifest)
        self.image_id = next(iter(self.assets.by_id))
        self.inspector = ImageInspector(self.assets, 'http://localhost:11434', 'model-test')

    def test_stable_page_id_and_source_link(self):
        other = self.root / 'another.json'
        build_manifest(self.root, other)
        self.assertEqual(next(iter(PageAssets(other).by_id)), self.image_id)
        linked = self.assets.link({'source': str(self.doc), 'section': 'TC12 PDF 54', 'kind': 'text'})
        self.assertEqual(linked['page_image']['image_id'], self.image_id)
        self.assertEqual(linked['source_type'], 'pdf_text_layer')
        self.assertEqual(linked['page_image']['kind'], 'page_image')
        self.assertIsNone(linked['page_image']['region'])

    @patch('advanced_rag.vision.ollama_json')
    def test_sends_original_png_and_specific_question(self, transport):
        transport.return_value = observed()
        result = self.inspector.inspect_image(self.image_id, 'Which way does the arrow point?')
        body = transport.call_args.args[-1]
        self.assertEqual(base64.b64decode(body['messages'][-1]['images'][0]), PNG)
        self.assertEqual(body['messages'][-1]['content'], 'Which way does the arrow point?')
        self.assertEqual(result['chunks'][0]['source_type'], 'vlm_observation')
        self.assertEqual(result['chunks'][0]['page_image']['printed_page'], 'TC12')
        self.assertTrue(self.inspector.metrics[0]['pixels_sent'])

    @patch('advanced_rag.vision.ollama_json')
    def test_opt_in_free_format_wraps_observation_and_rejects_uncertainty(self, transport):
        self.inspector.output_format = 'free'
        transport.side_effect = [
            observed('左邊'),
            observed('無法辨識', 'unclear'),
            {'message': {'role': 'assistant', 'content': '左邊'}, 'done_reason': 'stop'},
            {'message': {'role': 'assistant', 'content': '左邊'}, 'done_reason': 'length'},
        ]
        self.assertEqual(self.inspector.inspect_image(self.image_id, 'Which way?')['chunks'][0]['text'], '左邊')
        self.assertNotIn('format', transport.call_args.args[-1])
        self.assertEqual(self.inspector.inspect_image(self.image_id, 'Which way?')['error'], 'image_unclear')
        self.assertEqual(self.inspector.inspect_image(self.image_id, 'Which way?')['error'], 'invalid_vision_json')
        self.assertEqual(self.inspector.inspect_image(self.image_id, 'Which way?')['error'], 'vision_output_truncated')

    @patch('advanced_rag.vision.ollama_json')
    def test_paths_integrity_and_limits_are_enforced_before_transport(self, transport):
        self.assertEqual(self.inspector.inspect_image('../outside.png', 'Look')['error'], 'unknown_image_id')
        self.assertEqual(self.inspector.inspect_image(self.image_id, 'Look', region=(0, 0, 1, 1))['error'],
                         'crop_not_implemented')
        self.inspector.max_bytes = 1
        self.assertEqual(self.inspector.inspect_image(self.image_id, 'Look')['error'], 'image_byte_budget')
        self.inspector.max_bytes = 200
        self.inspector.max_pixels = 0
        self.assertEqual(self.inspector.inspect_image(self.image_id, 'Look')['error'], 'image_pixel_budget')
        self.inspector.max_pixels = 10
        self.png.write_bytes(PNG + b'changed')
        self.assertEqual(self.inspector.inspect_image(self.image_id, 'Look')['error'], 'image_manifest_mismatch')
        self.png.unlink()
        self.assertEqual(self.inspector.inspect_image(self.image_id, 'Look')['error'], 'image_file_missing')
        transport.assert_not_called()

    def test_manifest_rejects_traversal_even_if_asset_id_is_valid(self):
        data = json.loads(self.manifest.read_text(encoding='utf8'))
        data['images'][0]['asset'] = '../outside.png'
        self.manifest.write_text(json.dumps(data), encoding='utf8')
        with self.assertRaises(ValueError):
            PageAssets(self.manifest)

    @patch('advanced_rag.vision.ollama_json')
    def test_unsupported_model_fails_preflight(self, transport):
        transport.side_effect = [
            {'models': [{'name': 'qwen3:4b', 'digest': 'digest'}]},
            {'capabilities': ['completion']},
        ]
        with self.assertRaisesRegex(ValueError, 'vision_model_unsupported'):
            ImageInspector.validate_model('http://localhost:11434', 'qwen3:4b', 1)

    @patch('advanced_rag.vision.ollama_json')
    def test_unclear_and_failed_inspections_never_emit_citable_evidence(self, transport):
        transport.side_effect = [
            observed('', 'unclear'), {'message': assistant({'unexpected': 'output'})},
            TimeoutError('timed out'),
        ]
        for error in ('image_unclear', 'invalid_image_or_vision_output', 'vision_timeout'):
            result = self.inspector.inspect_image(self.image_id, 'Can you see the arrow?')
            self.assertEqual(result['error'], error)
            self.assertFalse(result['chunks'])

    @patch('advanced_rag.vision.ollama_json')
    def test_deadline_prevents_request_and_tool_budget_is_bounded(self, transport):
        self.inspector.deadline = time.perf_counter() - 1
        tools = PageTools(Mock(backend=None), self.assets, self.inspector, max_inspections=1)
        args = {'image_id': self.image_id, 'question': 'Where is the arrow?'}
        self.assertEqual(tools.execute('inspect_image', args)['error'], 'vision_timeout')
        self.assertEqual(tools.execute('inspect_image', args)['error'], 'image_call_budget')
        transport.assert_not_called()

    def test_image_action_is_advertised_only_when_enabled(self):
        model = Mock()
        model.chat.return_value = assistant({'action': 'finish'})
        plan_turn(model, 'Where?', ['prior search'], 5)
        options = model.chat.call_args.kwargs['response_format']
        self.assertNotIn('inspect_image', options['properties']['action']['enum'])
        model.chat.return_value = assistant({'action': 'inspect_image', 'image_id': self.image_id,
                                             'question': 'Where?'})
        reply = plan_turn(model, 'Where?', ['prior search'], 5, vision_enabled=True,
                          image_candidates=[self.assets.metadata(self.assets.by_id[self.image_id])])
        inspection = model.chat.call_args.kwargs['response_format']['anyOf'][1]
        self.assertEqual(inspection['properties']['image_id']['enum'], [self.image_id])
        self.assertEqual(set(inspection['required']), {'action', 'image_id', 'question'})
        self.assertFalse(inspection['additionalProperties'])
        self.assertEqual(reply['tool_calls'][0]['function']['name'], 'inspect_image')

    def test_bad_arguments_return_fields_and_discovered_candidates(self):
        documents = Mock(backend=None)
        documents.execute.return_value = {'chunks': [
            {'source': str(self.doc), 'section': 'TC12 PDF 54', 'kind': 'text'}]}
        tools = PageTools(documents, self.assets, self.inspector)
        tools.execute('search_documents', {'query': 'TC12'})
        result = tools.execute('inspect_image', {'image_id': 'unknown', 'query': 'extra'})
        self.assertEqual(result['missing_fields'], ['question'])
        self.assertEqual(result['extra_fields'], ['query'])
        self.assertEqual(result['candidates'][0]['image_id'], self.image_id)
        error = tools.execute('inspect_image', {'image_id': 'unknown', 'question': 'Where?'})
        self.assertEqual(error['error'], 'unknown_image_id')
        self.assertFalse(self.inspector.metrics)

    @patch('advanced_rag.vision.ollama_json')
    def test_adaptive_visual_flow_cites_inspection_not_page_marker(self, transport):
        transport.return_value = observed()
        planner, reviewer, answerer = Mock(metrics=[]), Mock(metrics=[]), Mock(metrics=[])
        planner.chat.side_effect = [
            assistant({'action': 'search_documents', 'query': 'insertion', 'k': 1}),
            assistant({'action': 'inspect_image', 'image_id': self.image_id,
                       'question': 'Where does the insertion arrow point?'}),
        ]
        documents = Mock(backend=None)
        documents.execute.return_value = {'chunks': [{
            'id': 'text', 'text': 'Insertion step.', 'index_text': 'Insertion step.',
            'source': str(self.doc), 'section': 'TC12 PDF 54', 'kind': 'text'}]}
        def review(state, ids, quotes):
            return assistant({
                'requirements': [{'requirement_id': 'R1', 'item': 'Where', 'state': state,
                                  'evidence_ids': ids, 'quotes': quotes}],
                'sufficient': state == 'supported', 'ambiguities': [], 'conflicts': [],
                'suggested_action': {'tool': 'inspect_image', 'reason': 'Check arrow pixels'},
            })
        reviewer.chat.side_effect = [
            assistant({'items': [{'item': 'Arrow direction', 'evidence_need': 'visual'}]}),
            review('supported', ['E1'], ['Insertion step.']),
            review('supported', ['E2'], ['The arrow points left.']),
        ]
        answerer.chat.return_value = assistant({'status': 'answered', 'answer': 'Left.',
                                                'citations': ['E2']})
        tools = PageTools(documents, self.assets, self.inspector)
        result = run_reliable('Which way does the insertion arrow point?', tools, planner,
                              reviewer, answerer, 3, 3, 8000, 5, vision_enabled=True)
        self.assertEqual(result['status'], 'answered')
        self.assertEqual(result['evidence_checks'][0]['requirements'][0]['state'], 'unchecked')
        self.assertEqual(result['trace'][1]['tool'], 'inspect_image')
        self.assertEqual(result['citations'], [result['evidence'][-1]['id']])
        self.assertEqual(tools.inspection_calls, 1)

    @patch('advanced_rag.vision.ollama_json')
    def test_clear_text_question_does_not_call_available_image_tool(self, transport):
        documents = Mock(backend=None)
        documents.execute.return_value = {'chunks': [{
            'id': 'text', 'text': 'Capacity 32 L', 'index_text': 'Capacity 32 L',
            'source': str(self.doc), 'section': 'TC12 PDF 54', 'kind': 'text'}]}
        planner, reviewer, answerer = Mock(metrics=[]), Mock(metrics=[]), Mock(metrics=[])
        planner.chat.return_value = assistant({'action': 'search_documents', 'query': 'capacity', 'k': 1})
        reviewer.chat.side_effect = [
            assistant({'items': [{'item': 'Capacity', 'evidence_need': 'text'}]}),
            assistant({'requirements': [{'requirement_id': 'R1', 'item': 'Capacity',
                                         'state': 'supported', 'evidence_ids': ['E1'],
                                         'quotes': ['32 L']}],
                       'sufficient': True, 'ambiguities': [], 'conflicts': [],
                       'suggested_action': {'tool': 'stop', 'reason': 'Found capacity'}}),
        ]
        answerer.chat.return_value = assistant({'status': 'answered', 'answer': '32 L', 'citations': ['E1']})
        tools = PageTools(documents, self.assets, self.inspector)
        result = run_reliable('Capacity?', tools, planner, reviewer, answerer, 3, 3, 8000, 5,
                              vision_enabled=True)
        self.assertEqual(result['status'], 'answered')
        self.assertEqual(tools.inspection_calls, 0)
        transport.assert_not_called()
