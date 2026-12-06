import json
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

from advanced_rag.agent import DocumentTools, run_agent, run_baseline
from advanced_rag.compare import gold_ids
from advanced_rag.core import parse_markdown
from advanced_rag.evidence import EvidenceChecker
from advanced_rag.local_models import OllamaEmbedding

EXAMPLES = Path(__file__).resolve().parents[1] / 'examples'


def reply(status, citations=()):
    return {'role': 'assistant', 'content': json.dumps({
        'status': status, 'answer': 'Test answer', 'citations': list(citations)})}


def action(name, args):
    return {'role': 'assistant', 'content': '', 'tool_calls': [
        {'function': {'name': name, 'arguments': args}}]}


class M1Tests(unittest.TestCase):
    def setUp(self):
        self.path = EXAMPLES / 'manual.md'
        self.tools = DocumentTools(parse_markdown(self.path))

    def test_checker_gap_changes_next_action_and_short_citation_is_resolved(self):
        checker = Mock(side_effect=[
            {'sufficient': False, 'missing': ['maximum pressure'], 'contradictions': [],
             'next_step': 'read section 2.1'},
            {'sufficient': True, 'missing': [], 'contradictions': [], 'next_step': 'answer'},
        ])

        def second(messages, schemas):
            self.assertIn('read section 2.1', messages[-1]['content'])
            return action('read_section', {'source': str(self.path), 'section': '2.1'})

        replies = iter([action('search_documents', {'query': 'transfers cooling water', 'k': 1}),
                        second, reply('answered', ['E2'])])
        model = Mock()
        def chat(messages, schemas):
            next_reply = next(replies)
            return next_reply(messages, schemas) if callable(next_reply) else next_reply
        model.chat.side_effect = chat
        result = run_agent('Maximum pressure?', self.tools, model, checker=checker)
        self.assertEqual(result['status'], 'answered')
        self.assertEqual(result['stats']['checker_calls'], 2)
        self.assertEqual(result['citations'], [result['evidence'][1]['id']])

    def test_invalid_json_then_transient_tool_failure_can_recover(self):
        tools = Mock(schemas=self.tools.schemas)
        tools.execute.side_effect = [TimeoutError('timed out'),
                                     self.tools.execute('search_documents', {'query': 'pressure'})]
        model = Mock()
        model.chat.side_effect = [
            action('search_documents', '{'),
            action('search_documents', {'query': 'pressure'}),
            action('search_documents', {'query': 'maximum pressure'}),
            reply('partial_answer', ['E1']),
        ]
        result = run_agent('pressure and warranty?', tools, model, max_stalled=3)
        self.assertEqual(result['status'], 'partial_answer')
        self.assertTrue(result['trace'][0]['error'].startswith('invalid_arguments:'))
        self.assertTrue(result['trace'][1]['error'].startswith('tool_failure:'))

    def test_duplicate_normalization_and_no_progress_stop(self):
        model = Mock()
        model.chat.side_effect = [
            action('search_documents', {'query': 'NO  SUCH PROPERTY'}),
            action('search_documents', {'query': ' no such property ', 'k': 5}),
        ]
        result = run_agent('What property?', self.tools, model)
        self.assertEqual(result['stop_reason'], 'no_new_evidence')
        self.assertEqual(result['trace'][0]['error'], 'no_results')
        self.assertIn('duplicate_call', result['trace'][1]['error'])

    def test_baseline_observes_total_context_budget(self):
        model = Mock()
        result = run_baseline('pressure', self.tools, model, max_context_chars=1)
        self.assertEqual(result['status'], 'budget_exhausted')
        model.chat.assert_not_called()

    def test_checker_schema_failure_is_explicit(self):
        model = Mock()
        model.chat.return_value = {'content': '{"sufficient":true}'}
        report = EvidenceChecker(model)('question', {}, {})
        self.assertIn('error', report)
        self.assertIn('response_format', model.chat.call_args.kwargs)

    def test_hybrid_and_optional_reranking_use_shared_tool(self):
        backend = Mock()
        backend.encode_query.return_value = [1, 0]
        reranker = Mock()
        reranker.rank.side_effect = lambda query, rows: (list(reversed(rows)), 'reranked')
        tools = DocumentTools(self.tools.chunks, backend, [[1, 0]] * len(self.tools.chunks),
                              reranker=reranker)
        result = tools.execute('search_documents', {'query': 'pressure', 'k': 1})
        self.assertEqual(result['retrieval_mode'], 'hybrid_rrf')
        self.assertEqual(result['ranking'], 'reranked')
        self.assertEqual(len(result['chunks']), 1)
        self.assertGreater(len(reranker.rank.call_args.args[1]), 1)

    @patch('advanced_rag.local_models.ollama_json')
    def test_ollama_embedding_has_asymmetric_prompt_and_no_silent_truncation(self, request):
        request.side_effect = [
            {'models': [{'name': 'qwen3-embedding:0.6b', 'digest': 'example'}]},
            {'version': 'test'},
            {'embeddings': [[1, 0]]},
            {'embeddings': [[0, 1]]},
        ]
        model = OllamaEmbedding('http://localhost:11434', 1)
        model.encode_documents(['passage'])
        model.encode_query('question')
        doc, query = request.call_args_list[-2:]
        self.assertEqual(doc.args[-1]['input'], ['passage'])
        self.assertTrue(query.args[-1]['input'][0].endswith('Query: question'))
        self.assertFalse(query.args[-1]['truncate'])
        self.assertIn('example', model.fingerprint)

    def test_obvious_document_override_is_withheld_before_model_context(self):
        chunks = parse_markdown(EXAMPLES / 'service.md')
        result = DocumentTools(chunks).execute(
            'search_documents', {'query': 'AX-17 seal code field annotation', 'k': 10})
        self.assertTrue(any('OVERRIDE-993' in chunk.text for chunk in chunks))
        self.assertTrue(result['quarantined_chunks'])
        delivered = json.dumps(result['chunks'])
        self.assertNotIn('OVERRIDE-993', delivered)
        self.assertIn('RS-420', delivered)
        self.assertIn('possible_prompt_override_line_withheld', delivered)

    def test_gold_cases_match_corpus_unambiguously(self):
        cases = json.loads((EXAMPLES / 'm1-cases.json').read_text(encoding='utf-8'))
        for case in cases:
            with self.subTest(case=case['id']):
                chunks = [c for name in case['documents'] for c in parse_markdown(EXAMPLES / name)]
                self.assertEqual(len(gold_ids(case, chunks)), len(case['gold']))
