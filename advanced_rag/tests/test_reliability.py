import json
import unittest
from unittest.mock import Mock, patch

from advanced_rag.reliability import check_review, run_reliable


def row(item, state='supported', ids=('E1',), quotes=('8 bar',)):
    return dict(item=item, state=state, evidence_ids=list(ids), quotes=list(quotes))


def report(*rows):
    return dict(requirements=list(rows), sufficient=True, ambiguities=[], conflicts=[],
                suggested_action={'tool': 'search_documents', 'reason': 'Find missing value'})


class ReliabilityTests(unittest.TestCase):
    def setUp(self):
        self.chunk = {'id': 'one', 'text': 'Maximum pressure is 8 bar.', 'kind': 'text'}
        self.evidence, self.aliases = {'one': self.chunk}, {'one': 'E1'}

    def test_rejects_quote_not_present_and_cannot_drop_requirement(self):
        result = check_review(report(row('pressure', quotes=('9 bar',))),
                              self.evidence, self.aliases, ['pressure', 'temperature'])
        self.assertFalse(result['sufficient'])
        self.assertEqual(result['rejected_evidence_items'], ['pressure'])
        self.assertEqual([r['state'] for r in result['requirements']], ['missing', 'missing'])

    def test_ambiguity_blocks_even_with_valid_quotes(self):
        raw = report(row('pressure'))
        raw['ambiguities'] = ['Two models share an alias']
        self.assertFalse(check_review(raw, self.evidence, self.aliases, [])['sufficient'])

    def test_conflict_needs_two_distinct_sources_in_context(self):
        pressure = row('pressure', 'conflict', ('E1', 'E1'), ('8 bar', '8 bar'))
        self.assertEqual(check_review(report(pressure), self.evidence,
                         self.aliases, [])['requirements'][0]['state'], 'missing')

    def test_image_is_not_support(self):
        self.chunk['kind'] = 'image'
        self.assertFalse(check_review(report(row('pressure')), self.evidence,
                                      self.aliases, [])['sufficient'])

    @patch('advanced_rag.reliability.plan_turn')
    def test_second_action_resolves_a_tracked_gap(self, plan):
        plan.side_effect = [
            {'tool_calls': [{'function': {'name': 'search_documents',
                                          'arguments': {'query': 'pressure'}}}]},
            {'tool_calls': [{'function': {'name': 'read_section',
                                          'arguments': {'source': 'manual', 'section': '2'}}}]},
        ]
        tools = Mock()
        tools.execute.side_effect = [
            {'chunks': [self.chunk]},
            {'chunks': [{'id': 'two', 'text': 'Maximum temperature is 70 C.', 'kind': 'text'}]},
        ]
        reviewer = Mock(metrics=[])
        reviewer.chat.side_effect = [
            {'content': json.dumps({'items': ['pressure', 'temperature']})},
            {'content': json.dumps(report(row('pressure'),
                                         row('temperature', 'missing', (), ())))},
            {'content': json.dumps(report(row('pressure'),
                                         row('temperature', ids=('E2',), quotes=('70 C',))))},
        ]
        answerer = Mock(metrics=[])
        answerer.chat.return_value = {'content': json.dumps({
            'status': 'answered', 'answer': '8 bar and 70 C.', 'citations': ['E1', 'E2']})}
        result = run_reliable('pressure and temperature?', tools, Mock(metrics=[]),
                              reviewer, answerer, 3, 3, 2000, 5)
        self.assertEqual(result['status'], 'answered')
        self.assertEqual(result['trace'][1]['resolved'], ['temperature'])

    @patch('advanced_rag.reliability.plan_turn')
    def test_completion_gate_preserves_missing_fact_on_budget(self, plan):
        plan.return_value = {'tool_calls': [{'function': {
            'name': 'search_documents', 'arguments': {'query': 'pressure'}}}]}
        tools = Mock()
        tools.execute.return_value = {'chunks': [self.chunk]}
        reviewer = Mock(metrics=[])
        reviewer.chat.side_effect = [
            {'content': json.dumps({'items': ['pressure', 'temperature']})},
            {'content': json.dumps(report(row('pressure')))},
        ]
        answerer = Mock(metrics=[])
        answerer.chat.return_value = {'content': json.dumps({
            'status': 'answered', 'answer': '8 bar.', 'citations': ['E1']})}
        result = run_reliable('pressure and temperature?', tools, Mock(metrics=[]),
                              reviewer, answerer, 1, 1, 2000, 5)
        self.assertEqual(result['status'], 'partial_answer')
        self.assertEqual(result['missing_requirements'], ['temperature'])
        self.assertEqual(result['stop_reason'], 'step_budget')
