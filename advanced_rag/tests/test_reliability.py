import json
import unittest
from unittest.mock import Mock, patch

from advanced_rag.reliability import check_review, run_reliable


def row(item, state='supported', ids=('E1',), quotes=('8 bar',), requirement_id='R1'):
    return dict(requirement_id=requirement_id, item=item, state=state,
                evidence_ids=list(ids), quotes=list(quotes))


def requirements(*items):
    return [dict(requirement_id=f'R{i}', item=item) for i, item in enumerate(items, 1)]


def report(*rows):
    return dict(requirements=list(rows), sufficient=True, ambiguities=[], conflicts=[],
                suggested_action={'tool': 'search_documents', 'reason': 'Find missing value'})


class ReliabilityTests(unittest.TestCase):
    def setUp(self):
        self.chunk = {'id': 'one', 'text': 'Maximum pressure is 8 bar.', 'kind': 'text'}
        self.evidence, self.aliases = {'one': self.chunk}, {'one': 'E1'}

    def test_rejects_quote_not_present_and_cannot_drop_requirement(self):
        result = check_review(report(row('pressure', quotes=('9 bar',))),
                              self.evidence, self.aliases, requirements('pressure', 'temperature'))
        self.assertFalse(result['sufficient'])
        self.assertEqual(result['rejected_evidence_items'], ['R1'])
        self.assertEqual([r['state'] for r in result['requirements']], ['unchecked', 'unchecked'])

    def test_ambiguity_blocks_even_with_valid_quotes(self):
        raw = report(row('pressure'))
        raw['ambiguities'] = ['Two models share an alias']
        self.assertFalse(check_review(raw, self.evidence, self.aliases, requirements('pressure'))['sufficient'])

    def test_conflict_needs_two_distinct_sources_in_context(self):
        pressure = row('pressure', 'conflict', ('E1', 'E1'), ('8 bar', '8 bar'))
        self.assertEqual(check_review(report(pressure), self.evidence,
                         self.aliases, requirements('pressure'))['requirements'][0]['state'], 'unchecked')

    def test_unquoted_locator_is_dropped_only_for_unique_exact_match(self):
        self.evidence['vision'] = {'kind': 'visual_observation', 'text': 'Arrow points left.'}
        self.aliases['vision'] = 'E2'
        prior = [{**requirements('direction')[0], 'evidence_need': 'visual'}]
        raw = report(row('direction', ids=('E1', 'E2'), quotes=('Arrow points left.',)))
        checked = check_review(raw, self.evidence, self.aliases, prior)
        self.assertTrue(checked['sufficient'])
        self.assertEqual(checked['requirements'][0]['evidence_ids'], ['E2'])
        self.assertEqual(checked['citation_repairs']['R1']['after'], ['E2'])

        self.evidence['one']['text'] = 'Arrow points left.'
        checked = check_review(raw, self.evidence, self.aliases, prior)
        self.assertEqual(checked['validation_issues']['R1'], ['citation_quote_count_mismatch'])

    def test_unknown_alias_cannot_be_repaired_away(self):
        result = check_review(report(row('pressure', ids=('E1', 'E999'))),
                              self.evidence, self.aliases, requirements('pressure'))
        self.assertFalse(result['sufficient'])
        self.assertIn('unknown_evidence_alias', result['validation_issues']['R1'])
        self.assertFalse(result['citation_repairs'])

    def test_explicit_uncertainty_cannot_support_visual_claim(self):
        self.chunk.update(kind='visual_observation', uncertain=['Pressure is too small to read'])
        result = check_review(report(row('pressure')), self.evidence, self.aliases,
                              [{**requirements('pressure')[0], 'evidence_need': 'visual'}])
        self.assertFalse(result['sufficient'])
        self.assertIn('explicit_visual_uncertainty', result['validation_issues']['R1'])

    def test_vision_alone_cannot_fill_a_text_requirement(self):
        self.chunk['kind'] = 'visual_observation'
        result = check_review(report(row('pressure')), self.evidence, self.aliases,
                              [{**requirements('pressure')[0], 'evidence_need': 'text'}])
        self.assertIn('wrong_evidence_modality', result['validation_issues']['R1'])

    def test_image_is_not_support(self):
        self.chunk['kind'] = 'image'
        self.assertFalse(check_review(report(row('pressure')), self.evidence,
                                      self.aliases, requirements('pressure'))['sufficient'])

    def test_relabeling_cannot_create_a_requirement_or_gap(self):
        checked = check_review(report(row('Maximum pres sure?')), self.evidence,
                               self.aliases, requirements('pressure'))
        self.assertTrue(checked['sufficient'])
        self.assertEqual(checked['requirements'][0]['item'], 'pressure')
        self.assertEqual(checked['requirements'][0]['reviewed_label'], 'Maximum pres sure?')
        with self.assertRaises(ValueError):
            check_review(report(row('extra', requirement_id='R2')), self.evidence,
                         self.aliases, requirements('pressure'))

    @patch('advanced_rag.reliability.plan_turn')
    def test_failed_new_review_never_reuses_old_support(self, plan):
        plan.side_effect = [
            {'tool_calls': [{'function': {'name': 'search_documents',
                                          'arguments': {'query': 'pressure'}}}]},
            {'tool_calls': [{'function': {'name': 'search_documents',
                                          'arguments': {'query': 'temperature'}}}]},
        ]
        tools = Mock()
        tools.execute.side_effect = [{'chunks': [self.chunk]}, {'chunks': [
            {'id': 'two', 'text': '70 C', 'kind': 'text'}]}]
        reviewer = Mock(metrics=[])
        reviewer.chat.side_effect = [
            {'content': json.dumps({'items': [dict(item=x, evidence_need='text') for x in ('pressure', 'temperature')]})},
            {'content': json.dumps(report(row('pressure'),
                                         row('temperature', 'missing', (), (), 'R2')))},
            TimeoutError('review timed out'),
        ]
        answerer = Mock(metrics=[])
        result = run_reliable('pressure and temperature?', tools, Mock(metrics=[]),
                              reviewer, answerer, 2, 2, 3000, 5)
        self.assertEqual(result['status'], 'execution_error')
        self.assertEqual(result['stop_reason'], 'evidence_review_timeout')
        self.assertEqual([c['evidence_version'] for c in result['evidence_checks']], [1, 2])
        self.assertEqual(result['checklist']['review_status'], 'timeout')
        answerer.chat.assert_not_called()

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
            {'content': json.dumps({'items': [dict(item=x, evidence_need='text') for x in ('pressure', 'temperature')]})},
            {'content': json.dumps(report(row('pressure'),
                                         row('temperature', 'missing', (), (), 'R2')))},
            {'content': json.dumps(report(row('pressure'),
                                         row('temperature', ids=('E2',), quotes=('70 C',), requirement_id='R2')))},
        ]
        answerer = Mock(metrics=[])
        answerer.chat.return_value = {'content': json.dumps({
            'status': 'answered', 'answer': '8 bar and 70 C.', 'citations': ['E1', 'E2']})}
        result = run_reliable('pressure and temperature?', tools, Mock(metrics=[]),
                              reviewer, answerer, 3, 3, 2000, 5)
        self.assertEqual(result['status'], 'answered')
        self.assertEqual(result['trace'][1]['resolved'], ['R2'])

    @patch('advanced_rag.reliability.plan_turn')
    def test_completion_gate_preserves_missing_fact_on_budget(self, plan):
        plan.return_value = {'tool_calls': [{'function': {
            'name': 'search_documents', 'arguments': {'query': 'pressure'}}}]}
        tools = Mock()
        tools.execute.return_value = {'chunks': [self.chunk]}
        reviewer = Mock(metrics=[])
        reviewer.chat.side_effect = [
            {'content': json.dumps({'items': [dict(item=x, evidence_need='text') for x in ('pressure', 'temperature')]})},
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
