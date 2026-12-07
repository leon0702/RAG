import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from advanced_rag.agent import plan_turn
from advanced_rag.graph_store import RelationStore, source_chunks
from advanced_rag.reliability import run_reliable
from advanced_rag.vision import PageTools


def entity(key, label, aliases=()):
    return dict(id=key, label=label, type='fixture', aliases=list(aliases))


def edge(key, subject, predicate, obj, page, anchor, polarity='affirmed'):
    return dict(id=key, subject=subject, predicate=predicate, object=obj,
                printed_page=page, anchor=anchor, polarity=polarity, condition='fixture scope',
                method='manual', review_status='source_reviewed', assertion='explicit')


class GraphTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.doc = Path(folder.name) / 'manual.md'
        self.doc.write_text('# TC13 PDF 55 Recipe\n\nThe recipe uses foil.\n\n'
                            '# TC19 PDF 61 Limits\n\nWhen lining the tray, foil must not touch the heater.\n',
                            encoding='utf8')
        self.path = Path(folder.name) / 'seed.json'
        self.seed = {
            'source_sha256': 'a'*64, 'edition': 'test',
            'markdown_sha256': hashlib.sha256(self.doc.read_bytes()).hexdigest(),
            'entities': [entity('recipe', 'Recipe', ['dish', 'item']),
                         entity('foil', 'Foil', ['item']), entity('heater', 'Heater')],
            'relations': [
                edge('r_uses', 'recipe', 'uses', 'foil', 'TC13', 'The recipe uses foil.'),
                edge('r_avoid', 'foil', 'avoid', 'heater', 'TC19',
                     'When lining the tray, foil must not touch the heater.', 'negative'),
            ],
        }
        self.store = self.load()
        self.query = {'entity': ' D I S H ', 'paths': [['uses', 'avoid']]}

    def load(self):
        self.path.write_text(json.dumps(self.seed), encoding='utf8')
        return RelationStore(self.path, self.doc, source_chunks(self.doc))

    def test_flat_join_and_graph_follow_same_two_edges_and_original_sources(self):
        graph = self.store.query(self.query)
        db = self.store.build_flat()
        self.addCleanup(db.close)
        self.assertEqual(graph, self.store.query(self.query, flat=db))
        path = graph['paths'][0]
        self.assertEqual([edge['id'] for edge in path], ['r_uses', 'r_avoid'])
        self.assertEqual(path[1]['polarity'], 'negative')
        self.assertEqual(path[1]['condition'], 'fixture scope')
        self.assertEqual([edge['sources'][0]['pdf_page'] for edge in path], [55, 61])
        evidence = {chunk['id']: chunk['text'] for chunk in graph['chunks']}
        for row in path:
            for source in row['sources']:
                self.assertIn(source['quote'], evidence[source['chunk_id']])

    def test_unknown_ids_ambiguity_and_limits_are_distinct(self):
        query = self.query
        for changes, reason in [
            ({'entity': 'unknown'}, 'unknown_entity'),
            ({'entity': 'item'}, 'ambiguous_entity'),
            ({'paths': [['r_uses']]}, 'unknown_predicate'),
            ({'paths': [['uses'] * 4]}, 'invalid_graph_arguments'),
            ({'limit': True}, 'invalid_graph_arguments'),
            ({'paths': [['avoid']]}, 'no_graph_result'),
        ]:
            result = self.store.query({**query, **changes})
            self.assertEqual(result['error'], reason)
            self.assertFalse(result['chunks'])
        candidates = self.store.query({**query, 'entity': 'item'})['candidates']
        self.assertEqual({entity['id'] for entity in candidates}, {'foil', 'recipe'})

    def test_result_limit_bounds_multiple_paths(self):
        query = {**self.query, 'paths': [['uses'], ['uses', 'avoid']], 'limit': 1}
        self.assertEqual(len(self.store.query(query)['paths']), 1)

    def test_unsupported_quote_and_unknown_relation_entity_are_rejected(self):
        self.seed['relations'][0]['anchor'] = 'An invented quote'
        with self.assertRaisesRegex(ValueError, 'Unsupported'):
            self.load()
        self.seed['relations'][0]['object'] = 'unsupported'
        with self.assertRaisesRegex(ValueError, 'Invalid reviewed relation'):
            self.load()

    def test_changed_document_cannot_load_stale_relation_sources(self):
        self.doc.write_text('A different version', encoding='utf8')
        with self.assertRaisesRegex(ValueError, 'pinned document'):
            self.load()

    def test_planner_can_choose_graph_as_first_action_but_only_when_enabled(self):
        model = Mock()
        model.chat.return_value = {'content': json.dumps({'action': 'search_graph', **self.query})}
        with self.assertRaises(ValueError):
            plan_turn(model, 'What is the foil limitation?', [], 5)
        plan = plan_turn(model, 'What is the foil limitation?', [], 5,
                         graph_catalog=self.store.catalog)
        tool = plan['tool_calls'][0]['function']
        self.assertEqual(tool['name'], 'search_graph')
        router = PageTools(Mock(backend=None), graph=self.store)
        self.assertIsNone(router.execute(tool['name'], tool['arguments'])['error'])
        self.assertEqual(router.execute('search_graph', {'filename': 'secret'})['error'],
                         'invalid_graph_arguments')

    def test_duplicate_graph_miss_stops_without_answering_or_claiming_absence(self):
        planner, reviewer, answerer = Mock(metrics=[]), Mock(metrics=[]), Mock(metrics=[])
        planner.chat.return_value = {'content': json.dumps({
            'action': 'search_graph', 'entity': 'recipe', 'paths': [['avoid']]})}
        reviewer.chat.side_effect = [
            {'content': json.dumps({'items': [{'item': 'constraint', 'evidence_need': 'text'}]})},
            {'content': json.dumps({
                'requirements': [{'requirement_id': 'R1', 'item': 'constraint', 'state': 'missing',
                                  'evidence_ids': [], 'quotes': []}],
                'sufficient': False, 'ambiguities': [], 'conflicts': [],
                'suggested_action': {'tool': 'search_documents', 'reason': 'Check original text'},
            })},
        ]
        result = run_reliable('What is the limit?', PageTools(Mock(backend=None), graph=self.store),
                              planner, reviewer, answerer, 4, 4, 6000, 5)
        self.assertEqual([step['error'] for step in result['trace']],
                         ['no_graph_result', 'duplicate_call'])
        self.assertEqual(result['status'], 'insufficient_evidence')
        self.assertEqual(result['stop_reason'], 'no_new_evidence')
        answerer.chat.assert_not_called()
