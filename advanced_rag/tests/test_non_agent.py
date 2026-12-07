import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from advanced_rag.agent import DocumentTools
from advanced_rag.core import parse_markdown
from advanced_rag.evidence_answer import parse_excerpts, question_parts
from advanced_rag.non_agent import (assemble_retrieval, candidate_pool, direct, neighbors, prefer_unique_heading, retrieval,
                                    structured_chunks)


class NonAgentTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / 'test.md'
        self.path.write_text('# TC13 PDF 55 食譜\n\n薄餅\n\n料理方法 1. 烘焗。\n\n'
                             '焗全雞\n\n料理方法 1. 使用烤叉。\n\n'
                             '![TC13](p55.png)\n\n# TC14 PDF 56\n\n其他。\n', encoding='utf8')
        self.chunks = list(structured_chunks(self.path, len, 800))

    def test_recipe_boundaries_and_source(self):
        self.assertEqual(len(self.chunks), 3)
        self.assertIn('薄餅', self.chunks[0].section)
        self.assertNotIn('焗全雞', self.chunks[0].text)
        lines = self.path.read_text(encoding='utf8').splitlines()
        self.assertEqual(self.chunks[0].text, '\n'.join(
            lines[self.chunks[0].line_start - 1:self.chunks[0].line_end]))
        self.assertEqual(neighbors(self.chunks[0], self.chunks), [])

    def test_unresolved_recipe_order_does_not_expand(self):
        self.path.write_text('# TC15 PDF 57 食譜\n\n焗蝦\n\n料理方法 1. 烘焗。\n\n'
                             '烤薯條\n\n材料 蝦\n\n料理方法 1. 炸。\n', encoding='utf8')
        chunks = list(structured_chunks(self.path, len, 800))
        self.assertTrue(all('unresolved_recipe_order' in c.warnings for c in chunks))
        self.assertEqual(neighbors(chunks[0], chunks), [])

    def test_budget_trace_keeps_pre_budget_candidates(self):
        chunks = parse_markdown(self.path)
        runtime = SimpleNamespace(chunks=chunks, tools=DocumentTools(chunks),
                                  assets=SimpleNamespace(link=lambda row: row),
                                  configuration={}, setup_seconds=0, embedding_stats=None)
        row = retrieval(runtime, '薄餅', 'bm25', True, 3, 1, 3000)
        self.assertTrue(row['ranked'])
        self.assertTrue(row['expanded'])
        self.assertTrue(row['omitted_by_budget'])
        self.assertFalse(row['evidence'])

    def test_citation_must_have_been_sent(self):
        class FakeChat:
            metrics = [{'done_reason': 'stop'}]

            def chat(self, messages, tools, **kwargs):
                if tools:
                    raise AssertionError('A direct answer must not declare tools')
                return {'content': json.dumps({'q1': [{'citation': 'E999', 'quote': '烘焗'}]})}

        chunk = self.chunks[0]
        runtime = SimpleNamespace(chat=lambda _: FakeChat(), args=SimpleNamespace(chat_model='fake'))
        row = {'question': '薄餅？', 'evidence': {chunk.id: vars(chunk)}}
        direct(runtime, row)
        self.assertEqual(row['status'], 'invalid_model_output')
        self.assertEqual(row['semantic_review'], 'not_run')
        self.assertIn('E999', row['raw_reply']['content'])


    def test_only_unique_exact_heading_can_promote_a_ranked_chunk(self):
        self.path.write_text('# manual PDF 1 型號\n\nModel No. example\n\n'
                             '# manual PDF 2 注意事項\n\n第一段\n\n第二段\n',
                             encoding='utf8')
        corpus = parse_markdown(self.path)
        ranked = [corpus[1], corpus[2], corpus[0]]
        ordered, match = prefer_unique_heading('手冊的型號是什麼？', ranked, corpus)
        self.assertEqual(ordered[0], corpus[0])
        self.assertEqual(match['original_rank'], 3)
        self.assertEqual(prefer_unique_heading('注意事項有什麼？', ranked, corpus),
                         (ranked, None))
        self.assertEqual(prefer_unique_heading('型號是什麼？', ranked[:2], corpus),
                         (ranked[:2], None))


    def test_rerank_keeps_full_trace_and_applies_heading_last(self):
        self.path.write_text('# PDF 1 型號\n\nModel example\n\n'
                             '# PDF 2 規格\n\nCapacity example\n', encoding='utf8')
        candidates = parse_markdown(self.path)
        runtime = SimpleNamespace(chunks=candidates, assets=SimpleNamespace(link=lambda row: row),
                                  configuration={}, setup_seconds=0, embedding_stats=None)
        reranker = SimpleNamespace(score=lambda question, chunks: [0.1, 0.9])
        result = assemble_retrieval(runtime, '型號？', 'hybrid', False, 1, 3000, 6500,
                                    candidates, True, reranker, 0.1)
        first, second = result['ranked']
        self.assertEqual((first['original_rank'], first['rerank_rank'], first['rank']), (1, 2, 1))
        self.assertEqual(second['rerank_score'], 0.9)
        self.assertEqual(list(result['evidence']), [candidates[0].id])


    def test_candidate_width_reaches_both_routes_but_top_k_stays_separate(self):
        self.path.write_text(''.join(f'# Section {i}\n\ncommon e{i}\n\n' for i in range(50)),
                             encoding='utf8')
        chunks = parse_markdown(self.path)
        backend = SimpleNamespace(encode_query=lambda _: [1.0, 1.0])
        tools = DocumentTools(chunks, backend, [[1.0, float(i + 1)] for i in range(50)])
        runtime = SimpleNamespace(chunks=chunks, tools=tools, assets=SimpleNamespace(link=lambda row: row),
                                  configuration={}, setup_seconds=0, embedding_stats=None)
        for width in (20, 40):
            candidates, stages = candidate_pool(runtime, 'common', 'hybrid', width)
            self.assertEqual(len(stages['bm25_ids']), width)
            self.assertEqual(len(stages['dense_ids']), width)
            self.assertEqual(stages['fusion_limit'], width)
            self.assertEqual(len(candidates), width)
            row = retrieval(runtime, 'common', 'hybrid', False, 5, 3000, 6500, candidate_width=width)
            self.assertEqual(len(row['evidence']), 5)
            self.assertEqual(row['candidate_width'], width)
            self.assertEqual(row['reranker_input_count'], 0)
        self.assertEqual(tools.rank('common', 20)[0], candidate_pool(runtime, 'common', 'hybrid', 20)[0])
        with self.assertRaises(ValueError):
            candidate_pool(runtime, 'common', 'hybrid', 81)


    def test_supported_part_is_retained_when_other_question_is_unanswered(self):
        parts = question_parts('配件放哪裡？可以作其他用途嗎？')
        evidence = {'chunk': {'kind': 'text', 'text': '把配件放在第三 層。'}}
        payload = {'q1': [{'citation': 'E1', 'quote': '放在第三層'}], 'q2': []}
        result = parse_excerpts({'content': json.dumps(payload)}, parts, evidence, {'chunk': 'E1'})
        self.assertEqual(result['status'], 'partial_answer')
        self.assertIn('放在第三 層', result['answer'])
        self.assertIn('可以作其他用途嗎？\n無法從提供的原文確認。', result['answer'])
        self.assertEqual(result['citations'], [evidence['chunk']])

    def test_invented_table_label_cannot_be_returned_as_source_quote(self):
        evidence = {'chunk': {'kind': 'table', 'text': '定時器 | 120 分鐘 / Stay On'}}
        payload = {'q1': [{'citation': 'E1', 'quote': '預設時間為120分鐘'}]}
        with self.assertRaisesRegex(ValueError, 'verbatim'):
            parse_excerpts({'content': json.dumps(payload)}, ['規格是什麼？'], evidence, {'chunk': 'E1'})


    def test_explicit_default_request_requires_source_label(self):
        text = '時間 120 分鐘。預設溫度 160 度。'
        evidence = {'chunk': {'kind': 'text', 'text': text}}
        aliases = {'chunk': 'E1'}
        question = ['120 分鐘是預設時間嗎？']
        payload = {'q1': [{'citation': 'E1', 'quote': '時間 120 分鐘'}]}
        value = parse_excerpts({'content': json.dumps(payload)}, question, evidence, aliases)
        self.assertEqual(value['status'], 'insufficient_evidence')
        self.assertEqual(value['answer_parts'][0]['withheld_reason'], 'default_property_not_explicit')
        self.assertFalse(value['citations'])
        payload['q1'][0]['quote'] = '預設溫度 160 度'
        value = parse_excerpts({'content': json.dumps(payload)}, ['預設溫度？'], evidence, aliases)
        self.assertEqual(value['status'], 'answered')

    def test_question_parts_use_explicit_line_breaks_but_respect_inline_prose(self):
        self.assertEqual(question_parts('列出必要工具\r\n\r\n再說明適用條件'),
                         ['列出必要工具', '再說明適用條件'])
        self.assertEqual(question_parts('先關機，拔插頭後再開始清潔'),
                         ['先關機，拔插頭後再開始清潔'])
        self.assertEqual(question_parts('需要什麼？\n怎樣使用？'), ['需要什麼？', '怎樣使用？'])
        self.assertEqual(len(question_parts('\n'.join(str(i) for i in range(20)))), 8)
