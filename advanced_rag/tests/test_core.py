import tempfile
from pathlib import Path
import unittest
from advanced_rag.core import (parse_markdown, expand_context, embed_cached,
                               bm25, cosine_rank, rrf, retrieval_metrics)


class FakeBackend:
    fingerprint = 'fake:v1:char-tokenizer:normalized'
    max_tokens = 1000
    count_tokens = staticmethod(len)

    def __init__(self):
        self.calls = 0
        self.fail_at = None

    def encode_documents(self, texts):
        self.calls += 1
        if self.calls == self.fail_at:
            raise RuntimeError('interrupted')
        return [[float(len(t)), 1.] for t in texts]


class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name)/'manual.md'
        self.path.write_text('# 1 Pump\n\nAX-17 此設備參見第 2.1 節。\n\n'
            '![diagram](pump.png)\n\n## 2.1 Limits\n\n'
            '| Parameter | Value |\n| --- | --- |\n| Pressure | 8 bar |\n\n'
            'Stop before maintenance.\n', encoding='utf-8')
        self.chunks = parse_markdown(self.path, max_tokens=500)
        self.backend = FakeBackend()
        self.cache = str(Path(self.tmp.name)/'cache.sqlite')

    def test_structure_and_reference(self):
        hit = self.chunks[0]
        self.assertEqual(hit.references, ['2.1'])
        result = expand_context([hit], self.chunks)
        self.assertTrue(any(c['kind'] == 'table' for c in result['chunks']))
        image = next(c for c in self.chunks if c.kind == 'image')
        self.assertIn('image_not_interpreted', image.warnings[0])
        self.assertEqual(hit.line_start, 3)

    def test_no_cross_document_expansion(self):
        other = Path(self.tmp.name)/'other.md'
        other.write_text('## 2.1 Limits\n\nUnrelated secret', encoding='utf-8')
        result = expand_context([self.chunks[0]], self.chunks+parse_markdown(other))
        self.assertFalse(any(c['source'] == str(other) for c in result['chunks']))

    def test_budget_and_atomic_table(self):
        chunks = parse_markdown(self.path, max_tokens=110 + len(str(self.path)))
        for c in chunks:
            if c.kind == 'text':
                self.assertLessEqual(len(c.index_text), 110 + len(str(self.path)))
        table = next(c for c in self.chunks if c.kind == 'table')
        result = expand_context([table], self.chunks, max_chars=1)
        self.assertEqual(result['chunks'], [])
        self.assertIn(table.id, result['skipped_budget'])

    def test_cache_resume_after_failure(self):
        self.backend.fail_at = 2
        with self.assertRaises(RuntimeError):
            embed_cached(self.chunks, self.backend, self.cache, batch_size=1)
        self.backend.fail_at = None
        vectors, stats = embed_cached(self.chunks, self.backend, self.cache, batch_size=1)
        self.assertEqual(len(vectors), len(self.chunks))
        self.assertEqual(stats['cache_hits'], 1)
        _, stats = embed_cached(self.chunks, self.backend, self.cache)
        self.assertEqual(stats['new_unique_embeddings'], 0)

    def test_cache_model_invalidation(self):
        embed_cached(self.chunks, self.backend, self.cache)
        self.backend.fingerprint = 'different-model:v2'
        _, stats = embed_cached(self.chunks, self.backend, self.cache)
        self.assertEqual(stats['cache_hits'], 0)

    def test_no_silent_truncation(self):
        self.backend.max_tokens = 10
        with self.assertRaisesRegex(ValueError, 'no truncation'):
            embed_cached(self.chunks, self.backend, self.cache)

    def test_invalid_vector_not_committed(self):
        self.backend.encode_documents = lambda texts: [[float('nan')] for t in texts]
        with self.assertRaisesRegex(ValueError, 'Invalid embedding'):
            embed_cached(self.chunks, self.backend, self.cache)

    def test_token_batch_budget(self):
        _, stats = embed_cached(self.chunks, self.backend, self.cache, batch_tokens=250)
        self.assertGreater(stats['batches'], 1)

    def test_sparse_dense_rrf_and_metrics(self):
        ranks = bm25('此設備 AX-17', self.chunks)
        self.assertEqual(ranks[0][0], 0)
        dense = cosine_rank([1,0], [[0,1],[1,0]])
        self.assertEqual(dense[0][0], 1)
        self.assertEqual(rrf([(0,1)], [(0,.2),(1,.9)])[0], 0)
        self.assertEqual(retrieval_metrics(['a','a','b'], ['a','b'], 2)['recall_at_k'], 1)

    def test_reference_trailing_punctuation(self):
        self.path.write_text('# 1 Intro\n\nSee section 2.1.\n', encoding='utf-8')
        self.assertEqual(parse_markdown(self.path)[0].references, ['2.1'])

    def test_long_paragraph_preserves_all_text(self):
        text = 'pump cooling water ' * 100
        self.path.write_text('# Pump\n\n' + text, encoding='utf-8')
        chunks = parse_markdown(self.path, max_tokens=120 + len(str(self.path)))
        self.assertEqual(''.join(c.text for c in chunks), text)
        self.assertTrue(all(len(c.index_text) <= 120 + len(str(self.path)) for c in chunks))

    def test_missing_headings_do_not_expand_entire_file(self):
        self.path.write_text('first paragraph\n\nsecond paragraph', encoding='utf-8')
        chunks = parse_markdown(self.path)
        result = expand_context([chunks[1]], chunks)
        self.assertEqual(len(result['chunks']), 1)

    def test_empty_document(self):
        self.path.write_text('', encoding='utf-8')
        self.assertEqual(parse_markdown(self.path), [])
        self.assertEqual(bm25('query', []), [])


if __name__ == '__main__':
    unittest.main()
