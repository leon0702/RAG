"""Synthetic retrieval smoke benchmark. Not an accuracy/performance claim."""
import json
from pathlib import Path
from .core import parse_markdown, bm25, expand_context, retrieval_metrics


def main():
    path = Path(__file__).parent / 'examples' / 'manual.md'
    chunks = parse_markdown(path)
    cases = [
        ('maximum pressure', lambda c: c.kind == 'table'),
        ('此設備 操作條件', lambda c: c.kind == 'table'),
        ('emergency shutdown', lambda c: 'Press STOP' in c.text),
    ]
    results = []
    for query, gold_predicate in cases:
        gold = [c.id for c in chunks if gold_predicate(c)]
        hits = [chunks[i] for i, _ in bm25(query, chunks, k=1)]
        expanded = expand_context(hits, chunks)
        expanded_ids = [c['id'] for c in expanded['chunks']]
        results.append({'query': query, 'gold_evidence': gold,
            'raw': retrieval_metrics([c.id for c in hits], gold, 1),
            'expanded_evidence_recall': len(set(expanded_ids) & set(gold))/len(gold),
            'expanded_characters': expanded['characters']})
    print(json.dumps({'scope': 'synthetic lexical smoke only', 'k': 1, 'results': results}, indent=2))


if __name__ == '__main__':
    main()
