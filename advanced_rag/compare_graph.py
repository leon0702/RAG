"""Retrieval-only A/B/C on one pinned manual. The plans and gold are offline."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import time

from .ask import Runtime, runtime_arguments
from .graph_store import PAGE, RelationStore


def expected_units(store, chunks, gold):
    units = []
    for item in gold:
        if isinstance(item, str):
            units.append(store.relations[item]['sources'])
        else:
            page, quote = item
            matches = [c for c in chunks if (PAGE.search(c.section) and
                        PAGE.search(c.section)[1] == page and quote in c.text)]
            if len(matches) != 1:
                raise ValueError(f'Cannot unambiguously locate gold: {page}: {quote}')
            units.append([{'chunk_id': matches[0].id, 'quote': quote}])
    return units


def score(result, units):
    evidence = {chunk['id']: chunk for chunk in result['chunks']}
    def present(source):
        return (source['chunk_id'] in evidence and
                source['quote'] in evidence[source['chunk_id']]['text'])
    matched = [all(present(source) for source in unit) for unit in units]
    return {
        'required_units': len(units),
        'covered_units': sum(matched),
        'coverage': sum(matched) / len(units) if units else None,
        'complete_evidence': all(matched) if units else None,
        'source_characters': sum(len(row['text']) for row in evidence.values()),
        'gold_evidence_chunks': sorted({source['chunk_id'] for unit in units for source in unit}),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('document', type=Path)
    parser.add_argument('records', type=Path)
    parser.add_argument('cases', type=Path)
    parser.add_argument('output', type=Path)
    runtime_arguments(parser)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a new output path')
    runtime = Runtime(args, [args.document])
    started = time.perf_counter()
    store = RelationStore(args.records, args.document, runtime.chunks)
    load_seconds = time.perf_counter() - started
    started = time.perf_counter()
    db = store.build_flat()
    flat_seconds = time.perf_counter() - started
    cases = json.loads(args.cases.read_text(encoding='utf8'))
    config = {'text': runtime.configuration, 'text_setup_seconds': runtime.setup_seconds,
              'embedding_stats': runtime.embedding_stats, 'text_k': args.baseline_k,
              'relations': len(store.relations), 'graph_load_seconds': load_seconds,
              'flat_index_seconds_after_load': flat_seconds}
    with closing(db), args.output.open('x', encoding='utf8') as stream:
        for case in cases:
            units = expected_units(store, runtime.chunks, case['gold'])
            plan = case['structured_query']
            for mode in ('text', 'flat', 'graph'):
                started = time.perf_counter()
                if mode == 'text':
                    result = runtime.tools.execute('search_documents', {
                        'query': case['question'], 'k': args.baseline_k})
                elif plan is None:
                    result = {'chunks': [], 'paths': [], 'error': 'outside_curated_scope'}
                else:
                    result = store.query(plan, flat=db if mode == 'flat' else None)
                elapsed = time.perf_counter()-started
                row = {'case': case, 'mode': mode, 'query_seconds': elapsed, **score(result, units),
                       'result': result, 'configuration': config}
                stream.write(json.dumps(row, ensure_ascii=False) + '\n')
                stream.flush()
                print(case['id'], mode, row['coverage'], result.get('error'), flush=True)


if __name__ == '__main__':
    main()
