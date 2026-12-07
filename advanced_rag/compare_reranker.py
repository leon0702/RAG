"""Run the fixed-pool, seven-question local lab ranking comparison."""
import argparse
import json
from pathlib import Path
from time import perf_counter

from .ask import Runtime, runtime_arguments
from .non_agent import CANDIDATE_WIDTH, assemble_retrieval, direct, structured_chunks
from .page_assets import PageAssets
from .session_cli import MODULE, profile_defaults


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    runtime_arguments(parser)
    parser.set_defaults(**(profile_defaults() | dict(no_checker=True, graph_records=None, vision_model=None)))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--retrieve-only', action='store_true')
    args = parser.parse_args()
    if not args.reranker_path:
        parser.error('--reranker-path must name a local CrossEncoder snapshot')
    if args.lexical_only or args.baseline_k != 5:
        parser.error('This comparison uses Hybrid with top 5')
    cases = json.loads((MODULE / 'examples/nb-h3203-local-lab-regression.json').read_text(encoding='utf8'))
    ids = {'model', 'capacity', 'timer', 'wash', 'pizza', 'oil', 'temperature'}
    with args.output.open('x', encoding='utf8') as stream:
        assets = PageAssets(args.page_manifest)
        runtime = Runtime(args, [assets.markdown], structured_chunks)
        for case in cases:
            if case['id'] not in ids:
                continue
            question = case['question']
            start = perf_counter()
            candidates, _ = runtime.tools.rank(question, CANDIDATE_WIDTH, apply_reranker=False)
            elapsed = perf_counter() - start
            for mode, reranker in (('unranked', None), ('bge', runtime.tools.reranker)):
                row = assemble_retrieval(runtime, question, 'hybrid', False, 5,
                                         args.context_chars, 6500, candidates, True, reranker, elapsed)
                if not args.retrieve_only:
                    start = perf_counter()
                    direct(runtime, row)
                    row['answer_seconds'] = perf_counter() - start
                stream.write(json.dumps({'case': case['id'], 'variant': mode, **row},
                                        ensure_ascii=False) + '\n')
                stream.flush()
                print(case['id'], mode, row['reranking'], row['status'], flush=True)


if __name__ == '__main__':
    main()