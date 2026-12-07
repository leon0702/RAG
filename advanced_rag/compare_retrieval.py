"""Retrieval-only width, heading and offline BGE comparisons for the lab."""
import argparse
import json
from pathlib import Path
from time import perf_counter

from .ask import Runtime, runtime_arguments
from .non_agent import CANDIDATE_WIDTHS, assemble_retrieval, candidate_pool, structured_chunks
from .page_assets import PageAssets
from .session_cli import MODULE, profile_defaults


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    runtime_arguments(parser)
    parser.set_defaults(**(profile_defaults() | dict(no_checker=True, graph_records=None, vision_model=None)))
    parser.add_argument('phase', choices=('width', 'heading', 'bge'))
    parser.add_argument('--candidate-width', type=int, choices=CANDIDATE_WIDTHS, default=20)
    parser.add_argument('--heading-priority', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.lexical_only or args.baseline_k != 5:
        parser.error('This comparison uses Hybrid and final top 5')
    if bool(args.reranker_path) != (args.phase == 'bge'):
        parser.error('Only the BGE phase requires a local --reranker-path')

    data = MODULE / 'examples'
    fixture = json.loads((data / 'nb-h3203-retrieval-audit.json').read_text(encoding='utf8'))
    original = json.loads((data / fixture['base']).read_text(encoding='utf8'))
    questions = [(c['id'], c['question']) for c in original if c['id'] in fixture['base_ids']]
    questions += [(c['id'], c['question']) for c in fixture['cases']]
    with args.output.open('x', encoding='utf8') as stream:
        assets = PageAssets(args.page_manifest)
        runtime = Runtime(args, [assets.markdown], structured_chunks)
        for case_id, question in questions:
            widths = CANDIDATE_WIDTHS if args.phase == 'width' else (args.candidate_width,)
            for width in widths:
                start = perf_counter()
                candidates, stages = candidate_pool(runtime, question, 'hybrid', width)
                elapsed = perf_counter() - start
                settings = {
                    'width': [(args.heading_priority, None)],
                    'heading': [(False, None), (True, None)],
                    'bge': [(args.heading_priority, None), (args.heading_priority, runtime.tools.reranker)],
                }[args.phase]
                for heading, reranker in settings:
                    try:
                        result = assemble_retrieval(runtime, question, 'hybrid', False, 5,
                                                    args.context_chars, 6500, candidates, heading,
                                                    reranker, elapsed, stages=stages)
                    except (OSError, RuntimeError, ValueError) as exc:
                        result = {'status': 'retrieval_error', 'error': str(exc),
                                  'candidate_ids': [c.id for c in candidates], 'stages': stages}
                    row = {'case': case_id, 'phase': args.phase, 'width': width,
                           'heading_enabled': heading, 'bge_requested': reranker is not None, **result}
                    stream.write(json.dumps(row, ensure_ascii=False) + '\n')
                    stream.flush()
                    print(case_id, width, heading, reranker is not None, result['status'], flush=True)


if __name__ == '__main__':
    main()
