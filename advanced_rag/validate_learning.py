"""Replay the frozen lab questions with real retrieval or manually supplied excerpts."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
from time import perf_counter

from .ask import Runtime, runtime_arguments
from .non_agent import direct, retrieval, structured_chunks
from .page_assets import PageAssets
from .session_cli import MODULE, profile_defaults


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    runtime_arguments(parser)
    parser.set_defaults(**(profile_defaults() | dict(no_checker=True, graph_records=None, vision_model=None)))
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--fixed-evidence', type=Path, help='Manual evidence map for the fixed replay')
    parser.add_argument('--only', action='append', default=[], help='Restrict to a case ID')
    args = parser.parse_args()
    if args.reranker_path or args.lexical_only or args.baseline_k != 5 or args.context_chars != 3000:
        parser.error('Learning validation freezes Hybrid/top 5/3000 chars with BGE off')
    spec = json.loads((MODULE / 'examples/nb-h3203-learning-variants.json').read_text(encoding='utf8'))
    jobs = [((f"{group['id']}-{index}"), group['id'], question)
            for group in spec['groups'] for index, question in enumerate(group['questions'], 1)]
    jobs += [(case['id'], case['id'], case['question']) for case in spec['challenges']]
    fixed = json.loads(args.fixed_evidence.read_text(encoding='utf8')) if args.fixed_evidence else None
    allowed = {c['id'] for c in spec['challenges'] if c.get('fixed_only')}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    assets = PageAssets(args.page_manifest)
    runtime = Runtime(args, [assets.markdown], structured_chunks)
    with args.output.open('x', encoding='utf8') as stream:
        for case, group, question in jobs:
            if args.only and case not in args.only:
                continue
            if fixed is not None:
                variants = [(name, evidence) for name, evidence in fixed.get(group, {}).items()]
            elif case in allowed:
                variants = []
            else:
                variants = [('automatic', None)]
            for mode, evidence in variants:
                started = perf_counter()
                try:
                    if evidence is None:
                        row = retrieval(runtime, question, 'hybrid', False, 5, 3000, 6500,
                                        heading_priority=True, candidate_width=40)
                    else:
                        row = {'question': question, 'status': 'ready', 'evidence': deepcopy(evidence),
                               'manual_evidence': True}
                    answer_started = perf_counter()
                    direct(runtime, row)
                    row['answer_seconds'] = perf_counter() - answer_started
                except (OSError, ValueError, RuntimeError) as exc:
                    row = {'question': question, 'status': 'execution_error', 'error': str(exc)}
                row.update(case=case, evidence_mode=mode, elapsed_seconds=perf_counter() - started)
                stream.write(json.dumps(row, ensure_ascii=False) + '\n')
                stream.flush()
                print(case, mode, row['status'], flush=True)


if __name__ == '__main__':
    main()
