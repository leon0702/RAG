"""Three-way comparison on a prepared manual; append every attempt to JSONL."""
import argparse
import json
from pathlib import Path

from .ask import Runtime, runtime_arguments

MODES = ('baseline', 'agent', 'agent_m11')


def gold_matches(case, chunks):
    groups = []
    for page, anchor in case['gold']:
        groups.append(sorted(c.id for c in chunks if page in c.section.split() and anchor in c.text))
    return groups


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('document', type=Path)
    parser.add_argument('--cases', type=Path,
                        default=Path(__file__).parent / 'examples/nb-h3203-m11.json')
    parser.add_argument('--split', choices=['dev', 'holdout', 'all'], default='all')
    parser.add_argument('--case', action='append')
    parser.add_argument('--output', type=Path, required=True)
    runtime_arguments(parser)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Cannot overwrite an existing run')
    cases = [c for c in json.loads(args.cases.read_text(encoding='utf8'))
             if args.split in {'all', c['split']} and
             (not args.case or c['id'] in args.case)]
    if not cases:
        parser.error('No selected cases')
    runtime = Runtime(args, [args.document])
    with args.output.open('x', encoding='utf8') as stream:
        for idx, case in enumerate(cases):
            gold = gold_matches(case, runtime.chunks)
            for mode in MODES[idx % 3:] + MODES[:idx % 3]:
                result = runtime.run(case['question'], mode)
                evidence = {chunk['id'] for chunk in result['evidence']}
                cites = set(result['citations'])
                row = {'case': case, 'mode': mode, 'result': result, 'gold_groups': gold,
                       'unmatched_gold_groups': sum(not group for group in gold),
                       'evidence_coverage': sum(bool(evidence.intersection(group)) for group in gold)
                       / len(gold) if gold else None,
                       'cited_coverage': sum(bool(cites.intersection(group)) for group in gold)
                       / len(gold) if gold else None}
                print(case['id'], mode, result['status'], flush=True)
                stream.write(json.dumps(row, ensure_ascii=False) + '\n')
                stream.flush()


if __name__ == '__main__':
    run()
