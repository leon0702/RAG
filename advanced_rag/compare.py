"""Paired comparison with explicit gold evidence and fields for human review."""
import argparse
import json
from pathlib import Path
from statistics import mean

from .ask import Runtime, runtime_arguments


def gold_ids(case, chunks):
    found = set()
    for document, excerpt in case['gold']:
        matches = [c.id for c in chunks
                   if Path(c.source).name == document and excerpt in c.text]
        if len(matches) != 1:
            raise ValueError(f"{case['id']}: expected one gold match for {document}: {excerpt}")
        found.add(matches[0])
    return found


def evaluate(run, case, gold, review):
    evidence = {chunk['id'] for chunk in run['evidence']}
    return {
        'case_id': case['id'], 'mode': run['configuration']['mode'],
        'expected_status': case['expected_status'],
        'status_matches': run['status'] == case['expected_status'],
        'reference': case['reference'], 'gold_ids': sorted(gold),
        'evidence_recall': len(evidence & gold) / len(gold) if gold else None,
        'all_gold_seen': gold <= evidence if gold else None,
        'citation_gold_coverage': len(set(run['citations']) & gold) / len(gold) if gold else None,
        'human_review': {key: review.get(key) for key in (
            'answer_correct', 'citations_support_claims', 'appropriate_abstention', 'notes')},
        'run': run,
    }


def summary(rows):
    report = {}
    for mode in ('baseline', 'agent'):
        selected = [r for r in rows if r['mode'] == mode]
        fields = {key: [r[key] for r in selected]
                  for key in ('status_matches', 'evidence_recall', 'all_gold_seen',
                              'citation_gold_coverage')}
        for key in ('answer_correct', 'citations_support_claims', 'appropriate_abstention'):
            fields[key] = [r['human_review'][key] for r in selected]
        for key in ('seconds', 'tool_calls', 'model_calls', 'checker_calls', 'tool_result_characters'):
            fields[key] = [r['run']['stats'][key] for r in selected]
        report[mode] = {}
        for key, values in fields.items():
            measured = [v for v in values if v is not None]
            report[mode][key] = {'mean': mean(measured) if measured else None,
                                 'measured': len(measured), 'total': len(values)}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases', type=Path, default=Path(__file__).parent / 'examples/m1-cases.json')
    parser.add_argument('--case', action='append', default=[])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--review', type=Path, help='Attach human labels to existing comparison')
    parser.add_argument('--existing', type=Path, help='Existing comparison JSON to review')
    runtime_arguments(parser)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output already exists')
    if bool(args.review) != bool(args.existing):
        parser.error('--review and --existing must be provided together')
    if args.existing:
        reviews = json.loads(args.review.read_text(encoding='utf-8'))
        rows = json.loads(args.existing.read_text(encoding='utf-8'))['cases']
        for row in rows:
            review = reviews.get(row['case_id'], {}).get(row['mode'], {})
            for key in ('answer_correct', 'citations_support_claims', 'appropriate_abstention'):
                if review.get(key) is not None and type(review[key]) is not bool:
                    parser.error(f'{key} review must be boolean or null')
            row['human_review'].update(review)
    else:
        cases = json.loads(args.cases.read_text(encoding='utf-8'))
        selected = [case for case in cases if not args.case or case['id'] in args.case]
        if not selected or set(args.case) - {case['id'] for case in selected}:
            parser.error('Unknown case or empty suite')
        rows, runtimes = [], {}
        for index, case in enumerate(selected):
            paths = tuple(args.cases.parent / path for path in case['documents'])
            if paths not in runtimes:
                runtimes[paths] = Runtime(args, paths)
            runtime = runtimes[paths]
            gold = gold_ids(case, runtime.chunks)
            # Alternate order to reduce warm-start bias. Record per-call load timings.
            modes = ('baseline', 'agent') if index % 2 == 0 else ('agent', 'baseline')
            for mode in modes:
                run = runtime.run(case['question'], mode, initial_k=case.get('agent_initial_k'))
                rows.append(evaluate(run, case, gold, {}))
                print(case['id'], mode, run['status'], run['stop_reason'], flush=True)
                if run['status'] == 'execution_error':
                    print(run['trace'][-1:] or run['evidence_checks'][-1:], flush=True)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump({'summary': summary(rows), 'cases': rows}, stream, ensure_ascii=False, indent=2)


if __name__ == '__main__':
    main()
