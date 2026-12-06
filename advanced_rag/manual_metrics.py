"""Aggregate all manual attempts, separating human judgments and retrieval metrics."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean


def metric(values):
    applicable = [value for value in values if value is not None]
    return {'mean': mean(applicable) if applicable else None,
            'measured': len(applicable), 'total': len(values)}


def aggregate(rows, reviews):
    result = {}
    for split in ('dev', 'holdout', 'all'):
        result[split] = {}
        for mode in ('baseline', 'agent', 'agent_m11'):
            selected = [row for row in rows if row['mode'] == mode
                        and (split == 'all' or row['case']['split'] == split)]
            runs = [row['result'] for row in selected]
            manual = [reviews.get(row['case']['id'], {}).get(mode, {}) for row in selected]
            inference = [call for run in runs for calls in run['inference'].values() for call in calls]
            result[split][mode] = {
                'attempts': len(selected),
                'status': dict(Counter(run['status'] for run in runs)),
                'stop_reasons': dict(Counter(run.get('stop_reason') or 'final_response' for run in runs)),
                'status_matches': metric([row['result']['status'] == row['case']['status']
                                          for row in selected]),
                'evidence_coverage': metric([row['evidence_coverage'] for row in selected]),
                'cited_coverage': metric([row['cited_coverage'] for row in selected]),
                'unmatched_gold_groups': sum(row['unmatched_gold_groups'] for row in selected),
                'human': {key: metric([judgment.get(key) for judgment in manual])
                          for key in ('complete', 'partial', 'citation_support',
                                      'premature_answer', 'appropriate_stop')},
                'tool_calls': metric([run['stats']['tool_calls'] for run in runs]),
                'tool_result_characters': metric([run['stats']['tool_result_characters'] for run in runs]),
                'seconds': metric([run['stats']['seconds'] for run in runs]),
                'additional_tool_turns': sum(max(0, sum(bool(event.get('tool')) for event in run['trace'])-1)
                                             for run in runs),
                'resolved_gap_turns': sum(bool(event.get('resolved')) for run in runs
                                          for event in run['trace'] if event.get('step', 0) > 1),
                'error_events': dict(Counter(
                    e['error'].split(':')[0] for run in runs for e in (
                        run['trace'] + run.get('evidence_checks', [])) if e.get('error'))),
                'prompt_tokens_observed': sum(call.get('prompt_eval_count') or 0 for call in inference),
                'completion_tokens_observed': sum(call.get('eval_count') or 0 for call in inference),
                'inference_calls_with_token_usage': sum(
                    call.get('prompt_eval_count') is not None for call in inference),
            }
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', type=Path, nargs='+')
    parser.add_argument('--review', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for path in args.runs for line in
            path.read_text(encoding='utf8').splitlines() if line]
    reviews = json.loads(args.review.read_text(encoding='utf8')) if args.review else {}
    seen = set()
    for row in rows:
        key = row['case']['id'], row['mode']
        if key in seen:
            parser.error(f'Duplicate run {key}')
        seen.add(key)
    with args.output.open('x', encoding='utf8') as stream:
        json.dump(aggregate(rows, reviews), stream, ensure_ascii=False, indent=2)

