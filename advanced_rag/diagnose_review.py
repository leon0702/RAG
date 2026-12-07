"""Replay a saved arrow trace and counterexamples, without search or vision calls."""
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path

from .diagnose_checker import LoggedChat
from .local_models import ollama_json
from .reliability import assess, check_review


def replay(endpoint, path, output, timeout):
    run = json.loads(path.read_text(encoding='utf8'))
    evidence = {row['id']: row for row in run['evidence']}
    ordered_ids = list(dict.fromkeys(key for event in run['trace']
                                    for key in event.get('evidence_ids', [])))
    if set(ordered_ids) != set(evidence):
        raise ValueError('Trace does not uniquely identify the delivered evidence')
    aliases = {key: f'E{i}' for i, key in enumerate(ordered_ids, 1)}
    visual_id = next(key for key in ordered_ids if evidence[key]['kind'] == 'visual_observation')
    requirements = run['requirements']
    question = run['user_input']
    version = run['evidence_version']
    models = ollama_json(endpoint, '/api/tags', timeout)['models']
    digest = next(row['digest'] for row in models if row['name'] == 'qwen3:4b')
    provider = ollama_json(endpoint, '/api/version', timeout)['version']
    base = {'evidence_version': version, 'question': question, 'aliases': aliases,
            'requirements': requirements, 'model': 'qwen3:4b', 'model_digest': digest,
            'ollama_version': provider}

    def serialize(stream, case, supplied, **data):
        stream.write(json.dumps({**base, 'case': case, 'evidence': supplied, **data},
                                ensure_ascii=False) + '\n')
        stream.flush()

    with output.open('x', encoding='utf8') as stream:
        for case in ('historical_observation', 'unrelated_observation'):
            supplied = deepcopy(evidence)
            if case == 'unrelated_observation':
                supplied[visual_id]['text'] = '圖中有一個圓形旋鈕。'
            model = LoggedChat('qwen3:4b', endpoint, timeout, 8192)
            try:
                checked = assess(model, question, supplied, aliases, requirements, True)
                data = {'checked': checked, 'status': 'accepted' if checked['sufficient'] else 'blocked'}
            except (ValueError, KeyError, TypeError, AttributeError, OSError) as exc:
                data = {'status': 'review_error', 'error': f'{type(exc).__name__}: {exc}'}
            serialize(stream, case, supplied, **data, model_calls=model.calls, usage=model.metrics)
            print(case, data['status'], flush=True)

        for case in ('unknown_alias', 'nonexistent_quote', 'explicit_uncertainty'):
            supplied = deepcopy(evidence)
            requirement = requirements[0]
            alias = 'E999' if case == 'unknown_alias' else aliases[visual_id]
            quote = '這個摘錄在觀察中不存在' if case == 'nonexistent_quote' else evidence[visual_id]['text']
            if case == 'explicit_uncertainty':
                supplied[visual_id]['uncertain'] = ['箭頭方向無法確認']
            synthetic = {'requirements': [{'requirement_id': requirement['requirement_id'],
                                          'item': requirement['item'], 'state': 'supported',
                                          'evidence_ids': [alias], 'quotes': [quote]}],
                         'sufficient': True, 'ambiguities': [], 'conflicts': [],
                         'suggested_action': {'tool': 'stop', 'reason': 'Synthetic validator input'}}
            checked = check_review(synthetic, supplied, aliases, requirements)
            serialize(stream, case, supplied, synthetic_checker_output=synthetic,
                      checked=checked, status='accepted' if checked['sufficient'] else 'blocked')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('saved_run', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--endpoint', default=os.environ.get('OLLAMA_HOST', 'http://localhost:11434'))
    parser.add_argument('--timeout', type=float, default=30)
    args = parser.parse_args()
    endpoint = args.endpoint if '://' in args.endpoint else 'http://' + args.endpoint
    replay(endpoint, args.saved_run, args.output, args.timeout)
