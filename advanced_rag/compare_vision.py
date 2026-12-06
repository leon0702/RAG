"""Serial paired evaluation. No gold information enters the runtime."""
import argparse
import json
from pathlib import Path

from .ask import Runtime, runtime_arguments


def evidence_summary(result):
    cited = set(result['citations'])
    vision = result['inference']['vision']
    inspected = [event['pdf_page'] for event in vision if event.get('pixels_sent')]
    return {
        'inspected_pages': inspected,
        'observation_pages': [event['pdf_page'] for event in vision if event.get('status') == 'observed'],
        'cited_visual_pages': [chunk['page_image']['pdf_page'] for chunk in result['evidence']
                               if chunk['kind'] == 'visual_observation' and chunk['id'] in cited],
        'tool_errors': [entry['error'] for entry in result['trace'] if entry.get('error')],
        'observed_tokens': {
            key: sum(usage.get(key) or 0 for group in result['inference'].values() for usage in group)
            for key in ('prompt_eval_count', 'eval_count')},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('document', type=Path)
    parser.add_argument('--split', choices=['dev', 'holdout', 'all'], default='all')
    parser.add_argument('--cases', type=Path,
                        default=Path(__file__).parent / 'examples/nb-h3203-m2.json')
    parser.add_argument('--output', type=Path, required=True)
    runtime_arguments(parser)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output already exists')
    if not args.page_manifest:
        parser.error('--page-manifest is required for manual comparison')
    runtime = Runtime(args, [args.document])
    cases = json.loads(args.cases.read_text(encoding='utf8'))
    with args.output.open('x', encoding='utf8') as stream:
        for i, case in enumerate(c for c in cases if args.split in ('all', c['split'])):
            for enabled in ((False, True) if i % 2 == 0 else (True, False)):
                mode = 'vision' if enabled else 'text'
                if enabled and not args.vision_model:
                    row = {'status': 'not_run', 'reason': 'no_selected_vision_model'}
                else:
                    result = runtime.run(case['question'], 'agent_m2', use_vision=enabled)
                    details = evidence_summary(result)
                    row = {**details, 'status': result['status'], 'result': result,
                           'inspected_expected_page': bool(
                               set(details['inspected_pages']).intersection(case['pages'])),
                           'unnecessary_image_calls': (result['stats']['image_tool_calls']
                                                       if case['kind'] == 'text' else None)}
                print(case['id'], mode, row['status'], flush=True)
                stream.write(json.dumps({'case': case, 'mode': mode, **row}, ensure_ascii=False) + '\n')
                stream.flush()


if __name__ == '__main__':
    main()
