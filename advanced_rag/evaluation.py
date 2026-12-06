"""Export an actual run + human reference for Ragas, without running a judge."""
import argparse
import json
from .core import retrieval_metrics


def evaluation_row(run, reference, relevant_ids=None):
    if run.get('status') != 'answered':
        raise ValueError('Only answered runs use answer-quality metrics; evaluate abstentions separately')
    if not isinstance(reference,str) or not reference.strip():
        raise ValueError('Provide a human-reviewed reference')
    evidence = run.get('evidence', [])
    if not evidence:
        raise ValueError('No evidence available')
    return {'user_input':run['user_input'], 'response':run['response'],
        'reference':reference, 'retrieved_contexts':[c['index_text'] for c in evidence],
        'retrieved_context_ids':[c['id'] for c in evidence],
        'reference_context_ids':relevant_ids or [],
        'configuration':run.get('configuration',{}),
        'context_scope':'all tool-returned evidence, first-seen order; not a single retrieval ranking'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run')
    p.add_argument('--reference', required=True)
    p.add_argument('--gold-id', action='append', default=[])
    p.add_argument('--output', required=True)
    a = p.parse_args()
    with open(a.run, encoding='utf-8') as f:
        run = json.load(f)
    row = evaluation_row(run,a.reference,a.gold_id)
    if a.gold_id:
        row['evidence_coverage'] = retrieval_metrics(row['retrieved_context_ids'], a.gold_id,
                                                    len(row['retrieved_context_ids']))['recall_at_k']
    with open(a.output,'x',encoding='utf-8') as f:
        f.write(json.dumps(row,ensure_ascii=False)+'\n')
    print(a.output)


if __name__ == '__main__':
    main()
