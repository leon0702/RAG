"""Optional Ragas 0.4 collections adapter. Invokes an external judge only on request.

Not installed or called by the agent. Run --help without Ragas installed.
"""
import argparse
import asyncio
import importlib.metadata
import json
import math


async def score_row(row, metrics):
    required = ('user_input','response','reference','retrieved_contexts')
    if any(not row.get(k) for k in required):
        raise ValueError('Missing evaluation fields')
    kwargs = {
        'context_precision': {k:row[k] for k in ('user_input','reference','retrieved_contexts')},
        'context_recall': {k:row[k] for k in ('user_input','reference','retrieved_contexts')},
        'faithfulness': {k:row[k] for k in ('user_input','response','retrieved_contexts')},
        'factual_correctness': {k:row[k] for k in ('response','reference')},
    }
    scores = {}
    for name, metric in metrics.items():
        result = await metric.ascore(**kwargs[name])
        value = float(result.value)
        if not math.isfinite(value):
            raise ValueError(f'{name} returned nonfinite score')
        scores[name] = value
    return scores


async def evaluate(rows, judge_model):
    from openai import AsyncOpenAI
    from ragas.llms import llm_factory
    from ragas.metrics.collections import ContextPrecision, ContextRecall, Faithfulness, FactualCorrectness
    async with AsyncOpenAI() as client:
        llm = llm_factory(judge_model,client=client)
        metrics = {'context_precision':ContextPrecision(llm=llm),
                   'context_recall':ContextRecall(llm=llm),
                   'faithfulness':Faithfulness(llm=llm),
                   'factual_correctness':FactualCorrectness(llm=llm)}
        results = []
        for row in rows:
            scores = await score_row(row,metrics)
            results.append({'user_input':row['user_input'], 'scores':scores,
                'context_scope':row.get('context_scope'),
                'configuration':row.get('configuration',{})})
        return {'judge_model':judge_model, 'ragas_version':importlib.metadata.version('ragas'),
                'results':results,
                'warning':'LLM judge scores require human calibration; not benchmark truth'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('input', help='Reviewed evaluation JSONL')
    p.add_argument('--judge-model',required=True)
    p.add_argument('--allow-external-judge',action='store_true',
                   help='Acknowledge document/answer data is sent to the configured OpenAI-compatible provider; may incur cost')
    p.add_argument('--output',required=True)
    a = p.parse_args()
    if not a.allow_external_judge:
        p.error('Explicit --allow-external-judge required')
    with open(a.input,encoding='utf-8') as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if not rows:
        p.error('Empty evaluation dataset')
    with open(a.output,'x',encoding='utf-8') as f:
        result = asyncio.run(evaluate(rows,a.judge_model))
        f.write(json.dumps(result,ensure_ascii=False,indent=2)+'\n')


if __name__ == '__main__':
    main()
