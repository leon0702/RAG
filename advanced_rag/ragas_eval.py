"""Optional Ragas 0.4 collections adapter. Invokes an external judge only on request.

Not installed or called by the agent. Run --help without Ragas installed.
"""
import argparse
import asyncio
import importlib.metadata
import json
import math
import os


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


async def evaluate(rows, judge_model, ollama_endpoint=None):
    from openai import AsyncOpenAI
    from ragas.llms import llm_factory
    from ragas.metrics.collections import ContextPrecision, ContextRecall, Faithfulness, FactualCorrectness
    options = {'max_retries': 0, 'timeout': 90}
    judge_digest = None
    provider_version = None
    if ollama_endpoint:
        from .local_models import ollama_json
        models = ollama_json(ollama_endpoint, '/api/tags', 15)['models']
        judge_digest = next((m['digest'] for m in models if m['name'] == judge_model), None)
        if not judge_digest:
            raise ValueError('Judge model must already be installed on Ollama')
        provider_version = ollama_json(ollama_endpoint, '/api/version', 15)['version']
        options.update(base_url=ollama_endpoint.rstrip('/') + '/v1', api_key='ollama')
    async with AsyncOpenAI(**options) as client:
        llm = llm_factory(judge_model, provider='openai', client=client, temperature=0)
        metrics = {'context_precision':ContextPrecision(llm=llm),
                   'context_recall':ContextRecall(llm=llm),
                   'faithfulness':Faithfulness(llm=llm),
                   'factual_correctness':FactualCorrectness(llm=llm)}
        results = []
        for row in rows:
            scores, errors = {}, {}
            for name, metric in metrics.items():
                try:
                    scores.update(await score_row(row, {name: metric}))
                except Exception as exc:
                    scores[name] = None
                    errors[name] = type(exc).__name__
            results.append({'user_input':row.get('user_input'), 'scores':scores,
                'errors':errors,
                'context_scope':row.get('context_scope'),
                'configuration':row.get('configuration',{})})
        return {'judge_model':judge_model, 'judge_digest':judge_digest,
                'ollama_version':provider_version, 'temperature': 0,
                'ragas_version':importlib.metadata.version('ragas'),
                'openai_version':importlib.metadata.version('openai'),
                'results':results,
                'warning':'LLM judge scores require human calibration; not benchmark truth'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('input', help='Reviewed evaluation JSONL')
    p.add_argument('--judge-model',required=True)
    judge = p.add_mutually_exclusive_group(required=True)
    judge.add_argument('--ollama-endpoint', nargs='?', const=os.environ.get(
        'OLLAMA_HOST', 'http://localhost:11434'), help='Use the installed Ollama judge via /v1')
    judge.add_argument('--allow-external-judge',action='store_true',
                   help='Acknowledge document/answer data is sent to the configured OpenAI-compatible provider; may incur cost')
    p.add_argument('--output',required=True)
    a = p.parse_args()
    endpoint = a.ollama_endpoint
    if endpoint and '://' not in endpoint:
        endpoint = 'http://' + endpoint
    with open(a.input,encoding='utf-8') as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if not rows:
        p.error('Empty evaluation dataset')
    with open(a.output,'x',encoding='utf-8') as f:
        result = asyncio.run(evaluate(rows, a.judge_model, endpoint))
        f.write(json.dumps(result,ensure_ascii=False,indent=2)+'\n')


if __name__ == '__main__':
    main()
