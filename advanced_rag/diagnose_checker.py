"""Compare direct and ledger-gated answers given identical human-selected evidence."""
import argparse
import json
from pathlib import Path
import time

from .agent import FINAL_SCHEMA, OllamaChat, answer_messages, parse_final
from .ask import runtime_arguments
from .core import parse_markdown
from .local_models import ollama_json
from .reliability import assess, requirements_for

QUESTIONS = ('規格表標示的容積是多少？', '規格表的定時器支援幾分鐘以及哪種連續模式？')


class LoggedChat(OllamaChat):
    def __init__(self, *args):
        super().__init__(*args)
        self.calls = []

    def chat(self, messages, tools, response_format=None):
        entry = {'messages': messages, 'format': response_format}
        self.calls.append(entry)
        try:
            reply = super().chat(messages, tools, response_format)
            entry['reply'] = reply
            return reply
        except (ValueError, OSError) as exc:
            entry['error'] = f'{type(exc).__name__}: {exc}'
            raise


def examine(question, model, evidence, aliases, gated):
    started = time.perf_counter()
    record = {'question': question, 'mode': 'gated' if gated else 'direct',
              'evidence_supplied': list(evidence.values())}
    try:
        assessment = []
        if gated:
            record['requirements'] = requirements_for(model, question)
            check = assess(model, question, evidence, aliases, record['requirements'])
            record['checklist'] = check
            assessment = [check]
        if gated and not check['sufficient']:
            record['status'] = 'checker_blocked'
        else:
            reply = model.chat(answer_messages(question, evidence, aliases, assessment), [],
                               response_format=FINAL_SCHEMA)
            record['status'], record['answer'], record['citations'] = parse_final(reply, evidence, aliases)
    except (ValueError, TypeError, KeyError, AttributeError, OSError) as exc:
        record.update(status='invalid_or_failed_output', error=f'{type(exc).__name__}: {exc}')
    record.update(seconds=time.perf_counter()-started, calls=model.calls, usage=model.metrics)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('document', type=Path)
    parser.add_argument('output', type=Path)
    runtime_arguments(parser)
    args = parser.parse_args()
    model = args.chat_model
    models = ollama_json(args.endpoint, '/api/tags', args.timeout)['models']
    digest = next(m['digest'] for m in models if m['name'] == model)
    version = ollama_json(args.endpoint, '/api/version', args.timeout)['version']
    from dataclasses import asdict
    table = next(chunk for chunk in parse_markdown(args.document)
                 if chunk.kind == 'table' and 'TC21' in chunk.section and
                 '32 L' in chunk.text and 'Stay On' in chunk.text)
    evidence = {table.id: asdict(table)}
    aliases = {table.id: 'E1'}
    with args.output.open('x', encoding='utf8') as stream:
        for question in QUESTIONS:
            for gated in (False, True):
                chat = LoggedChat(model, args.endpoint, args.timeout, args.chat_context_tokens)
                result = examine(question, chat, evidence, aliases, gated)
                result.update(model=model, model_digest=digest, ollama_version=version)
                stream.write(json.dumps(result, ensure_ascii=False) + '\n')
                stream.flush()
                print(result['mode'], result['status'], flush=True)


if __name__ == '__main__':
    main()
