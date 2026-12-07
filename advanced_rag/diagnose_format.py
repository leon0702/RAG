"""Compare the Ollama format parameter with an identical observation prompt."""
import argparse
import json
import os
from pathlib import Path

from .diagnose_vision import CASES, MODEL, classify, probe
from .local_models import ollama_json
from .page_assets import PageAssets
from .vision import CONTRACT_PROMPT, ImageInspector

CASES_TO_TEST = (
    ('arrow', 54, CASES['arrow'][2], '左'),
    ('dials', 54, CASES['dials'][2], '四顆'),
    ('indeterminate_plug', 50, '只看 TC8 插頭圖的外輪廓，圖片中插腳朝畫面的哪個方向？',
     '無法可靠辨識'),
)


def compare(endpoint, manifest, output, timeout):
    assets = PageAssets(manifest)
    digest = ImageInspector.validate_model(endpoint, MODEL, timeout)
    version = ollama_json(endpoint, '/api/version', timeout)['version']
    with output.open('x', encoding='utf8') as stream:
        for i, (case, page, question, reference) in enumerate(CASES_TO_TEST):
            entry = assets.by_page[page]
            row = {**entry, 'case': case, 'question': question, 'reference': reference,
                   'source_sha256': assets.source_sha256}
            for mode in (('free', 'schema') if i % 2 == 0 else ('schema', 'free')):
                result = probe(endpoint, timeout, assets.root, row, mode, 512, prompt=CONTRACT_PROMPT)
                result.update(model=MODEL, model_digest=digest, ollama_version=version)
                if 'response' in result:
                    result['json_contract_status'] = classify(result['response'], 'schema')[0]
                stream.write(json.dumps(result, ensure_ascii=False) + '\n')
                stream.flush()
                print(case, mode, result.get('json_contract_status', result['status']), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--endpoint', default=os.environ.get('OLLAMA_HOST', 'http://localhost:11434'))
    parser.add_argument('--timeout', type=float, default=60)
    args = parser.parse_args()
    compare(args.endpoint if '://' in args.endpoint else 'http://' + args.endpoint,
            args.manifest, args.output, args.timeout)
