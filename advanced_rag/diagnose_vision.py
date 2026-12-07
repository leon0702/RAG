"""Controlled, serial NB-H3203 image experiment. References are offline only."""
import argparse
import base64
import json
import os
from pathlib import Path
import re
import subprocess
from threading import Event, Thread
import time
from urllib.error import HTTPError

from .local_models import ollama_json
from .manual_tc import SHA256
from .page_assets import png_dimensions, sha
from .vision import FREE_PROMPT as PROMPT, ImageInspector, OBSERVATION_SCHEMA
# Normalized coordinates on the PDF page. No annotation is drawn onto the image.
CASES = {
    'dials': (54, (.405, .272, .615, .660),
              'TC12 中央直排的圖有幾顆大型圓形旋鈕？不計下方小指示燈。', '四顆'),
    'relative': (50, (.255, .165, .856, .399),
                 'TC8 圖中散熱孔的圓形放大圖在烤箱玻璃門的左邊還是右邊？', '右邊'),
    'arrow': (54, (.150, .150, .370, .241),
              'TC12 插入電源插頭的圖中，粗黑箭頭指向頁面的左邊還是右邊？', '左邊（略向上）'),
}
MAX_BYTES = 4_000_000
MAX_PIXELS = 3_000_000
MODEL = 'qwen2.5vl:3b'


def prepare(pdf, render, output):
    import pymupdf
    if sha(pdf.read_bytes()) != SHA256:
        raise ValueError('Unexpected PDF hash')
    output.mkdir(parents=True, exist_ok=False)
    assets = json.loads((render / 'assets.json').read_text(encoding='utf8'))
    if assets['source_sha256'] != SHA256:
        raise ValueError('Unexpected existing asset version')
    rows = []
    with pymupdf.open(pdf) as document:
        for case, (page, region, question, reference) in CASES.items():
            entry = next(entry for entry in assets['images'] if entry['pdf_page'] == page)
            png = (render / entry['asset']).read_bytes()
            if sha(png) != entry['sha256']:
                raise ValueError('Existing page hash mismatch')
            source = document[page - 1]
            rect = source.rect
            clip = pymupdf.Rect(*(value * (rect.width if i % 2 == 0 else rect.height)
                                  for i, value in enumerate(region)))
            for variant, data, box, zoom in (
                ('current', png, rect, 1.4),
                ('high_page', source.get_pixmap(matrix=pymupdf.Matrix(3, 3)).tobytes('png'),
                 rect, 3),
                ('high_crop', source.get_pixmap(matrix=pymupdf.Matrix(5, 5), clip=clip).tobytes('png'),
                 clip, 5),
            ):
                file = f'{case}-{variant}.png'
                (output / file).write_bytes(data)
                width, height = png_dimensions(data)
                rows.append(dict(case=case, variant=variant, asset=file, question=question,
                                 reference=reference, pdf_page=page, printed_page=entry['printed_page'],
                                 source_sha256=SHA256, sha256=sha(data), width=width, height=height,
                                 bytes=len(data), pdf_bounds_points=list(box), render_scale=zoom,
                                 manually_selected_region=variant == 'high_crop'))
    (output / 'inputs.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf8')


def classify(response, mode):
    message = response.get('message')
    content = message.get('content') if isinstance(message, dict) else None
    repeats = isinstance(content, str) and bool(re.search(r'(.{10,100})\1{2,}', content, re.S))
    if response.get('done_reason') == 'length':
        return 'output_truncated', repeats
    if not isinstance(content, str) or not content.strip():
        return 'missing_output', repeats
    if mode == 'free':
        return 'free_output', repeats
    try:
        value = json.loads(content)
    except (ValueError, TypeError):
        return 'invalid_json', repeats
    if (not isinstance(value, dict) or set(value) != set(OBSERVATION_SCHEMA['required'])
            or value['status'] not in ('observed', 'unclear')
            or not isinstance(value['observation'], str)
            or not isinstance(value['uncertain'], list)
            or any(not isinstance(item, str) for item in value['uncertain'])
            or (value['status'] == 'observed' and not value['observation'].strip())):
        return 'invalid_schema', repeats
    return ('model_unclear' if value['status'] == 'unclear' else 'observation'), repeats


def snapshot(endpoint):
    data = {}
    try:
        data['model_residency'] = [{key: model.get(key) for key in
                                    ('name', 'size', 'size_vram', 'context_length')}
                                   for model in ollama_json(endpoint, '/api/ps', 2)['models']]
    except (OSError, ValueError, KeyError):
        data['model_residency'] = None
    try:
        data['gpu_mib_used_total'] = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=memory.used,memory.total', '--format=csv,noheader,nounits'],
            text=True, timeout=2).strip()
    except (OSError, subprocess.SubprocessError):
        data['gpu_mib_used_total'] = None
    return data


def probe(endpoint, timeout, root, row, mode, tokens, prompt=PROMPT):
    data = (root / row['asset']).read_bytes()
    width, height = png_dimensions(data)
    if (sha(data) != row['sha256'] or len(data) > MAX_BYTES or width * height > MAX_PIXELS):
        raise ValueError('Image hash or explicit diagnostic budget check failed')
    payload = {'model': MODEL, 'stream': False, 'options': {
        'temperature': 0, 'num_ctx': 4096, 'num_predict': tokens, 'seed': 42},
        'messages': [{'role': 'system', 'content': prompt}, {
            'role': 'user', 'content': row['question'], 'images': [base64.b64encode(data).decode()]}]}
    if mode == 'schema':
        payload['format'] = OBSERVATION_SCHEMA
    record = {**row, 'mode': mode, 'prompt': prompt, 'options': payload['options'],
              'format': payload.get('format'), 'timeout': timeout, 'max_image_bytes': MAX_BYTES,
              'max_image_pixels': MAX_PIXELS}
    samples, stop = [], Event()
    def sample():
        while not stop.is_set():
            samples.append(snapshot(endpoint))
            stop.wait(0.8)
    observer = Thread(target=sample, daemon=True)
    observer.start()
    start = time.perf_counter()
    try:
        response = ollama_json(endpoint, '/api/chat', timeout, payload)
        record['response'] = response
        record['status'], record['repetition_detected'] = classify(response, mode)
    except HTTPError as exc:
        detail = exc.read(2000).decode(errors='replace')
        record.update(status='image_decode_error' if re.search(
            r'(decode|invalid image|unsupported image)', detail, re.I) else 'provider_http_error',
                      http_status=exc.code, provider_error_body=detail)
    except OSError as exc:
        record['status'] = ('timeout' if isinstance(exc, TimeoutError) or
                            isinstance(getattr(exc, 'reason', None), TimeoutError) else
                            'transport_error')
        record['error'] = str(exc)
    except ValueError as exc:
        record.update(status='invalid_provider_response', error=str(exc))
    finally:
        record['seconds'] = time.perf_counter() - start
        stop.set()
        observer.join(timeout=5)
        record['resource_samples'] = samples
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    setup = sub.add_parser('prepare')
    for arg in ('pdf', 'render', 'output'):
        setup.add_argument(arg, type=Path)
    run = sub.add_parser('run')
    run.add_argument('inputs', type=Path)
    run.add_argument('output', type=Path)
    run.add_argument('--endpoint', default=os.environ.get('OLLAMA_HOST', 'http://localhost:11434'))
    run.add_argument('--timeout', type=float, default=60)
    run.add_argument('--full-free-controls', action='store_true')
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare(args.pdf, args.render, args.output)
        return
    endpoint = args.endpoint if '://' in args.endpoint else 'http://' + args.endpoint
    digest = ImageInspector.validate_model(endpoint, MODEL, args.timeout)
    version = ollama_json(endpoint, '/api/version', args.timeout)['version']
    rows = json.loads(args.inputs.read_text(encoding='utf8'))
    plan = [(row, 'schema', 512) for row in rows] + [
        (row, 'free', 512) for row in rows if row['variant'] == 'high_crop']
    if args.full_free_controls:
        plan = [(row, 'free', 512) for row in rows
                if row['case'] in ('relative', 'arrow') and row['variant'] == 'current']
    truncated = None
    with args.output.open('x', encoding='utf8') as stream:
        def execute(row, mode, tokens):
            record = probe(endpoint, args.timeout, args.inputs.parent, row, mode, tokens)
            record.update(model=MODEL, model_digest=digest, ollama_version=version)
            stream.write(json.dumps(record, ensure_ascii=False) + '\n')
            stream.flush()
            print(row['case'], row['variant'], mode, tokens, record['status'], flush=True)
            return record
        for row, mode, tokens in plan:
            if execute(row, mode, tokens)['status'] == 'output_truncated' and truncated is None:
                truncated = (row, mode)
        if truncated:
            execute(*truncated, 128)


if __name__ == '__main__':
    main()
