"""Compare TC21 extraction and indexing using the frozen non-agent lab."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter

from .ask import Runtime, runtime_arguments
from .non_agent import direct, retrieval, structured_chunks, tc21_row_chunks
from .page_assets import PageAssets
from .session_cli import MODULE, profile_defaults


def same_index_source(parser, baseline):
    """Keep the embedding/BM25 source label constant across the isolated corpora."""
    def chunks(path, count, limit):
        actual = f'Source: {path}\n'
        reference = f'Source: {baseline}\n'

        def normalize(text):
            return reference + text[len(actual):] if text.startswith(actual) else text

        for chunk in parser(path, lambda text: count(normalize(text)), limit):
            yield replace(chunk, index_text=normalize(chunk.index_text))
    return chunks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('corrected_manifest', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--baseline-manifest', type=Path, default=profile_defaults()['page_manifest'])
    args = parser.parse_args()

    runtime_parser = argparse.ArgumentParser()
    runtime_arguments(runtime_parser)
    runtime_parser.set_defaults(**(profile_defaults() | dict(
        no_checker=True, graph_records=None, vision_model=None)))
    config = runtime_parser.parse_args([])

    original = PageAssets(args.baseline_manifest)
    corrected = PageAssets(args.corrected_manifest)
    if corrected.source_sha256 != original.source_sha256:
        parser.error('Both manifests must refer to the same PDF')
    spec = json.loads((MODULE / 'examples/nb-h3203-local-lab-regression.json').read_text(encoding='utf-8'))
    questions = [(c['id'], c['question']) for c in spec if c['id'] in {'capacity', 'timer', 'temperature'}]

    with args.output.open('x', encoding='utf-8') as stream:
        for variant, manifest, assets, chunk_parser in (
            ('before-whole', args.baseline_manifest, original, structured_chunks),
            ('after-whole', args.corrected_manifest, corrected, structured_chunks),
            ('after-rows', args.corrected_manifest, corrected, tc21_row_chunks),
        ):
            config.page_manifest = manifest
            runtime = Runtime(config, [assets.markdown], same_index_source(chunk_parser, original.markdown))
            for case_id, question in questions:
                try:
                    row = retrieval(runtime, question, 'hybrid', False, 5, 3000, 6500,
                                    heading_priority=True, candidate_width=40)
                    started = perf_counter()
                    direct(runtime, row)
                    row['answer_seconds'] = perf_counter() - started
                except (OSError, RuntimeError, ValueError) as exc:
                    row = {'question': question, 'status': 'execution_error', 'error': str(exc)}
                row.update(case=case_id, variant=variant, index_source=str(original.markdown))
                stream.write(json.dumps(row, ensure_ascii=False) + '\n')
                stream.flush()
                print(variant, case_id, row['status'], flush=True)


if __name__ == '__main__':
    main()