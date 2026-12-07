"""Run text RAG on explicit Markdown or text files using local Ollama."""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

from .agent import DocumentTools, OllamaChat, run_agent, run_baseline
from .core import parse_markdown, embed_cached
from .evidence import EvidenceChecker
from .reliability import run_reliable
from .local_models import LocalReranker, OllamaEmbedding, ollama_json
from .page_assets import PageAssets
from .graph_store import RelationStore
from .vision import ImageInspector, PageTools
from .session_cli import PROFILE, evaluate, new_output, profile_defaults, summarize


def runtime_arguments(parser):
    parser.add_argument('--chat-model', default='qwen3:4b')
    parser.add_argument('--checker-model')
    parser.add_argument('--no-checker', action='store_true')
    host = os.environ.get('OLLAMA_HOST', 'http://localhost:11434')
    parser.add_argument('--endpoint', default=host if '://' in host else 'http://' + host)
    parser.add_argument('--timeout', type=float, default=90)
    parser.add_argument('--overall-timeout', type=float, default=90)
    parser.add_argument('--page-manifest', type=Path)
    parser.add_argument('--graph-records', type=Path, help='Reviewed relation seed for agent_m2')
    parser.add_argument('--vision-model')
    parser.add_argument('--vision-timeout', type=float, default=30)
    parser.add_argument('--vision-context-tokens', type=int, default=4096)
    parser.add_argument('--vision-format', choices=['schema', 'free'], default='schema')
    parser.add_argument('--max-inspections', type=int, default=2)
    parser.add_argument('--max-image-bytes', type=int, default=4000000)
    parser.add_argument('--max-image-pixels', type=int, default=2000000)
    parser.add_argument('--chat-context-tokens', type=int, default=8192)
    parser.add_argument('--max-steps', type=int, default=6)
    parser.add_argument('--max-tool-calls', type=int, default=8)
    parser.add_argument('--context-chars', type=int, default=3000)
    parser.add_argument('--total-context-chars', type=int, default=12000)
    parser.add_argument('--baseline-k', type=int, choices=range(1, 11), default=5)
    parser.add_argument('--agent-initial-k', type=int, choices=range(1, 11), default=5)
    parser.add_argument('--lexical-only', action='store_true')
    parser.add_argument('--embedding-model', default='qwen3-embedding:0.6b')
    parser.add_argument('--embedding-backend', choices=['ollama', 'sentence-transformers'],
                        default='ollama')
    parser.add_argument('--embedding-tokens', type=int, default=2048)
    parser.add_argument('--revision')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--document-prompt', default='')
    parser.add_argument('--query-prompt')
    parser.add_argument('--reranker-path', type=Path)
    parser.add_argument('--reranker-tokens', type=int, default=512)
    parser.add_argument('--cache', type=Path,
                        default=Path(__file__).parent / '.runtime' / 'embeddings.sqlite')


class RerankerLoadError(ValueError):
    pass


class Runtime:
    def __init__(self, args, paths, chunk_parser=parse_markdown):
        started = time.perf_counter()
        self.args = a = args
        if min(a.timeout, a.chat_context_tokens, a.embedding_tokens, a.max_steps,
               a.max_tool_calls, a.context_chars, a.total_context_chars, a.overall_timeout,
               a.vision_timeout, a.vision_context_tokens, a.max_inspections, a.max_image_bytes, a.max_image_pixels) <= 0:
            raise ValueError('Timeout and budgets must be positive')
        paths = list(dict.fromkeys(str(Path(path)) for path in paths))
        if not paths or any(Path(path).suffix.lower() not in {'.md', '.txt'} for path in paths):
            raise ValueError('Supply Markdown or plain text documents')
        self.assets = PageAssets(a.page_manifest) if a.page_manifest else None
        if self.assets and self.assets.markdown not in {Path(path).resolve() for path in paths}:
            raise ValueError('Manifest markdown must be included in the text corpus')
        self.vision_digest = None
        if a.vision_model:
            if self.assets is None:
                raise ValueError('--vision-model requires --page-manifest')
            self.vision_digest = ImageInspector.validate_model(a.endpoint, a.vision_model, a.timeout)
        models = ollama_json(a.endpoint, '/api/tags', a.timeout)
        versions = {row['name']: row['digest'] for row in models['models']}
        self.checker_model = None if a.no_checker else a.checker_model or a.chat_model
        for name in (a.chat_model, self.checker_model):
            if name and name not in versions:
                raise ValueError(f'Model is not installed on the configured Ollama server: {name}')

        backend = None
        if not a.lexical_only:
            if a.embedding_backend == 'sentence-transformers':
                from .backends import SentenceTransformerBackend
                backend = SentenceTransformerBackend(a.embedding_model, a.revision, a.device,
                    document_prompt=a.document_prompt, query_prompt=a.query_prompt or '')
            else:
                backend = OllamaEmbedding(a.endpoint, a.timeout, a.embedding_model,
                                           a.document_prompt, a.query_prompt, a.embedding_tokens)
        self.chunks = []
        for path in paths:
            self.chunks.extend(chunk_parser(path, backend.count_tokens if backend else len,
                                             min(800, backend.max_tokens) if backend else 800))
        vectors, self.embedding_stats = None, None
        if backend:
            a.cache.parent.mkdir(parents=True, exist_ok=True)
            vectors, self.embedding_stats = embed_cached(self.chunks, backend, a.cache)
        reranker = None
        reranker_started = time.perf_counter()
        if a.reranker_path:
            if not a.reranker_path.is_dir():
                raise ValueError('--reranker-path must be an existing local model directory')
            try:
                reranker = LocalReranker(str(a.reranker_path.resolve()), a.device, a.reranker_tokens)
            except (ImportError, OSError, ValueError, TypeError, RuntimeError) as exc:
                raise RerankerLoadError(f'Cannot load the local CrossEncoder ({type(exc).__name__})') from exc
        self.reranker_load_seconds = time.perf_counter() - reranker_started if reranker else None
        self.graph = None
        if a.graph_records:
            if len(paths) != 1:
                raise ValueError('The pinned graph experiment requires one manual Markdown source')
            self.graph = RelationStore(a.graph_records, paths[0], self.chunks)
        self.tools = DocumentTools(self.chunks, backend, vectors, a.context_chars, reranker)
        self.configuration = {
            'corpus': [{'source': path, 'markdown_sha256': hashlib.sha256(
                Path(path).read_bytes()).hexdigest()} for path in paths],
            'manual_pdf_sha256': self.assets.source_sha256 if self.assets else None,
            'manual_edition': self.assets.edition if self.assets else None,
            'embedding_model': a.embedding_model if backend else None,
            'vision_configured': a.vision_model,
            'vision_configured_digest': self.vision_digest,
            'ollama_version': ollama_json(a.endpoint, '/api/version', a.timeout)['version'],
            'chat_model': a.chat_model, 'chat_digest': versions[a.chat_model],
            'checker_model': self.checker_model, 'checker_digest': versions.get(self.checker_model),
            'retrieval_mode': 'hybrid_rrf' if backend else 'lexical_only',
            'embedding_fingerprint': backend.fingerprint if backend else None,
            'reranker': str(a.reranker_path) if reranker else None,
            'reranker_tokens': a.reranker_tokens if reranker else None,
            'temperature': 0, 'think': False, 'max_output_tokens': 1024,
            'agent_action_format': 'schema_constrained_json',
            'chat_context_tokens': a.chat_context_tokens, 'request_timeout_seconds': a.timeout,
            'context_chars': a.context_chars, 'total_context_chars': a.total_context_chars,
        }
        self.setup_seconds = time.perf_counter() - started

    def chat(self, name):
        a = self.args
        return OllamaChat(name, a.endpoint, a.timeout, a.chat_context_tokens)

    def run(self, question, mode, initial_k=None, use_vision=None):
        a = self.args
        initial_k = a.agent_initial_k if initial_k is None else initial_k
        model = self.chat(a.chat_model)
        checker_chat = self.chat(self.checker_model) if self.checker_model and mode in {'agent', 'agent_m11', 'agent_m2'} else None
        answerer, inspector, page_tools = None, None, None
        if mode == 'agent_m2':
            if checker_chat is None:
                raise ValueError('M2 requires its evidence checker')
            use_vision = bool(a.vision_model) if use_vision is None else use_vision
            if use_vision and not self.vision_digest:
                raise ValueError('No validated vision model')
            deadline = time.perf_counter() + a.overall_timeout
            answerer = self.chat(a.chat_model)
            for role in (model, checker_chat, answerer):
                role.deadline = deadline
            if use_vision:
                inspector = ImageInspector(self.assets, a.endpoint, a.vision_model,
                                           a.vision_timeout, a.max_image_bytes,
                                           a.max_image_pixels, deadline, a.vision_context_tokens, a.vision_format)
            page_tools = PageTools(self.tools, self.assets, inspector, a.max_inspections, deadline,
                                   graph=self.graph)
            result = run_reliable(question, page_tools, model, checker_chat, answerer,
                                  a.max_steps, a.max_tool_calls, a.total_context_chars,
                                  initial_k, deadline=deadline, vision_enabled=bool(inspector))
        elif mode == 'agent_m11':
            if checker_chat is None:
                raise ValueError('M1.1 requires its evidence checker')
            answerer = self.chat(a.chat_model)
            result = run_reliable(question, self.tools, model, checker_chat, answerer,
                                  a.max_steps, a.max_tool_calls, a.total_context_chars, initial_k)
        elif mode == 'agent':
            result = run_agent(question, self.tools, model, a.max_steps, a.max_tool_calls,
                               a.total_context_chars,
                               checker=EvidenceChecker(checker_chat) if checker_chat else None,
                               initial_k=initial_k)
        elif mode == 'baseline':
            result = run_baseline(question, self.tools, model, a.total_context_chars, a.baseline_k)
        else:
            raise ValueError(f'Unknown mode: {mode}')
        result['configuration'] = {
            **self.configuration, 'mode': mode, 'checker_enabled': bool(checker_chat),
            'capabilities': {
                'search_documents': 'enabled',
                'read_section': 'enabled' if mode != 'baseline' else 'baseline_disabled',
                'search_graph': ('enabled' if page_tools is not None and self.graph else
                                 'not_configured' if mode != 'baseline' else 'baseline_disabled'),
                'inspect_image': ('enabled' if inspector else
                                  'not_configured' if mode != 'baseline' else 'baseline_disabled'),
            },
            'overall_timeout_seconds': a.overall_timeout if page_tools is not None else None,
            'max_steps': a.max_steps if mode != 'baseline' else 1,
            'max_tool_calls': a.max_tool_calls if mode != 'baseline' else 1,
            'baseline_k': a.baseline_k if mode == 'baseline' else None,
            'agent_initial_k': initial_k if mode != 'baseline' else None,
        }
        if page_tools is not None:
            result['configuration'].update(
                overall_timeout_seconds=a.overall_timeout, vision_enabled=bool(inspector),
                vision_model=a.vision_model if inspector else None,
                vision_digest=self.vision_digest if inspector else None,
                source_sha256=self.assets.source_sha256 if self.assets else None,
                vision_timeout_seconds=a.vision_timeout, vision_context_tokens=a.vision_context_tokens,
                vision_format=a.vision_format if inspector else None,
                max_inspections=a.max_inspections,
                max_image_bytes=a.max_image_bytes, max_image_pixels=a.max_image_pixels)
            result['stats']['image_tool_calls'] = page_tools.inspection_calls
            if self.graph:
                result['configuration']['graph'] = {
                    'relations': len(self.graph.relations), 'pdf_sha256': self.graph.source_sha256,
                    'records_sha256': hashlib.sha256(a.graph_records.read_bytes()).hexdigest(),
                    'method': 'adjacency_traversal',
                }
        result['embedding_stats'] = self.embedding_stats
        result['setup_seconds'] = self.setup_seconds
        result['inference'] = {'agent_or_answer': model.metrics,
                               'checker': checker_chat.metrics if checker_chat else [],
                               'answer': answerer.metrics if answerer else [],
                               'vision': inspector.metrics if inspector else []}
        return result


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    preflight = argparse.ArgumentParser(add_help=False)
    preflight.add_argument('--profile', choices=[PROFILE])
    selected, _ = preflight.parse_known_args(argv)
    parser = argparse.ArgumentParser(description=__doc__, parents=[preflight])
    parser.add_argument('input', nargs='?', help='Markdown, or the question with a profile')
    parser.add_argument('question', nargs='?')
    parser.add_argument('--document', action='append', default=[], help='Additional corpus files')
    parser.add_argument('--mode', choices=['agent', 'baseline', 'agent_m11', 'agent_m2', 'full'],
                        default='agent')
    parser.add_argument('--output', '--trace', dest='output', type=Path, help='New JSON or JSONL trace')
    parser.add_argument('--evaluate', type=Path, help='Serial baseline/full comparison from case JSON')
    parser.add_argument('--only-case', action='append', default=[], help='Limit a smoke evaluation')
    parser.add_argument('--format', choices=['summary', 'json'])
    runtime_arguments(parser)
    parser.add_argument('--no-vision', dest='vision_model', action='store_const', const=None)
    parser.add_argument('--no-graph', dest='graph_records', action='store_const', const=None)
    if selected.profile:
        parser.set_defaults(**profile_defaults())
    args = parser.parse_args(argv)
    if args.profile:
        if args.question is not None:
            parser.error('With --profile pass just the natural-language question')
        question = args.input
        document = args.page_manifest.parent / 'document.md'
    else:
        question, document = args.question, args.input
    if not document or (not args.evaluate and not question):
        parser.error('Provide a document and question, or use --profile with a question')
    if args.evaluate and question:
        parser.error('Evaluation takes questions from the case file')
    if args.only_case and not args.evaluate:
        parser.error('--only-case requires --evaluate')
    mode = 'agent_m2' if args.mode == 'full' else args.mode
    output = args.output
    if output and output.exists():
        parser.error('Output already exists')
    try:
        # A standalone baseline can be used even when optional Agent tools are unavailable.
        if mode == 'baseline' and not args.evaluate:
            args.graph_records = args.vision_model = None
        runtime = Runtime(args, [document, *args.document])
        if args.evaluate:
            cases = json.loads(args.evaluate.read_text(encoding='utf8'))
            output = output or new_output('.jsonl')
            evaluate(runtime, cases, output, args.only_case)
            print(f'詳細 trace　{output}')
            return
        result = runtime.run(question, mode)
        if args.profile or args.format == 'summary':
            output = output or new_output('.json')
        text = json.dumps(result, ensure_ascii=False, indent=2)
        if output:
            with output.open('x', encoding='utf-8') as stream:
                stream.write(text + '\n')
        style = args.format or ('summary' if args.profile else 'json')
        print(summarize(result, output) if style == 'summary' else text)
    except (OSError, ValueError, KeyError, ImportError) as exc:
        parser.exit(2, f'execution_error: {exc}\n')


if __name__ == '__main__':
    main()
