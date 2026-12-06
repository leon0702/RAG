"""Agent/baseline CLI. Calls only the explicitly configured Ollama endpoint."""
import argparse
import json
from pathlib import Path
from .agent import DocumentTools, OllamaChat, run_agent, run_baseline
from .core import parse_markdown, embed_cached


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('input')
    p.add_argument('question')
    p.add_argument('--mode', choices=['agent','baseline'], default='agent')
    p.add_argument('--chat-model', default='qwen3:4b')
    p.add_argument('--endpoint', default='http://localhost:11434')
    p.add_argument('--timeout', type=float, default=60)
    p.add_argument('--max-steps', type=int, default=6)
    p.add_argument('--max-tool-calls', type=int, default=8)
    p.add_argument('--context-chars', type=int, default=6000)
    p.add_argument('--total-context-chars', type=int, default=24000)
    p.add_argument('--embedding-model')
    p.add_argument('--revision')
    p.add_argument('--device', default='cpu')
    p.add_argument('--document-prompt', default='')
    p.add_argument('--query-prompt', default='')
    p.add_argument('--cache', default='rag-embeddings.sqlite')
    p.add_argument('--output', help='New JSON run file; existing files are never overwritten')
    a = p.parse_args()
    if Path(a.input).suffix.lower() not in {'.md','.txt'}:
        p.error('Normalize input to .md or .txt first')
    if a.timeout <= 0:
        p.error('timeout must be positive')
    backend, vectors = None, None
    if a.embedding_model:
        if not a.revision:
            p.error('--embedding-model requires --revision')
        from .backends import SentenceTransformerBackend
        backend = SentenceTransformerBackend(a.embedding_model, a.revision, a.device,
            document_prompt=a.document_prompt, query_prompt=a.query_prompt)
    chunks = parse_markdown(a.input, backend.count_tokens if backend else len,
                            min(400,backend.max_tokens) if backend else 400)
    embedding_stats = None
    if backend:
        vectors, embedding_stats = embed_cached(chunks, backend, a.cache)
    tools = DocumentTools(chunks, backend, vectors, a.context_chars)
    model = OllamaChat(a.chat_model, a.endpoint, a.timeout)
    # Reserve before any inference; fail early if caller would overwrite output.
    out = open(a.output, 'x', encoding='utf-8') if a.output else None
    try:
        result = (run_agent(a.question, tools, model, a.max_steps, a.max_tool_calls, a.total_context_chars)
                  if a.mode == 'agent' else run_baseline(a.question, tools, model))
        result['configuration'] = {'mode':a.mode, 'chat_model':a.chat_model,
            'retrieval_mode':'hybrid_rrf' if backend else 'lexical_only',
            'embedding_fingerprint':backend.fingerprint if backend else None,
            'max_steps':a.max_steps, 'max_tool_calls':a.max_tool_calls,
            'context_chars':a.context_chars, 'total_context_chars':a.total_context_chars}
        result['embedding_stats'] = embedding_stats
        text = json.dumps(result, ensure_ascii=False, indent=2)
        if out:
            out.write(text+'\n')
        print(text)
    finally:
        if out:
            out.close()


if __name__ == '__main__':
    main()
