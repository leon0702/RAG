"""Run from repository root: python -m advanced_rag --help."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
from .core import parse_markdown, bm25, expand_context, embed_cached, cosine_rank, rrf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    pdf = sub.add_parser('pdf', help='Local PDF -> Markdown + original page images; no OCR/VLM')
    pdf.add_argument('input')
    pdf.add_argument('output_dir')
    search = sub.add_parser('search')
    search.add_argument('input', help='UTF-8 Markdown or text; use pdf command first for PDFs')
    search.add_argument('query')
    search.add_argument('--model')
    search.add_argument('--revision', help='Immutable model commit SHA')
    search.add_argument('--device', default='cpu')
    search.add_argument('--document-prompt', default='')
    search.add_argument('--query-prompt', default='')
    search.add_argument('--cache', default='rag-embeddings.sqlite')
    search.add_argument('--batch-size', type=int, default=16)
    search.add_argument('--batch-tokens', type=int, default=4096)
    search.add_argument('--max-tokens', type=int, default=400)
    search.add_argument('--k', type=int, default=5)
    search.add_argument('--context-chars', type=int, default=6000)
    search.add_argument('--raw-chunks', action='store_true', help='Print normalized chunks for review')
    args = parser.parse_args()
    if args.command == 'pdf':
        from .pdf import extract_pdf
        print(extract_pdf(args.input, args.output_dir))
        return
    if Path(args.input).suffix.lower() not in ('.md', '.txt'):
        parser.error('Normalize to .md/.txt first; binary PDF is not text input')
    if args.model and not args.revision:
        parser.error('--model requires --revision')
    backend = None
    if args.model:
        from .backends import SentenceTransformerBackend
        backend = SentenceTransformerBackend(args.model, args.revision, args.device,
            args.batch_size, args.document_prompt, args.query_prompt)
    chunks = parse_markdown(args.input, backend.count_tokens if backend else len,
                            min(args.max_tokens, backend.max_tokens) if backend else args.max_tokens)
    if args.raw_chunks:
        print(json.dumps([asdict(c) for c in chunks], ensure_ascii=False, indent=2))
        return
    ranks = bm25(args.query, chunks, args.k)
    stats = {'mode': 'lexical_only', 'budget_unit': 'characters'}
    if backend:
        vectors, stats = embed_cached(chunks, backend, args.cache, args.batch_size, args.batch_tokens)
        ranks = rrf(ranks, cosine_rank(backend.encode_query(args.query), vectors, args.k), k=args.k)
        stats.update(mode='hybrid_rrf', budget_unit='model_tokens')
    ids = [item if isinstance(item, int) else item[0] for item in ranks]
    print(json.dumps({'stats': stats, 'retrieved_ids': [chunks[i].id for i in ids],
        'context': expand_context([chunks[i] for i in ids], chunks, args.context_chars)}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
