"""Inspect and run NB-H3203 retrieval stages without an Agent."""
import argparse
from dataclasses import asdict, replace
from itertools import groupby
import json
from pathlib import Path
import re
from time import perf_counter

from .agent import visible_chunk
from .evidence_answer import excerpt_messages, excerpt_schema, parse_excerpts, question_parts
from .ask import Runtime, runtime_arguments
from .core import digest, parse_markdown
from .graph_store import RelationStore, source_chunks
from .manual_tc import TC21_POWER_HEADERS, TC21_SPEC_HEADERS
from .page_assets import PageAssets
from .session_cli import profile_defaults
from .vision import ImageInspector


def structured_chunks(path, count_tokens, limit):
    """Group unambiguous recipe panels; preserve original blocks on mixed pages."""
    chunks = parse_markdown(path, count_tokens, limit)
    for section, page in groupby(chunks, key=lambda c: c.section):
        page = [c for c in page if c.kind != 'image' and
                not re.fullmatch(r'(?:TC\d+|食譜)', c.text.strip())]
        if not section.endswith(' 食譜'):
            yield from page
            continue

        titles = [i for i, c in enumerate(page)
                  if re.fullmatch(r'[\u3400-\u9fff]{2,12}', c.text)
                  and c.text != '附註']
        methods = [i for i, c in enumerate(page) if c.text.startswith('料理方法')]
        if not titles or [i + 1 for i in titles] != methods:
            yield from (replace(c, warnings=[*c.warnings, 'unresolved_recipe_order']) for c in page)
            continue
        yield from page[:titles[0]]
        for start, end in zip(titles, [*titles[1:], len(page)]):
            panel = page[start:end]
            title = section + ' > ' + panel[0].text
            prefix = f'Source: {path}\nSection: {title}\n'
            # Recursively bisect at existing paragraph boundaries if necessary.
            # Base parser already splits oversize individual paragraphs.
            yield from split_panel(panel, title, prefix, count_tokens, limit)


def split_panel(panel, title, prefix, count_tokens, limit):
    text = '\n\n'.join(c.text for c in panel)
    if count_tokens(prefix + text) > limit:
        if len(panel) == 1:
            yield panel[0]
        else:
            mid = len(panel) // 2
            yield from split_panel(panel[:mid], title, prefix, count_tokens, limit)
            yield from split_panel(panel[mid:], title, prefix, count_tokens, limit)
        return
    first, last = panel[0], panel[-1]
    yield replace(first, id=digest('\n'.join(c.id for c in panel)), section=title,
                  line_end=last.line_end, text=text, index_text=prefix + text,
                  references=sorted({r for c in panel for r in c.references}),
                  warnings=sorted({w for c in panel for w in c.warnings}))


def tc21_row_chunks(path, count_tokens, limit):
    """Index corrected TC21 rows with their headers while keeping source coordinates."""
    headers = {TC21_SPEC_HEADERS, TC21_POWER_HEADERS}
    seen = set()
    for chunk in structured_chunks(path, count_tokens, limit):
        if chunk.kind != 'table' or not chunk.section.endswith(' TC21 PDF 63 疑難排解與規格 > 規格表'):
            yield chunk
            continue
        header, divider, *rows = chunk.text.splitlines()
        fields = tuple(cell.strip() for cell in header.strip('|').split('|'))
        if fields not in headers or fields in seen:
            raise ValueError('TC21 row indexing requires Markdown extracted with --split-tc21')
        seen.add(fields)
        prefix = chunk.index_text[:-len(chunk.text)]
        for offset, row in enumerate(rows, start=2):
            text = '\n'.join((header, divider, row))
            line = chunk.line_start + offset
            warnings = [w for w in chunk.warnings if not w.startswith('over_token_budget:')]
            if count_tokens(prefix + text) > limit:
                warnings.append('over_token_budget: TC21 row exceeds chunking limit')
            yield replace(chunk, id=digest(f'{chunk.id}:{line}'), text=text, index_text=prefix + text,
                          line_start=line, line_end=line, warnings=warnings)
    if seen != headers:
        raise ValueError('Both corrected TC21 tables are required for row indexing')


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


def describe(chunk, assets):
    row = asdict(chunk)
    return assets.link(row)


def neighbors(hit, chunks):
    if hit.section.endswith(' 食譜'):
        # A page-level heading cannot establish a common recipe parent.
        return []
    index = chunks.index(hit)
    return [c for c in chunks[max(0, index - 1):index + 2] if c.id != hit.id
            and c.source == hit.source and c.section == hit.section and c.kind != 'image'
            and 'unresolved_recipe_order' not in c.warnings]


def prefer_unique_heading(question, ranked, corpus):
    """Promote at most one exact heading with a single substantive source block."""
    def label(chunk):
        heading = chunk.section.rsplit(' > ', 1)[-1]
        return re.sub(r'^.*\bPDF \d+\s+', '', heading).strip()

    query = ''.join(question.split()).casefold()
    counts = {}
    for chunk in corpus:
        title = label(chunk)
        if chunk.kind in {'text', 'table'} and re.fullmatch(r'[\u3400-\u9fff]{2,12}', title):
            counts[title] = counts.get(title, 0) + 1
    hits = [(len(label(c)), -i) for i, c in enumerate(ranked)
            if c.kind in {'text', 'table'} and counts.get(label(c)) == 1 and label(c) in query]
    if not hits:
        return ranked, None
    index = -max(hits)[1]
    chosen = ranked[index]
    return [chosen, *ranked[:index], *ranked[index + 1:]], {
        'heading': label(chosen), 'chunk_id': chosen.id, 'original_rank': index + 1,
    }


CANDIDATE_WIDTHS = (20, 40, 80)
CANDIDATE_WIDTH = 20  # Historical fixed-pool comparison.
DEFAULT_CANDIDATE_WIDTH = 40
DEFAULT_HEADING_PRIORITY = True


def retrieval(runtime, question, method, expand, k, chars, tokens, *, heading_priority=False,
              candidate_width=DEFAULT_CANDIDATE_WIDTH):
    started = perf_counter()
    ranked, stages = candidate_pool(runtime, question, method, candidate_width)
    candidate_seconds = perf_counter() - started
    return assemble_retrieval(runtime, question, method, expand, k, chars, tokens,
                              ranked, heading_priority, runtime.tools.reranker, candidate_seconds,
                              stages=stages)


def candidate_pool(runtime, question, method, width):
    if width not in CANDIDATE_WIDTHS:
        raise ValueError('Candidate width must be 20, 40, or 80')
    return runtime.tools.rank_candidates(question, width, method)


def assemble_retrieval(runtime, question, method, expand, k, chars, tokens,
                       candidates, heading_priority, reranker, candidate_seconds, *, stages=None):
    """Reuse identical candidates for a paired comparison; apply heading policy last."""
    started = perf_counter()
    ranked = list(candidates)
    original_ranks = {c.id: i for i, c in enumerate(ranked, 1)}
    score_by_id = {}
    reranking = 'disabled'
    if reranker is not None:
        reranking = 'no_candidates'
        if ranked:
            scores = reranker.score(question, ranked)
            reranking = 'reranker_skipped_token_limit' if scores is None else 'reranked'
            if scores is not None:
                score_by_id = {c.id: score for c, score in zip(ranked, scores)}
                ranked.sort(key=lambda c: -score_by_id[c.id])
    rerank_seconds = perf_counter() - started if reranker is not None else 0.0
    score_ranks = {c.id: i for i, c in enumerate(ranked, 1)}
    heading_match = None
    if heading_priority:
        ranked, heading_match = prefer_unique_heading(question, ranked, runtime.chunks)
    ranked_at = perf_counter()
    ranked_rows = [describe(c, runtime.assets) for c in ranked]
    hits = ranked[:k]
    candidates = hits + ([c for h in hits for c in neighbors(h, runtime.chunks)] if expand else [])
    unique = {c.id: c for c in candidates}
    evidence, omissions, quarantined = {}, {}, []
    used = estimated = 0
    for c in unique.values():
        row = visible_chunk(c)
        if not row:
            quarantined.append(c.id)
            continue
        row = runtime.assets.link(row)
        size = len(row['text'])
        # UTF-8 bytes are a conservative sizing proxy for this model/input,
        # including serialized metadata. Ollama reports actual prompt tokens.
        cost = len(json.dumps({**{k: v for k, v in row.items() if k != 'index_text'},
                               'id': 'E000'}, ensure_ascii=False).encode('utf8')) + 2
        reasons = []
        if used + size > chars:
            reasons.append('正文字符上限')
        if estimated + cost > tokens:
            reasons.append('序列化上下文上限')
        if reasons:
            omissions[c.id] = reasons
            continue
        evidence[c.id] = row
        used += size
        estimated += cost
    return {
        'question': question, 'method': method, 'expand': expand, 'k': k,
        'status': 'ready' if evidence else 'no_context' if hits else 'no_results',
        'ranked': [{**row, 'rank': i, 'original_rank': original_ranks[row['id']],
                    'rerank_rank': score_ranks[row['id']],
                    'rerank_score': score_by_id.get(row['id'])}
                   for i, row in enumerate(ranked_rows, 1)],
        'heading_match': heading_match,
        'expanded': [describe(c, runtime.assets) for c in unique.values()],
        'evidence': evidence, 'omitted_by_budget': list(omissions), 'budget_omissions': omissions,
        'quarantined': quarantined,
        'stages': stages, 'heading_priority': heading_priority,
        'reranker_candidate_count': len(ranked) if reranker is not None else 0,
        'reranker_input_count': len(ranked) if reranking == 'reranked' else 0,
        'context_chars': used, 'context_char_limit': chars,
        'estimated_context_tokens_utf8_bytes': estimated, 'context_estimate_limit': tokens,
        'reranking': reranking, 'candidate_width': stages['route_limit'] if stages else CANDIDATE_WIDTH,
        'candidate_seconds': candidate_seconds, 'rerank_seconds': rerank_seconds,
        'reranker_load_seconds': getattr(runtime, 'reranker_load_seconds', None),
        'ranking_seconds': candidate_seconds + ranked_at - started,
        'assembly_seconds': perf_counter() - ranked_at, 'retrieval_seconds': candidate_seconds + perf_counter() - started,
        'configuration': runtime.configuration, 'index_setup_seconds': runtime.setup_seconds,
        'embedding_stats': runtime.embedding_stats, 'chunk_count': len(runtime.chunks),
    }


def direct(runtime, row):
    """Select exhibited source quotes, without Agent or free-form synthesis."""
    row['semantic_review'] = 'not_run'
    parts = question_parts(row['question'])
    row['question_parts'] = parts
    evidence = row['evidence']
    if not evidence:
        return
    aliases = {key: f'E{i}' for i, key in enumerate(evidence, 1)}
    messages = excerpt_messages(parts, evidence, aliases)
    model = runtime.chat(runtime.args.chat_model)
    row.update(messages=messages, evidence_aliases=aliases, answer_protocol='source_excerpts')
    try:
        reply = model.chat(messages, [], response_format=excerpt_schema(len(parts)), allow_length=True)
        row['raw_reply'] = reply
        if model.metrics[-1]['done_reason'] == 'length':
            row.update(status='budget_exhausted', error='model_output_token_budget')
            return
        row.update(parse_excerpts(reply, parts, evidence, aliases))
    except OSError as exc:
        row.update(status='execution_error', error=str(exc))
    except (ValueError, KeyError, TypeError) as exc:
        row.update(status='invalid_model_output', error=str(exc))
    finally:
        row['inference'] = model.metrics



def inspect_chunks(assets, chunk_parser, document_prompt='', embedding_tokens=4096):
    count = lambda text: len((document_prompt + text).encode('utf8')) + 16
    chunks = list(chunk_parser(assets.markdown, count, min(800, embedding_tokens)))
    return [{**describe(c, assets), 'parent_section': c.section,
             'adjacent_ids': [n.id for n in neighbors(c, chunks)]} for c in chunks]


def query_relations(store, entity, paths, method):
    db = store.build_flat() if method == 'flat' else None
    try:
        return store.query({'entity': entity, 'paths': paths}, db)
    finally:
        if db is not None:
            db.close()


def inspect_page(args, assets, image_id, question):
    version = ImageInspector.validate_model(args.endpoint, args.vision_model, args.timeout)
    inspector = ImageInspector(assets, args.endpoint, args.vision_model, args.vision_timeout,
                               args.max_image_bytes, args.max_image_pixels, None,
                               args.vision_context_tokens, args.vision_format)
    result = inspector.inspect_image(image_id, question)
    return {
        'question': question, 'manual_selection': image_id, 'model_digest': version,
        'image_sha256': assets.by_id.get(image_id, {}).get('sha256'),
        'image_settings': {'max_bytes': args.max_image_bytes, 'max_pixels': args.max_image_pixels,
                           'context_tokens': args.vision_context_tokens, 'timeout': args.vision_timeout,
                           'format': args.vision_format, 'max_output_tokens': 512, 'seed': 42},
        'result': result, 'inference': inspector.metrics,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=['chunks', 'retrieve', 'answer', 'image', 'flat', 'graph'])
    parser.add_argument('query', nargs='?')
    parser.add_argument('--cases', type=Path, help='Use the text-answerable M4 development subset')
    parser.add_argument('--layout', choices=['current', 'structured'], default='current')
    parser.add_argument('--method', choices=['bm25', 'dense', 'hybrid'], default='hybrid')
    parser.add_argument('--expand', action='store_true')
    parser.add_argument('--tc21-rows', action='store_true', help='Index corrected TC21 by row')
    parser.add_argument('--candidate-width', type=int, choices=CANDIDATE_WIDTHS, default=DEFAULT_CANDIDATE_WIDTH)
    parser.add_argument('--heading-priority', action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument('--chunk')
    parser.add_argument('--image-id')
    parser.add_argument('--path', action='append')
    parser.add_argument('--trace', type=Path)
    parser.add_argument('--context-estimate', type=int, default=6500)
    runtime_arguments(parser)
    parser.set_defaults(**profile_defaults())
    args = parser.parse_args()
    if (not 1 <= args.context_estimate <= args.chat_context_tokens - 1500
            or args.context_chars <= 0):
        parser.error('Supply positive context budgets and reserve 1500 model context tokens')
    if args.tc21_rows and (args.layout != 'structured' or args.operation not in {'chunks', 'retrieve', 'answer'}):
        parser.error('--tc21-rows requires structured chunk, retrieval or answer mode')
    if args.trace and args.trace.exists():
        parser.error('Trace already exists')
    if args.operation in {'flat', 'graph', 'image'} and not args.query:
        parser.error('Supply an entity or image question')
    if args.operation == 'image' and not args.image_id:
        parser.error('Supply --image-id from the page manifest')
    if args.operation in {'flat', 'graph'} and not args.path:
        parser.error('Supply one or more --path values')
    try:
        assets = PageAssets(args.page_manifest)
        document = assets.markdown
        chunk_parser = structured_chunks if args.layout == 'structured' else parse_markdown
        if args.tc21_rows:
            chunk_parser = tc21_row_chunks
        if args.operation in {'flat', 'graph'}:
            store = RelationStore(args.graph_records, document, source_chunks(document))
            row = query_relations(store, args.query, [p.split(',') for p in args.path], args.operation)
            rows = [{'operation': args.operation, 'query': args.query, 'tool_result': row}]
        elif args.operation == 'image':
            rows = [inspect_page(args, assets, args.image_id, args.query)]
        elif args.operation == 'chunks':
            chunks = inspect_chunks(assets, chunk_parser, args.document_prompt, args.embedding_tokens)
            rows = [{'layout': args.layout, 'chunks': [
                c for c in chunks if not args.chunk or c['id'].startswith(args.chunk)]}]
        else:
            if bool(args.query) == bool(args.cases):
                parser.error('Supply a question or --cases, not both')
            if args.query and len(args.query.encode('utf8')) > 1500:
                parser.error('Question exceeds the direct-context allowance')
            args.graph_records = args.vision_model = None
            args.no_checker = True
            if args.lexical_only and args.method != 'bm25':
                parser.error('--lexical-only requires --method bm25')
            if args.lexical_only:
                base_parser = chunk_parser
                chunk_parser = lambda path, _count, _limit: base_parser(
                    path, lambda text: len((args.document_prompt + text).encode('utf8')) + 16,
                    min(800, args.embedding_tokens))
            runtime = Runtime(args, [document], chunk_parser)
            questions = [(None, args.query)]
            if args.cases:
                questions = [(c['id'], c['question']) for c in json.loads(args.cases.read_text(encoding='utf8'))
                             if c['pixels'] == 'none' and c['expected_disposition'] == 'answer']
            rows = []
            for case_id, question in questions:
                try:
                    if not question or len(question.encode('utf8')) > 1500:
                        raise ValueError('Question exceeds the direct-context allowance or is empty')
                    row = retrieval(runtime, question, args.method, args.expand, args.baseline_k,
                                    args.context_chars, args.context_estimate,
                                    heading_priority=(args.heading_priority if args.heading_priority is not None
                                                      else DEFAULT_HEADING_PRIORITY and args.layout == 'structured'),
                                    candidate_width=args.candidate_width)
                    if args.operation == 'answer':
                        direct(runtime, row)
                except (OSError, ValueError) as exc:
                    row = {'question': question, 'status': 'retrieval_error', 'error': str(exc)}
                rows.append({**row, 'case_id': case_id, 'layout': args.layout})
        if args.trace:
            args.trace.parent.mkdir(parents=True, exist_ok=True)
            with args.trace.open('x', encoding='utf8') as stream:
                json.dump(rows, stream, ensure_ascii=False, indent=2)
                stream.write('\n')
            for row in rows:
                print(row.get('case_id') or args.operation, row.get('status', ''), row.get('answer', ''))
            print(args.trace)
        else:
            print(json.dumps(rows, ensure_ascii=False, indent=2))
    except (OSError, ValueError, KeyError, ImportError, RuntimeError) as exc:
        parser.exit(2, f'execution_error: {exc}\n')


if __name__ == '__main__':
    main()
