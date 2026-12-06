"""Additive document-aware retrieval. Standard library only; no model downloads."""
from dataclasses import dataclass, asdict
from collections import Counter
import hashlib
import json
import math
import re
import sqlite3
import time


def digest(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


@dataclass
class Chunk:
    id: str
    source: str
    section: str
    line_start: int
    line_end: int
    kind: str
    text: str
    index_text: str
    references: list
    warnings: list


def parse_markdown(path, count_tokens=len, max_tokens=400):
    """Preserve headings/tables/assets; split text without silently truncating.

    count_tokens must include model special tokens and document prompt when used
    with a real embedder. Markdown is a normalized input contract, not PDF OCR.
    """
    if max_tokens < 1:
        raise ValueError('max_tokens must be positive')
    source = str(path)
    chunks, headings = [], []
    with open(path, encoding='utf-8') as stream:
        lines = iter(enumerate(stream, 1))
        pending = None
        while True:
            try:
                number, line = pending or next(lines)
                pending = None
            except StopIteration:
                break
            line = line.rstrip('\n')
            heading = re.match(r'^(#{1,6})\s+(.+)$', line)
            if heading:
                depth, title = len(heading[1]), heading[2].strip()
                headings = [(d, t) for d, t in headings if d < depth] + [(depth, title)]
                continue
            if not line.strip():
                continue
            kind = 'table' if line.lstrip().startswith('|') else 'image' if '![' in line else 'text'
            block, end = [line], number
            for next_number, next_line in lines:
                stripped = next_line.rstrip('\n')
                same_table = kind == 'table' and stripped.lstrip().startswith('|')
                same_text = (kind == 'text' and stripped.strip() and
                             not re.match(r'^#{1,6}\s|^\s*\||!\[', stripped))
                if same_table or same_text:
                    block.append(stripped)
                    end = next_number
                else:
                    pending = (next_number, next_line)
                    break
            text = '\n'.join(block)
            section = ' > '.join(t for _, t in headings)
            prefix = f'Source: {source}\nSection: {section}\n'
            warnings = []
            if kind == 'image':
                warnings.append('image_not_interpreted: caption/path only; supply original image to VLM')
            refs = re.findall(r'(?:第\s*(\d+(?:\.\d+)*)\s*節|(?:section|段落)\s*(\d+(?:\.\d+)*))', text, re.I)
            refs = sorted(set(a or b for a, b in refs))
            # Tables stay atomic. Oversize ones are rejected by embedding later,
            # rather than splitting rows away from headers or dropping cells.
            parts = [text]
            if kind == 'text':
                parts = []
                remaining = text
                while remaining:
                    low, high, best = 1, len(remaining), 0
                    while low <= high:
                        mid = (low + high) // 2
                        if count_tokens(prefix + remaining[:mid]) <= max_tokens:
                            best, low = mid, mid + 1
                        else:
                            high = mid - 1
                    if best == 0:
                        raise ValueError('Section metadata plus one character exceeds token budget')
                    parts.append(remaining[:best])
                    remaining = remaining[best:]
            for part_number, part in enumerate(parts):
                index_text = prefix + part
                flags = list(warnings)
                if count_tokens(index_text) > max_tokens:
                    flags.append('over_token_budget: normalize/split table with repeated headers before embedding')
                identity = json.dumps([source, section, number, end, part_number, part], ensure_ascii=False)
                chunks.append(Chunk(digest(identity), source, section, number, end, kind,
                                    part, index_text, refs, flags))
    return chunks


def expand_context(hits, corpus, max_chars=6000):
    """Hit first, then same-section neighbors and explicit section references.

    Returns whole chunks with provenance; never silently cuts a table. Does not
    resolve pronouns with invented entities or recursively traverse references.
    """
    if max_chars < 1:
        raise ValueError('max_chars must be positive')
    selected, seen, used = [], set(), 0
    candidates = list(hits)
    for hit in hits:
        for candidate in corpus:
            same_section = bool(hit.section) and candidate.section == hit.section
            explicit = any(re.search(r'(?<![\d.])' + re.escape(ref) + r'(?![\d.])', candidate.section)
                           for ref in hit.references)
            if candidate.source == hit.source and (same_section or explicit):
                candidates.append(candidate)
    skipped = []
    for chunk in candidates:
        if chunk.id in seen:
            continue
        seen.add(chunk.id)
        size = len(chunk.index_text)
        if used + size > max_chars:
            skipped.append(chunk.id)
            continue
        selected.append(asdict(chunk))
        used += size
    return {'chunks': selected, 'skipped_budget': skipped, 'characters': used}


def lexical_tokens(text):
    # Explicit CJK character + bigram baseline; production tokenization should
    # be evaluated on the document language, not whitespace-only splitting.
    lower = text.lower()
    latin = re.findall(r'[a-z0-9]+(?:[-_.][a-z0-9]+)*', lower)
    cjk = re.findall(r'[\u3400-\u9fff]+', lower)
    return latin + [token for run in cjk for token in
                    list(run) + [run[i:i+2] for i in range(len(run)-1)]]


def bm25(query, chunks, k=10):
    if k < 1:
        raise ValueError('k must be positive')
    tokens = [Counter(lexical_tokens(c.index_text)) for c in chunks]
    lengths = [sum(t.values()) for t in tokens]
    average = sum(lengths) / len(lengths) if lengths else 1
    scores = []
    for i, counts in enumerate(tokens):
        score = 0.0
        for term in set(lexical_tokens(query)):
            frequency = counts[term]
            if not frequency:
                continue
            df = sum(term in row for row in tokens)
            idf = math.log(1 + (len(tokens)-df+.5)/(df+.5))
            score += idf * frequency * 2.5 / (frequency + 1.5*(.25+.75*lengths[i]/average))
        if score:
            scores.append((i, score))
    return sorted(scores, key=lambda pair: (-pair[1], pair[0]))[:k]


def cosine_rank(query_vector, vectors, k=10):
    if k < 1:
        raise ValueError('k must be positive')
    if not vectors:
        return []
    if any(len(v) != len(query_vector) for v in vectors):
        raise ValueError('Incompatible embedding dimensions')
    qnorm = math.sqrt(sum(x*x for x in query_vector))
    if not qnorm:
        raise ValueError('Zero query vector')
    scores = []
    for i, vector in enumerate(vectors):
        norm = math.sqrt(sum(x*x for x in vector))
        if not norm:
            raise ValueError('Zero document vector')
        score = sum(a*b for a,b in zip(query_vector, vector))/(qnorm*norm)
        scores.append((i, score))
    return sorted(scores, key=lambda pair: (-pair[1], pair[0]))[:k]


def rrf(*rankings, k=10):
    if k < 1:
        raise ValueError('k must be positive')
    scores = Counter()
    for ranking in rankings:
        seen = set()
        for rank, (index, _) in enumerate(ranking, 1):
            if index not in seen:
                scores[index] += 1/(60+rank)
                seen.add(index)
    return sorted(scores, key=lambda pair: (-scores[pair], pair))[:k]


def embed_cached(chunks, backend, cache_path, batch_size=16, batch_tokens=4096):
    """Commit each batch; resume after failure. Cache identity belongs to backend.

    backend: fingerprint, max_tokens, count_tokens(text), encode_documents(texts).
    Fingerprint must capture model/revision/tokenizer/prompt/normalization/precision.
    Bounded batches avoid all-at-once model calls; output vectors still occupy
    memory. For huge corpora, use a persistent ANN/vector store downstream.
    """
    if batch_size < 1 or batch_tokens < 1:
        raise ValueError('Batch limits must be positive')
    started, hits, encoded, calls = time.perf_counter(), 0, 0, 0
    output, pending, pending_keys = [], [], {}
    with sqlite3.connect(cache_path) as db:
        db.execute('CREATE TABLE IF NOT EXISTS embeddings (key TEXT PRIMARY KEY, vector TEXT NOT NULL)')
        for chunk in chunks:
            count = backend.count_tokens(chunk.index_text)
            if count > min(backend.max_tokens, batch_tokens):
                raise ValueError(f'{chunk.id}: {count} tokens exceed model/batch budget; no truncation allowed')
            key = digest(backend.fingerprint + '\n' + chunk.index_text)
            output.append(key)
            row = db.execute('SELECT vector FROM embeddings WHERE key=?', (key,)).fetchone()
            if row:
                hits += 1
            elif key not in pending_keys:
                pending.append((key, chunk.index_text, count))
                pending_keys[key] = True
        batch, total = [], 0
        def flush():
            nonlocal encoded, calls
            if not batch:
                return
            vectors = backend.encode_documents([item[1] for item in batch])
            if len(vectors) != len(batch):
                raise ValueError('Embedding count mismatch')
            dimension = None
            for (key, _, _), vector in zip(batch, vectors):
                vector = [float(v) for v in vector]
                if not vector or not all(math.isfinite(v) for v in vector) or not any(vector):
                    raise ValueError('Invalid embedding')
                dimension = dimension or len(vector)
                if len(vector) != dimension:
                    raise ValueError('Embedding dimensions differ within batch')
                db.execute('INSERT OR REPLACE INTO embeddings VALUES (?,?)', (key, json.dumps(vector)))
            db.commit()
            encoded += len(batch)
            calls += 1
        for item in pending:
            if batch and (len(batch) >= batch_size or total + item[2] > batch_tokens):
                flush()
                batch, total = [], 0
            batch.append(item)
            total += item[2]
        flush()
        vectors = [json.loads(db.execute('SELECT vector FROM embeddings WHERE key=?', (key,)).fetchone()[0])
                   for key in output]
    dimensions = {len(v) for v in vectors}
    if len(dimensions) > 1:
        raise ValueError('Cache contains incompatible dimensions')
    return vectors, {'chunks': len(chunks), 'cache_hits': hits, 'new_unique_embeddings': encoded,
                     'batches': calls, 'seconds': time.perf_counter()-started}


def retrieval_metrics(ranked_ids, relevant_ids, k):
    if k < 1 or not relevant_ids:
        raise ValueError('Need positive k and at least one gold evidence id')
    ranked = list(dict.fromkeys(ranked_ids))[:k]
    relevant = set(relevant_ids)
    found = [i+1 for i, identity in enumerate(ranked) if identity in relevant]
    return {'recall_at_k': len(found)/len(relevant),
            'mrr_at_k': 1/found[0] if found else 0.0}
