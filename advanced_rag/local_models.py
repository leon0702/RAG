"""Local Ollama embedding and optional explicit cross-encoder scoring."""
import json
import math
import time
from urllib.request import Request, urlopen


def remaining_timeout(limit, deadline=None):
    if deadline is None:
        return limit
    remaining = deadline - time.perf_counter()
    if remaining <= 0:
        raise TimeoutError('Overall task budget exhausted')
    return min(remaining, limit)


def ollama_json(endpoint, path, timeout, body=None):
    data = None if body is None else json.dumps(body).encode()
    request = Request(endpoint.rstrip('/') + path, data=data,
                      headers={'Content-Type': 'application/json'})
    with urlopen(request, timeout=timeout) as response:
        return json.load(response)


class OllamaEmbedding:
    def __init__(self, endpoint, timeout, model='qwen3-embedding:0.6b',
                 document_prompt='', query_prompt=None, max_tokens=2048):
        self.endpoint, self.timeout, self.model = endpoint, timeout, model
        self.max_tokens = max_tokens
        self.deadline = None
        self.document_prompt = document_prompt
        self.query_prompt = query_prompt if query_prompt is not None else (
            'Instruct: Given a question, retrieve passages that answer it\nQuery: '
            if model.startswith('qwen3-embedding:') else '')
        models = ollama_json(endpoint, '/api/tags', timeout)['models']
        digest = next((m['digest'] for m in models if m['name'] == model), None)
        if not digest:
            raise ValueError(f'Embedding model is not installed locally: {model}')
        self.fingerprint = json.dumps({
            'model': model, 'digest': digest, 'num_ctx': max_tokens,
            'document_prompt': document_prompt, 'query_prompt': self.query_prompt,
            'provider': ollama_json(endpoint, '/api/version', timeout)['version'],
        }, sort_keys=True)

    def count_tokens(self, text):
        # Conservative byte guard for ordinary text; server rejects overflow.
        return len((self.document_prompt + text).encode('utf-8')) + 16

    def encode_documents(self, texts):
        return self._embed([self.document_prompt + text for text in texts])

    def encode_query(self, text):
        return self._embed([self.query_prompt + text])[0]

    def _embed(self, texts):
        vectors = ollama_json(self.endpoint, '/api/embed', remaining_timeout(self.timeout, self.deadline), {
            'model': self.model, 'input': texts, 'truncate': False,
            'options': {'num_ctx': self.max_tokens},
        })['embeddings']
        if len(vectors) != len(texts) or not vectors or not vectors[0]:
            raise ValueError('Unexpected embedding shape')
        dimension = len(vectors[0])
        if any(len(row) != dimension or not all(math.isfinite(x) for x in row)
               for row in vectors):
            raise ValueError('Invalid embedding vector')
        return vectors


class LocalReranker:
    """Optional local pair-classification model, e.g. bge-reranker-v2-m3."""
    def __init__(self, path, device, max_tokens):
        from sentence_transformers import CrossEncoder
        if max_tokens < 1:
            raise ValueError('Reranker token limit must be positive')
        self.model = CrossEncoder(path, device=device, max_length=max_tokens,
                                  local_files_only=True)
        self.max_tokens = self.model.max_length

    def score(self, query, chunks):
        """Return finite scores, or None if the model's token budget would truncate a pair."""
        pairs = [(query, chunk.index_text) for chunk in chunks]
        tokenizer = self.model.tokenizer
        if any(len(tokenizer(q, text, truncation=False)['input_ids']) > self.max_tokens
               for q, text in pairs):
            return None
        scores = self.model.predict(pairs)
        if len(scores.shape) != 1 or not all(math.isfinite(score) for score in scores):
            raise ValueError('Reranker must return one finite score per pair')
        return [float(score) for score in scores]

    def rank(self, query, chunks):
        scores = self.score(query, chunks)
        if scores is None:
            return chunks, 'reranker_skipped_token_limit'
        indices = sorted(range(len(chunks)), key=lambda i: -scores[i])
        return [chunks[i] for i in indices], 'reranked'
