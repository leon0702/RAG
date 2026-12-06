"""Optional real-model adapter. Importing this file does not download a model."""
import json


class SentenceTransformerBackend:
    def __init__(self, model_name, revision, device='cpu', batch_size=16,
                 document_prompt='', query_prompt=''):
        if not revision:
            raise ValueError('Pin an immutable model commit revision for reproducibility')
        from sentence_transformers import SentenceTransformer
        import sentence_transformers
        self.model = SentenceTransformer(model_name, revision=revision, device=device,
                                         local_files_only=True)
        self.max_tokens = self.model.max_seq_length
        self.batch_size = batch_size
        self.document_prompt, self.query_prompt = document_prompt, query_prompt
        self.fingerprint = json.dumps({'model': model_name, 'revision': revision,
            'max_tokens': self.max_tokens, 'document_prompt': document_prompt,
            'normalize': True, 'precision': 'float32',
            'sentence_transformers': sentence_transformers.__version__}, sort_keys=True)

    def count_tokens(self, text, prompt=None):
        prefix = self.document_prompt if prompt is None else prompt
        return len(self.model.tokenizer.encode(prefix + text, add_special_tokens=True, truncation=False))

    def encode_documents(self, texts):
        if any(self.count_tokens(text) > self.max_tokens for text in texts):
            raise ValueError('Document would be truncated')
        return self.model.encode_document(texts, prompt=self.document_prompt,
            batch_size=self.batch_size, normalize_embeddings=True,
            precision='float32', convert_to_numpy=True).tolist()

    def encode_query(self, text):
        if self.count_tokens(text, self.query_prompt) > self.max_tokens:
            raise ValueError('Query would be truncated')
        return self.model.encode_query([text], prompt=self.query_prompt,
            normalize_embeddings=True, precision='float32', convert_to_numpy=True)[0].tolist()
