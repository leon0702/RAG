# Document-aware Agentic RAG

本機瀏覽器介面 · [安裝、三項練習與驗證](LOCAL-LAB.zh-TW.md)

M4.1: [非 Agent 操作與導讀](M41-GUIDE.zh-TW.md) · [驗證結果](M41-VERIFICATION.zh-TW.md).

M4: [統一 CLI 與五分鐘展示](M4-GUIDE.zh-TW.md) · [端到端驗證](M4-VERIFICATION.zh-TW.md).

[M2 multimodal mode](M2-GUIDE.zh-TW.md) adds controlled Ollama page inspection and a
serial text-versus-vision evaluation protocol.

[M1.1 evidence reliability](M11-GUIDE.zh-TW.md) adds a separate adaptive mode and a
three-way evaluation on the Panasonic NB-H3203 Traditional Chinese manual.

Use the [M1 guide and interview walkthrough](M1-GUIDE.zh-TW.md) for the current
CLI, architecture, evaluation workflow, and model configuration. See the
[M1 verification record](M1-VERIFICATION.zh-TW.md) for measured results.
The core runs on Python 3.9+. Optional dependency support depends on the selected releases.

This is a separate, optional implementation. The original `RAG.ipynb`,
`document_intelligence_process.ipynb`, `README.md` and `requirement.txt` are untouched.
The notebook already implements BM25 + FAISS hybrid retrieval and a BGE reranker;
these are existing capabilities, not improvements claimed by this extension.

## Quick start: no credentials or model downloads

Run from the repository root:

```bash
python -m unittest discover -s advanced_rag/tests -v
python -m advanced_rag search advanced_rag/examples/manual.md '此設備 操作條件' --k 1
python -m advanced_rag search advanced_rag/examples/manual.md AX-17 --raw-chunks
```

Without `--model`, retrieval is **lexical only** and the chunk budget is measured
in characters, not model tokens. The fixture diagram is intentionally absent:
its caption is not visual evidence. The `search` command emits chunks/context; the optional `ask` command below generates answers.

## What is implemented

- Markdown heading hierarchy and source line ranges; deterministic chunk IDs.
- Deterministic source/section prefixes as indexing context. This is **not**
  LLM-generated Anthropic Contextual Retrieval and does not perform coreference
  resolution. A heading can clarify “此設備”; an ambiguous antecedent still needs
  neighboring evidence, human review, or a separately evaluated resolver.
- Atomic pipe tables. Oversized tables fail embedding rather than losing rows;
  normalize them into row groups with repeated headers before indexing.
- Same-section expansion plus explicit numeric references (`第 2.1 節`,
  `section 2.1`, `段落2.1`) within the same source, with a context budget and
  skipped-ID reporting. One-hop only; duplicate section numbering can be ambiguous.
- BM25 with a simple CJK character/bigram tokenizer; optional dense cosine + RRF.
- SQLite content cache, model fingerprinting, batch count/token limits, per-batch
  commit/resume, finite/nonzero vector checks and no silent model truncation.
- Retrieval Recall@K / MRR@K helpers and a tiny runnable smoke benchmark.
- Optional local PDF extraction with page PNGs, tables, source manifest and explicit
  OCR/visual interpretation warnings. It is a baseline, not semantic layout parsing.

## Optional PDF path

Use a **new virtual environment**, separate from legacy notebook dependencies:

```bash
python -m venv .venv-advanced
# Activate the environment using your operating system's command.
python -m pip install -r advanced_rag/requirements.txt
python -m advanced_rag pdf input.pdf extracted-manual
python -m advanced_rag search extracted-manual/document.md 'pressure'
```

`extracted-manual` must not exist, preventing accidental replacement. PDF is
processed one page at a time and output is streamed. Every page is saved for
later visual inspection; page images are **not interpreted or visually indexed**.
Table detection/reading order must be checked, especially multi-column layouts,
merged cells and scanned documents. Page headings retain page provenance, but
PDF semantic heading recovery, cross-page table stitching, and OCR are not
implemented. For those, supply reviewed Markdown from a layout/OCR service.
Exported page images consume disk; this command has no parsing resume/checkpoint.
Markdown line numbers refer to normalized text, not PDF coordinates.

## Real embeddings, with explicit configuration

Use an immutable Hugging Face model revision/commit SHA. Check the model card for
language coverage, document/query instructions, input limit, and hardware needs.
No `trust_remote_code` is enabled. Example (replace the revision placeholder):

```bash
python -m advanced_rag search advanced_rag/examples/manual.md 'maximum pressure' \
  --model sentence-transformers/all-MiniLM-L6-v2 \
  --revision MODEL_COMMIT_SHA --device cpu \
  --max-tokens 200 --batch-size 16 --batch-tokens 2048 \
  --cache minilm-cache.sqlite
```

Supply `--document-prompt` / `--query-prompt` if required by the model. Explicit
empty prompts disable implicit prompt defaults, making token accounting auditable.
Different model/revision/prompt/token limits/library version produce separate
cache identities. Document and query embeddings use the same model revision;
query/document prompts may intentionally differ. Changing the model requires a
new corpus embedding/index; vectors from different models must not be mixed even
if their dimensions match. Exact model determinism also requires locking hardware
and dependency versions; the provided requirements are compatibility ranges.

The tokenizer counts the **actual prefixed input**, special tokens and explicit
prompt. Oversized tables and queries raise errors instead of silent truncation.
Batch failure propagates; reduce batch size after OOM and rerun with the same
cache. Cloud API quota-aware retry/backoff is not implemented by this local adapter.

## Scale and speed are separate from quality

- Measure PDF parsing, embedding and index construction separately; a slow parser
  is not an embedding bottleneck. Report cold-cache and warm-cache timings.
- Batch by token budget and count; tune on the real device. No speedup claimed.
- Cache by content + encoder identity; a failed later batch does not erase earlier
  commits. Changed metadata is part of embedding text and therefore invalidates it.
- Never embed an entire thousand-page document as one vector. Keep searchable
  chunks and reconstruct context after retrieval. Whole-table rejection is an
  explicit preparation task, not a guarantee every arbitrary PDF will index.
- This small extension still keeps normalized chunks, pending inputs and final
  vectors in RAM; dense search is exhaustive and BM25 is a reference implementation.
  It is **not** an out-of-core or million-chunk search engine. Use persistent
  FAISS/ANN or a vector database for larger deployments. Parent expansion is a scan.

## Evaluate before calling it an improvement

```bash
python -m advanced_rag.benchmark
```

The benchmark only checks lexical retrieval + section expansion on a synthetic
manual. Gold labels are **evidence chunks**, not answer text matches. Expanded
Recall@K measures how much gold evidence was recovered after context expansion,
using the same retrieval K; expansion can add evidence outside the top K. Do not
compare it to raw Recall@K without reporting the additional context budget.
It does not validate real embeddings, LLM answers, OCR or multimodal quality.

For a real comparison, label held-out questions with source pages/sections:
local facts, exact identifiers, cross-section references, tables, images, and
unanswerable queries. Preserve the original notebook as the baseline; hold the
LLM fixed when comparing parsers/embedders and hold the retrieved evidence fixed
when comparing LLMs. Then evaluate the final combinations. Record evidence
Recall@K, ranking, answer correctness, citation support, abstention, p50/p95
latency, throughput and cost. Tune on a development set, report on a held-out set.

## How to use context with the existing notebook

This extension does not modify notebook execution or add a second reranker.
After review, `context['chunks']` can be converted to LangChain `Document`s,
keeping `text` as original evidence and source/section/line metadata for citations.
The current CLI can print JSON context for manual inspection. The existing BGE
reranker can be applied to the hybrid candidate pool **before** context expansion;
no new LangChain integration is claimed or tested here.

## Deliberately deferred

GraphRAG, generated contextual summaries, visual retrieval (ColPali), VLM answering,
automatic table partitioning, cloud embedding adapters, persistent ANN indexing
and production deployment. A basic native text Agent is available below; it
does not implement a dedicated query-decomposition planner.
Adding all techniques at once would prevent meaningful attribution of gains.

## Primary references

- [Sentence Transformers model APIs](https://www.sbert.net/docs/package_reference/sentence_transformer/model.html)
- [MiniLM model card and truncation limit](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
- [Contextual Retrieval](https://www.anthropic.com/research/contextual-retrieval)
- [ColPali paper](https://arxiv.org/abs/2407.01449)
- [Microsoft GraphRAG query types](https://microsoft.github.io/graphrag/query/overview/)

## Pre-M1 development notes

The CLI details below describe the initial implementation from PR #1.
The M1 guide above documents the current defaults and commands.

See [整合架構與實作狀態（繁體中文）](ARCHITECTURE.zh-TW.md) for the complete design,
including GraphRAG/multimodal contracts, deferred capabilities and honest status.
Text generation and the native tool-calling loop are implemented in `agent.py`.
They are not integrated into the old notebook and real-model quality is unverified.

With your existing Ollama server and a tool-capable model already available:

```bash
python -m advanced_rag.ask advanced_rag/examples/manual.md '此設備的壓力上限是多少？' --mode agent --output agent-run.json
python -m advanced_rag.ask advanced_rag/examples/manual.md '此設備的壓力上限是多少？' --mode baseline --output baseline-run.json
```

Default retrieval is explicitly **lexical only**. To use cached hybrid retrieval,
add `--embedding-model MODEL --revision COMMIT_SHA --device cuda`; explicit
`--document-prompt` / `--query-prompt` are available for model-specific instructions.
No new reranker runs in this CLI; the original notebook retains BGE reranking.
The model can call `search_documents` and `read_section`; graph/visual tools are
not advertised because they do not exist yet. Run files contain source evidence:
keep them outside public git unless their contents are intended to be public.
No credentials are written into source. `--output` requires a new filename.

The model must emit final JSON (`status`, `answer`, `citations`). Malformed JSON,
unread/unknown citations, image-only citations and exceeded budgets do not count
as successful answers. Citation checking proves membership, not semantic support.
`--max-steps`, `--max-tool-calls`, `--context-chars`, `--total-context-chars` and
`--timeout` configure limits; character limits are not exact model token budgets.
Prompt-injection resistance, model context overflow and semantic grounding need
real adversarial/evaluation testing. The baseline has a single evidence-call
budget; the agent can use multiple calls, so report additional context and cost.

Export a successful real run with a human-reviewed reference (synthetic example):

```bash
python -m advanced_rag.evaluation agent-run.json --reference 'Maximum pressure is 8 bar.' --output reviewed-eval.jsonl
```

Optional external LLM judge, **only when explicitly invoked**:

```bash
python -m pip install -r advanced_rag/requirements-eval.txt
# Configure OPENAI_API_KEY in the environment; never commit it.
python -m advanced_rag.ragas_eval reviewed-eval.jsonl --judge-model YOUR_JUDGE_MODEL --allow-external-judge --output scores.json
```

This sends the evaluation data to the configured provider and may incur API
costs; ChatGPT subscriptions do not configure API credentials. Adapter targets
the Ragas 0.4 collections API: ContextPrecision, ContextRecall, Faithfulness,
FactualCorrectness. Real Ragas installation/judge execution is not validated in
this environment; API compatibility and scoring require local verification.
Missing/failed results are not silently converted to zero or a passing score.
Do not use the synthetic manual as a real-world performance claim.

References:
- [Ollama native tool calling](https://docs.ollama.com/capabilities/tool-calling)
- [Ragas collections ContextPrecision](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/context_precision/)
