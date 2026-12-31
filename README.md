<h1 align="center">
  <img src="https://github.com/user-attachments/assets/60afcee1-049a-4d2c-845d-8953b4fae083" alt="" width="120" valign="middle">
  <br>
  Vector Graph RAG
</h1>

<p align="center">
  <strong>Graph RAG with pure vector search — no graph database needed.</strong>
</p>

<p align="center">
  <a href="https://pypi.org/project/vector-graph-rag/"><img src="https://img.shields.io/pypi/v/vector-graph-rag?style=flat-square&color=blue" alt="PyPI"></a>
  <a href="https://pypi.org/project/vector-graph-rag/"><img src="https://img.shields.io/badge/python-%3E%3D3.10-blue?style=flat-square&logo=python&logoColor=white" alt="Python"></a>
  <a href="https://github.com/zilliztech/vector-graph-rag/blob/main/LICENSE"><img src="https://img.shields.io/github/license/zilliztech/vector-graph-rag?style=flat-square" alt="License"></a>
  <a href="https://zilliztech.github.io/vector-graph-rag/"><img src="https://img.shields.io/badge/docs-vector--graph--rag-blue?style=flat-square" alt="Docs"></a>
  <a href="https://github.com/zilliztech/vector-graph-rag/stargazers"><img src="https://img.shields.io/github/stars/zilliztech/vector-graph-rag?style=flat-square" alt="Stars"></a>
  <a href="https://discord.com/invite/FG6hMJStWu"><img src="https://img.shields.io/badge/Discord-chat-7289da?style=flat-square&logo=discord&logoColor=white" alt="Discord"></a>
</p>

> 💡 Encode entities and relations as vectors in [Milvus](https://milvus.io/), retrieve multi-hop evidence with single-pass generative reranking or two-stage Jev scoring, without an iterative search loop.

<p align="center">
  <img src="https://github.com/user-attachments/assets/1185b651-ed72-4408-9dcd-25a74b12835b" alt="Vector Graph RAG Demo" width="800">
</p>

## What’s New

- **Two-stage Jev retrieval reaches the quality–latency Pareto frontier.** See the [evaluation results](evaluation/jev/README.md).

## ✨ Features

- **No Graph Database Required** — Pure vector search with Milvus, no Neo4j or other graph databases needed
- **Configurable Reranking** — Single-pass generative reranking or two-stage Jev relation and passage scoring
- **Knowledge-Intensive Friendly** — Optimized for domains with dense factual content: legal, finance, medical, literature, etc.
- **Zero Configuration** — Uses a single Milvus Lite file by default on Linux and macOS
- **Multi-hop Reasoning** — Subgraph expansion enables complex multi-hop question answering
- **State-of-the-Art Performance** — Two-stage Jev leads the compared baselines on MuSiQue and 2Wiki and reaches the quality–latency Pareto frontier. See the [latest results](evaluation/jev/README.md) and [historical three-dataset evaluation](docs/evaluation.md#historical-results).

## 📦 Installation

```bash
pip install vector-graph-rag
# or
uv add vector-graph-rag
```

**Windows:** The standard installation uses the PyMilvus client without Milvus Lite.
Pass a Milvus server URI or a Zilliz Cloud endpoint instead of a local `.db` path:

```python
from vector_graph_rag import VectorGraphRAG

rag = VectorGraphRAG(milvus_uri="http://localhost:19530")
```

This example assumes a reachable Milvus server. For a local `.db` file, run
the package on Linux or macOS.

<details>
<summary><b>With document loaders (PDF, DOCX, web pages)</b></summary>

```bash
pip install "vector-graph-rag[loaders]"
# or
uv add "vector-graph-rag[loaders]"
```

</details>

<details>
<summary><b>With additional embedding providers</b></summary>

```bash
pip install "vector-graph-rag[hf]"       # HuggingFace transformers
pip install "vector-graph-rag[ollama]"   # Ollama
pip install "vector-graph-rag[jina]"     # Jina AI
pip install "vector-graph-rag[all]"      # all optional providers
# or
uv add "vector-graph-rag[all]"
```

</details>

<details>
<summary><b>With OpenTelemetry tracing</b></summary>

```bash
pip install "vector-graph-rag[observability]"
# or
uv add "vector-graph-rag[observability]"
```

</details>

## 🚀 Quick Start

```python
from vector_graph_rag import VectorGraphRAG

rag = VectorGraphRAG()  # reads OPENAI_API_KEY from environment

rag.rebuild_texts([
    "Albert Einstein developed the theory of relativity.",
    "The theory of relativity revolutionized our understanding of space and time.",
])

result = rag.query("What did Einstein develop?")
print(result.answer)
```

> **Note:** Set `OPENAI_API_KEY` environment variable before running.

<details>
<summary>📄 <b>With pre-extracted triplets</b> — click to expand</summary>

Skip LLM extraction if you already have knowledge graph triplets:

```python
rag.rebuild_documents_with_triplets([
    {
        "passage": "Einstein developed relativity at Princeton.",
        "triplets": [
            ["Einstein", "developed", "relativity"],
            ["Einstein", "worked at", "Princeton"],
        ],
    },
])
```

</details>

<details>
<summary>🔄 <b>Incremental document updates</b> — click to expand</summary>

Use `upsert_documents_by_source()` when a source file, message, or page is
created or modified. In Vector Graph RAG, a `Document` is a passage/chunk; the
source object is identified by `metadata["source"]` or the explicit `source`
argument. The method replaces only that source's chunks and graph references.
Source-level writes are not transactionally atomic, but the same upsert/delete
operation can be retried after an interruption to converge the source back to a
consistent state.
See the [Incremental Updates guide](docs/guides/incremental-updates.md) for parser
integration, source key design, and retry recommendations.

```python
from langchain_core.documents import Document

rag.upsert_documents_by_source(
    documents=[
        Document(
            page_content="Einstein developed relativity at Princeton.",
            metadata={
                "source": "file:file-123",
                "triplets": [
                    ["Einstein", "developed", "relativity"],
                    ["Einstein", "worked at", "Princeton"],
                ],
            },
        ),
    ],
    extract_triplets=False,
)

rag.delete_documents_by_source("file:file-123")
```

> **Migration note:** v0.1.5 exposed `upsert_documents(document_id=...)` and
> `delete_documents(document_id)`. These names were removed in v0.2.0 because
> `Document` means passage/chunk in this project. Use the `*_by_source()` APIs
> shown above.

The legacy `add_*` ingestion helpers rebuild the full knowledge base and are planned
for removal in v1.0.0. For explicit full refreshes, use `rebuild_texts()`,
`rebuild_documents()`, or `rebuild_documents_with_triplets()`.

</details>

<details>
<summary>📈 <b>OpenTelemetry tracing</b> — click to expand</summary>

Vector Graph RAG can emit OpenTelemetry spans for ingestion, loaders,
embeddings, Milvus operations, retrieval, and generation. Configure the
OpenTelemetry SDK/exporter in your application, then attach request context
around RAG calls:

```python
from vector_graph_rag import VectorGraphRAG, observability_context

rag = VectorGraphRAG(collection_prefix="my_project")

with observability_context(
    request_id="req-123",
    tenant_id="tenant-a",
    graph_name="my_project",
    source="file-123",
):
    rag.upsert_documents_by_source(chunks, source="file-123")
```

The built-in spans avoid document text, prompts, query text, generated answers,
filters, and full URLs by default. See the
[Observability guide](docs/guides/observability.md) for setup details.

</details>

<details>
<summary>🌐 <b>Import from URLs and files</b> — click to expand</summary>

```python
from vector_graph_rag import VectorGraphRAG
from vector_graph_rag.loaders import DocumentImporter

# Import from URLs, PDFs, DOCX, etc. (with automatic chunking)
importer = DocumentImporter(chunk_size=1000, chunk_overlap=200)
result = importer.import_sources([
    "https://en.wikipedia.org/wiki/Albert_Einstein",
    "/path/to/document.pdf",
    "/path/to/report.docx",
])

rag = VectorGraphRAG(milvus_uri="./my_graph.db")
rag.rebuild_documents(result.documents, extract_triplets=True)

result = rag.query("What did Einstein discover?")
print(result.answer)
```

</details>

<details>
<summary>⚙️ <b>Custom configuration</b> — click to expand</summary>

```python
rag = VectorGraphRAG(
    milvus_uri="./my_data.db",          # or remote Milvus / Zilliz Cloud
    llm_model="gpt-4o",
    embedding_provider="openai",
    embedding_model="text-embedding-3-large",
    collection_prefix="my_project",     # isolate multiple datasets
)
```

All settings can also be configured via environment variables with `VGRAG_` prefix or a `.env` file:

```bash
VGRAG_LLM_MODEL=gpt-4o
VGRAG_EMBEDDING_PROVIDER=openai
VGRAG_EMBEDDING_MODEL=text-embedding-3-large
VGRAG_MILVUS_URI=http://localhost:19530
```

</details>

> 📖 Full Python API reference → [Python API docs](https://zilliztech.github.io/vector-graph-rag/reference/python-api/)

## 🔬 How It Works

**Indexing:**

```
Documents → Triplet Extraction (LLM) → Entities + Relations → Embedding → Milvus
```

**Query:**

```
Question → Entity Extraction → Vector Search → Subgraph Expansion → LLM Reranking → Answer
```

**Example:** *"What did Einstein develop?"*

1. Extract entity: `Einstein`
2. Vector search finds similar entities and relations in Milvus
3. Subgraph expansion collects neighboring relations
4. **Single-pass LLM reranking** selects the most relevant passages
5. Generate answer from selected passages

> 📖 Detailed pipeline walkthrough with diagrams → [How It Works](https://zilliztech.github.io/vector-graph-rag/architecture/how-it-works/) · [Design Philosophy](https://zilliztech.github.io/vector-graph-rag/architecture/design-philosophy/)

## 📊 Evaluation Results

### Historical evaluation — before September 2026

Before introducing Jev, we evaluated Vector Graph RAG on three multi-hop QA benchmarks (Recall@5):

<p align="center">
  <img src="https://github.com/user-attachments/assets/221a0c8d-a414-4234-ac8b-ba4223aaa2cc" alt="Recall@5: Naive RAG vs Vector Graph RAG" width="700">
</p>

| Method | MuSiQue | HotpotQA | 2WikiMultiHopQA | Average |
|--------|---------|----------|-----------------|---------|
| Naive RAG | 55.6% | 90.8% | 73.7% | 73.4% |
| IRCoT + HippoRAG¹ | 57.6% | 83.0% | 93.9% | 78.2% |
| HippoRAG 2² | **74.7%** | **96.3%** | 90.4% | 87.1% |
| **Vector Graph RAG** | 73.0% | **96.3%** | **94.1%** | **87.8%** |

¹ [HippoRAG (NeurIPS 2024)](https://arxiv.org/abs/2405.14831)  ² [HippoRAG 2 (2025)](https://arxiv.org/abs/2502.14802)

> 📖 Detailed analysis and reproduction steps → [Evaluation](https://zilliztech.github.io/vector-graph-rag/evaluation/)

### Latest evaluation — October 2026: two-stage Jev

**Two-stage Jev reaches the quality–latency Pareto frontier.**

**Jev 1.14 achieves 86.61% average Recall@5**, the highest among the compared methods, with **approximately 4.9 seconds of estimated direct API latency**. On MuSiQue and 2Wiki (1,000 questions each), two-stage Jev reaches the Pareto frontier using the displayed timings. This two-dataset result is separate from the historical three-dataset average above.

![Quality and additional model latency](docs/assets/evaluation/quality-latency.png)

See [Evaluation Results](evaluation/jev/README.md) for the gains over relation-only Jev and other baselines, timing details and reproduction instructions.

## 🗄️ Milvus Backend

Just change `milvus_uri` to switch between deployment modes:

**Milvus Lite** (default on Linux and macOS) — zero config, single-process, data stored in a local file. Great for prototyping and small datasets:

```python
rag = VectorGraphRAG(milvus_uri="./my_graph.db")  # just works
```

⭐ **Zilliz Cloud** — fully managed, [free tier available](https://cloud.zilliz.com/signup?utm_source=github&utm_medium=referral&utm_campaign=vector-graph-rag-readme) — [sign up](https://cloud.zilliz.com/signup?utm_source=github&utm_medium=referral&utm_campaign=vector-graph-rag-readme) 👇:

```python
rag = VectorGraphRAG(
    milvus_uri="https://in03-xxx.api.gcp-us-west1.zillizcloud.com",
    milvus_token="your-api-key",
)
```

<details>
<summary>⭐ Sign up for a free Zilliz Cloud cluster</summary>

You can [sign up](https://cloud.zilliz.com/signup?utm_source=github&utm_medium=referral&utm_campaign=vector-graph-rag-readme) on Zilliz Cloud to get a free cluster and API key.

![Sign up and get API key](https://raw.githubusercontent.com/zilliztech/CodeIndexer/master/assets/signup_and_get_apikey.png)

</details>

<details>
<summary>Self-hosted Milvus Server (Docker) — for advanced users</summary>

If you need a dedicated Milvus instance for multi-user or team environments, you can deploy Milvus standalone with Docker Compose. This requires Docker and some infrastructure knowledge. See the [official installation guide](https://milvus.io/docs/install_standalone-docker-compose.md) for detailed steps.

```python
rag = VectorGraphRAG(milvus_uri="http://localhost:19530")
```

</details>

## 🖥️ Frontend & REST API

Vector Graph RAG includes a React-based frontend for interactive graph visualization and a FastAPI backend.

```bash
# Backend
uv sync --extra api
uv run uvicorn vector_graph_rag.api.app:app --host 0.0.0.0 --port 8000

# Frontend
cd frontend && npm install && npm run dev
```

<p align="center">
  <img src="https://github.com/user-attachments/assets/8cc8e594-aed7-4ef5-8c3b-e5ff54275b64" alt="Frontend — interactive graph visualization with 4-step retrieval" width="800">
</p>

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/health` | GET | Health check |
| `/api/graphs` | GET | List available graphs |
| `/api/graph/{name}/stats` | GET | Get graph statistics |
| `/api/query` | POST | Query the knowledge graph |
| `/api/documents` | POST | Add documents |
| `/api/import` | POST | Import from URLs/paths |
| `/api/upload` | POST | Upload files |

See API docs at `http://localhost:8000/docs` after starting the server.

> 📖 Full endpoint reference → [REST API docs](https://zilliztech.github.io/vector-graph-rag/reference/rest-api/) · [Frontend guide](https://zilliztech.github.io/vector-graph-rag/guides/frontend/)

## 📚 Links

- [Documentation](https://zilliztech.github.io/vector-graph-rag/) — full guides, API reference, and architecture details
- [How It Works](https://zilliztech.github.io/vector-graph-rag/architecture/how-it-works/) — pipeline walkthrough with diagrams
- [Design Philosophy](https://zilliztech.github.io/vector-graph-rag/architecture/design-philosophy/) — why pure vector search, no graph DB
- [Milvus](https://milvus.io/) — the vector database powering Vector Graph RAG
- [FAQ](https://zilliztech.github.io/vector-graph-rag/faq/) — common questions and troubleshooting

## Contributing

Bug reports, feature requests, and pull requests are welcome! For questions and discussions, join us on [Discord](https://discord.com/invite/FG6hMJStWu).

## 📄 License

[MIT](LICENSE)
