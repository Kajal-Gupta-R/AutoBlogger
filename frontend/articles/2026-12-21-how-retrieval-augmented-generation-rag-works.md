# How Retrieval‑Augmented Generation (RAG) Works  

## 1. Introduction  

- **Why vanilla LLMs fall short** – they have a fixed knowledge cutoff, tend to hallucinate, and are limited by their context windows.  
- **What RAG adds** – a live knowledge source that the model can consult, turning pure language generation into *reason‑plus‑facts* inference.  
- **Workflow at a glance** – **retrieve** relevant passages → **augment** the prompt with those passages → **generate** the answer.

---

## 2. Core Concepts  

| Component | Role | Typical implementations |
|-----------|------|--------------------------|
| **Retriever** | Finds the most relevant text chunks for a query. | Dense embeddings (FAISS, Milvus), sparse BM25 (Elasticsearch), or hybrid (dense + sparse) pipelines. |
| **Augmentation** | Inserts the retrieved chunks into the LLM’s context. | Prompt concatenation, special `<context>` tokens, or multi‑turn windowing. |
| **Generator** | Consumes the augmented prompt and produces the final output. | Instruction‑tuned LLMs (e.g., LLaMA‑2‑Chat) or models fine‑tuned on retrieval‑augmented data. |

---

## 3. The Retrieval Pipeline  

### 3.1 Document Store & Indexing  

- **Corpora** – Wikipedia, web crawls, proprietary PDFs, code repositories, etc.  
- **Index structures**  
  - *FAISS* – flat or IVF‑PQ indexes for dense vectors.  
  - *Elasticsearch* – inverted index for BM25.  
  - *Milvus* – cloud‑native vector DB with hybrid‑search support.  

### 3.2 Query Encoding  

1. Tokenize the user query.  
2. Pass the tokens through an embedding model (e.g., `sentence‑transformers/all‑mpnet‑base‑v2` or OpenAI `text‑embedding‑ada‑002`).  
3. Obtain a 768‑dimensional query vector (often L2‑normalized).  

### 3.3 Similarity Search & Ranking  

- **Approximate Nearest‑Neighbor (ANN)** search returns the top‑k nearest document vectors.  
- **Optional re‑ranking** – a cross‑encoder (e.g., `cross‑encoder/ms‑marco‑MiniLM‑L‑6‑v2`) scores query–passage pairs jointly for higher precision.  

### 3.4 Post‑Processing  

| Step | Purpose |
|------|---------|
| **Filtering** | Enforce language, domain, or freshness constraints. |
| **Deduplication** | Remove near‑identical chunks (cosine similarity > 0.95). |
| **Chunking** | Split long passages into ≤ 200‑token windows with overlap to preserve context. |

#### Mini‑pipeline (Python, 🤗 Transformers + FAISS)

```python
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

# 1️⃣ Load encoder and index
embedder = SentenceTransformer("all-mpnet-base-v2")
index = faiss.read_index("wiki_index.faiss")          # pre‑built dense index
doc_texts = np.load("doc_texts.npy", allow_pickle=True)  # id → raw passage

def retrieve(query: str, k: int = 5) -> list[str]:
    # 2️⃣ Encode query
    q_vec = embedder.encode([query], normalize_embeddings=True)
    # 3️⃣ ANN search
    distances, ids = index.search(q_vec, k)
    # 4️⃣ Map ids → passages
    passages = [doc_texts[i] for i in ids[0]]
    return passages

# Example
print(retrieve("What are transformer attention heads?"))
```

---

## 4. Prompt Augmentation  

| Technique | How it works | Best suited for |
|-----------|--------------|-----------------|
| **Prompt template** | `Context: {retrieved}\nQuestion: {query}\nAnswer:` | Simple QA with tight token budgets. |
| **Chunk‑wise injection** | Multiple `<context_i>` blocks, each ≤ 200 tokens, fed sequentially via sliding windows. | Long documents or multi‑turn reasoning. |
| **Hierarchical prompting** | First LLM summarises the top‑k chunks; a second pass generates the final answer. | When raw passages exceed the model’s context window. |
| **Metadata tags** | Prefix each chunk with `Source:{title}` or `<doc_id>` tokens. | Enables citation or provenance tracking. |
| **Token‑budget control** | Truncate to the model’s max input (e.g., 4 k tokens for LLaMA‑2‑7B) or run a lightweight summariser on the retrieved set. | Production latency constraints. |

*Example template*

```
Context:
{retrieved_passage_1}
{retrieved_passage_2}
...
Question:
{user_query}
Answer:
```

---

## 5. Generation Strategies & Fine‑Tuning  

1. **Zero‑shot prompting** – feed the augmented prompt to an instruction‑tuned LLM without extra training.  
2. **RAG‑fine‑tune** – continue pre‑training on `(question, retrieved passages, answer)` triples.  
   - *LoRA adapters* let you adapt a frozen base model cheaply.  
3. **Grounding‑oriented losses**  
   - **Knowledge‑distillation loss** – penalise deviation from a teacher‑generated reference answer that is fully grounded in the retrieved facts.  
   - **Contrastive loss** – treat (question, correct passage) as positive pairs and unrelated passages as negatives.  
4. **Hallucination mitigation**  
   - **Answer verification** – a second pass checks each factual claim against the retrieved set.  
   - **Self‑critique loop** – the model first produces an answer, then a “critique” prompt asks it to flag unsupported statements and regenerate if needed.  

---

## 6. Evaluation & Practical Considerations  

### 6.1 Metrics  

| Metric | What it measures |
|--------|------------------|
| **Recall@k** | Fraction of queries whose ground‑truth passage appears in the top‑k results. |
| **Faithfulness** | FEVER, FACT‑Score, or human‑rated factual consistency. |
| **End‑to‑end QA** | Exact Match (EM) and F1 on benchmarks such as SQuAD or NaturalQuestions. |

### 6.2 Latency & Scalability  

| Component | Typical latency | Optimisation tips |
|-----------|----------------|-------------------|
| Retrieval | 10–50 ms (ANN) | Cache frequent queries; shard the index across GPUs. |
| Generation | 200–500 ms (7 B model) | Int8 quantisation, knowledge distillation, or async batching. |
| End‑to‑end | 250–600 ms | Pipeline parallelism and pre‑fetching of top‑k chunks. |

### 6.3 Security & Privacy  

- **Proprietary documents** – host the vector store on‑premise and enforce TLS + role‑based access.  
- **PII redaction** – run a NER filter on retrieved chunks before injection, or store only hashed identifiers.  

### 6.4 Real‑World Use Cases  

| Domain | Example |
|--------|---------|
| **Customer support** | Retrieve policy documents, augment the ticket description, generate a resolution. |
| **Code assistance** | Pull relevant API snippets from internal repos, embed them in the prompt, produce contextual code suggestions. |
| **Scientific literature QA** | Query a corpus of recent papers, summarise findings, and cite source IDs. |

---

## 7. Conclusion  

- **RAG pipeline recap** – dense/sparse retrieval → prompt augmentation → LLM generation, optionally fine‑tuned for factual grounding.  
- **Impact** – dramatically reduces hallucinations, extends knowledge beyond the model’s training cutoff, and leaves the LLM’s reasoning core untouched.  
- **Emerging trends** – multimodal retrieval (images, tables), dynamic knowledge graphs that evolve in real time, and continuous‑learning loops where user feedback updates the vector store.  
- **Takeaway** – adopt RAG whenever you need up‑to‑date, verifiable answers at scale. Start with a simple retrieve‑then‑prompt setup, then iterate with hybrid retrievers, fine‑tuning, and verification layers to meet production‑grade reliability.