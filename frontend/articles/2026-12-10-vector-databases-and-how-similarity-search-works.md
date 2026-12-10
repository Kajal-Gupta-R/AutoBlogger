# Vector Databases and How Similarity Search Works  

---  

## 1. Introduction  

- **Why a new kind of search?**  
  Traditional keyword‑based engines work well on structured text but struggle with unstructured modalities—free‑form prose, photos, audio clips, or video frames. Users now expect “find me anything that looks or sounds like this” rather than “contains these exact words.”  

- **What is a “vector” in ML?**  
  A vector is a dense, fixed‑dimensional array of floating‑point numbers that encodes the semantic essence of a piece of data. In an embedding space, similar items map to points that lie close together.  

- **Problem statement**  
  Given billions of vectors, we must retrieve the *k* most similar ones to a query vector **fast** and **accurately**—a task known as **similarity (nearest‑neighbor) search**.  

---  

## 2. From Raw Data to Embeddings  

### 2.1. What are embeddings?  

- Dense tensors (e.g., 128‑ to 1536‑dimensional) of real numbers.  
- Fixed size regardless of input length, which enables uniform indexing.  

### 2.2. Common models that generate them  

| Modality | Example model | Typical output dim |
|----------|---------------|--------------------|
| Text     | BERT, RoBERTa, OpenAI Ada | 768 – 1536 |
| Images   | CLIP (ViT‑B/32) | 512 |
| Audio    | Whisper, YAMNet | 1024 |
| Multimodal| CLIP‑ViT‑L/14 | 768 |

### 2.3. Pre‑processing steps  

1. **Tokenization / patching** – split text into WordPiece tokens or images into patches.  
2. **Pooling** – mean‑pool, CLS token, or attention pooling to collapse a sequence into a single vector.  
3. **Normalization** – L2‑normalize (`v = v / ‖v‖₂`) for cosine similarity; optionally quantize for storage.  

### 2.4. Storage considerations  

| Aspect | Recommendation |
|--------|----------------|
| Data type | `float32` for training; `float16` or `int8` (via quantization) for production. |
| Dimensionality | Higher dimensions capture nuance but increase index size & latency. 256 – 512 is a sweet spot for many text‑image workloads. |
| Quantization | Product Quantization (PQ) or Scalar Quantization reduces memory 4‑8× with < 1 % recall loss. |

---  

## 3. Core Concepts of Similarity Search  

### 3.1. Distance & similarity metrics  

| Metric | Formula (vectors **a**, **b**) | Typical use |
|--------|--------------------------------|-------------|
| Euclidean (L2) | `‖a − b‖₂` | Metric‑space trees |
| Cosine | `1 − (a·b) / (‖a‖·‖b‖)` | Normalized embeddings |
| Dot‑product | `‑(a·b)` (negative for minimization) | ANN libraries that optimise inner‑product |
| Manhattan (L1) | `‖a − b‖₁` | Rare, but useful for sparse vectors |

### 3.2. Exact vs. Approximate NN (ANN)  

| Approach | Guarantees | Complexity | When to use |
|----------|------------|------------|-------------|
| Exact (brute‑force) | 100 % recall | **O(N·d)** per query | Small datasets (< 1 M vectors) |
| ANN | Probabilistic recall (e.g., 95 %) | Sub‑linear (often **O(log N)** or **O(1)**) | Large‑scale, latency‑critical workloads |

### 3.3. Indexing structures  

- **Flat (brute‑force)** – no index; baseline for recall.  
- **Tree‑based** – KD‑Tree, Ball‑Tree; effective up to ~30 dimensions, degrade beyond.  
- **Graph‑based** – HNSW (Hierarchical Navigable Small World), NSW; state‑of‑the‑art recall‑latency trade‑off for > 30 d.  
- **Hash‑based** – LSH (Locality Sensitive Hashing), PQ (Product Quantization); excellent memory compression, modest recall.  

### 3.4. Trade‑offs  

| Index | Latency | Recall | Memory | Update cost |
|-------|---------|--------|--------|-------------|
| Flat | High (linear) | 100 % | High (raw vectors) | O(1) insert |
| HNSW | Low (few ms) | 95 – 99 % | Moderate (graph + vectors) | Log‑scale insert |
| PQ | Very low (binary ops) | 80 – 95 % | Low (codebooks) | Batch‑only typical |

---  

## 4. Architecture of a Vector Database  

### 4.1. Data‑ingestion pipeline  

```
raw data ──► preprocessing (tokenize/patch) ──► model inference (embed) ──►
normalize & quantize ──► write to vector DB (bulk API)
```

**Example (Python + Milvus)**  

```python
from pymilvus import Collection, connections, FieldSchema, CollectionSchema
import torch, transformers

# 1️⃣ Connect
connections.connect("default", host="localhost", port="19530")

# 2️⃣ Define schema (id + embedding)
fields = [
    FieldSchema(name="id", dtype="INT64", is_primary=True, auto_id=True),
    FieldSchema(name="embedding", dtype="FLOAT_VECTOR", dim=768)
]
schema = CollectionSchema(fields, "text_embeddings")
collection = Collection("faq_embeddings", schema)

# 3️⃣ Load model & tokenizer
model = transformers.AutoModel.from_pretrained(
    "sentence-transformers/all-MiniLM-L6-v2"
)
tokenizer = transformers.AutoTokenizer.from_pretrained(
    "sentence-transformers/all-MiniLM-L6-v2"
)

def embed(texts: list[str]):
    inputs = tokenizer(texts, padding=True, truncation=True, return_tensors="pt")
    with torch.no_grad():
        # CLS token (index 0) represents the whole sentence
        vectors = model(**inputs).last_hidden_state[:, 0, :]
    return vectors.numpy()

# 4️⃣ Insert a batch
vectors = embed(["What is your refund policy?", "How to reset my password?"])
ids = collection.insert([vectors])
print(f"Inserted IDs: {ids}")
```

### 4.2. Index building & maintenance  

- **Offline** – Build once after bulk load (e.g., HNSW with `M=32`, `efConstruction=200`).  
- **Online** – Incremental inserts update the graph locally; periodic compaction merges new nodes to keep `efSearch` optimal.  

### 4.3. Query execution flow  

1. **Client sends query vector** (or raw data → server‑side embed).  
2. **Vector transform** – re‑normalize if the index expects a specific metric.  
3. **Nearest‑neighbor lookup** – traverse the index (HNSW: enter top layer, descend, maintain a candidate pool).  
4. **Post‑filtering** – apply scalar predicates (date range, category) and/or re‑rank with a cross‑encoder.  

### 4.4. Integration points  

| Interface | Typical payload |
|-----------|-----------------|
| REST / gRPC | JSON `{ "vector": [...], "top_k": 10 }` |
| SDKs | Language‑specific client objects (Python, Go, Java, etc.) |
| Hybrid queries | `SELECT * FROM products WHERE category='shoes' ANN_SEARCH(embedding, query_vec, 10)` |

### 4.5. Scaling strategies  

- **Sharding** – Partition by vector hash or by tenant; each shard owns its own index.  
- **Replication** – Read‑only replicas serve low‑latency queries; the primary handles writes and index updates.  
- **GPU‑accelerated indexing** – Use cuBLAS / FAISS‑GPU to construct HNSW or IVF‑PQ in minutes for billions of vectors.  

---  

## 5. Real‑World Use Cases & Best Practices  

### 5.1. Semantic text search  

- **FAQ bots** – Embed both the user query and stored answers; retrieve the top‑k answers, then optionally re‑rank with a cross‑encoder for higher precision.  

**Best practice:** Keep the embedding dimension ≤ 384 for sub‑30 ms latency; monitor *Recall@10* against a labelled relevance set.  

### 5.2. Visual similarity  

- **E‑commerce recommendation** – CLIP embeddings of product photos enable “show me similar items” without manual tags.  

**Tip:** Store the original high‑dim vectors in cold storage; serve from a PQ‑compressed index for sub‑10 ms response time.  

### 5.3. Audio & speech  

- **Voice search** – Whisper‑generated utterance embeddings matched against a catalog of audio clips for music or podcast recommendation.  

**Practice:** Apply segment‑level pooling (mean over 1‑second windows) to keep the vector count manageable.  

### 5.4. Operational checklist  

| Aspect | Recommendation |
|--------|----------------|
| Dimensionality | Start with the model’s default; if latency > 30 ms, try PCA to 128 dim. |
| Ingestion mode | Batch (≥ 10 k vectors) for bulk loads; streaming for real‑time updates, but schedule periodic re‑indexing. |
| Monitoring | Track QPS, p99 latency, and `recall@k` (via a ground‑truth set). Alert on > 5 % recall drop. |
| Security | Encrypt data at rest (AES‑256), use TLS for APIs, enforce RBAC on collections. |
| Compliance | Store PII separately; treat the vector DB as stateless with respect to personal identifiers. |

---  

## 6. Conclusion  

Vector databases are now the backbone of modern similarity search, turning raw, unstructured content into searchable embeddings at scale. By coupling efficient ANN indexes (HNSW, IVF‑PQ) with robust ingestion pipelines and hybrid query capabilities, they deliver low‑latency, high‑recall retrieval across text, images, and audio.

### Emerging trends  

- **Multimodal retrieval** – Joint text‑image‑audio indexes enable “search with any modality.”  
- **Retrieval‑augmented generation (RAG)** – LLMs query vector stores to ground responses in factual data.  
- **On‑device vector stores** – Tiny ANN indexes on mobile/IoT devices for privacy‑preserving search.  

### Call to action  

Pick an open‑source vector DB (e.g., Milvus, Weaviate, Qdrant), load a modest dataset, and run a recall‑vs‑cost benchmark. Iterate on dimensionality, quantization, and index parameters until you meet your latency SLA—then scale out. The future of search is vector‑first; start building today.  