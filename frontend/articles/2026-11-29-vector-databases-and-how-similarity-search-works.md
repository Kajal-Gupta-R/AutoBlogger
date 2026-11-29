# Vector Databases and How Similarity Search Works  

---  

## 1. Introduction  

- **Why now?**  
  The past few years have seen an explosion of high‑dimensional data: text embeddings from large language models, visual embeddings from multimodal networks, audio fingerprints, graph node vectors, and more. Traditional relational stores struggle to answer “find the most similar items” queries at scale.  

- **What is a vector database?**  
  A purpose‑built storage and query engine that persists dense vectors (and optional payload metadata) and provides fast similarity search (nearest‑neighbor lookup).  

- **Pipeline preview**  

  1. **Encode** raw data → vector.  
  2. **Index** vectors for efficient lookup.  
  3. **Search** a query vector → candidate set.  
  4. **Re‑rank** (optional) and return the top‑k results.  

---  

## 2. Foundations of Vector Representations  

### 2.1 From raw data to vectors  

| Modality | Typical models |
|----------|----------------|
| Text | BERT, RoBERTa, OpenAI `text‑embedding‑ada‑002`, etc. |
| Images | CLIP, ResNet, Vision Transformers |
| Audio | wav2vec, HuBERT |
| Graphs | GraphSAGE, GAT |
| Tabular | Autoencoders, TabNet |

### 2.2 Properties of embedding spaces  

| Property | Typical behavior |
|----------|-------------------|
| **Dimensionality** | 64 – 4096 for modern models; higher dimensions increase storage and index cost. |
| **Sparsity vs. density** | Learned embeddings are usually dense (most values non‑zero). |
| **Metric friendliness** | Embeddings are often L2‑normalized, making cosine similarity equivalent to inner product. |

### 2.3 Common similarity/distance metrics  

- **Cosine similarity** – `cos θ = (a·b) / (‖a‖ ‖b‖)`. Preferred when vectors are L2‑normalized.  
- **Euclidean (L2) distance** – `‖a‑b‖₂`. Works well for unnormalized embeddings.  
- **Inner product** – identical to cosine for normalized vectors; many ANN libraries optimize for max‑inner‑product.  
- **Manhattan (L1), Jaccard, Hamming** – niche cases (sparse binary vectors, set similarity).  

---  

## 3. Core Concepts of Similarity Search  

### 3.1 Exact vs. Approximate Nearest Neighbor (ANN) search  

| Aspect | Exact NN | Approximate NN |
|--------|----------|----------------|
| **Accuracy** | 100 % recall | Tunable (e.g., 95 % recall) |
| **Latency** | Linear scan → O(N) | Sub‑millisecond for millions of vectors |
| **Memory** | No extra structures | Index overhead (often 5‑30 × data size) |

### 3.2 Indexing structures  

| Structure | Typical use‑case | Highlights |
|-----------|------------------|------------|
| **Tree‑based** (KD‑Tree, Ball Tree) | ≤ 30‑dim data | Fast exact search; degrades quickly with dimensionality. |
| **Hash‑based** (LSH) | High‑dim, binary‑like vectors | Probabilistic guarantees; simple implementation. |
| **Graph‑based** (HNSW, NSW) | General‑purpose ANN | Small‑world navigation → high recall, logarithmic search cost. |
| **Quantization** (PQ, OPQ, IVF) | Very large collections | Compress vectors → lower memory; trade accuracy for speed. |

### 3.3 Query workflow  

1. **Encode** the user query (text, image, etc.) with the same model that generated the stored vectors.  
2. **Retrieve** a candidate set from the index (e.g., top‑k from HNSW).  
3. **Re‑rank** (optional) by computing the exact distance on the original vectors for higher precision.  
4. **Return** the final top‑k IDs and associated payloads.  

---  

## 4. Architecture of Modern Vector Databases  

### 4.1 Storage layer  

- **Persistent vectors** – often stored in columnar formats (Parquet, Arrow) or object stores (S3, MinIO) for durability.  
- **Metadata coupling** – each vector has a primary key and optional payload (JSON, tags, timestamps).  

### 4.2 Index management  

- **Dynamic updates** – inserts, deletes, and upserts trigger incremental index rebuilds or lazy background re‑balancing.  
- **Multi‑index strategies** – e.g., a coarse IVF index for filtering + a fine‑grained HNSW for final ANN, giving a hybrid of speed and recall.  

### 4.3 Query engine  

- **Distributed routing** – queries are sharded by vector‑ID hash; a coordinator aggregates results from the relevant shards.  
- **GPU/CPU acceleration** – libraries such as FAISS, CuVS, or custom CUDA kernels can be plugged in for massive parallel distance calculations.  

### 4.4 Ecosystem integrations  

| Integration | Typical API |
|-------------|-------------|
| **REST / gRPC** | Language‑agnostic endpoints (`/search`, `/upsert`, …) |
| **LangChain** | `VectorStore` interface for LLM‑driven retrieval |
| **Milvus SDK** | Python, Java, Go, Node clients |
| **Pinecone client** | Managed service with simple `upsert`/`query` calls |
| **Feature stores** | Direct ingestion from Spark, Flink, or Delta Lake pipelines |

---  

## 5. Practical Considerations & Best Practices  

### 5.1 Choosing the right metric  

| Use case | Recommended metric |
|----------|--------------------|
| Text similarity | Cosine (vectors usually L2‑normalized) |
| Image retrieval | Inner product or Euclidean (depends on model output) |
| Binary hash codes | Hamming distance |

### 5.2 Selecting an indexing algorithm  

| Data size | Dimensionality | Latency SLA | Recommended index |
|-----------|----------------|-------------|-------------------|
| < 1 M | ≤ 50 | < 10 ms | KD‑Tree (exact) |
| 1 M – 100 M | 128 – 512 | < 5 ms | HNSW (M≈16, efConstruction≈200) |
| > 100 M | > 256 | < 2 ms | IVF‑PQ (nlist≈4096, nprobe≈10) + optional HNSW overlay |

### 5.3 Managing index freshness  

- **Batch ingestion** – accumulate vectors and rebuild the index nightly (cost‑effective for static catalogs).  
- **Real‑time ingestion** – use incremental HNSW insertion or a “write‑ahead” log that merges into the main index every few seconds.  

### 5.4 Evaluating quality  

- **Recall@k** – fraction of true nearest neighbors recovered.  
- **Precision@k** – relevance of returned items.  
- **MRR (Mean Reciprocal Rank)** – useful for recommendation ranking.  
- **Latency** – 95‑th‑percentile response time under realistic load.  

#### Example: FAISS (local) vs. Milvus (managed)

```python
# ---------- FAISS (local) ----------
import faiss, numpy as np

dim = 384
vectors = np.random.random((100_000, dim)).astype('float32')
index = faiss.IndexFlatIP(dim)          # exact inner‑product search
index.add(vectors)

query = np.random.random((1, dim)).astype('float32')
D, I = index.search(query, k=5)          # D = similarities, I = ids
print("FAISS top‑5 ids:", I[0])

# ---------- Milvus (managed) ----------
from pymilvus import Collection, FieldSchema, CollectionSchema, DataType, connections

connections.connect(host="localhost", port="19530")

schema = CollectionSchema([
    FieldSchema(name="id", dtype=DataType.INT64, is_primary=True),
    FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=dim)
])
col = Collection(name="demo_vectors", schema=schema)

col.insert([list(range(len(vectors))), vectors.tolist()])
col.create_index(
    field_name="embedding",
    params={"metric_type": "IP", "index_type": "IVF_FLAT", "params": {"nlist": 1024}}
)

search_params = {"metric_type": "IP", "params": {"nprobe": 10}}
results = col.search(query.tolist(), "embedding", param=search_params, limit=5)
print("Milvus top‑5 ids:", [r.id for r in results[0]])
```

### 5.5 Scaling strategies  

- **Horizontal sharding** – split the vector space by a hash of the primary key; each shard runs its own index.  
- **Replica sets** – read‑only replicas for low‑latency queries; writes go to a primary node.  
- **Hybrid cloud/on‑prem** – keep hot vectors on‑prem with GPU acceleration, and sync cold archives to a managed cloud service for cost efficiency.  

---  

## 6. Conclusion  

Vector databases bridge the gap between dense, high‑dimensional embeddings and sub‑millisecond similarity queries. By persisting vectors, coupling them with rich metadata, and exposing ANN indexes (HNSW, IVF‑PQ, etc.), they enable real‑time semantic search, recommendation, and anomaly detection at scale.

The ecosystem is evolving rapidly: new hardware (TPUs, dedicated vector accelerators), open‑source projects (Milvus, Weaviate, Qdrant, FAISS), and managed services (Pinecone, Zilliz Cloud) are lowering the barrier to entry.

**Next step:** pick a starter DB (e.g., Milvus or Weaviate), load a modest dataset of text or image embeddings, experiment with at least two index types (HNSW vs. IVF‑PQ), and measure recall vs. latency. Iterate until you meet your SLA, then scale out with sharding or a managed offering.

Happy vector searching!