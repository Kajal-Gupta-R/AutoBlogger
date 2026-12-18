# Embeddings – Turning Text into Numbers That Capture Meaning  

---  

## Introduction  

- **Why raw text isn’t directly usable** – Most machine‑learning algorithms expect fixed‑size numeric tensors. Plain strings have variable length, ambiguous encoding, and no notion of similarity, so they must be transformed before a model can consume them.  
- **Embedding in one sentence** – An embedding is a dense, continuous vector that encodes a piece of text (word, sub‑word, sentence, or document) such that semantically similar texts are close together in the vector space.  
- **High‑level pipeline**  

  ```text
  raw text → tokenizer → token IDs → model → embedding vectors → downstream task
  ```  

- **What you’ll learn**  

  1. Classic static word‑level embeddings and their limits.  
  2. Modern contextual embeddings built on Transformer architectures.  
  3. How to generate, fine‑tune, and integrate embeddings in real applications.  
  4. Evaluation metrics and production‑ready best practices.  

---  

## 1. Foundations of Text Representation  

### 1.1 One‑Hot and Bag‑of‑Words Recap  

| Method      | Representation                     | Strengths                               | Limitations                                                            |
|-------------|------------------------------------|----------------------------------------|-------------------------------------------------------------------------|
| **One‑hot** | Binary vector of vocabulary size   | Simple, fully interpretable            | Extremely sparse, no similarity information, size grows with vocab    |
| **Bag‑of‑Words (BoW)** | Term‑frequency (or TF‑IDF) vector | Captures word counts, easy to compute | Still high‑dimensional, ignores order, no semantic similarity          |

### 1.2 The Notion of a **Semantic Space**  

A semantic space is a geometric embedding where Euclidean or cosine distance reflects linguistic similarity (e.g., “king – queen ≈ man – woman”). The goal is to map discrete symbols to points that obey such relational constraints.

### 1.3 Desired Properties of Good Embeddings  

- **Dense** – Hundreds of dimensions, not millions.  
- **Continuous** – Small meaning changes produce small vector changes.  
- **Similarity‑preserving** – Cosine similarity aligns with human judgments of relatedness.  
- **Compositional** – Vectors for phrases or sentences can be derived from constituent token vectors (e.g., via pooling).  

---  

## 2. Classic Embedding Techniques  

### 2.1 Word2Vec (CBOW & Skip‑gram)  

- **Intuition** – Predict a word from its context (CBOW) or predict context words from a target (Skip‑gram).  
- **Training objective** – Maximize the probability of observed word‑context pairs while minimizing that of randomly sampled negative pairs (negative sampling).  
- **Result** – A lookup table `W ∈ ℝ^{|V|×d}` where each row is a word vector.  

### 2.2 GloVe  

- **Idea** – Factorize a global word‑co‑occurrence matrix `X`.  
- **Objective**  

  \[
  J = \sum_{i,j} f(X_{ij})\bigl(w_i^\top \tilde{w}_j + b_i + \tilde{b}_j - \log X_{ij}\bigr)^2
  \]  

  where `f` down‑weights rare co‑occurrences.  
- **Outcome** – Two sets of vectors (word and context) that can be summed for a final embedding.  

### 2.3 FastText  

- **Sub‑word modeling** – Represents each word as the sum of its character n‑gram vectors.  
- **Benefit** – Handles out‑of‑vocabulary (OOV) words gracefully because any unseen word can be composed from known n‑grams.  

### 2.4 Comparison Table  

| Model      | Typical Dimensionality | Training Data (size) | OOV Handling | Main Use‑Case |
|------------|------------------------|----------------------|--------------|---------------|
| Word2Vec   | 100 – 300              | 100 M – 1 B tokens    | No (zero vector) | Quick prototyping, classic similarity |
| GloVe      | 100 – 300              | 6 B – 42 B tokens (Common Crawl) | No | Large‑scale corpora, static embeddings |
| FastText   | 100 – 300              | 600 M – 2 B tokens    | **Yes** (sub‑word composition) | Morphologically rich languages, OOV robustness |
| BERT (base) | 768                    | 3.3 B tokens (Books + Wikipedia) | **Yes** (WordPiece) | Contextual understanding, downstream fine‑tuning |
| GPT‑3 (Ada) | 12288 (model‑dependent) | 570 B tokens (WebText, etc.) | **Yes** (Byte‑Pair Encoding) | Few‑shot prompting, generation‑centric tasks |

---  

## 3. Contextual Embeddings & Transformers  

### 3.1 Limitations of Static Word Vectors  

- **Polysemy** – “bank” (river) vs. “bank” (finance) share the same vector.  
- **Context dependence** – No way to adapt a representation to surrounding words.  

### 3.2 Encoder‑Only Models (BERT, RoBERTa)  

- **Architecture** – Stacked self‑attention layers that produce a hidden state for each token.  
- **Output** – Token‑level contextual vectors `h_i^{L}` where `L` is the final layer.  

### 3.3 Decoder‑Only & Encoder‑Decoder Models (GPT, T5)  

| Model type | Core idea | Typical embedding source |
|------------|-----------|--------------------------|
| **Decoder‑only** (GPT) | Autoregressive language modeling; the hidden state after the last token represents the whole prompt. | Final hidden state of the last token. |
| **Encoder‑decoder** (T5) | Encode a source sequence, then decode a target; the encoder’s final hidden states are contextual embeddings. | Encoder’s final layer outputs (often pooled). |

### 3.4 Extracting Embeddings  

| Extraction strategy | Description | When to use |
|---------------------|-------------|-------------|
| **CLS token** (BERT) | Vector of the special `[CLS]` token (first position). | Sentence‑level classification. |
| **Mean pooling** | Average of all token vectors (usually from the last layer). | General sentence embedding (e.g., semantic search). |
| **Last‑layer token vectors** | Direct per‑token embeddings. | Token‑level tasks (NER, POS). |
| **Weighted pooling (attention‑based)** | Learnable weights over token vectors. | Fine‑grained semantic similarity or when certain tokens are more informative. |

---  

## 4. Practical Generation & Usage  

### 4.1 Pre‑trained vs. Fine‑tuned Embeddings  

| Scenario | Recommendation |
|----------|----------------|
| **Domain‑agnostic tasks** (generic similarity) | Use off‑the‑shelf pre‑trained embeddings (e.g., `sentence‑transformers/all‑mpnet‑base‑v2`). |
| **Domain‑specific vocabulary** (legal, biomedical) | Fine‑tune the encoder on a small in‑domain corpus or adopt a domain‑adapted model (e.g., BioBERT). |
| **Resource‑constrained environments** | Freeze the encoder and train only a lightweight classifier on top. |
| **Rapid prototyping** | Start with a pre‑trained model, evaluate, then decide whether fine‑tuning yields measurable gains. |

### 4.2 Tokenization Strategies and Their Impact  

| Tokenizer | Sub‑word granularity | Vocabulary size | Effect on vector shape |
|-----------|----------------------|-----------------|------------------------|
| WordPiece (BERT) | Medium (≈30 %–50 % of a word) | ~30 k | Fixed‑length token IDs → fixed‑size embedding matrix |
| Byte‑Pair Encoding (GPT) | Variable, bias toward frequent n‑grams | ~50 k | Same as above; longer words become more tokens → longer sequences |
| Unigram (SentencePiece) | Probabilistic, can produce very short tokens | ~32 k | Similar to BPE; shorter sequences improve speed but may increase OOV fragmentation |

### 4.3 Dimensionality Reduction  

- **PCA** – Fast linear projection; useful for storage compression (e.g., 768 → 128).  
- **t‑SNE / UMAP** – Non‑linear visualizations; ideal for exploratory analysis of clusters.  

```python
# Example: Reduce BERT embeddings with PCA and plot with UMAP
import torch, umap, matplotlib.pyplot as plt
from transformers import AutoTokenizer, AutoModel
from sklearn.decomposition import PCA

model_name = "sentence-transformers/all-mpnet-base-v2"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name)

def embed(texts):
    inputs = tokenizer(texts, padding=True, truncation=True, return_tensors="pt")
    with torch.no_grad():
        out = model(**inputs).last_hidden_state.mean(dim=1)   # mean pooling
    return out.cpu().numpy()

sentences = ["I love pizza", "The cat sat on the mat", "Quantum physics is fascinating"]
vectors = embed(sentences)

# PCA to 64‑dim
pca = PCA(n_components=64)
vectors_pca = pca.fit_transform(vectors)

# UMAP to 2‑D for plotting
reducer = umap.UMAP(n_components=2, random_state=42)
proj = reducer.fit_transform(vectors_pca)

plt.scatter(proj[:, 0], proj[:, 1])
for i, txt in enumerate(sentences):
    plt.annotate(txt, (proj[i, 0], proj[i, 1]))
plt.title("UMAP of Sentence Embeddings")
plt.show()
```

### 4.4 Integration into Downstream Pipelines  

| Task | Typical embedding use | Implementation hint |
|------|-----------------------|---------------------|
| **Similarity search** | Store vectors in an ANN index (FAISS, Annoy) | Pre‑compute embeddings, add them to the index, query with cosine similarity. |
| **Classification** | Feed pooled vectors to a linear classifier (logistic regression, MLP) | Freeze the encoder; train only the classifier for speed. |
| **Clustering** | Run K‑means / DBSCAN on embeddings | Reduce dimensionality first to mitigate the curse of dimensionality. |
| **Retrieval‑augmented generation** | Use embeddings to fetch relevant passages, then feed them to a generative model | Combine with RAG pipelines (e.g., Haystack, LangChain). |

---  

## 5. Evaluation & Best Practices  

### 5.1 Intrinsic Evaluation  

- **Word similarity** – Spearman correlation on datasets such as *SimLex‑999* or *WordSim‑353*.  
- **Analogy** – “king – man + woman = queen” accuracy (Google Analogy dataset).  
- **Probing tasks** – Simple classifiers that test whether embeddings encode syntactic or semantic properties (POS, tense, etc.).  

### 5.2 Extrinsic Evaluation  

- Measure downstream performance: accuracy/F1 for classification, MAP/NDCG for retrieval, BLEU/ROUGE for generation.  
- Compare against a strong baseline (e.g., BoW) to quantify the added value of embeddings.  

### 5.3 Common Pitfalls  

| Pitfall | Symptom | Remedy |
|---------|---------|--------|
| **Domain shift** | Sharp drop in downstream metrics. | Fine‑tune on in‑domain data or switch to a domain‑specific pre‑trained model. |
| **Embedding bias** | Unfair predictions across demographic groups. | Apply debiasing techniques (e.g., Hard‑Debias) and monitor fairness metrics. |
| **Over‑parameterization** | High latency with marginal accuracy gain. | Distill the model (e.g., MiniLM) or apply quantization (int8). |
| **Neglecting tokenization effects** | Inconsistent vector lengths, sudden OOV spikes. | Align tokenizer vocab with your corpus; consider custom BPE merges if needed. |

### 5.4 Monitoring Embedding Quality in Production  

1. **Drift detection** – Periodically compute cosine similarity between a reference set of embeddings and newly observed ones.  
2. **Latency tracking** – Log inference time per request; raise alerts if it exceeds a predefined threshold.  
3. **Health dashboards** – Visualize embedding norm distributions; abrupt shifts may indicate data‑pipeline problems.  

---  

## Conclusion  

- **Recap** – Embeddings translate raw, variable‑length text into fixed‑size, similarity‑preserving vectors, enabling every downstream ML task from search to generation.  
- **Emerging trends** – Multimodal embeddings that fuse text, image, and audio (e.g., CLIP, FLAVA); Retrieval‑augmented generation (RAG) that couples dense retrieval with large language models for up‑to‑date knowledge.  
- **Call to action** – Pick a pre‑trained model from Hugging Face, generate a few vectors, visualize them with UMAP, and iterate: fine‑tune if your domain demands it, or deploy the frozen encoder behind a similarity service.  

### Suggested Next Steps & Resources  

- **Reading**:  
  - “Neural Word Embedding” (Mikolov et al., 2013)  
  - “BERT: Pre‑training of Deep Bidirectional Transformers” (Devlin et al., 2019)  
