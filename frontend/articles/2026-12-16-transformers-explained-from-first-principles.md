# Transformers Explained from First Principles  

## 1. Introduction  

- **Motivation** – Understanding transformers from the ground up demystifies why they dominate NLP, vision, and multimodal tasks, and equips you to debug, adapt, or extend them.  
- **Brief history** – Early sequence models relied on recurrence (RNNs, LSTMs). The 2017 *Attention Is All You Need* paper replaced recurrence with a pure attention mechanism, enabling parallel training and truly long‑range dependencies.  
- **What you’ll learn & who it’s for** – This article walks through the math and intuition behind every core component. It assumes familiarity with Python and basic linear algebra and targets engineers, researchers, and students who want a solid, first‑principles grasp of transformers.  

---

## 2. Foundations of Sequence Modeling  

### 2.1. Traditional approaches: RNNs, LSTMs, and their limitations  

| Model | Core idea | Main drawbacks |
|-------|-----------|----------------|
| **RNN** | Process tokens sequentially: \\(h_t = f(h_{t-1}, x_t)\\) | *Sequential bottleneck* – no parallelism across time steps |
| **LSTM / GRU** | Add gates to mitigate vanishing gradients | Still suffers from the bottleneck, a fixed‑size hidden state, and instability on very long sequences |

### 2.2. Contextual representations  

A *contextual* embedding for token \\(i\\) depends on **all** other tokens, not just its predecessor. In transformers this is achieved by weighted sums of *value* vectors, where the weights come from pairwise token similarity (the attention scores).  

### 2.3. Linear‑algebra recap (vectors, matrices, dot products)  

| Concept | Symbol | Meaning |
|---------|--------|---------|
| Vector | \\(\mathbf{v} \in \mathbb{R}^d\\) | A point in \\(d\\)-dimensional space (e.g., a token embedding). |
| Matrix | \\(\mathbf{W} \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}\\) | Linear transformation (projection). |
| Dot product | \\(\mathbf{a}\!\cdot\!\mathbf{b}= \sum_i a_i b_i\\) | Measures similarity; the core of attention scores. |
| Softmax | \\(\text{softmax}(\mathbf{z})_i = \frac{e^{z_i}}{\sum_j e^{z_j}}\\) | Normalizes a vector into a probability distribution. |

These operations form the building blocks of the attention mechanism.  

---

## 3. The Attention Mechanism  

### 3.1. Intuition: “paying attention” to relevant tokens  

When we read a sentence we focus more on words that clarify the meaning of the current word. Attention computes a relevance score between each **query** (the token we’re processing) and every **key** (tokens that can provide context), then aggregates the **values** (information carriers) accordingly.  

### 3.2. Scaled dot‑product attention  

1. **Raw scores**: \\(S = QK^{\top}\\) (matrix of dot products).  
2. **Scale**: \\(S_{\text{scaled}} = \frac{S}{\sqrt{d_k}}\\) to keep the variance stable as \\(d_k\\) grows.  
3. **Softmax**: \\(A = \text{softmax}(S_{\text{scaled}})\\) – a probability distribution over the tokens.  
4. **Weighted sum**: \\(\text{output} = AV\\).  

\[
\boxed{\text{Attention}(Q,K,V)=\text{softmax}\!\Big(\frac{QK^{\top}}{\sqrt{d_k}}\Big)V}
\]

### 3.3. Queries, Keys, and Values  

All three are linear projections of the same input matrix \\(\mathbf{X}\\):

```python
# PyTorch‑style
Q = X @ W_Q   # (seq_len, d_k)
K = X @ W_K   # (seq_len, d_k)
V = X @ W_V   # (seq_len, d_v)
```

- **Query (Q)** – asks “what should I look for?”.  
- **Key (K)** – answers “how relevant am I to the query?”.  
- **Value (V)** – carries the actual information that will be aggregated.  

### 3.4. Multi‑head attention  

A single head mixes all features into one similarity space, potentially conflating distinct linguistic patterns. Multi‑head attention splits the model dimension \\(d_{\text{model}}\\) into \\(h\\) heads, each with its own \\((Q_i, K_i, V_i)\\).  

\[
\text{head}_i = \text{Attention}(Q_i, K_i, V_i)
\]

The heads are concatenated and linearly projected back:

\[
\text{MHA}(X) = \text{Concat}(\text{head}_1,\dots,\text{head}_h) \; W_O
\]

Different heads can specialize (e.g., syntax vs. semantics).  

### 3.5. Visualising attention maps (a simple example)  

Sentence: **“The cat sat on the mat.”**  

| Query token | Attention weights over the five tokens |
|-------------|----------------------------------------|
| **sat** | `[0.05, 0.60, 0.10, 0.15, 0.10]` (largest weight on **cat**) |
| **the** (first) | `[0.30, 0.20, 0.25, 0.15, 0.10]` (spread across nouns) |

Plotting these vectors as a heatmap instantly reveals which words each token “looks at”.  

---

## 4. Architecture of the Transformer  

### 4.1. Encoder and decoder stacks – high‑level diagram  

```
Input → [Embedding + PosEnc] → Encoder (N×) → Encoder output
                                          ↓
                                 Decoder (N×) → Linear → Softmax → Output
```

- **Encoder** – `N` identical layers, each containing Multi‑Head Self‑Attention (MHSA) followed by a Position‑wise Feed‑Forward Network (FFN).  
- **Decoder** – `N` identical layers, each with (1) masked MHSA (self), (2) encoder‑decoder attention, and (3) FFN.  

### 4.2. Positional encoding  

Attention is permutation‑invariant, so we inject order information with sinusoidal vectors:

\[
\begin{aligned}
\text{PE}_{(pos,2i)}   &= \sin\!\Big(\frac{pos}{10000^{2i/d_{\text{model}}}}\Big)\\
\text{PE}_{(pos,2i+1)} &= \cos\!\Big(\frac{pos}{10000^{2i/d_{\text{model}}}}\Big)
\end{aligned}
\]

The resulting matrix is added to the token embeddings before the first encoder layer.  

### 4.3. Feed‑forward sub‑layer and residual connections  

Each layer contains a two‑layer MLP applied position‑wise:

\[
\text{FFN}(x) = \text{max}(0, xW_1 + b_1)W_2 + b_2
\]

A **residual (skip) connection** surrounds every sub‑layer:

\[
x' = \text{LayerNorm}(x + \text{SubLayer}(x))
\]

Residuals preserve gradients and allow very deep stacks.  

### 4.4. Layer normalization  

Applied after each residual addition:

\[
\text{LayerNorm}(x) = \frac{x - \mu}{\sigma} \odot \gamma + \beta
\]

Normalizing across features reduces covariate shift and enables larger learning rates.  

### 4.5. Data flow through one encoder layer (pseudocode)

```python
def encoder_layer(x, mask=None):
    # 1️⃣ Multi‑head self‑attention
    attn_out = multi_head_attention(x, x, x, mask)   # (seq_len, d_model)
    x = layer_norm(x + attn_out)                     # residual + norm

    # 2️⃣ Position‑wise feed‑forward
    ffn_out = feed_forward(x)                        # (seq_len, d_model)
    x = layer_norm(x + ffn_out)                      # residual + norm
    return x
```

Repeating this block `N` times yields the final encoder representation.  

---

## 5. Training Dynamics & Practical Considerations  

### 5.1. Masking strategies  

| Mask type | Purpose |
|-----------|---------|
| **Padding mask** | Prevents attention to padded (zero) tokens. |
| **Causal mask** | In decoders, blocks information flow from future positions, enforcing auto‑regressive generation. |

```python
# PyTorch example: causal mask
seq_len = 5
causal_mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1).bool()
```

### 5.2. Loss and teacher forcing  

- **Loss** – Cross‑entropy between the softmax output and the target token IDs.  
- **Teacher forcing** – During training the decoder receives the ground‑truth previous token instead of its own prediction, stabilizing gradients and speeding convergence.  

### 5.3. Scaling laws  

Empirical studies (e.g., Kaplan *et al.*, 2020) show loss roughly follows  

\[
\text{Loss} \approx A \cdot (\text{compute})^{-\alpha} + B \cdot (\text{data})^{-\beta}
\]

A useful rule of thumb:

| Scale | Parameters | Training tokens | Typical use |
|-------|------------|----------------|-------------|
| **Small** | 10–30 M | ≈ 100 M | Prototyping, edge devices |
| **Base**  | 110–125 M | 1–3 B | General‑purpose NLP (BERT‑base, GPT‑2‑small) |
| **Large** | 350–770 M | > 10 B | State‑of‑the‑art language models |

### 5.4. Common pitfalls  

| Issue | Symptoms | Mitigation |
|-------|----------|------------|
| **Over‑fitting** | Training loss ↓, validation loss ↑ | Apply dropout (0.1–0.3), early stopping, or increase data size. |
| **Attention collapse** | Many heads output uniform distributions | Prune redundant heads or add an auxiliary diversity loss. |
| **Gradient explosion/vanishing** | Unstable loss curves | Use AdamW with a learning‑rate warm‑up (e.g., 4 k steps) and gradient clipping. |

### 5.5. Notable variants  

| Variant | Core modification |
|---------|-------------------|
| **BERT** | Encoder‑only, bidirectional self‑attention; pre‑trained with Masked LM + Next Sentence Prediction. |
| **GPT** | Decoder‑only, causal self‑attention; trained as an autoregressive language model. |
| **Vision Transformer (ViT)** | Images are split into patches → tokens; same encoder stack as NLP. |
| **T5 / Encoder‑decoder hybrids** | Unified “text‑to‑text” framework; same architecture for both sides, with task‑specific prefixes. |

---

## 6. Conclusion  

- **Core principles recap** – Transformers replace recurrence with scaled dot‑product attention, allowing parallel processing of contextual representations. Multi‑head attention, sinusoidal positional encodings, residual connections, and layer normalization together yield a stable, expressive architecture.  
- **Why first‑principles matter** – Knowing the math behind each component lets you spot bugs (e.g., an incorrectly shaped mask), experiment with novel projections, or adapt the model to new modalities.  
- **Next steps**  
  1. **Implement a minimal transformer** from scratch (≈ 200 LOC) to cement the concepts.  
  2. Read the seminal papers: *Attention Is All You Need* (Vaswani et al., 2017), *BERT* (Devlin et al., 2018), *GPT‑3* (Brown et al., 2020).  
  3. Explore emerging families: sparse attention, retrieval‑augmented models, and multimodal transformers.  

Happy building!