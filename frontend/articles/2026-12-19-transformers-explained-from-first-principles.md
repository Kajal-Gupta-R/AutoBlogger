## Transformers Explained from First Principles  

### 1. Introduction  

- **Why sequence modeling matters** – Language, time‑series, and video are fundamentally ordered data. Accurate models enable translation, speech‑to‑text, forecasting, and many other tasks.  
- **Limitations of RNNs and CNNs** – RNNs process tokens one‑by‑one, creating long computational graphs that hinder parallelism and cause vanishing/exploding gradients. CNNs need deep stacks to capture long‑range dependencies, which is inefficient for truly global context.  
- **What you will gain** – An intuitive picture of attention, the exact mathematics behind it, a walk‑through of the full Transformer, and practical tips for training and deployment.  

---

### 2. Foundations: From Neural Nets to Sequence Modeling  

#### Feed‑forward networks & back‑propagation  

A feed‑forward layer computes  

\[
\mathbf{h}= \sigma(\mathbf{W}\mathbf{x}+ \mathbf{b}),
\]

and gradients are propagated via the chain rule. Because each element of a batch is processed independently, this paradigm scales well on modern hardware.  

#### Recurrent Neural Networks (RNNs) & LSTMs  

RNNs introduce a hidden state  

\[
\mathbf{h}_t = f(\mathbf{x}_t, \mathbf{h}_{t-1})
\]

to capture temporal information. LSTMs add input, forget, and output gates to mitigate vanishing gradients, but they still require **sequential** updates: \(\mathbf{h}_t\) cannot be computed before \(\mathbf{h}_{t-1}\).  

#### Bottleneck of sequential processing  

| Issue | Consequence |
|------|-------------|
| **Parallelism** | GPUs excel at matrix ops on whole batches; RNNs force a time‑step loop, under‑utilizing the hardware. |
| **Path length** | To relate token 1 and token \(n\), an RNN traverses \(n\) steps, causing gradient signals to decay with distance. |

---

### 3. The Core Idea – Attention  

#### Intuition  

“Look where it matters”: each token decides which other tokens to attend to, weighting their contributions according to relevance.  

#### Scaled dot‑product attention  

Given queries \(\mathbf{Q}\), keys \(\mathbf{K}\), and values \(\mathbf{V}\) (all of shape *seq_len × \(d_k\)*):

\[
\text{Attention}(\mathbf{Q},\mathbf{K},\mathbf{V})=
\operatorname{softmax}\!\left(\frac{\mathbf{Q}\mathbf{K}^{\!\top}}{\sqrt{d_k}}\right)\mathbf{V}.
\]

The scaling factor \(\sqrt{d_k}\) prevents large dot‑products from saturating the softmax.  

#### Multi‑head attention  

Split the model dimension \(d_{\text{model}}\) into \(h\) heads, each with its own \((\mathbf{Q}_i,\mathbf{K}_i,\mathbf{V}_i)\). Compute attention per head, then concatenate:

\[
\text{MHAtt}(\mathbf{Q},\mathbf{K},\mathbf{V})=
\operatorname{Concat}(\text{head}_1,\dots,\text{head}_h)\mathbf{W}_O.
\]

Multiple heads let the model attend to different subspaces (e.g., syntax vs. semantics) simultaneously.  

#### Computational benefits  

- **Parallelism** – All pairwise dot‑products are a single matrix multiplication \(\mathbf{Q}\mathbf{K}^{\!\top}\), executed in one GPU kernel.  
- **Reduced path length** – Any token can attend to any other in **one** layer, dramatically shortening gradient paths.  

---

### 4. The Transformer Architecture  

#### High‑level encoder‑decoder diagram  

```
input → Encoder (N layers) → latent representation → Decoder (N layers) → output
```

Both sides share the same building block (self‑attention + feed‑forward).  

#### Encoder block  

1. **Self‑attention**  
2. **Add & Norm** (residual connection + LayerNorm)  
3. **Position‑wise Feed‑Forward** (two linear layers with GELU)  
4. **Add & Norm**  

#### Decoder block  

1. **Masked self‑attention** (prevents attending to future tokens)  
2. **Add & Norm**  
3. **Encoder‑decoder attention** (queries from decoder, keys/values from encoder)  
4. **Add & Norm**  
5. **Feed‑Forward** + **Add & Norm**  

#### Positional encoding  

Because attention is permutation‑invariant, we inject order information:

\[
\begin{aligned}
\text{PE}_{(pos,2i)}   &= \sin\!\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right),\\
\text{PE}_{(pos,2i+1)} &= \cos\!\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right).
\end{aligned}
\]

These sinusoidal vectors are added to token embeddings, allowing the model to extrapolate to longer sequences.  

#### Parameter count & scaling laws  

- **Embedding + projection matrices**: \(d_{\text{model}}^2\) per layer.  
- **Attention heads**: \(3 \times d_{\text{model}} \times d_k\) for \(\mathbf{Q},\mathbf{K},\mathbf{V}\) plus \(d_{\text{model}} \times d_{\text{model}}\) for the output projection.  

Empirically, performance scales roughly as  

\[
\text{Perf} \propto \text{data}^{0.5} \quad\text{and}\quad \text{Perf} \propto \text{compute}^{0.5}
\]

(Kaplan *et al.*, 2020).  

---

### 5. Training, Optimization, and Practical Tricks  

#### Objectives  

| Model | Objective |
|------|-----------|
| **BERT** | Masked Language Modeling (MLM) – randomly mask tokens and predict them. |
| **GPT** | Autoregressive next‑token prediction. |

#### Loss & teacher forcing  

Cross‑entropy between predicted logits \(\mathbf{p}_t\) and ground‑truth token \(y_t\):

\[
\mathcal{L}= -\sum_{t}\log \mathbf{p}_t(y_t).
\]

During training the decoder receives the *true* previous token (teacher forcing), which stabilises gradients.  

#### Regularization  

- **Dropout** (0.1–0.2) on attention weights and feed‑forward activations.  
- **Label smoothing** (\(\epsilon\approx0.1\)) to avoid over‑confidence.  
- **Weight decay** (\(1\!\times\!10^{-4}\)) on all parameters *except* LayerNorm and embeddings.  

#### Learning‑rate schedule  

```python
def get_lr(step, d_model, warmup=4000):
    """
    step   : current optimizer step (1‑based)
    d_model: model dimension
    warmup : number of warm‑up steps
    """
    arg1 = step ** -0.5
    arg2 = step * (warmup ** -1.5)
    return (d_model ** -0.5) * min(arg1, arg2)
```

The schedule linearly warms up for the first `warmup` steps, then decays proportionally to \(step^{-0.5}\).  

#### Efficient implementations  

| Technique | Why it helps |
|-----------|--------------|
| **Tensor reshaping** – combine batch and head dimensions to call `torch.nn.functional.scaled_dot_product_attention` in a single kernel. | Reduces kernel launch overhead. |
| **Fused kernels** – fuse bias addition, dropout, and residual addition. | Cuts memory traffic and improves throughput. |
| **Mixed precision** – use `torch.cuda.amp` (float16 for matmuls, float32 for loss scaling). | Halves memory use and roughly doubles speed on modern GPUs. |

**Code snippet – single‑head scaled dot‑product attention (PyTorch)**  

```python
import torch
import torch.nn.functional as F

def scaled_dot_product_attention(Q, K, V, mask=None):
    """
    Q, K, V: (batch, seq_len, d_k)
    mask   : (batch, seq_len, seq_len) with 0 for allowed positions,
             -inf where attention should be blocked (e.g., causal mask)
    """
    d_k = Q.size(-1)
    scores = torch.matmul(Q, K.transpose(-2, -1)) / torch.sqrt(torch.tensor(d_k, dtype=Q.dtype))
    if mask is not None:
        scores = scores + mask          # mask contains -inf where we block attention
    attn = F.softmax(scores, dim=-1)
    output = torch.matmul(attn, V)
    return output, attn
```

---

### 6. From Theory to Impact – Applications & Future Directions  

#### NLP breakthroughs  

- **BERT** – bidirectional MLM; pre‑trained encoders that can be fine‑tuned on a wide range of downstream tasks.  
- **GPT series** – large‑scale autoregressive models that exhibit few‑shot and even zero‑shot learning.  
- **T5** – a unified “text‑to‑text” framework that shows “any NLP task is seq2seq”.  

#### Vision Transformers (ViT) & cross‑modal models  

- Images are split into fixed‑size patches, each treated as a token; the same self‑attention stack processes them.  
- **CLIP**, **Florence**, **FLAVA** combine text and image streams via shared Transformer layers, enabling zero‑shot image classification and multimodal retrieval.  

#### Limitations  

- **Data hunger** – State‑of‑the‑art performance appears only after training on billions of tokens.  
- **Inference cost** – Quadratic attention (\(O(seq^2)\)) limits the usable context length.  
- **Interpretability** – Attention maps are not always faithful explanations of model decisions.  

#### Emerging research  

- **Sparse / linear attention** (Longformer, Performer, etc.) reduces complexity to \(O(seq\log seq)\) or \(O(seq)\).  
- **Retrieval‑augmented generation** – external memory indexed by dense vectors (RAG, RETRO) lets models consult large corpora at inference time.  
- **Ethics & governance** – model provenance, bias mitigation, and carbon‑aware training are becoming first‑class concerns.  

---

### 7. Conclusion  

1. We began with basic feed‑forward networks, identified the bottlenecks of recurrent models, and derived the attention mechanism that removes sequential dependencies.  
2. The Transformer stacks self‑attention, residual connections, and positional encodings into a highly parallelizable architecture whose scaling behavior explains recent AI breakthroughs.  

**Takeaways**  

- Master the scaled dot‑product attention formula and its multi‑head extension.  
- Use the warm‑up learning‑rate schedule; it is essential for stable training.  
- Leverage mixed‑precision and fused kernels to keep training costs tractable.  

**Next steps**  

- Explore the Hugging Face 🤗 Transformers library.  
- Run the “tiny‑transformer” tutorial on a single GPU to solidify the concepts.  
- Experiment with sparse‑attention variants (e.g., Longformer) to handle longer sequences.  

*Happy modeling!*