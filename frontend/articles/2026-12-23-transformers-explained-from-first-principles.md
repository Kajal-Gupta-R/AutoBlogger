# Transformers Explained from First Principles  

---  

## Introduction  

- **Motivation** – Understanding the fundamentals of Transformers lets you debug, adapt, and innovate beyond “black‑box” APIs.  
- **Brief history of sequence modeling** – n‑gram models → recurrent neural networks (RNNs) → Long Short‑Term Memory (LSTM) → attention‑augmented RNNs → the Transformer (Vaswani *et al.*, 2017).  
- **What you’ll learn**  
  1. Core linear‑algebra concepts that underlie attention.  
  2. How scaled dot‑product attention is derived.  
  3. The complete encoder‑decoder stack and the role of each component.  
  4. Training tricks that make large language models converge.  
  5. A minimal, runnable implementation and practical scaling tips.  

---  

## 1. Foundations of Sequence Modeling  

### 1.1. Recurrent neural networks (RNNs) and their limitations  

| Aspect | Description |
|--------|-------------|
| **Recurrence** | `hₜ = f(hₜ₋₁, xₜ)` – the hidden state is updated step‑by‑step. |
| **Back‑propagation through time (BPTT)** | Forces sequential updates → poor GPU utilization. |
| **Vanishing / exploding gradients** | Limit the effective context window (≈ 10–20 tokens for vanilla RNNs, ≈ 100–200 for LSTMs). |

### 1.2. Why we need parallelism and long‑range dependencies  

* **Parallelism** – GPUs excel at large matrix multiplications, but RNNs require a serial pass through the sequence.  
* **Long‑range dependencies** – Natural language often links tokens hundreds of positions apart (e.g., coreference). RNNs struggle because the gradient must travel through many time steps.  

### 1.3. Core mathematical concepts  

| Concept | Definition | Relevance for Transformers |
|---------|------------|----------------------------|
| **Vector** | Ordered list of numbers `v ∈ ℝᵈ`. | Token embeddings live in a vector space. |
| **Matrix** | 2‑D array `W ∈ ℝ^{d_out × d_in}`. | Linear projections (`W_Q`, `W_K`, `W_V`) are matrix multiplications. |
| **Dot product** | `a·b = Σ_i a_i b_i`. | Measures similarity between queries and keys. |
| **Softmax** | `σ(z_i) = exp(z_i) / Σ_j exp(z_j)`. | Turns raw attention scores into a probability distribution. |

---  

## 2. The Attention Mechanism  

### 2.1. Intuition – “paying attention” to relevant parts of a sequence  

When reading a sentence you focus more on words that help you predict the next word. Attention formalises this by assigning a weight to each token based on its relevance to the current token.  

### 2.2. Scaled dot‑product attention  

Given queries **Q**, keys **K**, and values **V** (all `ℝ^{N×d_k}`):

\[
\text{Attention}(Q,K,V)=\operatorname{softmax}\!\Bigl(\frac{QK^{\top}}{\sqrt{d_k}}\Bigr)V
\]

*The scaling factor* `√d_k` *prevents the softmax from saturating when* `d_k` *is large.*  

### 2.3. Query, key, value triplet and linear projections  

```python
# Pseudo‑code (PyTorch‑like)
Q = x @ W_Q   # (N, d_k)
K = x @ W_K   # (N, d_k)
V = x @ W_V   # (N, d_v)
```

* `W_Q`, `W_K`, `W_V` are learned weight matrices.  
* In self‑attention the same embedding serves simultaneously as query, key, and value.  

### 2.4. Multi‑head attention – why multiple perspectives help  

* Split the model dimension: `d_model = h × d_k`.  
* Each head learns its own `Q, K, V` space, capturing distinct relational patterns (syntactic, semantic, positional).  
* Concatenate the heads and apply a final linear projection `W_O`:

\[
\text{MultiHead}(Q,K,V)=\operatorname{Concat}(\text{head}_1,\dots,\text{head}_h)W_O
\]

---  

## 3. Architecture of the Transformer Encoder‑Decoder  

### 3.1. Encoder stack  

Each encoder layer consists of four sub‑components:

1. **Multi‑head self‑attention** (full context).  
2. **Add & Norm** – residual connection followed by layer normalisation.  
3. **Position‑wise feed‑forward network (FFN)**  

\[
\text{FFN}(x)=\operatorname{ReLU}(xW_1+b_1)W_2+b_2
\]  

4. **Add & Norm** again.  

### 3.2. Decoder stack  

1. **Masked multi‑head self‑attention** – a causal mask blocks future tokens.  
2. **Add & Norm**.  
3. **Encoder‑decoder attention** – queries come from the decoder, keys/values from the encoder output.  
4. **Add & Norm**.  
5. **FFN** + **Add & Norm**.  

### 3.3. Positional encodings – injecting order information  

Attention is permutation‑invariant, so we add a positional vector `p_i`. The original sinusoidal encoding is deterministic:

\[
\begin{aligned}
PE_{(pos,2i)}   &= \sin\!\Bigl(\frac{pos}{10000^{2i/d_{\text{model}}}}\Bigr)\\
PE_{(pos,2i+1)} &= \cos\!\Bigl(\frac{pos}{10000^{2i/d_{\text{model}}}}\Bigr)
\end{aligned}
\]

The token representation becomes `x_i + PE_i`. Learned positional embeddings are an equally popular alternative.  

### 3.4. Residual connections and layer normalisation  

* **Residual (skip) connections** preserve gradient flow and let each sub‑layer learn a perturbation of its input.  
* **LayerNorm** stabilises training by normalising across the feature dimension:

\[
\operatorname{LN}(x)=\frac{x-\mu}{\sigma}\odot\gamma+\beta
\]  

---  

## 4. Training Objectives and Optimisation  

### 4.1. Teacher forcing and next‑token prediction  

During training the decoder receives the **ground‑truth** previous token (teacher forcing) and predicts the next token `y_t`:

\[
P(y_t \mid y_{<t}, \mathbf{x}) = \operatorname{softmax}\bigl(W_{\text{logits}}\,h_t\bigr)
\]  

### 4.2. Cross‑entropy loss and label smoothing  

* **Cross‑entropy**  

\[
\mathcal{L}_{\text{CE}} = -\sum_{t}\log P\bigl(y_t^{\text{true}}\bigr)
\]  

* **Label smoothing** (e.g., ε = 0.1) replaces the one‑hot target `t` with  

\[
(1-\varepsilon)\,t + \frac{\varepsilon}{K}
\]  

where `K` is the vocabulary size. This reduces over‑confidence.  

### 4.3. Adam optimiser and learning‑rate schedule (warm‑up)  

The original paper uses the following schedule (with Adam `β₁=0.9, β₂=0.98, ε=10⁻⁹`):

```python
def lr(step, d_model, warmup=4000):
    """Learning‑rate schedule from Vaswani et al."""
    return d_model**-0.5 * min(step**-0.5, step * warmup**-1.5)
```

The schedule rises linearly during the warm‑up phase, then decays proportionally to `step⁻⁰·⁵`.  

### 4.4. Regularisation  

| Technique | Where it is applied | Typical value |
|-----------|--------------------|---------------|
| **Dropout** | After attention weights, FFN, embeddings, and residual sums | 0.1 – 0.3 |
| **Stochastic depth** (layer dropout) | Randomly skips whole sub‑layers during training | 0.1 – 0.2 |
| **Weight decay** | Adam optimiser | 0.01 |

---  

## 5. From Theory to Practice  

### 5.1. Minimal Transformer implementation (PyTorch‑style)  

```python
import math
import torch
import torch.nn.functional as F
from torch import nn

class MultiHeadSelfAttention(nn.Module):
    """Scaled dot‑product multi‑head self‑attention."""
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.d_k = d_model // n_heads
        self.n_heads = n_heads

        self.W_Q = nn.Linear(d_model, d_model)
        self.W_K = nn.Linear(d_model, d_model)
        self.W_V = nn.Linear(d_model, d_model)
        self.W_O = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """
        x : (B, N, d_model)
        mask : (B, 1, 1, N)  – 0 for padded positions, 1 otherwise
        """
        B, N, _ = x.shape

        # Linear projections and split into heads
        Q = self.W_Q(x).view(B, N, self.n_heads, self.d_k).transpose(1, 2)  # (B, h, N, d_k)
        K = self.W_K(x).view(B, N, self.n_heads, self.d_k).transpose(1, 2)
        V = self.W_V(x).view(B, N, self.n_heads, self.d_k).transpose(1, 2)

        # Scaled dot‑product
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)  # (B, h, N, N)

        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))

        attn = F.softmax(scores, dim=-1)               # (B, h, N, N)
        out = torch.matmul(attn, V)                    # (B, h, N, d_k)

        # Concatenate heads
        out = out.transpose(1, 2).contiguous().view(B, N, -1)  # (B, N, d_model)
        return self.W_O(out)


class TransformerEncoderLayer(nn.Module):
    """One encoder layer: self‑attention + feed‑forward."""
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.self_attn = MultiHeadSelfAttention(d_model, n_heads)
        self.norm1 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Linear(d_ff, d_model)
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        # Self‑attention block
        attn = self.self_attn(x, mask)
        x = self.norm1(x + self.dropout(attn))

        # Feed‑forward block
        ff = self.ff(x)
        x = self.norm2(x + self.dropout(ff))
        return x
```

A decoder layer adds a **masked** self‑attention sub‑layer and a second attention that receives the encoder output as `K, V`. Stacking the layers yields the full Transformer.  

### 5.2. Popular libraries and pre‑trained models  

| Library | Main offering | Typical entry point |
|---------|---------------|---------------------|
| **Hugging Face Transformers** | Hundreds of ready‑to‑use models (BERT, GPT‑2, T5, etc.) | `AutoModel.from_pretrained(...)` |
| **Fairseq** | Research‑grade implementations, especially for translation | `fairseq.models.transformer.TransformerModel` |
| **TensorFlow / Keras** | Native `tf.keras.layers.MultiHeadAttention` | `tf.keras.Model` subclassing |

All provide tokeniser utilities, padding masks, and one‑line fine‑tuning scripts.  

### 5.3. Scaling considerations  

| Scale | Typical configuration | Compute budget | Remarks |
|-------|-----------------------|----------------|---------|
| **Tiny** | 2 layers, 4 heads, 64‑dim | < 1 GPU‑hr | Ideal for teaching or unit tests. |
| **Base** | 6 layers, 8 heads, 512‑dim | ≈ 10 GPU‑hrs on 8 × A100 | BERT‑base, GPT‑2‑small. |
| **Large** | 24 layers, 16 heads, 1024‑dim | > 100 GPU‑hrs | BERT‑large, GPT‑2‑medium. |
| **XL** | 48+ layers, 32+ heads, 2048‑dim | Thousands of GPU‑hrs | Requires model‑parallelism, mixed‑precision, and sharded optimisers (e.g., ZeRO). |

* **