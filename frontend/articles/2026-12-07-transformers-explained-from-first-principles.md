# Transformers Explained from First Principles  

---  

## 1. Introduction  

- **Why transformers matter** – They dominate modern NLP, vision, and multimodal AI because they scale smoothly with data and compute while capturing long‑range dependencies.  
- **A brief history** – Early sequence models (RNNs, LSTMs) processed tokens one at a time, which limited parallelism. The 2017 *Attention Is All You Need* paper replaced recurrence with **self‑attention**, enabling massive speed‑ups and higher accuracy.  
- **First‑principles approach** – Starting from linear algebra and probability, we derive the attention formula and assemble the complete architecture without assuming deep‑learning jargon.  
- **Article roadmap** – Foundations → attention → full transformer → training dynamics → (optional) applications → conclusion.  

---  

## 2. Foundations: Linear Algebra & Probability Primer  

| Concept | Definition | Typical use in transformers |
|---------|------------|-----------------------------|
| **Vector** | An ordered list \\(x \in \mathbb{R}^d\\) | Token embedding, query/key/value vectors |
| **Matrix** | A 2‑D tensor \\(W \in \mathbb{R}^{d_{\text{out}}\times d_{\text{in}}}\\) | Linear projections, feed‑forward layers |
| **Tensor** | Generalisation to \\(n\\) dimensions (e.g., \\(B \times T \times d\\)) | Batched inputs |
| **Dot product** | \\(a^\top b = \sum_i a_i b_i\\) | Similarity between a query and a key |
| **Outer product** | \\(a b^\top\\) | Building attention‑weight matrices |
| **Broadcasting** | Implicit expansion of dimensions for element‑wise ops | Adding positional encodings to every token |
| **Softmax** | \\(\text{softmax}(z_i)=\frac{e^{z_i}}{\sum_j e^{z_j}}\\) | Turns scores into a probability distribution over tokens |
| **Gradient descent** | \\(\theta \leftarrow \theta - \eta \nabla_\theta \mathcal{L}\\) | Parameter updates during training |
| **Back‑propagation** | Chain rule applied through the computational graph | Computes \\(\nabla_\theta \mathcal{L}\\) for all layers |

> **Takeaway:** Every transformer operation is a differentiable composition of matrix multiplications, element‑wise nonlinearities, and normalisations, which makes gradient‑based learning possible.  

---  

## 3. The Core Idea: Attention  

### 3.1 Intuition  

Attention lets each token **query** the whole sequence and **aggregate** information from the most relevant positions—much like looking up a word in a dictionary while reading a sentence.  

### 3.2 Scaled Dot‑Product Attention  

Given  

- query matrix \\(Q \in \mathbb{R}^{T_q \times d_k}\\),  
- key matrix \\(K \in \mathbb{R}^{T_k \times d_k}\\),  
- value matrix \\(V \in \mathbb{R}^{T_k \times d_v}\\),

the attention output is  

\[
\text{Attention}(Q,K,V)=\operatorname{softmax}\!\Bigl(\frac{QK^\top}{\sqrt{d_k}}\Bigr)\,V .
\]

The factor \\(\sqrt{d_k}\\) prevents the dot products from growing too large, which would push the softmax into regions with vanishing gradients.  

### 3.3 Multi‑Head Attention  

Instead of a single sub‑space, we split the model dimension into \\(h\\) heads. For head \\(i\\):

\[
\begin{aligned}
Q_i &= QW_i^{Q}, \quad
K_i = KW_i^{K}, \quad
V_i = VW_i^{V},
\end{aligned}
\]

where \\(W_i^{Q},W_i^{K},W_i^{V} \in \mathbb{R}^{d_{\text{model}}\times d_k}\\). Each head computes scaled dot‑product attention independently, then the results are concatenated and linearly projected:

\[
\text{MultiHead}(Q,K,V)=\operatorname{Concat}(\text{head}_1,\dots,\text{head}_h)\,W^{O},
\]

with \\(W^{O} \in \mathbb{R}^{hd_v \times d_{\text{model}}}\\). This parallelism lets the model capture a variety of relational patterns simultaneously.  

### 3.4 Visualising Attention Maps  

An attention map is a \\(T_q \times T_k\\) matrix of softmax scores. Darker cells indicate stronger focus. Plotting these maps often reveals syntactic (e.g., subject‑verb) or semantic (e.g., coreference) relationships learned by the model.  

---  

## 4. Building the Transformer Architecture  

### 4.1 Encoder–Decoder Overview  

```
Input → Embedding → PosEnc → [Encoder Layer]×N → Encoder Output
                                          ↓
                                     Decoder Input (shifted)
                                          ↓
                               [Decoder Layer]×N → Output logits
```

- **Encoder** processes the entire source sequence bidirectionally.  
- **Decoder** generates the target sequence autoregressively, attending both to previously generated tokens and to the encoder output.  

### 4.2 Positional Encodings  

Self‑attention has no notion of order, so we inject positional information with sinusoidal encodings:

\[
\begin{aligned}
\text{PE}_{(pos,2i)}   &= \sin\!\Bigl(\frac{pos}{10000^{\,2i/d_{\text{model}}}}\Bigr),\\
\text{PE}_{(pos,2i+1)} &= \cos\!\Bigl(\frac{pos}{10000^{\,2i/d_{\text{model}}}}\Bigr).
\end{aligned}
\]

The resulting vector is added to the token embedding; the model can learn to use relative positions because any linear combination of sines and cosines is itself a sinusoid.  

### 4.3 Feed‑Forward Networks & Residual Connections  

Each layer contains a **position‑wise feed‑forward network** (identical across positions):

\[
\text{FFN}(x)=\operatorname{ReLU}(xW_1+b_1)W_2+b_2,
\]

with \\(W_1\in\mathbb{R}^{d_{\text{model}}\times d_{\text{ff}}}\\) and \\(W_2\in\mathbb{R}^{d_{\text{ff}}\times d_{\text{model}}}\\).  

Both the attention sub‑layer and the FFN are wrapped in **residual connections** followed by **layer normalisation**:

\[
\begin{aligned}
x' &= \operatorname{LayerNorm}\bigl(x + \operatorname{Dropout}(\text{Sublayer}(x))\bigr).
\end{aligned}
\]

### 4.4 Normalisation & Dropout  

- **LayerNorm** normalises across the feature dimension, stabilising training.  
- **Dropout** (typically 0.1) is applied after the attention weights, after the FFN, and on the residual sums.  

---  

## 5. Training Dynamics & Practical Tips  

### 5.1 Objectives  

- **Language modelling (decoder‑only)** – maximise \\(\log p(y_t\mid y_{<t},x)\\).  
- **Sequence‑to‑sequence** – sum of cross‑entropy losses over all target positions.  

### 5.2 Masking  

| Mask | Purpose | Implementation |
|------|---------|----------------|
| **Causal (future) mask** | Prevent a decoder token from attending to positions > t | Add an upper‑triangular matrix of \\(-\infty\\) to the attention scores before softmax |
| **Padding mask** | Ignore padded positions in variable‑length batches | Multiply the attention scores by a binary mask (0 for padding, 1 otherwise) |  

### 5.3 Optimiser & Learning‑Rate Schedule  

- **AdamW** (Adam with decoupled weight decay) is the de‑facto optimiser.  
- **Original schedule** (warm‑up followed by inverse‑square‑root decay):

```python
def lr_schedule(step, d_model, warmup=4000):
    arg1 = step ** -0.5
    arg2 = step * (warmup ** -1.5)
    return (d_model ** -0.5) * min(arg1, arg2)
```

Modern code often switches to a cosine decay after the warm‑up phase.  

### 5.4 Scaling Laws  

Empirical studies show that loss follows a power law in three axes:

- **Depth** (number of layers) – returns diminish after a certain point.  
- **Width** (model dimension) – larger \\(d_{\text{model}}\\) improves representation capacity.  
- **Data & compute** – more tokens and FLOPs reduce loss roughly as \\(L \propto N^{-\alpha}\\) with \\(\alpha \approx 0.07\\) (Kaplan *et al.*, 2020).  

---  

## 6. From Theory to Applications *(optional extension)*  

### 6.1 Pre‑training vs. Fine‑tuning  

1. **Pre‑training** on massive, generic corpora learns universal language representations.  
2. **Fine‑tuning** adapts the model to a downstream task by adding a small task‑specific head and training on a labelled dataset.  

### 6.2 Prompt Engineering & Inference Tricks  

- **Prompt design** (few‑shot examples) steers a frozen model’s behaviour without parameter updates.  
- **Key/value caching** stores previously computed K/V pairs, reducing the cost of generating long sequences.  
- **Decoding strategies** – beam search for higher‑quality deterministic outputs; nucleus (top‑p) sampling for diverse, human‑like text.  

### 6.3 Notable Variants  

| Variant | Core modification |
|---------|-------------------|
| **GPT** (decoder‑only) | Autoregressive causal mask; no encoder. |
| **BERT** (encoder‑only) | Masked language modelling; bidirectional attention. |
| **Vision Transformer (ViT)** | Image patches as tokens; same self‑attention pipeline. |
| **Longformer / Sparse Transformer** | Local + global attention patterns to handle very long sequences efficiently. |

---  

## 7. Conclusion  

- **Fundamental pipeline** – Linear projections → scaled dot‑product attention → multi‑head parallelism → residual connections + layer normalisation → position‑wise feed‑forward network.  
- **Why a first‑principles view helps** – Understanding the underlying mathematics demystifies design choices (e.g., scaling factor, sinusoidal encodings) and guides principled extensions.  
- **Future directions** – More efficient attention kernels, richer positional schemes, and unified multimodal architectures.  

### Next steps  

1. **Implement** a minimal transformer block (see the PyTorch snippet below).  
2. **Run** the Hugging Face `transformers` tutorial on fine‑tuning BERT for a downstream task.  
3. **Read** *Scaling Laws for Neural Language Models* (Kaplan *et al.*, 2020) for a deeper view of model‑size vs. data trade‑offs.  

---  

### Minimal Transformer Block (PyTorch)

```python
import math
import torch
import torch.nn as nn

class MiniTransformerBlock(nn.Module):
    """A compact implementation of a Transformer encoder layer."""
    def __init__(self, d_model=256, n_head=8, d_ff=512, dropout=0.1):
        super().__init__()
        assert d_model % n_head == 0, "d_model must be divisible by n_head"
        self.n_head = n_head
        self.d_k = d_model // n_head

        # Linear projections for Q, K, V
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)

        # Output projection
        self.W_o = nn.Linear(d_model, d_model)

        # Position‑wise feed‑forward network
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Linear(d_ff, d_model)
        )

        # Normalisation and dropout
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        """
        x:   (B, T, d_model)
        mask: (B, 1, T, T) containing 0 for positions to mask,
              1 for valid positions (optional)
        """
        B, T, _ = x.size()

        # ----- Multi‑head self‑attention -----
        Q = self.W_q(x).view(B, T, self.n