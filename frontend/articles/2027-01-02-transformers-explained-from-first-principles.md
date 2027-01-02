# Transformers Explained from First Principles  

---  

## 1. Introduction  

- **Why transformers matter** – Since 2017 they have become the de‑facto architecture for language, code, vision, and multimodal models, delivering state‑of‑the‑art performance with fewer training tricks than RNNs or CNNs.  
- **Historical context** – Early sequence models relied on **recurrent neural networks (RNNs)** and **convolutional neural networks (CNNs)**. Both struggle with long‑range dependencies: RNNs suffer from vanishing gradients, while CNNs need deep stacks to enlarge receptive fields. The *attention* mechanism, introduced in *Neural Machine Translation by Jointly Learning to Align and Translate* (Bahdanau et al., 2015) and later formalised as **scaled dot‑product attention** (Vaswani et al., 2017), solved this bottleneck.  
- **What “first principles” means** – We will derive every component from basic linear‑algebraic concepts (vectors, matrices, softmax) rather than assuming the reader already knows the “black‑box” transformer.  
- **Roadmap** –  
  1. Foundations of sequence modelling  
  2. The core idea: attention (intuition → math)  
  3. Transformer block architecture  
  4. Training mechanics and scaling laws  
  5. Minimal implementation walkthrough  
  6. Conclusion & next steps  

---  

## 2. Foundations of Sequence Modelling  

### 2.1 Representing data as vectors  

| Step                | Description                                                | Typical shape |
|---------------------|------------------------------------------------------------|---------------|
| **Tokenization**    | Split raw text into discrete symbols (words, sub‑words, characters). | `seq_len` |
| **Embedding lookup**| Map each token id *i* → dense vector *e*₍ᵢ₎ ∈ ℝᵈ.           | `(seq_len, d)` |
| **Positional augmentation**| Add a position‑dependent term (see §4.4).          | `(seq_len, d)` |

Mathematically, the embedding matrix **E** ∈ ℝ^{|V| × d} is a learned linear map  

\[
\text{one‑hot}(i) \;\xrightarrow{\;E\;}\; e_i .
\]

### 2.2 Limitations of traditional recurrent and convolutional approaches  

* **RNNs** compute a hidden state  

\[
h_t = f(h_{t-1}, x_t),
\]

so the gradient flowing across time is a product of Jacobians. This product decays (or explodes) exponentially, making it hard to learn dependencies beyond ≈ 50 tokens.  

* **CNNs** apply a fixed‑size kernel *k*. After *L* layers the receptive field is *k·L*. To cover a 512‑token sequence with a 3‑kernel you would need ~170 layers—inefficient and difficult to train.  

Both architectures encode a *local* inductive bias; they lack a direct path for a token to “see” any other token in constant depth.

### 2.3 The need for a global, differentiable operation  

A global operation should  

1. **Be permutation‑invariant** (order handled separately).  
2. **Allow every token to attend to every other token** in O(1) depth.  
3. **Be differentiable** for gradient‑based learning.  

Attention satisfies all three. Its computational cost is  

\[
O(\text{seq\_len}^2 \cdot d),
\]

quadratic in length but linear in depth—acceptable for most practical sequence lengths.

---  

## 3. The Core Idea: Attention  

### 3.1 Intuition  

When we read a sentence, for each word we implicitly ask, “Which other words are relevant for understanding this one?” The answer is a weighted sum of the other word representations, where the weights are the **attention scores**.

### 3.2 Scaled dot‑product attention  

Given query matrix **Q** ∈ ℝ^{n × dₖ}, key matrix **K** ∈ ℝ^{m × dₖ}, and value matrix **V** ∈ ℝ^{m × dᵥ}:

\[
\operatorname{Attention}(Q,K,V)=
\operatorname{softmax}\!\Bigl(\frac{QK^{\top}}{\sqrt{d_k}}\Bigr)\,V .
\]

* `QKᵀ` produces an *n × m* matrix of raw similarity scores.  
* Division by √dₖ stabilises the softmax (prevents saturation).  
* Softmax is applied row‑wise, yielding a probability distribution over the *m* keys for each query.  

### 3.3 Deriving queries, keys, and values  

Starting from token embeddings **X** ∈ ℝ^{seq_len × d_model} we learn three linear projections:

\[
\begin{aligned}
Q &= XW_Q , & W_Q &\in \mathbb{R}^{d_{\text{model}}\times d_k},\\
K &= XW_K , & W_K &\in \mathbb{R}^{d_{\text{model}}\times d_k},\\
V &= XW_V , & W_V &\in \mathbb{R}^{d_{\text{model}}\times d_v}.
\end{aligned}
\]

A linear map preserves the vector‑space structure while letting the model learn a task‑specific similarity metric. The three projection matrices are trained jointly with the rest of the network.

### 3.4 Multi‑head attention  

Instead of a single (Q,K,V) triple we split the model dimension *d_model* into *h* heads:

\[
d_k = d_v = \frac{d_{\text{model}}}{h}.
\]

Each head computes its own attention:

\[
\text{head}_i = \operatorname{Attention}(Q_i, K_i, V_i) \in \mathbb{R}^{\text{seq\_len}\times d_v}.
\]

The heads are concatenated and projected back to *d_model*:

\[
\operatorname{MultiHead}(X)=
\operatorname{Concat}(\text{head}_1,\dots,\text{head}_h)\,W_O,\qquad
W_O\in\mathbb{R}^{h d_v \times d_{\text{model}}}.
\]

**Why multiple heads?**  
Different heads can specialise (e.g., one focuses on syntax, another on long‑range semantics). Mathematically this is equivalent to learning a richer, block‑structured linear transformation.

---  

## 4. Architecture of the Transformer Block  

### 4.1 Encoder vs. decoder – high‑level diagram  

```
Encoder
  (Input Embedding + PosEnc)
      ↓
  [Self‑Attn → Add&Norm → FFN → Add&Norm] × N

Decoder
  (Target Embedding + PosEnc)
      ↓
  [Masked Self‑Attn → Add&Norm →
   Cross‑Attn (Encoder→Decoder) → Add&Norm →
   FFN → Add&Norm] × N
```

- The **encoder** processes the source sequence once.  
- The **decoder** generates output autoregressively; its self‑attention is masked so that position *t* cannot attend to future positions *> t*.

### 4.2 Self‑attention + residual connection + layer normalisation  

For any sub‑layer **S** (self‑attention or feed‑forward network):

\[
\text{Output}= \operatorname{LayerNorm}\bigl( X + S(X) \bigr).
\]

*Residual* connections preserve the original representation, easing gradient flow. *LayerNorm* (Ba et al., 2016) normalises across the feature dimension, stabilising training.

### 4.3 Position‑wise feed‑forward network  

Each token passes through an identical two‑layer MLP:

\[
\operatorname{FFN}(x)=\max(0, xW_1+b_1)W_2+b_2,
\]

where  

* \(W_1\in\mathbb{R}^{d_{\text{model}}\times d_{\text{ff}}}\),  
* \(W_2\in\mathbb{R}^{d_{\text{ff}}\times d_{\text{model}}}\),  

and \(d_{\text{ff}}\) is typically 4 × \(d_{\text{model}}\). The network adds non‑linearity without mixing token positions.

### 4.4 Positional encodings  

Because attention is permutation‑invariant, we inject a deterministic signal **P** ∈ ℝ^{seq_len × d_model}:

\[
\begin{aligned}
PE_{(pos,2i)}   &= \sin\!\bigl(pos / 10000^{2i/d_{\text{model}}}\bigr),\\
PE_{(pos,2i+1)} &= \cos\!\bigl(pos / 10000^{2i/d_{\text{model}}}\bigr).
\end{aligned}
\]

The input to the first encoder layer is therefore `X + PE`. The sinusoidal basis enables the model to extrapolate to longer sequences because any relative offset can be expressed as a linear combination of the basis functions.

---  

## 5. Training Mechanics and Scaling Laws  

### 5.1 Objectives  

| Objective | Description | Typical use |
|-----------|-------------|-------------|
| **Causal language modelling** | Predict token \(x_t\) given \(x_{<t}\). | Autoregressive generation (GPT‑style). |
| **Masked language modelling** | Randomly replace 15 % of tokens with `[MASK]` and predict the original token. | Bidirectional pre‑training (BERT‑style). |

For both, the per‑token loss is the cross‑entropy  

\[
\mathcal{L} = -\log p_{\theta}(x_t \mid \text{context}).
\]

### 5.2 Back‑propagation through attention  

The softmax inside attention is differentiable, so gradients flow from the loss through the output  

\[
O = \operatorname{softmax}\!\Bigl(\frac{QK^{\top}}{\sqrt{d_k}}\Bigr)V
\]

to **Q**, **K**, **V**, and ultimately to the embedding matrix **E**. A compact form of the gradients (ignoring batch dimensions) is

\[
\begin{aligned}
\Delta &= \operatorname{softmax}\!\Bigl(\frac{QK^{\top}}{\sqrt{d_k}}\Bigr)^{\top}\frac{\partial \mathcal{L}}{\partial O},\\[4pt]
\frac{\partial \mathcal{L}}{\partial Q} &= \frac{1}{\sqrt{d_k}}\,\Delta K,\\
\frac{\partial \mathcal{L}}{\partial K} &= \frac{1}{\sqrt{d_k}}\,Q^{\top}\Delta,\\
\frac{\partial \mathcal{L}}{\partial V} &= \Delta^{\top}.
\end{aligned}
\]

These expressions make it clear that the three projections are tightly coupled during learning.

### 5.3 Optimisers, schedules, and regularisation  

| Component | Typical choice | Rationale |
|-----------|----------------|-----------|
| Optimiser | **AdamW** (Adam + decoupled weight decay) | Handles sparse gradients and works well with large learning rates. |
| Learning‑rate schedule | **Warm‑up + cosine decay**: \(\displaystyle \text{lr}=d_{\text{model}}^{-0.5}\,\min\bigl(\text{step}^{-0.5},\ \text{step}\cdot\text{warmup}^{-1.5}\bigr)\) | Early warm‑up prevents divergence; cosine decay matches empirical scaling. |
| Dropout | 0.1 – 0.2 on attention weights and FFN activations | Mitigates over‑fitting, especially for very large models. |
| Label smoothing | ε = 0.1 | Encourages calibrated probability estimates. |

### 5.4 Empirical scaling laws  

Kaplan *et al.* (2020) observed that the training loss \(L\) follows a power‑law relationship with model size \(N\), dataset size \(D\), and compute \(C\):

\[
L(N,D,C)=A\,N^{-\alpha}+B\,D^{-\beta}+C\,C^{-\gamma}+ \text{const},
\]

where \(A,B,C,\alpha,\beta,\gamma\) are fitted constants.  

**Implications**

* Doubling the number of parameters roughly halves the loss **if** data and compute are also doubled.  
* **Emergent abilities** (in‑context learning, chain‑of‑thought reasoning) appear abruptly once a critical product \(N\cdot D\cdot C\) is crossed, rather than improving linearly.

---  

## 6. From Theory to Practice: Building a Minimal Transformer  

### 6.1 Forward‑pass pseudocode (PyTorch‑style)

```python
def transformer_block(x, mask=None):
    """
    x   : (B, T, d_model)   batch of token embeddings
    mask: (B, 1, T, T)      optional attention mask (0 = hide, 1 = keep)
    returns (B, T, d_model)
    """
    B, T, _ = x.shape

    # ---- 1. Linear projections ------------------------------------------------
    q = x @ W_Q          # (B, T