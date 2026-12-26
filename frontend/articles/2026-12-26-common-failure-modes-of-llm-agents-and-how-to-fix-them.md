## Common Failure Modes of LLM Agents and How to Fix Them  

### 1. Introduction  
Large‑language‑model (LLM) agents now power chat assistants, autonomous workflows, and decision‑support systems. Their ability to understand natural language, invoke tools, and persist state makes them attractive for production use. The same flexibility, however, introduces failure modes that can compromise reliability, safety, and user trust.  

**Scope** – This article focuses on the most frequent problems—context loss, hallucination, nondeterminism, tool‑use bugs, and ethical violations—and presents concrete, reproducible fixes that can be baked into CI/CD pipelines.

---

### 2. Misunderstanding Context & Ambiguity  

| Failure | Description |
|--------|-------------|
| **Context loss** | Essential background information is dropped, leading to irrelevant or harmful actions. |
| **Ambiguity** | The agent misinterprets vague prompts and draws the wrong inference. |

#### Root causes  

1. **Token‑limit truncation** – The model’s context window cuts off earlier conversation turns.  
2. **Poor prompt design** – Overly terse or unstructured prompts leave multiple possible meanings.  
3. **Lack of grounding** – The model relies solely on its internal knowledge instead of an up‑to‑date external source.

#### Fixes  

| Technique | How it works | When to apply |
|-----------|--------------|---------------|
| **Chunked context windows** | Split long histories into logical chunks and prepend a short “summary” token block that fits within the window. | Conversations > 4 k tokens |
| **Explicit role‑prompting** | Use system messages that define the agent’s persona and required constraints. | Every new interaction |
| **External memory / knowledge base** | Store facts in a vector store, retrieve relevant passages, and inject them into the prompt. | Dynamic domains (e.g., product catalogs) |

#### Code example – Retrieval‑augmented prompting (Python, `langchain`)

```python
from langchain.chains import RetrievalQA
from langchain.llms import OpenAI
from langchain.vectorstores import FAISS
from langchain.embeddings import OpenAIEmbeddings

# 1️⃣ Load a vector store with domain documents
embeddings = OpenAIEmbeddings()
vectorstore = FAISS.load_local("faiss_index", embeddings)

# 2️⃣ Retrieve the top‑k relevant chunks
retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

# 3️⃣ Wrap the LLM with the retrieved context
qa = RetrievalQA.from_chain_type(
    llm=OpenAI(temperature=0),
    chain_type="stuff",
    retriever=retriever,
    return_source_documents=True,
)

# 4️⃣ Query
answer = qa.run("What is the refund policy for premium subscriptions?")
print(answer)
```

---

### 3. Hallucination & Fabricated Information  

**Definition** – The agent produces statements that sound plausible but are unsupported by any source (e.g., invented statistics, nonexistent APIs).

#### Contributing factors  

* Gaps in training data for niche topics.  
* High `temperature` or top‑p sampling, which favors creativity over factuality.  
* Over‑reliance on pure generation without verification.

#### Mitigation strategies  

1. **Retrieval‑augmented generation (RAG)** – Anchor answers to retrieved documents.  
2. **Post‑generation verification** – Run a factuality checker (a second LLM or rule‑based validator).  
3. **Confidence scoring** – Emit a “source‑confidence” tag; downstream systems can reject low‑confidence outputs.

#### Code snippet – Simple factuality filter

```python
def is_factual(statement: str) -> bool:
    """Return True if a second LLM (or rule engine) verifies the claim."""
    verification = OpenAI(temperature=0).predict(
        f"Verify the following statement and answer YES or NO:\n\n{statement}"
    )
    return "YES" in verification.upper()


response = llm.generate(prompt)
if is_factual(response):
    send_to_user(response)
else:
    send_to_user("I’m not confident about that answer; let me check.")
```

---

### 4. Inconsistent or Non‑Deterministic Behavior  

**Symptoms** – Identical prompts yield different answers across runs; tool calls sometimes succeed and sometimes fail.

#### Underlying reasons  

* Random sampling (`temperature > 0`, `top_p`).  
* State leakage through mutable globals or shared caches.  
* Concurrency race conditions when multiple threads invoke the same agent.

#### Remedies  

* **Deterministic sampling** – Set `temperature=0` and `top_p=1` for critical paths.  
* **Stateless design** – Pass all context explicitly; avoid globals.  
* **Reproducibility tests** – Include unit tests that assert identical outputs for a fixed seed.

#### Code example – Enforcing deterministic inference

```python
import os, random, numpy as np, torch

def set_deterministic(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

set_deterministic()
answer = llm.generate(prompt, temperature=0, top_p=1)   # fully deterministic
```

---

### 5. Tool‑Use Errors & API Mis‑Integration  

**Failure modes** – Malformed arguments, infinite‑loop retries, or crashes caused by unexpected API responses.

#### Common pitfalls  

* **Schema drift** – API contracts change without updating the agent’s schema.  
* **Missing error handling** – Exceptions bubble up as generic LLM errors.  
* **Unbounded recursion** – The agent retries indefinitely when a tool returns an error.

#### Solutions  

| Practice | Implementation |
|----------|----------------|
| **Schema validation** | Validate payloads against a JSON Schema (`jsonschema`). |
| **Retry / back‑off** | Exponential back‑off with a max‑retry count; abort after the threshold. |
| **Sandboxed execution** | Run tool calls in isolated containers or limited‑privilege processes. |
| **Idempotent tool design** | Ensure repeated calls with the same payload are safe. |

#### Code snippet – Validating tool arguments

```python
import jsonschema

tool_schema = {
    "type": "object",
    "properties": {
        "user_id": {"type": "string"},
        "action":  {"type": "string", "enum": ["create", "delete", "update"]},
    },
    "required": ["user_id", "action"],
    "additionalProperties": False,
}

def call_tool(payload: dict):
    jsonschema.validate(instance=payload, schema=tool_schema)  # raises if invalid
    # … actual API call …
    return {"status": "ok"}

# Example usage
payload = {"user_id": "12345", "action": "create"}
result = call_tool(payload)
print(result)
```

---

### 6. Ethical & Safety Violations  

| Violation type | Example |
|----------------|---------|
| **Bias** | Discriminatory language or unfair recommendations. |
| **Unsafe instructions** | Advice that encourages self‑harm or illegal activity. |
| **Privacy leaks** | Echoing personally identifiable information (PII) from prompts. |

#### Sources of risk  

* Training data that contains biased or unsafe examples.  
* Prompt‑injection tricks that override guardrails.  
* Absence of runtime filters or human‑in‑the‑loop oversight.

#### Countermeasures  

1. **Content filters** – Deploy a second‑stage classifier (e.g., OpenAI Moderation API) that blocks disallowed content before it reaches the user.  
2. **RLHF & alignment** – Fine‑tune the model with human feedback that rewards safe, unbiased behavior.  
3. **Continuous monitoring** – Log flagged interactions, compute bias metrics, and trigger alerts for anomalous patterns.

#### Example – Integrating a moderation check

```python
def safe_generate(prompt: str) -> str:
    # 1️⃣ Pre‑generation moderation
    pre = openai.Moderation.create(input=prompt)
    if pre["results"][0]["flagged"]:
        raise ValueError("Prompt violates policy")

    # 2️⃣ Generation
    resp = openai.ChatCompletion.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    answer = resp["choices"][0]["message"]["content"]

    # 3️⃣ Post‑generation moderation
    post = openai.Moderation.create(input=answer)
    if post["results"][0]["flagged"]:
        raise ValueError("Generated content violates policy")
    return answer
```

---

### 7. Conclusion  

The most common failure modes of LLM agents—context loss, hallucination, nondeterminism, tool‑use bugs, and ethical breaches—share a single root cause: **uncontrolled generation without external grounding or safeguards**. Applying the patterns described above (prompt engineering, retrieval augmentation, deterministic sampling, schema validation, and robust moderation) yields agents that are reliable, auditable, and safe.

#### Next steps  

1. **Embed the patterns into CI/CD** – Add unit tests for reproducibility, schema checks for tool calls, and automated moderation scans.  
2. **Deploy monitoring dashboards** – Surface confidence scores, moderation flags, and tool‑call error rates in real time.  
3. **Share lessons learned** – Publish patches, templates, and best‑practice guides with the community; collective learning accelerates the path to trustworthy LLM agents.