# Evaluating LLM Applications in Production  

## Introduction  
Deploying large language models (LLMs) in customer‑facing or internal systems promises higher automation, richer user experiences, and new revenue streams. Production environments, however, impose constraints that are rarely encountered in research labs:

| Constraint | Why It Matters |
|------------|----------------|
| **Latency & cost** | Real‑time responses must meet SLA budgets while keeping per‑token spend under control. |
| **Reliability** | A single hallucination can damage brand trust or expose sensitive data. |
| **Compliance** | Data‑residency, privacy regulations, and ethical‑use policies must be enforced continuously. |

The evaluation framework below treats these constraints as first‑class citizens. It combines business‑level success criteria, systematic data and prompt validation, performance benchmarking, observability, and governance into a repeatable workflow.

---

## 1. Define Success Criteria  

| Dimension | Metric | Typical Target |
|-----------|--------|----------------|
| **Business** | Conversion‑rate uplift, tickets resolved per hour, NPS improvement | +5 % conversion, 90 % ticket‑resolution |
| **Technical** | Accuracy (F1, BLEU, ROUGE), latency (p99), throughput (req/s), cost per 1 k tokens | F1 ≥ 0.85, p99 ≤ 200 ms, ≥ 500 req/s, $0.02/1 k tokens |
| **Risk** | Hallucination rate, PII‑leak incidents, compliance violations | < 0.1 % hallucinations, 0 PII leaks |

### Trade‑off Matrix  

| Goal | Desired Quality | Desired Efficiency | Risk Tolerance |
|------|----------------|-------------------|----------------|
| **Customer‑support bot** | High (accurate resolutions) | Moderate (≤ 150 ms) | Low (no hallucinations) |
| **Content generation** | Medium (creative variance) | High (batch throughput) | Medium (post‑filtering) |

Capture this matrix in a simple spreadsheet or a YAML file; downstream tests will reference it automatically.

---

## 2. Validate Data & Prompts  

### 2.1 Data Provenance & Representativeness  
1. **Source audit** – Log the origin (CRM, logs, public corpora) and licensing for every dataset.  
2. **Distribution check** – Compare feature histograms (topic, language, length) against live traffic using KL‑divergence.  

```python
import pandas as pd
from scipy.stats import entropy

def kl_divergence(p, q):
    """Return KL(p‖q). Both arrays must sum to 1."""
    return entropy(p, q)

train = pd.read_csv('train_topic_counts.csv')
prod  = pd.read_csv('prod_topic_counts.csv')
kl = kl_divergence(train['freq'], prod['freq'])
print(f'KL divergence: {kl:.4f}')
```

A KL > 0.2 indicates a coverage gap and signals the need for additional data collection.

### 2.2 Prompt‑Robustness Testing  
* **Variations** – paraphrase, case changes, whitespace, emoji insertion.  
* **Adversarial inputs** – contradictory facts, ambiguous queries, jailbreak attempts.  

Automate with a parameterised harness:

```bash
for p in prompts/*.txt; do
  for v in variations/*.txt; do
    python run_prompt.py --prompt "$p" --variation "$v" >> results.csv
  done
done
```

Measure answer consistency (e.g., Jaccard similarity). Flag any drop > 10 %.

### 2.3 Ground‑Truth Creation & Continuous Evaluation  
| Phase | Action | Frequency |
|-------|--------|-----------|
| **Initial labeling** | Domain experts annotate ~5 k balanced examples. | One‑off |
| **Active learning** | Surface low‑confidence outputs to annotators; add corrected pairs to the test set. | Weekly |
| **Versioning** | Store datasets in DVC, LakeFS, or Git‑LFS to guarantee reproducibility. | Ongoing |

---

## 3. Assess Performance & Scalability  

### 3.1 Latency Benchmarking  
Run micro‑benchmarks on every target hardware class (GPU, CPU, inference‑ASIC) with realistic prompt lengths.

| Hardware | p50 (ms) | p95 (ms) | Cost / request |
|----------|----------|----------|----------------|
| A100 40 GB | 45 | 78 | $0.001 |
| T4 16 GB  | 78 | 120 | $0.0008 |
| Intel CPU | 210 | 350 | $0.0005 |

### 3.2 Load‑Testing at Scale  
Use **locust** or **k6** to simulate concurrent users and traffic bursts:

```bash
k6 run --vus 500 --duration 5m load_test.js
```

Collect:

* **Throughput** (req/s)  
* **Error rate** (HTTP 5xx, model‑level failures)  
* **Queue latency** (time spent waiting in the request queue)

Scale horizontally until the target throughput (e.g., 2 000 req/s) is reached with < 1 % error.

### 3.3 Cost Analysis & Budgeting  
Compute total cost of ownership (TCO):

```
TCO = (Compute cost per hour × Hours) +
      (Storage cost per GB × Data size) +
      (API cost per token × Tokens processed)
```

Set daily‑spend alerts at, for example, 80 % of the allocated budget.

---

## 4. Monitoring, Observability, and Feedback Loops  

### 4.1 Real‑time Metrics  

| Metric | Source | Alert Threshold |
|--------|--------|-----------------|
| Latency (p99) | Inference gateway | > 250 ms |
| Error rate | HTTP status | > 0.5 % |
| Hallucination score* | Light‑weight self‑check model | > 0.05 |
| PII‑leak probability | Regex/ML detector | > 0.01 |

\*The hallucination score is produced by a compact “self‑check” model that flags low‑confidence or contradictory outputs.

### 4.2 Automated Rollback  
1. **Prometheus** scrapes metrics; **Alertmanager** forwards critical alerts to Slack/webhook.  
2. A Kubernetes **Job** rolls back the deployment to the previous stable model tag.

```yaml
apiVersion: batch/v1
kind: Job
metadata:
  name: rollback-llm
spec:
  template:
    spec:
      containers:
      - name: rollback
        image: myregistry/llm-deployer:{{previous_tag}}
      restartPolicy: Never
```

### 4.3 Human‑in‑the‑Loop Pipelines  
* **Drift detection** – Daily sample of live queries; compute embedding distance to the training set. Trigger a review when the distance exceeds a preset threshold.  
* **Correction UI** – Agents edit erroneous responses; the corrected pairs re‑enter the active‑learning loop.

---

## 5. Security, Compliance, and Ethical Governance  

### 5.1 Data Privacy  
* **PII redaction** – Run a deterministic scrubbing pipeline (e.g., Microsoft Presidio) before logging or sending data to the model.  
* **Region‑locked storage** – Enforce bucket policies that map user locale to compliant storage zones.

### 5.2 Model Safety  
* **Bias detection** – Run demographic‑parity tests on a curated benchmark (e.g., Gendered Pronoun dataset).  
* **Content filtering** – Chain a toxicity classifier (OpenAI Moderation API or a custom model) after generation; block or rewrite unsafe outputs.  
* **Jailbreak resistance** – Include adversarial prompts in the robustness suite and require a “safe‑response” rate > 95 %.

### 5.3 Documentation & Audits  
Maintain a **Model Card** and **Data Sheet** versioned alongside code. Log every model promotion with:

* Model hash  
* Training‑data snapshot ID  
* Evaluation scores (business, technical, safety)

Store the immutable log in an append‑only ledger to satisfy audit requirements.

---

## Conclusion  
Evaluating LLMs for production requires a **holistic** checklist that spans business impact, technical performance, robustness, observability, and governance. By:

1. Codifying success criteria in a trade‑off matrix,  
2. Systematically validating data and prompts,  
3. Benchmarking latency, throughput, and cost,  
4. Instrumenting real‑time monitoring with automated rollback, and  
5. Embedding security, compliance, and ethical safeguards,  

organizations can move from ad‑hoc experiments to reliable, scalable AI services.

**Next steps**  
* Adopt this framework as a living SOP.  
* Iterate on metrics each sprint.  
* Embed continuous evaluation into the CI/CD pipeline.  

A structured evaluation culture turns LLM deployments from risky pilots into sustainable revenue generators.