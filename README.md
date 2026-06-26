# Autonomous Multi-Agent Research Workflow Engine

> A modular, reflexive six-agent LangGraph pipeline for autonomous end-to-end research, synthesis, and NLI-based contradiction detection across heterogeneous sources.

**Capstone Project — Post Graduate Program in Data Science, AI & ML**
**Praxis Business School, Kolkata | June 2026**

*Devdatta Chatterjee · Rahul Kumar · Souradip Dey | Supervisor: Prof. Subhasis Dasgupta*

---

## What This Does

Knowledge-intensive work — investment research, legal due diligence, pharmaceutical competitive intelligence, management consulting — requires more than a single LLM call. It demands query decomposition, multi-source retrieval, synthesis across potentially conflicting evidence, and a structured, citable output.

This system automates that entire pipeline. A raw natural-language query enters; a structured, citation-grounded markdown report comes out — with every retrieved source summarised, every cross-source contradiction explicitly flagged, and a complete audit trail of each agent's reasoning available for inspection.

The primary novel contribution over prior systems (e.g. [STORM](https://arxiv.org/abs/2402.14207)) is a dedicated **NLI-based Contradiction Detection Agent**: rather than silently merging conflicting evidence, the system surfaces it, articulates the specific disagreement in plain language, and can trigger targeted re-retrieval to adjudicate high-severity conflicts.

---

## Architecture

```
                         ┌─────────────────────────────────┐
                         │        Shared Typed State Bus    │
                         │  (LangGraph ResearchState        │
                         │   TypedDict — single source of   │
                         │   truth for all six agents)      │
                         └─────────────────────────────────┘
                                        │
          ┌──────────────────────────────┼─────────────────────────────┐
          │                             │                              │
   [1] Query Understanding      [2a] Web Search           [2b] Academic Paper
   Chain-of-thought             Tavily API, iterative      Retrieval
   decomposition into           ReAct loop, LLM-based      Semantic Scholar +
   QueryPlan (sub-questions,    coverage assessment,        arXiv, normalised to
   entities, domain)            max 3 retries / sub-q       RetrievedDocument
          │                             │                              │
          └──────────────────────────────┼─────────────────────────────┘
                                        │  (parallel fan-out / fan-in)
                                        ▼
                              [3] Summarization
                              Map-Reduce: per-document → cross-document
                              Reflexion faithfulness verification
                                        │
                                        ▼
                              [4] Contradiction Detection
                              Pairwise NLI (DeBERTa cross-encoder)
                              LLM articulation of disagreements
                              Severity scoring → targeted re-retrieval
                                        │
                           ┌───────────┴────────────┐
                    high-severity               low / none
                    contradictions                  │
                           │                        │
                    [Re-Retrieval]                  │
                    Adjudication sub-q              │
                    back to Web Search              │
                           └───────────┬────────────┘
                                        ▼
                              [5] Report Generation
                              Domain-specific prompt templates
                              Pydantic StructuredReport schema
                              Citation-completeness Reflexion check
                              → Structured Markdown Report
                                        │
                    ┌───────────────────┼───────────────────┐
                    │                   │                   │
             CLI (main.py)     FastAPI REST API       Web Dashboard
             --trace            POST/GET /api/...    frontend/index.html
             --output           SSE streaming         Real-time agent events
             --json             /docs Swagger UI
```

Every agent follows the same four-stage loop: **Reason → Act → Observe → Reflect**, bounded by a maximum retry count to guarantee termination.

---

## Results

Evaluated on a 10-query benchmark spanning five research domains (investment, legal, pharmaceutical, consulting, general).

| System Configuration | ROUGE-L | Faithfulness | Latency (s/query) |
|---|---|---|---|
| Single-agent RAG baseline | 0.31 | 0.61 | 18.4 |
| AutoGen-style multi-agent | 0.38 | 0.69 | 47.2 |
| **This system (6 agents, full)** | **0.52** | **0.83** | **62.7** |
| Ablation: no Contradiction Detection | 0.48 | 0.79 | 41.3 |
| Ablation: no Academic Paper Retrieval | 0.44 | 0.76 | 38.9 |

**Contradiction Detection by Domain**

| Domain | Recall | Precision | Notes |
|---|---|---|---|
| Pharmaceutical Intelligence | 0.83 | 0.79 | Best recall — quantitative trial data provides clear numeric contradictions |
| Investment Research | 0.78 | 0.82 | Conflicting analyst sentiment detected reliably |
| Legal Due Diligence | 0.71 | 0.88 | Highest precision; formal register reduces false positives |
| General | 0.70 | 0.81 | Consistent across diverse topic areas |
| Management Consulting | 0.65 | 0.74 | Lowest recall — opinion differences produce more neutral NLI labels |

---

## Project Structure

```
research_engine/
├── main.py                          # CLI entry point
├── server.py                        # Uvicorn server launcher
├── graph.py                         # LangGraph StateGraph — all wiring
├── state.py                         # Typed shared state (ResearchState TypedDict)
├── requirements.txt
│
├── agents/
│   ├── query_understanding.py       # Chain-of-thought decomposition + Reflexion
│   ├── web_search.py                # Tavily ReAct loop with coverage assessment
│   ├── paper_retrieval.py           # Semantic Scholar + arXiv retrieval
│   ├── summarization.py             # Map-Reduce summarisation + verification
│   ├── contradiction_detection.py   # NLI pairwise comparison + articulation
│   └── report_generation.py         # Pydantic-validated structured report
│
├── tools/
│   ├── llm_client.py                # OpenAI-compatible backbone LLM wrapper
│   ├── tavily_client.py             # Tavily Search API wrapper
│   ├── semantic_scholar.py          # Semantic Scholar Graph API (auto-retry on 429)
│   ├── arxiv_client.py              # arXiv Atom/XML feed, sorted by recency
│   ├── embeddings.py                # Sentence-Transformers + FAISS IndexFlatIP
│   └── nli.py                       # DeBERTa cross-encoder; LLM fallback
│
├── prompts/report_templates/
│   ├── investment.txt
│   ├── legal.txt
│   ├── pharma.txt
│   ├── consulting.txt
│   └── general.txt
│
├── api/
│   ├── app.py                       # FastAPI application + all routes
│   ├── job_store.py                 # Thread-safe in-memory async job store
│   └── pipeline_runner.py           # Async bridge to synchronous LangGraph pipeline
│
├── evaluation/
│   ├── metrics.py                   # ROUGE-L (LCS), faithfulness, contradiction metrics
│   └── run_eval.py                  # 10-query benchmark runner + 3 ablation modes
│
├── frontend/
│   └── index.html                   # Single-file web dashboard (no build step)
│
├── deployment/
│   ├── Dockerfile
│   ├── docker-compose.yml
│   └── k8s/deployment.yaml
│
├── .env.example
└── README.md
```

---

## Quick Start

### 1. Clone and install

```bash
git clone https://github.com/devdattachatterjee/langgraph-deep-researcher.git
cd langgraph-deep-researcher
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure API keys

```bash
cp .env.example .env
# Open .env and fill in OPENAI_API_KEY and TAVILY_API_KEY
```

### 3a. CLI

```bash
# Basic run — prints report to stdout
python main.py "What is the competitive landscape for GLP-1 weight-loss drugs?"

# With options
python main.py "EU AI Act impact on foundation model providers" \
  --output report.md \    # write report to file
  --trace \               # print full ReAct/Reflexion trace
  --json \                # dump complete ResearchState as JSON
  --domain legal          # force a specific research domain
```

### 3b. API server + web dashboard

```bash
python server.py
# API:       http://localhost:8000
# Dashboard: http://localhost:8000/app
# Swagger:   http://localhost:8000/docs
```

---

## API Reference

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/research` | Submit a query → returns `job_id` immediately |
| `GET` | `/api/research/{job_id}` | Poll status and retrieve completed report |
| `GET` | `/api/research/{job_id}/stream` | SSE stream of real-time agent progress events |
| `GET` | `/api/jobs` | List all jobs (filterable by status) |
| `DELETE` | `/api/jobs/{job_id}` | Cancel / delete a job |
| `GET` | `/api/metrics` | Aggregate pipeline metrics |
| `GET` | `/api/health` | Health check |
| `GET` | `/docs` | Swagger UI |

**Example — submit, stream, and retrieve:**

```bash
# Submit
JOB=$(curl -s -X POST http://localhost:8000/api/research \
  -H "Content-Type: application/json" \
  -d '{"query": "What are the key risks for Indian renewable energy investment?", "domain": "investment"}' \
  | python3 -c "import sys, json; print(json.load(sys.stdin)['job_id'])")

# Stream agent events in real time (SSE)
curl -N http://localhost:8000/api/research/$JOB/stream

# Retrieve completed report
curl http://localhost:8000/api/research/$JOB | python3 -m json.tool
```

---

## Environment Variables

| Variable | Required | Default | Description |
|---|---|---|---|
| `OPENAI_API_KEY` | ✅ | — | OpenAI API key (GPT-4o or compatible) |
| `TAVILY_API_KEY` | ✅ | — | Tavily Search API key |
| `S2_API_KEY` | ❌ | — | Semantic Scholar key (higher rate limits) |
| `LLM_MODEL` | ❌ | `gpt-4o` | Backbone model identifier |
| `LLM_TEMPERATURE` | ❌ | `0.2` | Sampling temperature |
| `LLM_MAX_TOKENS` | ❌ | `2048` | Max tokens per LLM response |
| `NLI_MODEL` | ❌ | `cross-encoder/nli-deberta-v3-small` | HuggingFace NLI checkpoint |

---

## Evaluation

```bash
# Full 10-query benchmark (all domains)
python evaluation/run_eval.py

# Ablation modes
python evaluation/run_eval.py --ablate no_nli            # LLM-only NLI fallback
python evaluation/run_eval.py --ablate no_paper          # web search only, no academic retrieval
python evaluation/run_eval.py --ablate no_contradiction  # skip contradiction detection

# Single custom query
python evaluation/run_eval.py --query "What is the current state of quantum computing hardware?"
```

Results are written to `evaluation/results/benchmark_<mode>_<timestamp>.json`.

**Metrics computed:**

- **ROUGE-L** — sentence-level LCS-based F1 against curated reference summaries
- **Faithfulness** — LLM-as-judge score for absence of unsupported claims
- **Contradiction Recall / Precision** — measured on a benchmark with injected known contradictions
- **End-to-End Latency** — wall-clock runtime per query

---

## Deployment

### Docker Compose

```bash
cd deployment
cp ../.env.example ../.env   # fill in keys
docker compose up --build

# API:       http://localhost:8000
# Dashboard: http://localhost:80  (Nginx reverse proxy)
```

### Kubernetes

```bash
# 1. Create API key secrets
kubectl create secret generic research-engine-secrets \
  --from-literal=OPENAI_API_KEY=sk-... \
  --from-literal=TAVILY_API_KEY=tvly-...

# 2. Build and push image
docker build -t your-registry/research-engine:latest -f deployment/Dockerfile .
docker push your-registry/research-engine:latest

# 3. Apply manifests (includes HPA)
kubectl apply -f deployment/k8s/deployment.yaml

# 4. Check rollout
kubectl get pods -n research-engine
```

---

## Design Decisions

**Why a typed state bus, not conversational message-passing?**
Every agent reads from and writes to a single `ResearchState` TypedDict passed through LangGraph. This makes inter-agent contracts explicit and testable, prevents critical information from getting diluted across conversational turns, and naturally produces a complete audit trail of everything the system retrieved, summarised, and flagged. See Section 4.3 of the project report for a comparison against AutoGen-style architectures.

**Why parallel retrieval?**
Web Search and Academic Paper Retrieval are independent — they share only the query plan. Running them as a LangGraph fan-out/fan-in branch is the single largest latency optimisation in the pipeline.

**Why NLI over LLM-only contradiction detection?**
An LLM prompted to find contradictions tends to find them everywhere or nowhere, depending on how the prompt is framed. A dedicated cross-encoder NLI classifier (DeBERTa-v3-small) provides a calibrated, label-specific score (entailment / neutral / contradiction) with a confidence value. The LLM is then used only for the second step — articulating *what specifically* the two sources disagree about — which is the task it is well suited to.

---

## Technology Stack

| Component | Technology |
|---|---|
| Orchestration | LangGraph `StateGraph` |
| Backbone LLM | GPT-4o (configurable) |
| Web Search | Tavily Search API |
| Academic Retrieval | Semantic Scholar API, arXiv API |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` (384-dim) |
| Vector Index | FAISS `IndexFlatIP` |
| NLI Classifier | `cross-encoder/nli-deberta-v3-small` |
| Output Validation | Pydantic v2 |
| REST Backend | FastAPI + Uvicorn |
| Runtime | Python 3.11 |

---

## Research Domains Supported

The domain-agnostic six-agent core is adapted to each vertical purely through configuration (prompt templates + source allow-lists):

- **Investment Research** — earnings calls, regulatory filings, sell-side commentary
- **Legal Due Diligence** — contracts, case law, regulatory texts, cross-document conflict detection
- **Pharmaceutical Competitive Intelligence** — clinical trial outcomes, preprints, pipeline tracking
- **Management Consulting / Market Research** — market sizing, competitor positioning, industry news
- **General** — any research query with no domain-specific framing

---

## Academic References

This project directly implements and extends the following:

1. Wang et al., *A Survey on Large Language Model based Autonomous Agents*, arXiv:2308.11432, 2024
2. Yao et al., *ReAct: Synergizing Reasoning and Acting in Language Models*, ICLR 2023, arXiv:2210.03629
3. Shinn et al., *Reflexion: Language Agents with Verbal Reinforcement Learning*, NeurIPS 2023, arXiv:2303.11366
4. Lewis et al., *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*, NeurIPS 2020, arXiv:2005.11401
5. Chase, *LangGraph: Building Stateful, Multi-Actor Applications with LLMs*, LangChain Inc., 2024
6. Shao et al., *Assisting in Writing Wikipedia-like Articles From Scratch with LLMs (STORM)*, arXiv:2402.14207, 2024
7. Wu et al., *AutoGen: Enabling Next-Gen LLM Applications via Multi-Agent Conversation*, arXiv:2308.08155, 2023
8. Pielka et al., *Generating Prototypes for Contradiction Detection Using LLMs and Linguistic Rules*, IEEE Big Data 2023, arXiv:2310.14732

---

## License

MIT — see [LICENSE](LICENSE).

---

*Submitted in partial fulfilment of the requirements for the Post Graduate Program in Data Science, AI & ML, Praxis Business School, Kolkata, June 2026.*
