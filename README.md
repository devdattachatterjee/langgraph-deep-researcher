# Autonomous Multi-Agent Research Workflow Engine

**Capstone Project — Praxis Tech School, Kolkata**

A production-grade, six-agent LangGraph pipeline that transforms a raw research question into a structured, citation-grounded markdown report — with automatic contradiction detection, a FastAPI backend, and a live web dashboard.

---

## Architecture

```
Query → [Query Understanding] → [Web Search ‖ Paper Retrieval]
      → [Summarization] → [Contradiction Detection]
      → [Report Generation] → Structured Markdown Report
                  ↑
         FastAPI REST API + SSE streaming
                  ↑
         React-style HTML/JS Dashboard
```

---

## Project Structure

```
research_engine/
├── main.py                          # CLI entry point
├── server.py                        # Uvicorn server launcher
├── graph.py                         # LangGraph StateGraph wiring
├── state.py                         # Typed shared state (ResearchState)
│
├── agents/
│   ├── query_understanding.py       # Sub-question decomposition
│   ├── web_search.py                # Tavily live web retrieval
│   ├── paper_retrieval.py           # Semantic Scholar + arXiv
│   ├── summarization.py             # Map-Reduce summarization
│   ├── contradiction_detection.py   # NLI pairwise comparison
│   └── report_generation.py        # Pydantic-validated report
│
├── api/
│   ├── app.py                       # FastAPI application + all routes
│   ├── job_store.py                 # Thread-safe in-memory job store
│   └── pipeline_runner.py           # Async bridge (thread pool executor)
│
├── tools/
│   ├── llm_client.py               # OpenAI wrapper
│   ├── tavily_client.py            # Tavily Search API
│   ├── semantic_scholar.py         # Semantic Scholar API
│   ├── arxiv_client.py             # arXiv API
│   ├── embeddings.py               # Sentence-Transformers + FAISS
│   └── nli.py                      # NLI classifier (DeBERTa / LLM fallback)
│
├── frontend/
│   └── index.html                   # Full dashboard (single-file, no build step)
│
├── prompts/report_templates/        # Domain-specific report framing
│   ├── investment.txt
│   ├── legal.txt
│   ├── pharma.txt
│   ├── consulting.txt
│   └── general.txt
│
├── evaluation/
│   ├── metrics.py                   # ROUGE-L, faithfulness, contradiction recall
│   └── run_eval.py                  # Benchmark runner + ablation harness
│
├── deployment/
│   ├── Dockerfile                   # Production Docker image
│   ├── docker-compose.yml           # Full stack: API + Nginx
│   ├── nginx/nginx.conf             # Reverse proxy + SSE support
│   └── k8s/deployment.yaml          # Kubernetes manifests + HPA
│
├── .env.example                     # API key template
├── requirements.txt
└── README.md
```

---

## Quick Start

### 1. Install

```bash
git clone <your-repo-url> && cd research_engine
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure

```bash
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY and TAVILY_API_KEY
```

### 3a. CLI usage

```bash
python main.py "What is the competitive landscape for GLP-1 drugs?"
python main.py "EU AI Act impact on foundation models" --output report.md --trace
```

### 3b. API + Dashboard

```bash
python server.py          # starts at http://localhost:8000
# Open http://localhost:8000/app  → Dashboard UI
# Open http://localhost:8000/docs → Swagger API docs
```

---

## API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/research` | Submit a query → returns `job_id` immediately |
| `GET` | `/api/research/{job_id}` | Poll status + report |
| `GET` | `/api/research/{job_id}/stream` | SSE stream of agent progress events |
| `GET` | `/api/jobs` | List all jobs (filter by status) |
| `DELETE` | `/api/jobs/{job_id}` | Cancel / delete a job |
| `GET` | `/api/metrics` | Aggregate pipeline metrics |
| `GET` | `/api/health` | Health check |
| `GET` | `/docs` | Swagger UI |

### Example: submit and poll

```bash
# Submit
JOB=$(curl -s -X POST http://localhost:8000/api/research \
  -H "Content-Type: application/json" \
  -d '{"query":"What are SEBI algo trading regulations?","domain":"legal"}' \
  | python3 -c "import sys,json; print(json.load(sys.stdin)['job_id'])")

# Poll
curl http://localhost:8000/api/research/$JOB | python3 -m json.tool

# Stream events (SSE)
curl -N http://localhost:8000/api/research/$JOB/stream
```

---

## Docker Deployment

```bash
cd deployment
cp ../.env.example ../.env   # fill in keys
docker compose up --build
# API:       http://localhost:8000
# Dashboard: http://localhost:80
```

## Kubernetes Deployment

```bash
# 1. Create secrets
kubectl create secret generic research-engine-secrets \
  --from-literal=OPENAI_API_KEY=sk-... \
  --from-literal=TAVILY_API_KEY=tvly-...

# 2. Build and push image
docker build -t your-registry/research-engine:latest -f deployment/Dockerfile .
docker push your-registry/research-engine:latest

# 3. Apply manifests
kubectl apply -f deployment/k8s/deployment.yaml

# 4. Check status
kubectl get pods -n research-engine
```

---

## Evaluation

```bash
python evaluation/run_eval.py                        # full benchmark (10 queries)
python evaluation/run_eval.py --ablate no_nli        # ablation: no NLI
python evaluation/run_eval.py --ablate no_paper      # ablation: no academic retrieval
python evaluation/run_eval.py --query "custom query" # single query
```

Results saved to `evaluation/results/benchmark_<mode>_<timestamp>.json`.

| Metric | Description |
|--------|-------------|
| ROUGE-L | LCS-based F1 vs. reference summaries |
| Faithfulness | LLM-as-Judge hallucination score |
| Contradiction Recall | % of seeded contradictions detected |
| Contradiction Precision | % of detections that were real |
| Latency | Wall-clock pipeline runtime |

---

## Environment Variables

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `OPENAI_API_KEY` | ✅ | — | OpenAI API key |
| `TAVILY_API_KEY` | ✅ | — | Tavily Search key |
| `S2_API_KEY` | ❌ | — | Semantic Scholar (higher rate limits) |
| `LLM_MODEL` | ❌ | `gpt-4o` | Backbone model |
| `LLM_TEMPERATURE` | ❌ | `0.2` | Sampling temperature |
| `LLM_MAX_TOKENS` | ❌ | `2048` | Max response tokens |
| `NLI_MODEL` | ❌ | `cross-encoder/nli-deberta-v3-small` | NLI checkpoint |

---

*Submitted in partial fulfilment of Praxis Tech School Capstone requirements.*
