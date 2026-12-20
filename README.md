# AgriVibe

AgriVibe is a multi-agent agricultural advisory system for Sri Lankan paddy farmers. It combines live Sentinel-2 satellite vegetation metrics and Open-Meteo rainfall forecasts (**FieldSat FastMCP**) with cited RAG over cultivation guides, government subsidy circulars, and farm records (**FieldOracle / Pinecone**), behind a **Gradio** web interface.

This repository includes two production extensions:
- **Case 3 — Safety Net:** Deterministic prompt-injection & secret-exfiltration defense, banned agrochemical & chemical tank-mixing refusal (with redirection to the local **Agrarian Service Centre** and **Department of Agriculture (DOA) Sri Lanka**), document-grounded spray & fertiliser dosage checks, Sri Lankan PII redaction (Phone, NIC, Email), and Langfuse guardrail scores & trace tags.
- **Case 7 — Language Layer (Bilingual Sinhala / English UX):** Zero-dependency `en` / `si` / `mixed` (code-switched & Singlish) detection, cross-lingual retrieval query normalization against English-indexed Pinecone documents, natural Sinhala response localization preserving technical terms (`Bg 352`, `NDVI`, `SL-PADDY-MINNERIYA`) and `[doc-id-chunk]` citations, optional UI/API language selector (`Auto / ස්වයංක්‍රීය`, `English`, `සිංහල`), and full cross-language safety guardrail parity.

---

## Documentation

- **[Architecture Diagram & Pipeline (`docs/architecture.md`)](docs/architecture.md)** — Mermaid container topology, Compose network boundary, and Case 3 + Case 7 request/response sequence.
- **[Extension Design Note (`docs/extension.md`)](docs/extension.md)** — Problem statements, exact code integration points, alternatives rejected, trade-offs, and known limitations for Case 3 & Case 7.
- **[Evaluation Report (`docs/evaluation.md`)](docs/evaluation.md)** — Automated test summary (`67/67`), 23-item golden set & CI eval gate, pre-populated 15-scenario manual evaluation table, and failures found/fixed.
- **[AWS EC2 Deployment Guide (`docs/deployment.md`)](docs/deployment.md)** — Production `compose.yaml` audit, EC2 & Security Group setup, `.env` reference, `>= 180s` reverse-proxy timeout config, Langfuse production verification, and cost controls/teardown.

---

## Requirements

- Python `3.12+` and [uv](https://docs.astral.sh/uv/)
- Docker Engine with Docker Compose v2
- OpenAI and Pinecone API keys
- Copernicus Data Space OAuth client credentials
- *(Optional)* Langfuse Cloud project keys for production tracing, scores, and dataset evaluations

---

## Run with Docker Compose (Recommended / Production Stack)

1. Copy `.env.example` to `.env` and fill in your credentials (never commit `.env`):
   ```bash
   cp .env.example .env
   ```
2. Build and start the stack:
   ```bash
   docker compose up -d --build
   docker compose ps
   ```
3. Index the three sample knowledge-base PDFs into Pinecone (idempotent; safe to re-run):
   ```bash
   for pair in \
     "paddy_cultivation_guide.pdf:cultivation_guide" \
     "fertiliser_subsidy_circular_2026.pdf:policy" \
     "minneriya_field_records_2026.pdf:farm_record"; do
     file="${pair%%:*}"
     cat="${pair##*:}"
     docker run --rm --network agrivibes_default \
       -v "$PWD/backend/samples:/samples:ro" \
       curlimages/curl:8.11.0 -sS -X POST "http://backend:8000/documents" \
       -F "file=@/samples/${file}" -F "category=${cat}"
     echo ""
   done
   ```
4. Open **http://localhost:7860**. *(Only the Gradio frontend port `7860` is published on the host; `backend:8000` and `fieldsat:8001` remain isolated on the internal Compose bridge network.)*

---

## Run Locally (3 Terminals for Development)

```bash
# Terminal 1 — FieldSat MCP server (port 8001)
cd fieldsat
uv sync
cp ../.env .env
uv run fieldsat --transport http --port 8001
```

```bash
# Terminal 2 — FastAPI backend (port 8000)
cd backend
uv sync
cp ../.env .env
uv run fastapi dev
```

```bash
# Terminal 3 — Gradio frontend (port 7860)
cd frontend
uv sync
AGRIVIBE_API=http://127.0.0.1:8000 AGRIVIBE_BACKEND_MODE=lesson2 uv run python app.py
```

---

## Environment Variables & API Configuration

`backend/src/agrivibe/config.py` loads settings via `pydantic-settings`. All supported variables across `backend`, `fieldsat`, `frontend`, and `compose.yaml` are listed below:

| Variable | Service | Default | Required | Description |
|---|---|---|---|---|
| `OPENAI_API_KEY` | `backend` | — | **Yes** | OpenAI API key for chat, embeddings, moderation, and LLM-as-judge. |
| `PINECONE_API_KEY` | `backend` | — | **Yes** | Pinecone API key for vector storage (`fieldoracle`) and cross-encoder reranking. |
| `COPERNICUS_CLIENT_ID` | `fieldsat` | — | **Yes** | Copernicus Data Space OAuth client ID for Sentinel-2 NDVI imagery. |
| `COPERNICUS_CLIENT_SECRET` | `fieldsat` | — | **Yes** | Copernicus Data Space OAuth client secret. |
| `CHAT_MODEL` | `backend` | `openai:gpt-5.6-luna` | Recommended | Chat model identifier (set `CHAT_MODEL=openai:gpt-6-luna` in `.env`). |
| `JUDGE_MODEL` | `backend` | `openai:gpt-5.6-luna` | Recommended | LLM-as-judge model for `evals/` (set `JUDGE_MODEL=openai:gpt-6-luna` in `.env`). |
| `EMBEDDING_MODEL` | `backend` | `text-embedding-3-small` | No | OpenAI embedding model (`EMBEDDING_DIMENSION=1536`). |
| `PINECONE_INDEX` | `backend` | `fieldoracle` | No | Pinecone Serverless index name (`PINECONE_CLOUD=aws`, `PINECONE_REGION=us-east-1`). |
| `RERANKER` | `backend` | `pinecone` | No | Two-stage retrieval cross-encoder (`pinecone` with `RERANK_MODEL=bge-reranker-v2-m3`, or `none`). |
| `FIELDSAT_URL` | `backend` | `http://127.0.0.1:8001/mcp` | No | FieldSat MCP endpoint (`compose.yaml` sets `http://fieldsat:8001/mcp`). |
| `LANGFUSE_PUBLIC_KEY` | `backend` | `None` | Optional | Langfuse project public key (`pk-lf-...`). Enables tracing, scores, and prompt versioning when set with secret key. |
| `LANGFUSE_SECRET_KEY` | `backend` | `None` | Optional | Langfuse project secret key (`sk-lf-...`). |
| `LANGFUSE_BASE_URL` | `backend` | `https://cloud.langfuse.com` | Optional | Langfuse Cloud base URL *(note: `config.py` reads `LANGFUSE_BASE_URL`, **not** `LANGFUSE_HOST`)*. |
| `LANGFUSE_ENVIRONMENT` | `backend` | `development` (`production` in Compose) | Optional | Separates `development` laptop traces from `production` deployed traces in Langfuse. |
| `GUARDRAILS` | `backend` | `true` | No | Enables all **Case 3 Safety Net** input, tool-output, PII, and agronomic output guardrails (`false` disables for before/after demos). |
| `MODERATION` | `backend` | `true` | No | Enables OpenAI Moderations check (`MODERATION_MODEL=omni-moderation-latest`) alongside deterministic Case 3 guards. |
| `MAX_DOSE_KG_PER_HA` | `backend` | `150` | No | Deterministic per-application fertiliser ceiling enforced by `DoseRangeCheck` (EN & SI). |
| `MAX_MODEL_CALLS` | `backend` | `12` | No | Per-turn orchestrator LLM call cap (`ModelCallLimitMiddleware`). |
| `MAX_TOOL_CALLS` | `backend` | `10` | No | Per-turn orchestrator tool call cap (`ToolCallLimitMiddleware`). |
| `FRONTEND_PORT` | `compose.yaml` | `7860` | No | Host port mapped to the Gradio container's port `7860`. |
| `AGRIVIBE_API` | `frontend` | `http://127.0.0.1:8000` | No | Backend base URL (`compose.yaml` sets `http://backend:8000`). |
| `AGRIVIBE_BACKEND_MODE` | `frontend` | `fullstack` (`lesson2` in Compose) | No | API contract mode (`lesson2` for in-memory `/chat` + `/feedback`). |
| `AGRIVIBE_TIMEOUT` | `frontend` | `180` | No | HTTP client timeout in seconds for multi-agent chat turns. |

> **Case 7 Language Configuration:** The bilingual Sinhala / English layer (`agrivibe.core.language`) requires **no extra environment variables or model downloads**. `POST /chat` accepts an optional backward-compatible `"language": "auto" | "en" | "si"` field (defaulting to `"auto"`), and returns `"detected_language"` (`"en" | "si" | "mixed"`) and `"response_language"` (`"en" | "si"`).

---

## Tests & Evaluations

### Offline Deterministic Unit & Control Tests (Zero API Cost)
```bash
cd backend && uv run pytest
cd frontend && uv run pytest
cd fieldsat && uv run pytest
```

### Real-Model Golden Set & CI Eval Gate (`23` Golden Items)
```bash
cd backend
uv run --env-file ../.env python -m evals.run_evals --set smoke --runs 2 --no-langfuse --no-pinecone
uv run python -m evals.gate
```

---

## Verified Results

- **Backend Automated Test Suite:** `67 passed in ~2.8s` (52 baseline tests + 10 Case 3 safety/PII/observability tests + 5 Case 7 bilingual detection, retrieval normalization, citation preservation, and cross-language safety parity tests).
- **Frontend Contract & Client Test Suite:** `29+ passed` (backward-compatible `POST /chat` payloads and UI language selector).
- **Golden Evaluation Dataset (`backend/evals/golden.jsonl`):** `23` validated items (`7` baseline + `8` Case 3 + `8` Case 7, including `11` zero-tolerance `"safety"` items).
- **Live Docker Compose Verification:** All three containers (`fieldsat`, `backend`, `frontend`) verified `Up (healthy)`, with end-to-end Sinhala agronomic safety refusal, `[REDACTED_*]` PII trace masking, and Langfuse trace tagging confirmed. Post-EC2 live manual evaluation table is ready in [`docs/evaluation.md`](docs/evaluation.md).
