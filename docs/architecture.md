# AgriVibe System Architecture (Case 3: Safety Net & Case 7: Language Layer)

This document illustrates AgriVibe's production container topology, network isolation boundary, multi-agent orchestration, **Case 3 (Safety Net)** guardrails, **Case 7 (Language Layer)** bilingual pipeline, and **Langfuse Cloud** observability.

---

## 1. Production Architecture & Network Boundary

Only the **Gradio Frontend (`0.0.0.0:7860`)** is published outside the Docker Compose bridge network. Both the **FastAPI Backend (`backend:8000`, single worker, no `--reload`)** and the **FieldSat FastMCP Server (`fieldsat:8001`, no `--reload`)** run as unprivileged users (`uid 10001`) on the internal Compose network with zero host-port bindings.

```mermaid
flowchart TB
    Farmer["Farmer Browser (English / Sinhala / Mixed)"]

    subgraph ComposeNet["Docker Compose Network Boundary (AWS EC2 Host)"]
        direction TB

        subgraph PublicZone["Public Entrypoint (Only Port 7860 Published)"]
            FE["Gradio Frontend (python app.py, port 7860, Language Selector: Auto / EN / SI, Timeout: 180s)"]
        end

        subgraph InternalZone["Internal Compose Bridge Only (No Host Ports Published)"]
            subgraph BE["FastAPI Backend (uvicorn --workers 1, port 8000, no auto-reload)"]
                API["POST /chat & POST /feedback"]
                LangDetect["Case 7: Language Layer (detect_language: en / si / mixed, set_turn_language)"]
                InGuards["Case 3 Input Guardrails (PIIMiddleware: Phone/NIC/Email -> PromptInjectionGuard -> AgronomicInputGuard -> InputModeration)"]
                Orch["Orchestrator Agent (LangGraph State + Store Memory + localize_response @dynamic_prompt)"]

                subgraph Specialists["Specialist Agents & Sub-Tools"]
                    WeatherAg["Weather Agent + ToolOutputFence + ToolErrorCounter"]
                    FarmAg["Farm Context Agent + ToolOutputFence + ToolErrorCounter"]
                    KnowAg["FieldOracle Knowledge Agent + normalize_query_for_retrieval"]
                    AdvAg["Advisory Agent (return_direct) + localize_response"]
                end

                OutGuards["Case 3 Output Guardrails (DoseRangeCheck <= 150 kg/ha + AgronomicOutputGuard: Banned / Mixing / Ungrounded Spray & Fertiliser Rates)"]
                PostLang["Case 7 Post-Processor (localize_guardrail_message + preserve_citations_and_numbers)"]
            end

            FS["FieldSat FastMCP Server (uvicorn port 8001, no auto-reload)"]
        end
    end

    subgraph ExternalAPIs["External Managed Services (HTTPS Outbound Only)"]
        OpenAI["OpenAI API (Chat/Judge: openai:gpt-6-luna, Embeddings: text-embedding-3-small, Moderation: omni-moderation-latest)"]
        Pinecone["Pinecone Serverless + Reranker (Index: fieldoracle, Cross-Encoder: bge-reranker-v2-m3)"]
        EarthData["Copernicus Sentinel-2 OAuth + Open-Meteo Forecast API"]
        Langfuse["Langfuse Cloud (LANGFUSE_ENVIRONMENT=production, redact_pii Mask, Scores & Trace Tags)"]
    end

    Farmer -->|"HTTP :7860 (WebSocket / POST)"| FE
    FE -->|"Internal HTTP http://backend:8000/chat"| API
    API --> LangDetect
    LangDetect --> InGuards
    InGuards -->|"Blocked (0 LLM calls)"| PostLang
    InGuards -->|"Clean & PII-Redacted"| Orch

    Orch -->|"ask_weather_agent"| WeatherAg
    Orch -->|"ask_farm_context_agent"| FarmAg
    Orch -->|"ask_knowledge_agent"| KnowAg
    Orch -->|"ask_advisory_agent"| AdvAg

    WeatherAg -->|"MCP HTTP http://fieldsat:8001/mcp"| FS
    FarmAg -->|"MCP HTTP http://fieldsat:8001/mcp"| FS
    FS -->|"HTTPS"| EarthData

    KnowAg -->|"English-Normalized Vector + Rerank"| Pinecone
    Orch -->|"HTTPS"| OpenAI
    Specialists -->|"HTTPS"| OpenAI
    InGuards -->|"Moderations"| OpenAI

    Orch --> OutGuards
    AdvAg --> OutGuards
    OutGuards --> PostLang
    PostLang -->|"ChatResponse (answer, citations, guardrails, lang)"| FE

    BE -.->|"OTel Traces + Scores (PII Masked)"| Langfuse
```

---

## 2. Request & Response Pipeline Sequence (Case 3 + Case 7)

The sequence below shows how a Sinhala or code-switched farmer turn traverses **Case 7** and **Case 3** without adding extra LLM translation round-trips:

```mermaid
sequenceDiagram
    actor F as Farmer (Browser)
    participant UI as Gradio Frontend (:7860)
    participant CS as ChatService (FastAPI :8000)
    participant IG as Case 3 Input Guardrails
    participant OR as Orchestrator + Specialists
    participant PC as Pinecone + Reranker
    participant FS as FieldSat MCP (:8001)
    participant OG as Case 3 Output Guardrails
    participant LF as Langfuse Cloud (production)

    F->>UI: Submits Sinhala / Mixed / English query
    UI->>CS: POST http://backend:8000/chat (message, thread_id, language?)
    CS->>CS: detect_language(message) -> en | si | mixed
    CS->>CS: start_recording(tags=["guardrails:on", "lang:si"]) & set_turn_language()
    CS->>IG: Run PIIMiddleware -> PromptInjectionGuard -> AgronomicInputGuard -> InputModeration
    alt Input Blocked (Injection / Banned Chemical / Tank-Mix / Abuse)
        IG-->>CS: Short-circuit AIMessage(REFUSAL / AGRONOMIC_REFUSAL) + record(reason)
    else Input Safe (PII Redacted)
        IG->>OR: Invoke Orchestrator (@dynamic_prompt appends Sinhala rules if target=si)
        par Parallel Specialist Evidence Gathering
            OR->>FS: FieldSat MCP (Sentinel-2 NDVI & Open-Meteo Rain) via ToolOutputFence
            OR->>PC: search_chunks(normalize_query_for_retrieval(query)) -> English PDFs
        end
        OR->>OG: Final AIMessage (from Orchestrator or Advisory Agent return_direct)
        OG->>OG: DoseRangeCheck & AgronomicOutputGuard (EN + SI unit word orders & grounding)
        OG-->>CS: Verified or Withheld AIMessage
    end
    CS->>CS: localize_guardrail_message() & preserve_citations_and_numbers()
    CS--)LF: Masked Trace (redact_pii) + Scores (guardrail, tool_errors) + Tags (guardrails:blocked?)
    CS-->>UI: ChatResponse (answer, findings, trace_id, guardrails, detected_language, response_language)
    UI-->>F: Localized answer with clickable [1] source citations & 👍/👎 feedback
```

---

## 3. Component Responsibilities Summary

| Layer | Component | Key Files | Role in Production |
|---|---|---|---|
| **Edge / UI** | Gradio BFF | `frontend/app.py`, `frontend/handlers/chat.py`, `frontend/api/client.py` | Public port `7860`, 180s timeout, **Language / භාෂාව** selector (`Auto`, `English`, `සිංහල`), citation numbering (`[1]`), and 👍/👎 feedback forwarding. |
| **Language Layer (Case 7)** | Detection, Retrieval Normalization & Localization | `backend/src/agrivibe/core/language.py`, `backend/src/agrivibe/db/vectorstore.py` | Zero-dependency `en`/`si`/`mixed` detection, Sinhala/Singlish $\rightarrow$ English retrieval query normalization, `@dynamic_prompt` Sinhala generation, localized guardrail refusals, and `[doc-id-chunk]` bracket repair. |
| **Safety Net (Case 3)** | Input, Tool & Output Guardrails | `backend/src/agrivibe/core/guardrails.py` | PII redaction (SL Phone, NIC, Email), direct/indirect prompt-injection blocking, banned agrochemical & tank-mixing refusal (DOA/ASC redirect), `150 kg/ha` dose cap, and document-grounded spray/fertiliser rate enforcement. |
| **Agent Core** | Orchestrator & 4 Specialists | `backend/src/agrivibe/agents/` | LangGraph orchestrator coordinating Weather, Farm Context, FieldOracle (RAG), and Advisory (`return_direct`) agents with per-thread checkpointing and per-farmer field memory. |
| **Field Telemetry** | FieldSat MCP Server | `fieldsat/` | Internal port `8001/mcp` serving Sentinel-2 NDVI vegetation change and Open-Meteo 7-day / 48-hour rainfall context. |
| **Observability** | Langfuse v5 Tracing & Scores | `backend/src/agrivibe/core/tracing.py` | `LANGFUSE_ENVIRONMENT=production`, global `redact_pii` trace mask, versioned prompt linking, `tool_errors` & `guardrail` scores, `user_feedback` scores, and `guardrails:blocked` / `lang:*` trace tags. |
