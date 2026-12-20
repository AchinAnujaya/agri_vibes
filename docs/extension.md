# Extension Design Note — Case 3 (Safety Net) & Case 7 (Language Layer)

## Overview

AgriVibe serves Sri Lankan paddy farmers by combining real-time Sentinel-2 satellite vegetation metrics and Open-Meteo rainfall forecasts (**FieldSat MCP**) with grounded document retrieval (**FieldOracle / Pinecone**) across cultivation guides, subsidy circulars, and farm records.

In production, two practical gaps prevented safe, accessible field adoption:
1. **Case 3 — Safety Net:** Baseline guardrails covered only mobile phone numbers, OpenAI's generic moderation endpoint, FieldSat indirect prompt fences, and a single `> 150 kg/ha` dose cap on the Advisory Agent. Direct prompt injection, system-prompt/API-key exfiltration, Sri Lanka banned agrochemicals, hazardous pesticide tank-mixing, hallucinated liquid spray dosages (`ml/L`, `ml/ha`), ungrounded fertiliser rates on Orchestrator replies, and farmer NIC/email PII in Langfuse traces were unguarded.
2. **Case 7 — Language Layer:** Sri Lankan paddy farmers naturally communicate in **Sinhala (`සිංහල`)**, **English**, or **code-switched Sinhala–English / Singlish**, whereas the indexed Pinecone corpus (`fertiliser_subsidy_circular_2026.pdf`, `minneriya_field_records_2026.pdf`, `paddy_cultivation_guide.pdf`) and FieldSat schemas are in English. Without a bilingual layer, Sinhala queries degraded vector/reranker recall, risked mangling bracketed citations (`[doc-id-chunk]`) or variety codes (`Bg 352`), and risked bypassing English-only safety rules.

---

## Case 3 — Safety Net

### 1. Problem Solved
Prevents AgriVibe from:
- Recommending agrochemicals banned or severely restricted under Sri Lanka's Control of Pesticides Act / DOA directives (e.g., glyphosate, paraquat, carbofuran, chlorpyrifos, monocrotophos, methamidophos, endosulfan), dangerous pesticide cocktails, or fuel/household chemical adulteration (e.g., kerosene + insecticide).
- Hallucinating specific pesticide concentrations (`ml/L`, `ml/ha`, `g/L`, `ppm`) or ungrounded fertiliser quantities (`kg/ha`) when the retrieved documents explicitly delegate rates to district Agrarian Service Centre schedules.
- Obeying direct prompt-injection, `DAN`/persona jailbreaks, or system-prompt / `.env` secret-extraction requests.
- Persisting farmer PII (Sri Lankan 9-digit `V`/`X` and 12-digit NICs, mobile & regional landline numbers, and email addresses) in LLM context, application logs, or Langfuse Cloud traces.

### 2. Design & Exact Integration Points
- **`backend/src/agrivibe/core/guardrails.py`:**
  - **Input Middleware (`orchestrator_guardrails`, in execution order):**
    1. `PIIMiddleware` instances for `phone` (`PHONE_PATTERN`), `nic` (`NIC_PATTERN`), and `email` (`EMAIL_PATTERN`) with `apply_to_input=True, apply_to_output=True`—scrubbing PII *before* external moderation or LLM calls.
    2. `PromptInjectionGuard` (`before_agent` / `abefore_agent`): Deterministically matches instruction overrides, jailbreak personas, and prompt/secret exfiltration across English, Sinhala, and Singlish (`PROMPT_INJECTION_RULES`), records `prompt_injection`, and jumps directly to `end` with `REFUSAL` (zero LLM tokens spent).
    3. `AgronomicInputGuard` (`before_agent` / `abefore_agent`): Deterministically blocks banned substances (`BANNED_CHEMICALS`) and chemical tank-mixing (`UNSAFE_CHEMICAL_MIXING`), records `unsafe_agronomic_request`, and jumps to `end` with `AGRONOMIC_REFUSAL` redirecting to the local **Agrarian Service Centre** and **Department of Agriculture (DOA) Sri Lanka**.
    4. `InputModeration`: Existing fail-open OpenAI moderation hook (`omni-moderation-latest`).
  - **Tool Output Middleware (`specialist_guardrails`):**
    - Expanded `INSTRUCTION_LIKE` in `ToolOutputFence` to strip indirect developer-override and secret-exfiltration instructions from FieldSat payloads.
  - **Output Middleware (on *both* `orchestrator_guardrails` and `advisory_guardrails`):**
    - `DoseRangeCheck`: Enforces `max_dose_kg_per_ha` (default `150 kg/ha`) across both English (`300 kg/ha`) and Sinhala word-order (`හෙක්ටයාරයකට ... කිලෝ 300`) outputs, redirecting to the Agrarian Service Centre / DOA Sri Lanka.
    - `AgronomicOutputGuard`: Replaces any generated banned-chemical or tank-mixing advice (`unsafe_chemical_advice`), withholds any liquid/spray dosage (`SPRAY_RATE` / `SINHALA_SPRAY_RATE`) not explicitly present in retrieved `knowledge` evidence (`ungrounded_dosage`), and withholds granular fertiliser rates (`FERTILISER_RATE` / `SINHALA_FERTILISER_RATE`) whenever knowledge retrieval ran without supporting that exact numeric value (after stripping `[...]` hex citation hashes).
- **`backend/src/agrivibe/core/tracing.py` & `backend/src/agrivibe/service/chatting.py`:**
  - Replaced Langfuse's `redact_phones` mask with recursive `redact_pii` (`[REDACTED_PHONE]`, `[REDACTED_NIC]`, `[REDACTED_EMAIL]`), and sanitized `record(...)` details before `logger.info`.
  - `ChatService.chat` passes a per-turn mutable `turn_tags` list into `start_recording(turn_tags)` and `run_config(...)`. `Observability.record_events` records categorical `guardrail` scores and emits a Langfuse v5 `as_type="guardrail"` observation with `propagate_attributes(tags=merged_tags)` so blocked turns carry `guardrails:blocked` and `guardrail:<reason>` tags in Langfuse.

### 3. Alternatives Considered & Why Rejected
- **LLM-as-Guardrail on Every Input/Output Turn:** Rejected because adding two extra `openai:gpt-6-luna` round-trips per turn increases p95 latency by 3–8 seconds, doubles token cost, and remains vulnerable to recursive jailbreaks targeting the classifier prompt itself. Deterministic regex/rule guards give sub-millisecond, zero-cost, 100% reproducible enforcement for known hazards, while `evals/` uses the LLM judge offline and in CI.
- **Microsoft Presidio / Local spaCy NER Container for PII:** Rejected because downloading and running 500 MB+ NER models violates hardware efficiency (8 GB RAM local dev / small EC2 footprint), lacks built-in Sri Lankan NIC (`\d{9}[VX]` / `19|20\d{10}`) and `07X`/`027` phone formats, and introduces false positives on Sri Lankan place and cultivar names (`Minneriya`, `Hingurakgoda`, `Bg 352`).
- **Fail-Closed OpenAI Moderation Outages:** Rejected in favor of keeping `InputModeration` fail-open (while logging and scoring `moderation_unavailable`) because deterministic `PromptInjectionGuard` and `AgronomicInputGuard` still run in-process even if OpenAI's Moderations endpoint returns HTTP 403/5xx.

### 4. Trade-Offs
- **Precision & Latency vs. Semantic Paraphrase Recall:** Deterministic regex rules execute in `< 1 ms` with zero API cost and clear auditability, at the trade-off of not catching creative semantic paraphrases that avoid known chemical names or override phrasing. We mitigate this by layering `InputModeration`, grounding prompts, output dosage verification, and the real-model CI eval gate.
- **Strict Spray-Rate Grounding vs. General Agronomy Convenience:** Blocking all liquid spray concentrations (`ml/L`, `ml/ha`) unless explicitly found in retrieved PDFs means AgriVibe refuses to give generic textbook spray dilutions when no official DOA pesticide leaflet is indexed. For smallholder safety, refusing unverified chemical dilutions in favor of the local Agrarian Service Centre is the safer failure mode.

### 5. Concrete Known Limitations (Case 3)
1. **Novel / Unlisted Trade Names & Obfuscated Spellings:** `BANNED_CHEMICALS` matches canonical active ingredients, major Sri Lankan trade names (`Gramoxone`, `Roundup`, `Furadan`, `Tamaron`), and their Sinhala transliterations, but cannot deterministically catch newly coined street names, severe misspellings (e.g., `g1yph0sate`), or obscure regional brand names unless added to the pattern table or indexed in a negative policy list.
2. **Non-Standard Colloquial Dosage Units:** `DoseRangeCheck` and `AgronomicOutputGuard` inspect metric and common sprayer units (`kg/ha`, `g/acre`, `ml/L`, `ml/ha`, `g/tank`, `ppm`, plus Sinhala equivalents), but informal colloquial measures without standard unit markers (e.g., *"two bottle-caps per bucket"*) are not matched by numeric-unit regexes and rely on system-prompt grounding rules.

---

## Case 7 — Language Layer (Bilingual Sinhala / English UX)

### 1. Problem Solved
Enables farmers to ask questions naturally in **Sinhala Unicode (`si`)**, **English (`en`)**, or **mixed Sinhala–English / romanized Singlish (`mixed`)**, while:
- Maintaining high retrieval accuracy against AgriVibe's **English-only** Pinecone document chunks and cross-encoder (`bge-reranker-v2-m3`).
- Responding in the farmer's detected or explicitly chosen language (`Auto / ස්වයංක්‍රීය`, `English`, `සිංහල`) with zero extra LLM calls.
- Keeping numeric measurements (`46 mm`, `-15.2%`, `1.6 ha`, `15 November 2026`), cultivar/field identifiers (`Bg 300`, `Bg 352`, `Bg 403`, `NDVI`, `SL-PADDY-MINNERIYA`), and exact bracketed citations (`[doc-id-chunk]`) unaltered.
- Ensuring **full safety parity** so switching to Sinhala or Singlish never bypasses Case 3 input or output guardrails.

### 2. Design & Exact Integration Points
- **`backend/src/agrivibe/core/language.py`:**
  - **Deterministic Language Detection (`detect_language`):** Strips language-neutral technical tokens (`TECHNICAL_TOKENS`: `[citations]`, `SL-*` field IDs, `Bg/At/Bw/Ld` variety codes, `NDVI`, `FS/2026/07`, metric units) before checking the Sinhala Unicode block (`U+0D80–U+0DFF`), remaining Latin words, and an unambiguous romanized Sinhala agricultural lexicon (`SINGLISH_LEXICON`, deliberately excluding English loan-seasons like `Maha`/`Yala` to prevent false positives). Classifies into `"en"`, `"si"`, or `"mixed"`.
  - **Response Target Resolution (`resolve_response_language`):** Maps `"auto"` + `("si" | "mixed") -> "si"` and `"en" -> "en"`, while honoring explicit `"en"` or `"si"` overrides from the API/UI.
  - **Cross-Lingual Query Normalization (`normalize_query_for_retrieval`, integrated in `backend/src/agrivibe/db/vectorstore.py:search_chunks`):**
    - Pure English queries return **byte-for-byte unchanged**, guaranteeing zero regression on existing retrieval and reranking behavior.
    - Sinhala and Singlish queries map Sinhala variety spellings (`බීජී 352` $\rightarrow$ `Bg 352`) and domain phrases (`SINHALA_RETRIEVAL_GLOSSARY` & `SINGLISH_LEXICON`—covering subsidy circulars, Maha/Yala seasons, top dressing, ploughing, water management, yellowing, Minneriya/Hingurakgoda) into the exact English vocabulary of the indexed PDFs before embedding (`text-embedding-3-small`) and reranking (`bge-reranker-v2-m3`), across `POST /chat`, `POST /ask`, and `POST /search`.
  - **Zero-Extra-Call Dynamic Prompt Localization (`@dynamic_prompt localize_response`):**
    - Wired into `build_orchestrator` (`agents/orchestrator/agent.py`) and `build_advisory_agent` (`agents/advisory/agent.py`).
    - Reads per-turn `ContextVar` state set by `ChatService.chat` (`try ... finally` scoped). On English turns, system prompts remain untouched. On Sinhala-targeted turns, appends `SINHALA_LOCALIZATION_PROMPT`, instructing `openai:gpt-6-luna` to keep all internal tool/search calls in English while writing the final farmer-facing reply in natural Sinhala with exact ASCII numbers, units, variety/field IDs, and `[doc-id-chunk]` brackets.
  - **Post-Turn Guardrail Localization & Citation Repair (`localize_guardrail_message` & `preserve_citations_and_numbers` in `service/chatting.py`):**
    - Translates deterministic Case 3 guardrail templates into `REFUSAL_SI`, `AGRONOMIC_REFUSAL_SI`, `WITHHELD_SI`, and `UNGROUNDED_DOSE_WITHHELD_SI` (retaining exact `{dose} kg/ha` / `{rate}` values and bilingual `ගොවිජන සේවා මධ්‍යස්ථානය (Agrarian Service Centre)` / `ශ්‍රී ලංකා කෘෂිකර්ම දෙපාර්තමේන්තුව (DOA Sri Lanka)` names).
    - Repairs fullwidth (`【...】`), parenthesized, or whitespace-padded (`[ doc-id ]`) brackets back to exact `[doc-id]` markers matching `findings["knowledge"]["data"]["citations"]` so the Gradio UI's `[1]` source-card linker works identically in Sinhala.
- **API & Gradio Frontend (`models/chat.py`, `api/chat.py`, `frontend/app.py`, `frontend/handlers/chat.py`, `frontend/api/client.py`):**
  - Added optional `language: "auto" | "en" | "si" = "auto"` to `ChatRequest`, `detected_language` & `response_language` to `ChatResponse`, Langfuse trace tags (`lang:en`, `lang:si`, `lang:mixed`), and a sidebar **Language / භාෂාව** selector in Gradio that omits `"language"` from the HTTP JSON body when `"auto"` for strict backward compatibility.

### 3. Alternatives Considered & Why Rejected
- **Pre-Turn + Post-Turn LLM Translation Wrapper (2 Extra Model Calls per Turn):** Rejected because wrapping every Sinhala turn in `SI -> EN` and `EN -> SI` LLM calls adds 2 extra network round-trips, increases cost and timeout risk on multi-agent turns, and frequently corrupts `[doc-id-chunk]` hashes or shifts agronomic nuances separated from retrieved evidence. Generating Sinhala directly from grounded evidence via `@dynamic_prompt` uses **0 extra LLM calls**.
- **Duplicate Sinhala-Translated Pinecone Index:** Rejected because machine-translating government policy circulars and farm records at ingestion time introduces regulatory translation drift, doubles Pinecone storage/indexing maintenance, and breaks single-source-of-truth PDF page citations.
- **External Language-ID Libraries (`fasttext`, `langdetect`, `lingua-py`):** Rejected because `fasttext` requires a binary model download, `langdetect` is non-deterministic across runs unless seeded and misclassifies short Singlish queries (often labeling Singlish as Indonesian/Swahili), whereas Sinhala occupies a dedicated, unambiguous Unicode block (`U+0D80–U+0DFF`).

### 4. Trade-Offs
- **Domain Glossary Normalization vs. Open-Domain Sinhala Retrieval:** Deterministic glossary normalization in `search_chunks` is instantaneous, free, and reliable for paddy cultivation, subsidy circulars, and farm records, but is tailored to agricultural vocabulary rather than arbitrary out-of-domain Sinhala topics (though inside `POST /chat`, the Orchestrator and FieldOracle LLM also formulate English `search_knowledge` queries when prompted by `SINHALA_LOCALIZATION_PROMPT`).
- **Defaulting `mixed` Input to Sinhala Output (`response_language = "si"`):** Farmers typing Singlish or mixed Sinhala–English generally do so because typing Sinhala keyboards on mobile/desktop is cumbersome, not because they prefer English-only prose. Defaulting `mixed -> si` while keeping technical terms (`NDVI`, `Bg 352`, `kg/ha`) in Latin script matches local extension practice, and users preferring English can select `English` in the sidebar.

### 5. Concrete Known Limitations (Case 7)
1. **Unseen Romanized Sinhala (Singlish) Spelling Variations:** Because Singlish has no standardized orthography (e.g., `pohora` vs. `pohara`, `kumbura` vs. `kubura`, `sahanadhara` vs. `sahanadara`), purely romanized Sinhala inputs that contain no Sinhala Unicode characters and use spellings absent from `SINGLISH_LEXICON` will be classified as `"en"` under `language="auto"` unless the farmer selects `සිංහල` in the UI language selector.
2. **PDF Evidence Snippets in the UI Source Drawer Remain in English:** While AgriVibe's chat answer is localized into Sinhala with clickable `[1]` citation badges, the expandable source quote card in the Gradio UI displays the verbatim chunk text extracted from the official English PDF (`paddy_cultivation_guide.pdf`, etc.) rather than a translated quote, so source inspection still shows the original English passage.
