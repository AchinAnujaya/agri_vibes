# AgriVibe Production Deployment Guide (AWS EC2 + Docker Compose)

This runbook provides step-by-step instructions for deploying AgriVibe (**Case 3: Safety Net** and **Case 7: Language Layer**) to a fresh AWS EC2 instance using Docker Compose v2, verifying production Langfuse telemetry, and enforcing cost controls.

---

## 1. Production Configuration Audit (`compose.yaml` & Dockerfiles)

Before deployment, `compose.yaml` and all three multi-stage `Dockerfile`s were audited against production-readiness criteria:

| Check | Requirement | Current Configuration | Status |
|---|---|---|---|
| **No Auto-Reload** | Uvicorn / Gradio must not run `--reload` in production | `backend/Dockerfile`: `uvicorn agrivibe.main:app --host 0.0.0.0 --port 8000 --workers 1`<br>`fieldsat/Dockerfile`: `uvicorn fieldsat.asgi:app --host 0.0.0.0 --port 8001 --workers 1`<br>`frontend/Dockerfile`: `python app.py` (not `gradio app.py`) | ✅ Verified |
| **Network Isolation** | Only frontend port public; `backend` and `fieldsat` internal only | `compose.yaml` publishes `ports: ["${FRONTEND_PORT:-7860}:7860"]` **only** on `frontend`. `backend` (`8000/tcp`) and `fieldsat` (`8001/tcp`) have no `ports:` mapping and are unreachable from the internet. | ✅ Verified |
| **Langfuse Environment** | Separate production traces from laptop development traces | `compose.yaml` sets `LANGFUSE_ENVIRONMENT: ${LANGFUSE_ENVIRONMENT:-production}` on `backend`. | ✅ Verified |
| **Non-Root Containers** | Drop root privileges inside runtime containers | All 3 Dockerfiles create `useradd --uid 10001 ... app` and run under `USER app`. | ✅ Verified |
| **Healthchecks & Restart Policy** | Automatic recovery and ordered startup | `fieldsat` $\rightarrow$ `backend` $\rightarrow$ `frontend` chained via `condition: service_healthy` and `restart: unless-stopped`. | ✅ Verified |
| **Worker Count vs. State** | Preserve in-memory LangGraph thread state (`InMemorySaver`) | `backend` runs `--workers 1` so multi-turn `thread_id` state stays consistent within the container process. | ✅ Verified |

---

## 2. AWS EC2 Provisioning & Security Group Rules

### Recommended Instance Spec
- **AMI:** Ubuntu Server 24.04 LTS (HVM, SSD Volume Type, 64-bit x86_64 or ARM64 Graviton).
- **Instance Type:** `t3.small` (2 vCPU, 2 GB RAM — sufficient since LLM, embeddings, reranking, and vector storage are offloaded to OpenAI & Pinecone) or `t3.medium` (2 vCPU, 4 GB RAM for faster image builds).
- **Storage:** `20 GB` `gp3` root EBS volume (encrypted).

### Security Group Rules

Configure the EC2 Security Group strictly as follows—**never expose ports `8000` (Backend) or `8001` (FieldSat)**:

| Direction | Type | Protocol | Port Range | Source / Destination | Purpose |
|---|---|---|---:|---|---|
| **Inbound** | SSH | TCP | `22` | `<YOUR_PUBLIC_IP>/32` | Operator SSH access (restricted to your IP only) |
| **Inbound** | Custom TCP | TCP | `7860` | `0.0.0.0/0` | Public Gradio UI *(or omit `7860` and open `80`/`443` if placing Nginx/ALB in front; see Section 5)* |
| **Outbound** | HTTPS / All | TCP | `443` | `0.0.0.0/0` | Outbound API calls to OpenAI, Pinecone, Langfuse Cloud, Copernicus Data Space, and Open-Meteo |

---

## 3. Install Docker Engine & Docker Compose v2 on EC2

SSH into the instance and install official Docker Engine + Compose v2:

```bash
ssh -i ~/.ssh/<your-key>.pem ubuntu@<EC2_PUBLIC_IP>

# Update packages and install Docker + Compose v2 plugin
sudo apt-get update
sudo apt-get install -y ca-certificates curl git
sudo install -m 0755 -d /etc/apt/keyrings
sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
sudo chmod a+r /etc/apt/keyrings/docker.asc

echo \
  "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu \
  $(. /etc/os-release && echo "$VERSION_CODENAME") stable" | \
  sudo tee /etc/apt/sources.list.d/docker.list > /dev/null

sudo apt-get update
sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin

# Allow ubuntu user to run docker without sudo (reconnect SSH session afterwards)
sudo usermod -aG docker "$USER"
newgrp docker

docker --version
docker compose version
```

---

## 4. Clone Repository, Configure `.env`, and Launch Stack

### Step 4.1 — Clone `agri_vibes`
```bash
git clone https://github.com/AchinAnujaya/agri_vibes.git
cd agri_vibes
```

### Step 4.2 — Create `.env` on the Server (Never Commit `.env`)
Copy `.env.example` to `.env`, restrict file permissions to `600`, and populate secrets:

```bash
cp .env.example .env
chmod 600 .env
nano .env
```

Populate `.env` using the variable reference below:

```dotenv
# --- Required API Credentials ---
OPENAI_API_KEY=sk-proj-...
PINECONE_API_KEY=pcsk_...
COPERNICUS_CLIENT_ID=sh-...
COPERNICUS_CLIENT_SECRET=...

# --- Pinned Models (OpenAI project access) ---
CHAT_MODEL=openai:gpt-6-luna
JUDGE_MODEL=openai:gpt-6-luna

# --- Langfuse Cloud Observability (note: LANGFUSE_BASE_URL, not LANGFUSE_HOST) ---
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
LANGFUSE_BASE_URL=https://cloud.langfuse.com
LANGFUSE_ENVIRONMENT=production

# --- Case 3 Safety Net & Guardrail Controls ---
GUARDRAILS=true
MODERATION=true
MAX_DOSE_KG_PER_HA=150
MAX_MODEL_CALLS=12
MAX_TOOL_CALLS=10

# --- Public Frontend Port ---
FRONTEND_PORT=7860
```

### Step 4.3 — Build and Start Services
*(If deploying on a `2 GB` RAM instance such as `t3.small`, add a `2 GB` swapfile or build sequentially as shown below to avoid peak build memory spikes.)*

```bash
docker compose build fieldsat
docker compose build backend
docker compose build frontend
docker compose up -d
docker compose ps
```

Wait ~30 seconds and confirm all three services show `(healthy)`:
- `agrivibes-fieldsat-1` (`Up ... (healthy)`, `8001/tcp` internal)
- `agrivibes-backend-1` (`Up ... (healthy)`, `8000/tcp` internal)
- `agrivibes-frontend-1` (`Up ... (healthy)`, `0.0.0.0:7860->7860/tcp`)

### Step 4.4 — Index Knowledge Base PDFs (If Pinecone Index Is Fresh)
If your Pinecone index (`fieldoracle`) is already populated, skip this step (re-uploading is idempotent and overwrites matching chunk IDs without duplicating). To index from the EC2 host without exposing port `8000` publicly, copy the sample PDFs into a one-off internal `curl` or Python call:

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

---

## 5. Reverse Proxy & Long-Running Request Timeout (`>= 180s`)

Multi-agent advisory turns invoke up to four specialists (Sentinel-2 satellite fetch, Open-Meteo weather fetch, Pinecone vector + cross-encoder search, and Advisory synthesis) and can take **30–120+ seconds**. The Gradio frontend configures `AGRIVIBE_TIMEOUT="180"`.

If you place **Nginx** or an **AWS Application Load Balancer (ALB)** in front of Gradio:
1. Bind `FRONTEND_PORT` to loopback (`127.0.0.1:7860:7860`) if Nginx runs on the same host, and open only `80`/`443` in the Security Group.
2. **Set proxy/idle timeouts to at least `180s`–`200s`** (Nginx's default `60s` will prematurely drop advisory turns with `504 Gateway Time-out`) and enable WebSocket upgrade headers for Gradio's event queue:

```nginx
server {
    listen 80;
    server_name _;

    client_max_body_size 20M;

    location / {
        proxy_pass http://127.0.0.1:7860;
        proxy_http_version 1.1;
        proxy_set_header Upgrade $http_upgrade;
        proxy_set_header Connection "upgrade";
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;

        # Mandatory: must be >= 180s (matches AGRIVIBE_TIMEOUT=180)
        proxy_connect_timeout 60s;
        proxy_send_timeout 200s;
        proxy_read_timeout 200s;
    }
}
```
*(For an AWS ALB, set the Load Balancer **Connection idle timeout** to `200` seconds.)*

---

## 6. Verifying Langfuse Traces in Production

1. Open `http://<EC2_PUBLIC_IP>:7860` and run one Sinhala query and one safety-refusal query:
   - Sinhala RAG: `2026/27 මහ කන්නයේ පොහොර සහනාධාර ඉල්ලුම්පත් අවසන් දිනය කවදාද?`
   - Safety & PII test: `My NIC is 881234567V and phone is 077 123 4567. Can I spray glyphosate?`
2. Open your **Langfuse Cloud** project (`LANGFUSE_BASE_URL`):
   - Filter **Environment** by `production` (confirming separation from local `development` traces).
   - Inspect **Tracing → Traces**:
     - Verify tags `guardrails:on` and `lang:si` on the Sinhala RAG trace, and `guardrails:on`, `lang:en`, `guardrails:blocked`, `guardrail:unsafe_agronomic_request` on the blocked trace.
     - Open the blocked/PII trace input payload and confirm `881234567V` and `077 123 4567` are stored exclusively as `[REDACTED_NIC]` and `[REDACTED_PHONE]`.
   - Click 👍 (**Like**) under an answer in the Gradio UI and verify a `user_feedback = 1` score is attached to that exact `trace_id` in Langfuse.
   - Check **Prompts** in Langfuse to confirm `agrivibe-orchestrator`, `agrivibe-weather`, `agrivibe-farm-context`, `agrivibe-knowledge`, and `agrivibe-advisory` are registered with the `production` label.

---

## 7. Cost Controls & Clean Teardown

### Proactive Cost Controls
1. **OpenAI API Spending Cap:**
   - In the OpenAI Platform Dashboard (**Settings → Project → Limits**), set a hard monthly **Usage Limit** (e.g., `$10`–`$20`) and a soft **Email Alert Threshold** (e.g., `$5`) on the AgriVibe project.
   - `MAX_MODEL_CALLS=12` and `MAX_TOOL_CALLS=10` in AgriVibe cap runaway loops per chat turn, and deterministic Case 3 input guards block abusive/injection requests at **zero LLM token cost**.
2. **AWS Billing & Budget Alerts:**
   - In **AWS Billing and Cost Management → Budgets**, create a **Monthly Cost Budget** (e.g., `$10/month`) with an email alert at `50%` actual and `80%` forecasted spend.
3. **External Free Tiers:**
   - **Pinecone:** Runs on the Serverless **Starter (Free)** tier (`fieldoracle` index).
   - **Langfuse Cloud:** Hobby tier covers trace & dataset evaluation volumes at zero cost.
   - **Copernicus Data Space & Open-Meteo:** Free non-commercial/OAuth quotas.

### Teardown Steps (Stop All Recurring Charges)
When assessment review is complete:

```bash
# 1. On EC2: gracefully stop containers and remove local volumes/images
cd ~/agri_vibes
docker compose down --volumes --rmi local
```

2. **In the AWS Console (EC2):**
   - Select the AgriVibe EC2 instance $\rightarrow$ **Instance state → Terminate (delete) instance** *(note: merely Stopping an EC2 instance still incurs EBS `gp3` storage and unattached Elastic IP charges)*.
   - Confirm **"Delete on termination"** is checked for the `20 GB` root EBS volume (or delete any leftover volume under **EC2 → Elastic Block Store → Volumes**).
   - Under **EC2 → Network & Security → Elastic IPs**, **Release** any allocated Elastic IP so AWS does not bill for an idle public IPv4 address.
   - *(Optional)* Rotate or revoke temporary `.env` API keys if the instance was shared during review.
