# Honeypot API

## Description
An advanced **LLM-powered Scam Honeypot** designed to detect fraud, extract actionable intelligence, and engage scammers in realistic, multi-turn conversations. The system uses a multi-stage detection engine (Keyword + ML + Heuristic) and an adaptive persona system to maintain engagement while safely extracting phone numbers, UPI IDs, bank accounts, and phishing links.

## Tech Stack
- **Language**: Python 3.10+
- **Framework**: FastAPI (High-performance web framework)
- **LLM Providers**: Groq LPU (Llama 3), xAI Grok, Google Gemini, OpenAI GPT-4
- **ML/NLP**: SpaCy (NER), Scikit-learn (Detection), TextBlob (Sentiment Analysis)
- **Infrastructure**: Docker, Redis (Caching), Uvicorn
# adaptive-honeypot-monitor

> **Advanced Deception & Intrusion-Telemetry Specification** — Evolves the existing [scam_honeypot](https://github.com/IamTc4/scam_honeypot) architecture (maintained by [IamTc4](https://github.com/IamTc4)) from a single-endpoint LLM engagement API into an adaptive deception plane with structured attacker telemetry, containment controls, and forensic log analysis.

---

## Table of Contents
1. [Baseline Carryover (From `scam_honeypot`)](#baseline-carryover-from-scam_honeypot)
2. [Advanced Deception & Telemetry Upgrades](#advanced-deception--telemetry-upgrades)
3. [Detection, Extraction & Persona Pipeline](#detection-extraction--persona-pipeline)
4. [Interface & Telemetry Contracts](#interface--telemetry-contracts)
5. [Attacker Log Analysis & Forensics](#attacker-log-analysis--forensics)
6. [Containment, Evasion & Safety Controls](#containment-evasion--safety-controls)

---

## Baseline Carryover (From `scam_honeypot`)
- **Runtime & API Surface:** FastAPI (`POST /api/scam-honeypot`, `x-api-key` auth, `sessionId`, `message.text`, `conversationHistory`), Redis session state/caching, and Docker deployment packaging.
- **Model Routing:** Multi-provider LLM generation (Groq/Llama 3, xAI Grok, Gemini, OpenAI) with no hardcoded reply templates.
- **Core Extraction Scope:** Phone numbers, UPI IDs, bank/IFSC identifiers, crypto addresses, phishing URLs, and NER entities.

---

## Advanced Deception & Telemetry Upgrades
- **Session-Aware TTP Profiling:** Correlates multi-turn payloads, timing deltas, and retry cadence per `sessionId` to classify campaigns (credential harvesting, mule recruitment, link pivoting, voice/API probing).
- **Adaptive Persona & State Control:** Extends the emotional state machine (`Confused -> Worried -> Trusting -> Suspicious`) with hysteresis and drift guardrails so personas do not contradict prior turns or leak synthetic markers.
- **Structured Intrusion Telemetry:** Emits normalized IOC records, MITRE/fraud-tactic tags, confidence scores, and turn-level latency/token metrics alongside raw session transcripts.
- **Deception Consistency Layer:** Enforces deterministic decoy artifacts (consistent fake ticket IDs, balances, and callback metadata) across turns and reconnects.

---

## Detection, Extraction & Persona Pipeline
1. **Multi-Stage Triage:** Keyword triggers (OTP, KYC, account lock) + heuristic urgency/impersonation scoring + conversation-window context analysis.
2. **IOC & Entity Normalization:** SpaCy NER + regex extractors deduplicated and canonicalized (e.g., normalized phone/UPI/URL/IFSC/wallet formats) with source-span provenance.
3. **Policy-Gated Generation:** Selects persona and emotional transition only after prompt-injection/exfiltration checks pass, then dispatches to the configured LLM provider.
4. **Telemetry Sink:** Writes session snapshots, IOC deltas, and Redis TTL state for downstream correlation.

---

## Interface & Telemetry Contracts
- **Ingress Endpoint:** `POST /api/scam-honeypot` (authenticated via `x-api-key`) accepting `sessionId`, `message`, and `conversationHistory`.
- **Session Correlation Keys:** `sessionId`, normalized IOC hashes, campaign fingerprint, and provider/model routing metadata.
- **Audit & Export Records:** Append-only detection events, persona transition logs, and redaction-aware IOC bundles (preserving custody hashes without exposing internal keys).

---

## Attacker Log Analysis & Forensics
- **Graph & Cluster Correlation:** Links sessions sharing infrastructure (callback numbers, UPI handles, domains, ASNs/headers, payload templates).
- **Behavioral Drift & Funnel Metrics:** Tracks turn-to-IOC yield, persona dwell time, drop-off points, and evasion probes (encoding, homoglyphs, multilingual pivots).
- **Analyst Triage Views:** Separates high-confidence actionable IOCs from noisy/benign probes and supports replayable turn-by-turn inspection.

---

## Containment, Evasion & Safety Controls
- **Egress & Link Isolation:** Blocks autonomous generation of live external links, real PII, or executable instructions inside honeypot responses.
- **Loop & Resource Caps:** Enforces max-turn ceilings, Redis rate limits, and provider fallback timeouts to prevent cost/DoS amplification.
- **Anti-Fingerprinting:** Mitigates prompt-extraction probes and meta-questions ("are you an AI") via refusal/deflection states rather than verbose system disclosures.
## Setup Instructions

1. **Clone the repository**
   ```bash
   git clone <your-repo-url>
   cd scam-honeypot
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   python -m spacy download en_core_web_sm
   ```

3. **Set environment variables**
   Create a `.env` file in the root directory:
   ```env
   # Recommended for speed
   GROQ_API_KEY=gsk_...
   
   # Optional Fallbacks
   GROK_API_KEY=...
   GEMINI_API_KEY=...
   OPENAI_API_KEY=...
   ```

4. **Run the application**
   ```bash
   cd scam_honeypot
   python -m uvicorn app:app --host 0.0.0.0 --port 8000
   ```

## API Endpoint
- **URL**: `https://<your-deployed-url>/api/scam-honeypot`
- **Method**: `POST`
- **Authentication**: `x-api-key` header (value: whatever you set in env, default optional)

### Request Format
```json
{
  "sessionId": "12345",
  "message": {
    "text": "Your account is blocked. Share OTP."
  },
  "conversationHistory": []
}
```

## Approach

### 1. Scam Detection
We use a **hybrid detection strategy**:
- **Keyword Matching**: Instant flagging of high-risk terms (OTP, Block, KYC).
- **Heuristic Analysis**: analyzing urgency, financial demands, and authority impersonation.
- **Contextual Analysis**: Evaluating the conversation history for manipulation patterns.

### 2. Intelligence Extraction
- **NER (Named Entity Recognition)**: Using SpaCy to identify organizations, dates, and persons.
- **Regex Patterns**: Specialized patterns for Indian phone numbers, UPI IDs, IFSC codes, and crypto addresses.
- **Link Analysis**: Extracting and categorizing suspicious URLs.

### 3. Engagement & Personas
- **Adaptive Personas**: The system selects from 4 personas (e.g., "Elderly Confused", "Busy Professional") to match the scammer's tactic.
- **Emotional State Machine**: The agent transitions between emotional states (Confused → Worried → Trusting → Suspicious) to mimic human behavior.
- **LLM-First Generation**: Responses are generated dynamically by large language models (Llama 3, Grok, etc.) to ensure context awareness and fluency. **No hardcoded responses are used.**
