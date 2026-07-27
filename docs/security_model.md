# ARBITER: Security Architecture & Threat Model

## 1. Authentication & Authorization Framework

- **Authentication**: JWT Bearer Tokens signed using RSA-256 / HS256 algorithms (`/v1/auth/token`).
- **Role-Based Access Control (RBAC)**:
  - `Admin`: Full access to execute benchmark suites, alter Neo4j graph topologies, and modify judge trust score thresholds.
  - `Evaluator`: Access to `POST /evaluate`, `POST /judge`, and `POST /compare`.
  - `Viewer`: Read-only access to `/dashboard`, `/metrics`, `/drift`, and `/reports`.

---

## 2. API Key Management & Rate Limiting

- **API Keys**: Hashed via SHA-256 before storage in PostgreSQL (`api_keys` table). Passed via `X-API-Key` header.
- **Rate Limiting**: Enforced via Redis Token Bucket algorithm at FastAPI Gateway level:
  - `Free Tier`: 60 requests/minute, 5,000 requests/day.
  - `Enterprise Tier`: 1,000 requests/minute, uncapped daily limits.

---

## 3. Prompt Injection Isolation & Sandbox Controls

> [!CAUTION]
> LLM judges and target models can be vulnerable to untrusted text payloads containing prompt injection vectors or adversarial code execution scripts.

- **Instruction Boundary Isolation**: User inputs are strictly wrapped in XML-demarcated blocks (`<input_target>...</input_target>`) within judge system prompts to prevent instruction hijacking.
- **Code Execution Sandbox**: Generated code evaluation (e.g., HumanEval benchmarks) runs strictly within ephemeral, network-isolated Docker containers with non-root privileges, 512MB RAM caps, and 5-second execution timeouts.

---

## 4. PII Handling & Data Sanitization

- **Preprocessing Anonymization**: Presidio / spaCy NER pipeline scans evaluation prompts for PII entities (`EMAIL`, `PHONE_NUMBER`, `SSN`, `IP_ADDRESS`) prior to routing to external LLM provider APIs.
- **Data Retention & Encryption**: Encryption at rest using AES-256 for PostgreSQL and Neo4j data volumes; TLS 1.3 encryption in transit for all internal microservice calls.

---

## 5. Security Audit Logging

All administrative actions, API key issuances, graph modifications, and evaluation failures produce structured JSON audit logs in `audit_logs`:

```json
{
  "timestamp": "2026-07-27T21:45:00Z",
  "event_type": "JUDGE_QUARANTINED",
  "actor_id": "system_drift_monitor",
  "judge_name": "gpt-4-legacy-judge",
  "reason": "Trust score collapsed below threshold (74.2 < 80.0)",
  "ip_address": "10.0.4.12"
}
```
