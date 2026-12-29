# PayGuard AI — Security & Responsible AI Controls

## 1. Secret Management
- All credentials (`GEMINI_API_KEY`, `JWT_SECRET_KEY`, `DATABASE_URL`, `NEO4J_PASSWORD`, `REDIS_URL`) are loaded exclusively from environment variables or `.env` (gitignored).
- `.env.example` contains safe placeholders only; no real secrets are committed.

## 2. Authentication & Authorization
- Passwords hashed using **Argon2** (`argon2-cffi`).
- Stateless **HS256 JWT** tokens verified with constant-time `hmac.compare_digest` signature comparison and expiration checks.
- Set `AUTH_REQUIRED=true` in production to enforce bearer tokens on protected endpoints; demo mode defaults to `false` so local portfolio walkthroughs remain frictionless while still supporting real login.

## 3. API Hardening
- Strict **Pydantic** input validation on all transaction, investigation, review, and auth payloads.
- Sliding-window **rate limiting** middleware (`RATE_LIMIT_PER_MINUTE`, default `120`).
- Security response headers (`X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy`).
- Parameterized SQLAlchemy ORM queries and parameterized Cypher queries (zero string-interpolated queries).

## 4. Audit Logging
- Login events, predictions, batch scorings, investigation launches, and human review decisions are recorded in the `audit_logs` table with actor, action, entity ID, timestamp, and metadata.

## 5. Prompt-Injection Defense
- Untrusted data (merchant names, retrieved knowledge-base passages, external memos) passes through `sanitize_untrusted_text()`, neutralizing control phrases (`ignore previous instructions`, `<system>`, `override risk`, `execute block/freeze`, etc.).
- `build_safe_prompt()` wraps trusted instructions separately inside `<trusted_system_instructions>` and untrusted context inside `<untrusted_evidence>` / `<transaction_data>` tags.

## 6. Responsible AI Guardrails
- **No autonomous punitive actions:** PayGuard AI never automatically blocks transactions, freezes accounts, or submits filings.
- **Non-accusatory language:** Reports frame risk neutrally and explicitly highlight contradicting/mitigating signals alongside supporting evidence.
- **Graph ethics:** Shared devices or IPs are explicitly caveated as investigative signals, never proof of fraud.
