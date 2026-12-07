<!-- File: SECURITY.md -->
# Security Policy

## Supported Versions

Security fixes apply directly to the latest `main` branch and tagged `v1.x` releases.

| Branch / Tag | Supported |
| --- | --- |
| `main` / `v1.0.0` | Yes |
| Earlier pre-release commits | No |

## Reporting a Vulnerability

Please do **not** open public GitHub issues for security vulnerabilities, exposed credentials, or exploit details.

1. Use **GitHub Private Vulnerability Reporting** (`Security` -> `Advisories` -> `Report a vulnerability`) on `AliHaider704/WasteAI`.
2. Include steps to reproduce, affected endpoint or file path, and potential impact.
3. Expect an acknowledgment within 72 hours and a status update as remediation progresses.

## Built-in Privacy and Server Hardening

- **Zero persistent image storage:** Uploaded photos (`<= 2 MB`) are decoded in RAM, scored, and discarded immediately after inference.
- **Minimal cache:** Only classification JSON outputs are cached in SQLite (`result_cache`, 7-day TTL, keyed by SHA-256 content hash).
- **Log hygiene:** Server logs record zero client IP addresses, zero request bodies, and zero uploaded image data.
- **Host isolation:** Production `uvicorn` runs on `127.0.0.1:8100` behind Nginx TLS 1.3 and `fail2ban` rate-limit jails (`429`), inside a 19-flag `systemd` sandbox (`ProtectSystem=strict`, `NoNewPrivileges=yes`, `PrivateTmp=yes`).
