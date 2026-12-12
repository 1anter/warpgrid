# Security Policy

## Supported Versions

Security fixes are provided on the latest minor release series and `main`:

| Version | Supported |
| ------- | --------- |
| `v0.8.x` | Yes |
| `< v0.8.0` | No |

## Reporting a Vulnerability

Please **do not** open a public GitHub issue for security vulnerabilities.

Instead, report vulnerabilities privately via GitHub Security Advisories:
- Go to the repository's **Security** tab -> **Advisories** -> **Report a vulnerability**.

Please include:
- A clear description of the vulnerability and its impact (e.g., HTTP/SSE parser bug, auth bypass, GGUF/safetensors loader out-of-bounds read/write, SSD cache path traversal, or DoS vector).
- Minimal reproduction steps or a proof-of-concept payload.
- Build target, OS, and compiler/GPU backend details (`CUDA`, `ROCm`, `Metal`, `NO_CUDA`, `Vulkan`).

We aim to acknowledge reports within 72 hours and coordinate a fix and disclosure timeline with the reporter.

## Deployment Security Notes

- Always pass `--api-key` (or `WARPGRID_API_KEY`) when binding `warpgrid` beyond `127.0.0.1`.
- Treat untrusted model checkpoints (`.gguf`, `.safetensors`) and plugin binaries as code/data inputs from trusted sources only.
- When exposing `/dashboard`, restrict CORS origins via `--dashboard-cors-origin` rather than wildcard `*`.
