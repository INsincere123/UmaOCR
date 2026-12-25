# UmaOCR

## Working together

- Use your judgment for routine decisions. Point out risks and suggest better approaches
  when helpful. For key decisions, explain the trade-offs in plain language, recommend
  an option with reasons, and ask the user before proceeding.
- Check current code, `config/development.yaml` and user settings for actual behavior.
  Keep [the user guide](docs/首版使用说明.md) current. Edit README only on request.
- Use `.venv\Scripts\python.exe` for the app and tests. Keep WGC in `.venv-wgc`.
  See [setup](docs/安装与开发环境.md) for dependencies and lockfiles.

## Project boundaries

- Work from captured pixels only. Do not modify the game, access its memory or automate play.
  Use WGC for bound windows and DXcam for screen regions. Keep overlays out of captures.
- Keep OCR local. Downloads and API translation require explicit user action.
  Never switch translation backends silently. Protect keys with Windows DPAPI. Mock API tests.
- Keep the UI responsive. Discard stale results per item, even in batches. Preserve unrelated
  requests, manual edits and user data. Release only resources owned by this app.

## Verification

- Choose checks based on impact. Review diffs and links for docs, and inspect layout as needed.
  For small fixes, use focused pytest cases and Ruff on affected Python files.
- Skip full regression for small changes unless requested. If a test fails, investigate
  and rerun affected cases. Expand coverage when evidence points to a wider impact.
- Reserve the full suite for user requests, release checks or broad changes that focused
  tests cannot cover. Explain why before running it.
- Summarize what you checked and any gaps. Distinguish simulations, real capture and gameplay.
