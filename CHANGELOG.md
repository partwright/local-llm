# local-llm

## Current state — 2026-12-13

Qwen4-35B-A3B under llama-server on the work MacBook, behind a slot proxy, serving agent clients
on the Mac, the tailnet and, through a reverse tunnel, Kubernetes pods.

- One endpoint for OpenAI Chat, Responses and Anthropic Messages; the model loads on the first
  request and unloads after 15 idle minutes.
- Two slots shared by many clients: a conversation's slot state is saved to SSD and restored, so a
  returning agent skips the prefill.
- Models, storage and speed through the admin API: pinned Hugging Face revisions, sha256-checked
  downloads, per-group token and time sums.
- Starts at login as LocalLLM.app; tailnet callers need the token.
- Not yet: nothing ships beyond the docs; the relay needs a live kubectl login.
