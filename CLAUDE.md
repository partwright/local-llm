# local-llm

@../lab/STYLE.md

Local model serving on the owner's Mac; [README.md](README.md) has the setup and its reasons.

- Weights, slot files and logs live in the ignored `.cache/`; never delete `.cache/models` while
  `llama-server` runs: it maps the files, and a deleted one only lives until the next restart.
- Numbers in the README are measured; a new one names how it was measured.
- No employer names, namespaces or credentials in any file: the relay takes its namespace from
  `RELAY_NS`.
