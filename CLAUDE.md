# local-llm

Local model serving on the owner's work MacBook; [docs/README.md](docs/README.md) has the setup
and its reasons. Private repository, checked out inside the lab.

- Weights, slot files and logs live in `~/.config/partlab/local-llm/` on the serving Mac, never in
  the app; never delete `models/` while `llama-server` runs: it maps the files, and a deleted one
  only lives until the next restart.
- `partlab deploy local-llm:work` ships LocalLLM.app to the work MacBook
  ([docs/README.md](docs/README.md#deploy)); the build's own scratch is the ignored `.cache/`.
- Numbers in the docs are measured; a new one names how it was measured.
- No employer names, namespaces or credentials in any file: the relay takes its namespace from
  `RELAY_NS`.
