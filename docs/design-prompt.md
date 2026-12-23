# Why Claude's system prompt is rewritten this way

- **`/claude` rewrites Claude's system prompt by rules.** Its first block is a billing header whose
  version carries a per-conversation fingerprint (`2.1.345.3db`, `.825` in two captures), so every
  conversation parted from every other right after the tools and no prefix snapshot was ever made;
  the route drops it. The rest is cut into sections keyed by XML tag path (per system block:
  `<computer_use>` opens in one and closes in the next) or `#`/`##` heading, and
  `local_llm/prompt_rules/<entrypoint>/<version>.toml` replaces some: `product_information` and
  `knowledge_cutoff` say Qwen4 in Claude's harness, policy sections go, and the owner's
  personalization (`tools/AGENTS/anthropic/5-gen/prompt.template.md`, which Desktop never sends
  here) takes the place of the Desktop sections it contradicts or of dropped ones: tone, asking,
  verification, evidence, calculation, Markdown by default (Office formats only when named), and the
  web tools (webshot's shot first: a page as an image costs far fewer tokens than its DOM text), and
  the owner's `{{user_context?}}`, which `context.sh` fills from the lab's private config through
  `tools/render_context.py` after the build, so the serving Mac never holds the context file.
- **`[[edit]]` rewrites what no section holds alone, by regex.** The "You are powered by" line
  naming the configured Claude model sits between sections, and one wrong sentence inside a long
  section is not worth replacing it whole. A pattern rather than a copy, because the model name and
  the session's paths change remotely; an edit that matches nothing drifts. Edits strip the
  instructions for the tools claude-local disables (`mcp__cowork`'s `present_files`, folder
  requests, live artifacts and `save_skill`; `Agent`'s subagents): Desktop drops Visualizer's text
  with its tool, but still sends these. Then `[rename]` swaps the word Claude for Qwen, so a
  3B-active model reads its own name instead of mapping one to the other on every rule, but not in
  `keep`'s product names: renamed, "Claude Code", "Claude Max" and "the Claude API" become Qwen
  Code, Qwen-Max and the Qwen API, real Alibaba products the model would believe it runs on. Local
  paths in recorded texts are masked to `<session>/...`, so a rules file names no machine and a new
  session drifts nothing; a test fails one that does. Desktop's system prompt is 23% shorter with
  the owner's context filled in (73,227 to 56,132 characters, the 2.1.345 capture). A version seen
  first gets a copy of the latest one's rules in the state directory. Each request is checked
  against the version's recorded sections: new and missing keys, edits that matched nothing, and a
  replaced section whose word-set Jaccard distance from the recorded text passes
  `drift_max_distance`, still replaced. On a conversation's first turn the report is appended to the
  reply as one more text block, and cut from the history the client sends back, since the model
  never wrote it and the saved slot state lacks it; `logs/prompt_drift/` keeps it with the request,
  and `tools/prompt_rules.py` refreshes a rules file from that request.
- **Rules change in the explainers' loop.** Draft every replacement whole in the rules file; the
  owner reviews the TOML and answers in a batch, a tone remark applies to every replacement, and the
  file settles before the docs do.
