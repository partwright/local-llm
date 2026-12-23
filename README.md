# local-llm

Open-weight models under llama.cpp on a Mac or an Android phone, shared by many coding agents at
once, each returning conversation restored from disk instead of read again.

## Why

An agent sends its whole context every turn and spends most of its time in tools. On a laptop or a
phone the prefill is the cost: a slot per agent wastes memory, a fresh slot per turn re-reads 100k
tokens. local-llm keeps a few slots, saves each conversation's state to SSD and restores it when the
agent comes back: 7.5k tokens restore in 0.08 s against 13 s of prefill on an M2 Max
([design](docs/design.md)).

## What it does

- One server for OpenAI Chat, OpenAI Responses and Anthropic Messages: Claude Code, OpenCode and
  other agent clients point at it unchanged.
- Models load on the first request and unload when idle; adding one checks weights and KV cache
  against the host's memory before the download.
- A new conversation starts from a saved prefix of the system prompt and tools, cut at an exact
  chat-template boundary.
- Speech: GigaAM and tinyasr stream over a WebSocket, several engines merged into one text with the
  words they dispute marked, word times and probabilities per recogniser.
- One codebase for both hosts: the Mac on Metal, the phone on its CPU with KleidiAI's SME kernels;
  the platform is a config overlay, not a branch ([the phone](docs/design-phone.md)).

## Get it

Each `v<version>` [release](https://github.com/partwright/local-llm/releases) carries the phone's
build (a static aarch64 musl llama-server and tinyasr-pipe, the Python site and the source) and the
Mac's self-contained `LocalLLM.app` for arm64, all checked by `SHA256SUMS`
([releases](docs/releases.md)). `dist.sh` builds the app on an arm64 Mac.

## More

- [Setup, endpoints and configuration](docs/README.md)
- [Design: slots, prefixes, seams](docs/design.md)
- [Speech recognition and the merge](docs/speech.md)
- [Changelog](CHANGELOG.md)

## License

MIT ([LICENSE](LICENSE)), except [`tinyasr-pipe/`](tinyasr-pipe), which vendors GPL-3.0 tinyasr and
is GPL-3.0-or-later ([its LICENSE](tinyasr-pipe/LICENSE)); every tinyasr-pipe in a release is built
from that source at the release's tag.
