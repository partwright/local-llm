# local-llm

Local models, offline, behind one server on a Mac or an Android phone: one LLM shared by several
coding agents at once, dictation, and the text in a picture.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/readme/chat.dark.svg"> <img
    src="docs/readme/chat.light.svg" height="300" alt="chat: an agent's turn reaches app.py,
    slots.py finds its conversation and a free slot, turns.py has llama-server restore the
    conversation's slot file from SSD and save the state back">
  </picture>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/readme/dictation.dark.svg"> <img
    src="docs/readme/dictation.light.svg" height="300" alt="dictation: coderote's microphone streams
    audio to asr/merge.py, which feeds offline engines and merges their texts, wordfix.py applies
    the owner's spelling and the text returns to the preview line">
  </picture>
</p>

## Why

Two agents on one laptop, each sending its whole 100k-token context every turn and spending most of
its time in tools: a slot per agent wastes the memory, a fresh slot per turn re-reads everything,
and under Ollama every trial timed out on that. local-llm keeps two slots, parks each conversation's
state on SSD and restores it when the agent returns: 7.5k tokens come back in 0.08 s against 13 s of
prefill on an M2 Max ([design](docs/design.md)). The same code runs on a Galaxy S26 on its CPU,
where it also serves the phone's local dictation (GigaAM on sherpa-onnx, and tinyasr, several
recognisers merged into one text) and reads pictures and names on small ONNX models ([the
phone](docs/design-phone.md), [speech](docs/speech.md)). Huge respect to
[llama.cpp](https://github.com/ggml-org/llama.cpp), which does the hard part and made the rest
possible, and to [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx).

## Use

Needs arm64 macOS; Tailscale.app only to share it with your other devices. The phone build serves a
private Android app. Take `LocalLLM-macos-arm64.tar.gz` from a
[release](https://github.com/partwright/local-llm/releases), then:

```
tar -xzf LocalLLM-macos-arm64.tar.gz -C ~/Applications
~/Applications/LocalLLM.app/Contents/Resources/install.sh
# a model: repo, revision, file (docs/README.md#run)
curl -X POST localhost:11434/admin/models \
  -H 'Content-Type: application/json' \
  -d @model.json
ANTHROPIC_BASE_URL=http://localhost:11434/claude claude
```

Endpoints, speech, reading, configuration and deploy: [docs/README.md](docs/README.md).

## Contact

Write me: partwright.reply@proton.me
