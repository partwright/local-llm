# Audio into the model: research

What it takes for the local Qwen to hear the speaker's audio itself (who speaks, tone, background,
not only words), and what to build first. Research of 2026-12-23 for alisa's todo "Audio straight
into the model"; the owner picked the projector + LoRA route. Four research agents and two local
measurements; their raw reports, with every source and mark, are in `.cache/local-llm/research/`
(`serving.md`, `training.md`, `data.md`, `capabilities.md`). This page is the synthesis. Exempt from
the lab's page-length cap by the owner's choice.

Marks used below: *unverified* where a figure came from a search result or a summary the agent did
not open; *inference* where the conclusion is ours, not a source's. Everything else was read in the
source (code at a pinned commit, a paper, a model card) or measured here.

## Verdict

1. **Keep the transcript; add audio beside it.** On every semantic benchmark read, ASR then a strong
   LLM ties or beats end-to-end audio models (VoiceBench: Whisper + GPT-4o 87.23,
   GPT-4o-audio 86.42; best open end-to-end 23.4 points below a Whisper + Llama-8B cascade). What
   audio adds is what text cannot carry: speaker traits (AIR-Bench gender 21.9 cascade vs 91.1
   Qwen3-Omni), sound events, and a little emotion (59.5 vs 62.2: most emotion is in the words). So
   the projector is an acoustic side channel next to the merged GigaAM + tinyasr text, not its
   replacement.
2. **Two models already hear Russian, untrained by us.** Qwen3-Omni-30B-A3B runs in llama.cpp today
   with Russian speech input and loses 0.7 BFCL points of tool calling against its text sibling.
   Sber's GigaChat3.1-Audio-10B-A1.8B (MIT) is the exact GigaAM graft from alisa's todo, built on
   the text model alisa already benchmarked. Score both on the speaker's own commands before renting
   anything.
3. **Our own LoRA is cheap in GPU and expensive in care.** About 31 GPU-hours, $124-279 at today's
   prices, single H200 or B200. The cost is elsewhere: targets must be written by Qwen3.6 itself
   (foreign targets break instruction following), ASR-heavy data biases the model to transcribe, and
   the one LoRA measured on a voice path broke its echo handling.
4. **The encoder is chosen by llama.cpp.** mtmd has graphs for Whisper and for Qwen3-Omni's AuT, not
   for GigaAM. AuT's output width is already 2048, Qwen3.6's hidden size, and it runs in stock
   llama-server. GigaAM, best on Russian far-field by 4x, needs a C++ graph or a small "features"
   projector type.
5. **Speaker ID and emotion are side models, now.** sherpa-onnx 2.0.4 (in this venv) has the speaker
   embedding API; CAM++ keeps three speakers apart on 2 s cuts in 20 ms on this M1 Pro. GigaAM-Emo
   is the Russian emotion model (MIT, ONNX). Neither needs the LLM to hear.

## Plan

| Phase | What                                                                                             | Needs                                                                          | Effort (inference)   |
|-------|--------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------|----------------------|
| 0     | Speaker ID (pooled per session), emotion tag, sound-event tag beside the recognisers             | side models in local-llm's speech registry, voiceprints in alisa's data folder | 2-4 days             |
| 0     | Russian eval set from the speaker: owner's commands, TV on, guests, self-repairs, disputed words | the kept clips, fixed (first-clip Ogg bug)                                     | 1 day plus recording |
| 1     | Qwen3-Omni-30B-A3B in llama-server, scored on the eval set against the cascade                   | a registry entry with its mmproj, an `audio` capability derived with a test    | 1 day                |
| 1     | GigaChat3.1-Audio-10B-A1.8B scored the same way                                                  | Transformers or vLLM on a rented GPU; no llama.cpp path                        | 1 day                |
| 2     | Our projector into frozen Qwen3.6, trained on Qwen3.6's own answers                              | rented H200/B200, stock llama-server with AuT                                  | 3-5 days             |
| 3     | LoRA on attention, DeltaNet and the shared expert, for paralinguistics and Russian               | same GPU; forgetting and barge-in re-tests                                     | 3-5 days             |
| 4     | GigaAM encoder in mtmd, or mid-layer injection                                                   | llama.cpp patch                                                                | 1-2 weeks            |

Phase 0 also produces the labels phase 2 trains on (speaker, emotion, events), and phase 1 decides
whether phase 2 is worth it: if Qwen3-Omni already beats the cascade on tone and addressee, our LoRA
only buys keeping Qwen3.6, the best of alisa's text models (47/52 checks), as the one that
answers.

## 1. Serving: what llama.cpp runs today

Read in llama.cpp master `5c9cd370` (2026-12-22, tag b13638). Our build b12977 is about 650 builds
older: anything merged after early November 2026 may be missing from it (inference from b-numbers).

### Audio graphs in libmtmd

About 20 audio encoder graphs under `tools/mtmd/models/`; projector enum in `mtmd-impl.h`:544-649.

| Graph                | Projector types                           | Encoder                                               | Since           |
|----------------------|-------------------------------------------|-------------------------------------------------------|-----------------|
| `whisper-enc.cpp`    | ULTRAVOX, VOXTRAL, QWEN2A, and four more  | Whisper + per-type projector                          | 2025            |
| `qwen3a.cpp`         | QWEN3A (Qwen3-Omni, Qwen3-ASR), FISH_RT_A | AuT: conv stem on 1 s chunks + transformer            | #19441, 2026-04 |
| `conformer.cpp`      | LFM2A                                     | NeMo FastConformer, rel-pos table hard-coded 512 wide | #18106, 2025-12 |
| `parakeet.cpp`       | PARAKEET                                  | FastConformer, any width                              | #22520, 2026-07 |
| `granite-speech.cpp` | GRANITE_SPEECH                            | Conformer + windowed Q-Former                         | #22101, 2026-05 |
| `gemma4a.cpp`        | GEMMA4A, GEMMA4UA                         | Gemma 4 conformer, streaming                          | #21421, 2026-04 |

Also Voxtral Realtime, LFM3-Audio, MiMo, VibeVoice-ASR, Moshi, Nemotron and Cohere transcribers.
Gemma 3n audio has an enum and a converter but no graph: not supported.

**No GigaAM graph.** v3 is a Conformer with rotary attention and 4x subsampling, 768 wide; neither
conformer graph loads it (8x subsampling, relative positions), though most blocks are the same ops.
v4 is a "Zapformer", a Zipformer relative with stacks at several time resolutions: a larger port.
The agents disagree on v4's stack layout (code defaults: 4 stacks, dims 320-768; the checkpoint
config: 3 stacks, dims 768/1024/768); the checkpoint config is what loads. transcribe.cpp has a GGUF
port of GigaAM-v3 (Q4_K_M 174 MB, FLEURS-ru WER 5.57 %), the natural starting point for an mtmd
graph.

### Tokens a command costs

Mel settings are hard-coded per projector type, not read from the GGUF, so reusing a type inherits
its front end. The Whisper family always encodes whole 30 s windows:

| Utterance | Ultravox | Voxtral | Qwen3A (AuT) | LFM2A / Parakeet | GigaAM, 4 frames joined |
|-----------|----------|---------|--------------|------------------|-------------------------|
| 2 s       | 188      | 375     | 26           | 25               | 13                      |
| 5 s       | 188      | 375     | 65           | 63               | 31                      |

(Counts from `n_output_tokens()` by script; GigaAM's from 25 frames/s, 4 joined, as in Sber's
recipe; the serving agent's 50/125 assumed no joining.) alisa's commands are 4-5 s (the kept clips
decode to 4.08-5.02 s), so AuT costs about a third of Whisper's prefill.

### Over HTTP

- `/v1/chat/completions` takes `{"type": "input_audio", "input_audio": {"data": "<base64>"}}`; WAV,
  MP3 and FLAC only (miniaudio, sniffed by magic), resampled to the model's rate. alisa keeps Ogg
  Opus, so the client converts.
- The media id is the SHA-256 of the file, so the prompt cache reuses an identical clip.
- Also `/v1/audio/transcriptions` and a `/v1/realtime` websocket (#31269, 2026-10).
- **No endpoint takes precomputed embeddings**, and no PR proposes one. libllama can
  (`llama_batch_ext_add_embd`); the server's prompt state is a token list whose media slots can only
  be built by `mtmd_tokenize` from a bitmap.

Smallest patches if the encoder runs outside llama-server (designs, not built):

1. **A "features" projector type, about 200 lines, no server change.** The "audio file" is a small
   blob (magic, frame count, width, f32 rows) that the helper recognises; the graph is only our
   projector. local-llm already runs GigaAM in onnxruntime for ASR, so its encoder output could ride
   the existing media path, with caching, slots and LoRA unchanged.
2. An `input_embeds` content part in the server: 300+ lines through tokenisation, caching and
   context shift. Harder to keep rebased.
3. A native GigaAM graph, about 400 lines plus a converter class. The upstreamable end state.

### A custom mmproj and a LoRA

- mtmd checks only that the projector's output width equals the text model's `n_embd`, and picks
  positions from the LLM's RoPE type. Qwen3.6 (`qwen35moe`) and Qwen4 (`qwen4exp`) use interleaved
  M-RoPE; audio rows get one position copied to all sections. No other architecture check, so an
  AuT- or Ultravox-shaped mmproj at width 2048 loads beside Qwen3.6 (inference).
- Conversion is a `MmprojModel` subclass in `convert_hf_to_gguf.py --mmproj` that writes the
  projector type and renames tensors; Ultravox's is ten lines over Whisper's. Qwen3.6 already has a
  vision mmproj: keeping both means one merged file written with gguf-py (inference).
- `--lora` and `--mmproj` load together; per-request `"lora": [{"id": 0, "scale": 1.0}]` works. LoRA
  reaches MoE experts at runtime and Qwen3.5-MoE's DeltaNet projections.
- **Activated LoRA (aLoRA)** is supported: the adapter switches on only from an invocation token on.
  Starting it at the audio span keeps the system prompt's KV prefix shared with text turns
  (inference), which matters for local-llm's parked slots.
- Two costs for the slot proxy: requests with different LoRA sets are not batched together, and the
  disk prompt cache skips any LoRA set other than the startup one. Start the speaker's server with
  the adapter applied, or use aLoRA.
- Whether `convert_lora_to_gguf.py` maps PEFT adapters on Qwen3.6's fused 3-D expert tensors is
  unverified: keep the LoRA off the routed experts.

### Named models

| Model                                   | In llama.cpp         | Russian input                                      |
|-----------------------------------------|----------------------|----------------------------------------------------|
| Qwen3-Omni-30B-A3B                      | yes, ggml-org GGUFs  | listed; FLEURS 19-language average WER 5.33        |
| Qwen3-ASR 0.6B / 1.7B                   | yes                  | CV-ru WER 8.28; Golos farfield 20.22               |
| Qwen2.5-Omni 3B / 7B                    | yes                  | not checked                                        |
| Voxtral Mini 3B                         | yes                  | not supported (card lists 8 languages, no Russian) |
| Gemma 4 E2B / E4B                       | yes, streaming       | not checked                                        |
| GigaChat3.1-Audio-10B-A1.8B             | no (no GigaAM graph) | yes, its purpose; Golos crowd WER 14.7             |
| Kimi-Audio, Step-Audio, MiniCPM-o audio | no                   | -                                                  |

### MLX

mlx-lm and mlx-vlm run `qwen3_5_moe` and Qwen4; mlx-lm's `Model.__call__` takes `input_embeddings=`,
so soft-prompt injection is one line on the Python side. mlx-vlm has a LoRA/QLoRA trainer whose ASR
task accepts a custom model class (the hook for frozen encoder + projector + Qwen LoRA on the Mac),
an `input_audio` server and Qwen3-Omni. mlx-audio has no GigaAM. A 4-bit 35B-A3B is about 20 GB, so
Mac QLoRA fits 64 GB with short sequences (inference), but Unsloth advises against QLoRA for
Qwen3.5: the Mac is for a smoke test, the rented GPU for the run.

## 2. Training: recipes and what breaks

### What others trained

| Project                            | Encoder -> adapter -> LLM                                                                   | Trains                                         | Audio                                   | Compute                                              |
|------------------------------------|---------------------------------------------------------------------------------------------|------------------------------------------------|-----------------------------------------|------------------------------------------------------|
| ultravox-qwen3.6-27b (third party) | Whisper-v3-turbo -> SwiGLU, stack 8 -> Qwen3.6-27B frozen                                   | projector + Whisper LoRA r8, KL to text logits | English ASR sets                        | 1x B200, 10k steps, 6.5 h; loss flat after about 500 |
| DeSTA2                             | Whisper-small -> Q-former (22M) -> Llama3-8B frozen                                         | adapter only                                   | **155 h**, metadata as text             | 2x A40                                               |
| DeSTA2.5-Audio                     | Whisper-v3 layers 8/16/24/32 -> Q-former -> Llama3.1-8B frozen                              | adapter only (131M)                            | 7,000 h                                 | 960 A100-hours                                       |
| GigaChat Audio (Sber)              | GigaAM Max -> 4 frames joined -> linear -> GigaChat 3.1 MoE                                 | projector + LoRA on FFN and attention          | SSL 700k h, ASR 100k h, SFT about 10k h | not stated                                           |
| L3Voice (arXiv 2612.14970)         | Whisper-turbo encoder -> 17.7M Conv+Transformer bridge -> Qwen3.5-4B frozen, **at layer 3** | bridge only, KL to the LLM's own text logits   | about 35 h                              | 2.5 h on one L4, about $2                            |
| AzeroS                             | semantic projector, then a paralinguistic projector -> Qwen2.5-7B frozen                    | projectors only, self-generated targets        | 25k h + 3k h                            | not stated                                           |
| Phi-4-multimodal                   | Conformer -> MLP -> Phi-4-mini                                                              | projector, then speech LoRA r320               | 2M h                                    | not stated                                           |
| SALMONN                            | Whisper + BEATs -> window Q-former -> Vicuna-13B                                            | Q-former + LoRA r8                             | about 4,400 h SFT                       | not stated                                           |
| Qwen3-Omni                         | AuT 650M (20M h) -> MoE 30B-A3B                                                             | encoders, then everything                      | 2T tokens                               | not stated                                           |

Sber's notes from Habr 904894: a simple linear projector beat complex ones; most ASR data was
dropped from SFT because it biased the model to transcribe, and a small clean ASR set cut that bias
"tens of times"; end-to-end beat their own ASR + LLM 68:32 side by side; IFEval fell 89.63 to 86.88.
The released model lost MMLU-Pro 62.04 to 52.86 against its text base, which is the forgetting cost
of their full SFT.

### What breaks, and the rule each implies

- **Foreign targets** (DeSTA2.5 ablation): adapter-only on self-written targets keeps instruction
  following (Speech-IFEval -0.24 to +0.40); LoRA on another model's targets drops it 10.11; LoRA on
  self-written targets costs 2.52 and barely helps. Rule: every training target is Qwen3.6's own
  answer, in its own chat template and thinking mode.
- **Task overfitting** (SALMONN): deterministic targets pull the LoRA to "always transcribe". Their
  fix halves the LoRA scale at test time; llama-server's per-request scale makes that knob free.
- **Injection depth** (L3Voice): the same training at layer 0, where mtmd puts mmproj rows, reached
  KL 3.24 against 0.57 at layer 3; hybrid linear-attention models peak at layers 3-4. Qwen3.6 is
  that kind of hybrid: 40 layers as 10 x (3 Gated DeltaNet + 1 Gated Attention), so layer 3 is its
  first full-attention layer. Mid-layer injection needs a llama.cpp patch.
- **LoRA vs barge-in** (L3Voice): a rank-16 dialogue LoRA moved the layer-4 representation and
  raised false stops on the system's own playback from 0 % to 100 %. Re-test echo and barge-in after
  any LoRA.
- **Language collapse** (Typhoon, Thai): English-only SFT gave Thai WER 80.86; 10 % Thai prompts
  brought it to 16.89. Russian goes into every stage.
- **The speech-QA gap** (Phi-4-mm): MMMLU from speech 38.5 vs about 72 from text. Keep the
  transcript in the prompt and the gap mostly does not apply (inference).

### Ways to cut training

| Lever                                               | Evidence                                                                    | Verdict                                                                                                |
|-----------------------------------------------------|-----------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------|
| Frozen LLM, adapter only, self-written targets      | DeSTA2 155 h; ultravox-qwen3.6 6.5 h; L3Voice 35 h                          | the strongest lever                                                                                    |
| Metadata written as text, the LLM describes (DeSTA) | DeSTA2: Dynamic-SUPERB 56.78 vs Qwen2-Audio 51.69                           | the trick for paralinguistics; phase 0's tags are that metadata                                        |
| Reuse Qwen3-Omni's AuT and projector                | AuT outputs 2048 = Qwen3.6 hidden; vocabularies differ (152,064 vs 248,320) | warm start, retrain the projector; no paper measured cross-generation transfer: a 30-minute eval tells |
| CTC-compressed interface (Soundwave, LegoSLM)       | 1/50 of the data                                                            | keeps words, drops tone: wrong trade here                                                              |
| TTS-synthesised instructions                        | LLaMA-Omni 418 h; Voxtral                                                   | needed for Russian instructions; emotion only if the TTS controls it                                   |
| Fewer steps                                         | loss flat at step 500 of 10k                                                | a smoke test is about 1 GPU-hour                                                                       |

### Recipe for Qwen3.6 (inference from the above)

1. **S0, targets:** Qwen3.6 under llama-server, its own template, answers over transcripts plus
   metadata of CV-ru, Golos, Dusha and sound captions: "what do you hear", answers to the spoken
   request, labels.
2. **S1, alignment:** projector only, LLM frozen, KL to Qwen3.6's logits on the text version of the
   same utterance (L3Voice, Ultravox). One GPU-hour smoke test first.
3. **S2, LoRA:** r8-16 on attention, DeltaNet projections and the shared expert, not the routed
   experts; DeSTA-style descriptions and ASR+X labels (transcript then emotion, gender, events), a
   small clean ASR share. Speech-IFEval and a text benchmark (alisa's 52 checks) before and after.
4. **Export:** mmproj GGUF plus LoRA GGUF, served with a per-request scale or as aLoRA; merge into
   the base and quantise once only if every request uses it.

### Memory, GPUs and money

- Qwen3.6-35B-A3B: 70 GB in bf16, 35 GB in fp8. S1 (LLM frozen) needs the bf16 weights plus encoder
  and activations: one H200 141 GB or B200 180 GB; one H100 80 GB only with fp8 base weights. S2:
  Unsloth measures a bf16 LoRA on Qwen3.5-35B-A3B at 74 GB.
- Tools: Ultravox's repo swaps backbones with `--text-model` (proven on dense Qwen3.6, untested on
  the hybrid MoE); ms-swift supports Qwen3.5 MoE and Qwen3-Omni and recommends Megatron-SWIFT for
  MoE; NeMo AutoModel ships a `qwen3_6_35b_lora.yaml` (8 GPUs, LoRA dim 8). LLaMA-Factory and
  torchtune were not checked.
- On-demand prices fetched 2026-12-23, per GPU-hour: H200 $3.99 (vast.ai median of 2 offers) to
  $5.29 (RunPod); B200 $7.50-8.99; H100 SXM $4.39-4.89; A100 80 GB $0.54-3.19.
- Budget: S0 3 + S1 8 + S2 12 + evals and one failed run 8 = 31 GPU-hours: $124 (vast H200) to $279
  (RunPod B200). The ultravox-qwen3.6 run alone was $49-58 at B200 prices.

## 3. Encoder choice

| Encoder                       | Serves in stock llama-server     | Russian                                               | Paralinguistics                                                                            | Cost a 5 s command              |
|-------------------------------|----------------------------------|-------------------------------------------------------|--------------------------------------------------------------------------------------------|---------------------------------|
| Qwen3-Omni AuT (0.6B, 20M h)  | yes (QWEN3A, since b8769)        | listed; Qwen3-ASR's AuT 20.22 % WER on Golos farfield | trained for sound and music                                                                | 65 tokens                       |
| Whisper-large-v3(-turbo)      | yes (ULTRAVOX)                   | 16.11 % Golos farfield                                | proven in DeSTA, AzeroS                                                                    | 188 tokens, a 30 s encoder pass |
| GigaAM-v4 (238M, 7M h)        | no: C++ graph or "features" type | 3.62 % Golos farfield, 5.99 % average                 | ASR fine-tuning discards speaker and emotion cues; use the `ssl` checkpoint or a mid layer | 31 tokens (4 joined)            |
| GigaAM Multilingual-v2 (774M) | no                               | 2.84 % Golos farfield                                 | as above                                                                                   | 31 tokens                       |

The split that resolves the conflict (inference): the transcript keeps coming from GigaAM and
tinyasr, so the audio channel's job is tone, speaker and background, not words. AuT's weaker
far-field WER then matters little, and it serves today. Prototype on AuT with Qwen3-Omni's projector
as the warm start; port GigaAM's `ssl` encoder only if the eval shows AuT missing what GigaAM's
features carry.

## 4. Side models, now

### Speaker ID

sherpa-onnx 2.0.4 exposes `SpeakerEmbeddingExtractor`, `SpeakerEmbeddingManager` (enrol a list of
embeddings, search with a threshold), `OfflineSpeakerDiarization` and `AudioTagging`; no emotion API
(its result's `emotion` and `event` fields are filled only by SenseVoice, which has no Russian).
Models download from the `speaker-recongition-models` release (upstream's spelling); none is trained
on Russian, and speaker embeddings are largely language-independent (inference).

Measured on this M1 Pro, 2 threads, sherpa's labelled test clips: three Mandarin speakers, close
mic, 9 clips of 2.3-8.2 s, every pair compared, each clip cut from its start
(`.cache/local-llm/verify/speaker_check.py`). Gap = lowest same-speaker cosine minus highest
different-speaker cosine; above zero one threshold separates all pairs.

| Model                                   | Dim | Gap full | Gap 2 s | Gap 1 s | ms per clip at 2 s |
|-----------------------------------------|-----|----------|---------|---------|--------------------|
| 3D-Speaker CAM++ zh_en advanced (28 MB) | 192 | +0.20    | +0.17   | +0.05   | 20                 |
| NeMo TitaNet-small (40 MB)              | 192 | +0.32    | +0.08   | -0.14   | 17                 |
| WeSpeaker ResNet34-LM (26 MB)           | 256 | +0.25    | -0.01   | -0.06   | 59                 |

The data agent's run (1 thread, one enrolment clip each, test clips cut to 1/2/3 s) found the same
trend: at 1 s every model scores the true speaker 0.41-0.52, below the examples' 0.6 threshold;
ERes2NetV2 is most accurate and 6x slower (303 ms per 3 s). Nine trials a cell is a trend, not an
error rate, and close-talk Mandarin flatters far-field Russian.

Design (inference, consistent with the Home Assistant proxy that scores the owner 0.3-0.5 and TV
voices -0.04-0.07):

- Closed set of 2-5 household voices, top-1 with a margin, "unknown" a valid answer; pool embeddings
  across a conversation's turns, since single 1-2 s commands sit on the threshold.
- Enrol 10-30 s through the speaker itself, at the usual distance: enrolment-vs-test mismatch is the
  main far-field loss (FFSVC). Or cluster unknown voices and name them on the site.
- local-llm returns the embedding in `done` and stays stateless; alisa keeps voiceprints in its data
  folder (biometric data, the user-context class), matches them and tags the prompt. The threshold
  lives in config.
- The same embedding drops TV and unenrolled voices before the LLM: Full-Duplex-Bench shows every
  model answers background speech it should ignore (GPT-4o 0.93 of the time).

### Emotion

| Model                            | Classes                       | Russian result                          | Licence    | ONNX                                |
|----------------------------------|-------------------------------|-----------------------------------------|------------|-------------------------------------|
| GigaAM-Emo (v1 encoder)          | positive, sad, angry, neutral | Dusha crowd macro F1 0.84, podcast 0.67 | MIT        | yes, in the `gigaam` package        |
| HuBERT-large on Dusha (xbgoose)  | 4 + other                     | F1 0.81                                 | Apache-2.0 | export expected to work, unverified |
| XLS-R-300m on Dusha (KELONMYOSA) | 4 + other                     | macro F1 0.85, split unnamed            | Apache-2.0 | no                                  |
| emotion2vec+                     | 9                             | none published                          | FunASR     | no official                         |

Podcast F1 0.67 is the realistic number for natural speech. GigaAM-Emo's encoder is v1, so it cannot
share the ASR pass; a small head on the v4 encoder output already computed for ASR, trained on
Dusha, would cost almost nothing per phrase (inference; minutes of training on the Mac). Latency of
either was not measured.

### Sound events

sherpa-onnx's zipformer AudioSet tagger covers doorbell, alarm, crying, dog, kettle. Feeding good
captions to an LLM nearly ties the LLM hearing the audio (MMAU 70.9 vs 71.6, Gemini-2.5-Pro), so a
tag in the prompt gets most of the value without a projector. Continuous tagging means audio leaves
the speaker outside the wake word: keep it on the LAN, store labels not audio, make the mode
visible.

## 5. Data

| Set                   | Hours                                 | Labels                        | Licence                               | Use                                                 |
|-----------------------|---------------------------------------|-------------------------------|---------------------------------------|-----------------------------------------------------|
| Golos farfield        | 132 + 1.4 test                        | text                          | Sber licence PDF (not read)           | the one real far-field set: SberPortal at 1, 3, 5 m |
| Golos crowd           | 1,095                                 | text                          | same                                  | assistant-style commands                            |
| Dusha crowd / podcast | 256 / 91                              | 4 emotions, 8,308 speakers    | same; podcast audio not redistributed | emotion, speaker variety                            |
| Common Voice ru 23.0  | 290                                   | text, age and gender optional | CC0, Mozilla Data Collective only     | age, gender, accents                                |
| SOVA RuDevices        | 101                                   | text                          | CC BY 4.0                             | consumer-device speech                              |
| OpenSTT               | about 20,000                          | text                          | CC BY-NC 4.0                          | volume; radio and calls                             |
| YODAS ru              | 5,596 uploader captions + 34,026 auto | text                          | CC BY 4.0                             | volume, noisy                                       |
| RESD                  | 2.3                                   | 7 emotions                    | MIT                                   | eval only                                           |

MLS and Emilia have no Russian. **No open Russian spoken-instruction set exists**, so instructions
are synthesised: Qwen3-TTS (0.6B/1.7B, Apache, Russian, voice from a text description such as "angry
tone") or Fun-CosyVoice 3 (0.5B, Apache, Russian, instructed emotion and speed); no published
Russian quality numbers for either. Mix with Golos farfield, Dusha and RuDevices, add room impulses
or replay through the Station, so the projector learns speech rather than TTS artefacts. Real speech
is held out for evaluation. No Russian benchmark covers paralinguistics: the eval set is ours
(phase 0).

## 6. What it opens, ranked

| #  | Feature                                                                             | Needs                      | Why here                                                              |
|----|-------------------------------------------------------------------------------------|----------------------------|-----------------------------------------------------------------------|
| 1  | Per-person memory and tool tiers from speaker ID                                    | side                       | biggest daily win; prerequisite for 6 and 9                           |
| 2  | Ignore TV and voices not addressed to the speaker                                   | side (speaker ID + tagger) | every benchmarked model fails it                                      |
| 3  | Sound events into context and triggers                                              | side (tagger)              | captions nearly tie hearing                                           |
| 4  | Semantic turn end: wait through hesitation, answer fast after a finished command    | side now, projector later  | RoCS-Turn: 78.9 % fewer false interruptions than silence + smart-turn |
| 5  | Qwen3-Omni and GigaChat-Audio on our eval set                                       | eval                       | decides whether to train                                              |
| 6  | Acoustic side channel: speaker traits, tone, age group, noise beside the transcript | projector                  | the measured end-to-end gain is exactly these                         |
| 7  | The LLM re-hears disputed words instead of choosing between two ASR texts           | projector + LoRA           | a direct upgrade of today's merge; cascade as teacher                 |
| 8  | Emotion and tone tags shaping replies                                               | side                       | cheap; limited, text carries most emotion                             |
| 9  | Child mode: age group gates content, never authorisation                            | side or projector          | AIR age: frozen-LLM projectors 61-66 vs cascade 41                    |
| 10 | Backchannels, prosody-matched replies                                               | speech output              | needs Russian speech out; out of scope                                |

Barge-in needs hardware echo cancellation, not the LLM: L3Voice's learned canceller fell to 0 %
recall under a real room response, macOS VoiceProcessingIO got 140/140. Whether the Station's DSP
cancels its own playback in the stream alisa receives is unknown.

## 7. Security

- A voiceprint identifies, it does not authenticate. None of the speaker models detects replay or a
  clone; SASV 2022 put plain ECAPA at 23.83 % SASV-EER under spoofing (unverified), and the TTS
  models above clone from seconds of audio. Google's own Voice Match warns the same.
- Audio into the tool-calling LLM widens the attack surface over a cascade: auditory prompt
  injection reached 79-96 % success across 13 audio LLMs and made voice agents take unauthorised
  actions (arXiv 2604.14604, abstract); WhisperInject 0.70-0.81 white-box. A perturbation against a
  cascade must survive ASR into words, which the logs show.
- Design (inference): authorisation is computed in the MCP layer from identity confidence, device
  and time, never from the model's output. Tiers: open (lamps, timers, music) for anyone; personal
  (memory, calendar) for an enrolled voice above threshold; sensitive (locks, purchases, messages,
  deleting memory) never by voice alone. A tool call the projector path proposes that neither
  transcript supports is refused and logged: today's two-engine merge already detects disagreement,
  extend it to audio vs transcript. Memory writes from unknown voices go to a quarantine scope.

## 8. Found on the way

- alisa's kept clips (5 on the NUC, 2026-12-22) decode to 4.08-5.02 s; the first clip of each
  session declares 1.76 s in its Ogg granules while ffmpeg decodes 4.72 s, so any loader trusting
  the header truncates it. In alisa's todo; fix before the clips become an eval set.
- tinyasr transcribed the first clip as English; alisa's `[hearing.languages]` (c485964) sets it to
  Russian. In alisa's todo to check on a new clip.

## Open questions

- Does b12977 have QWEN3A and the `input_audio` path (expected: both predate it), or does phase 1
  need a llama.cpp move?
- Qwen3-Omni's Russian on the speaker's far-field audio: no per-language WER published.
- Is the Station's stream echo-cancelled and beamformed, or raw? It decides speaker-ID accuracy and
  barge-in.
- `convert_lora_to_gguf.py` on Qwen3.6's fused experts: untested, avoided by the LoRA targets.
- GigaChat3.1-Audio's community MLX port (`ai-babai/gigachat-audio-mlx`): not fetched; it would let
  phase 1 run on the Mac.
- Latency of GigaAM-Emo and the speaker models on the NUC, which serves alisa.
- Golos, Dusha and Common Voice licence terms: not read (personal use, but noted).
