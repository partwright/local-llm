# Adapting a recogniser to its speaker

A design, nothing built. Any user of the dictation gets a recogniser tuned to their own voice: an
accent, two languages in one sentence, the terms they say. The recogniser is GigaAM v4; tinyasr
stays as it is, an independent second opinion.

## What decides the design

- **Labels, not audio, are the scarce part.** A client that keeps its recordings (coderote's clips:
  a WAV, each engine's words and chances) has the audio already. What the engines wrote is no label:
  trained on its own output, a model learns its mistakes.
- **GigaAM's trainer takes this model** (salute-developers/GigaAM, `train_utils`): TSV manifests of
  `path, duration, transcription_e2e`, RNN-T heads, clips of 20 s at most. It has full fine-tuning
  and a frozen encoder, no LoRA: the adapter layers are ours to add.
- **sherpa-onnx loads no adapter.** The LoRA is merged into the weights, exported to ONNX and
  quantised to int8: a speaker's model is a whole one, 240 MB, beside the shared one.
- **How much speech**: with 5 minutes of read speech a speaker, a rank-8 LoRA took stock Whisper
  base.en from 0.329 to 0.202 WER on accented English; over an adapter already trained on that
  accent it gained 0.013, and 10 minutes were not reliably better than 5 (arXiv 2612.17480). GigaAM,
  Russian and spontaneous speech are untested.

## Steps

1. **Collect.** `POST /admin/adapt/<speaker>/clips`: audio and the engines' words. Stored under the
   state's `adapt/<speaker>/`, never sent anywhere by itself.
2. **Label.** Where the engines agree at high chances the text stands; a dispute needs a person, or
   a model with the conversation as context and a person's yes. Each label records which it was.
   Clips are cut at pauses to 20 s, by the parts of "Joined parts" (speech.md).
3. **Hold out** a fifth, by day rather than by clip, people's labels only: neighbouring clips share
   words, and a score on them flatters.
4. **Offer to train** past a threshold of labelled speech, a setting; 15 minutes to start with, a
   guess from the figure above.
5. **Train** on a machine that can: `POST /v1/adapt/jobs` takes the labelled set and answers with
   progress, then the model's files with their sha256. LoRA on the encoder's attention, a share of
   other speakers' Russian and English in every batch against forgetting.
6. **Gate.** The new model replaces the shared one for that speaker only if it beats it on the
   held-out set in each language on its own, and loses nothing on a fixed public set. Otherwise it
   is deleted and the reason shown.
7. **Serve** as one more `[asr.recognisers.<name>]`, so a client picks it like any other, and going
   back is picking the old one.

## The replacement list goes

The list patches spellings after the fact, one misheard form at a time, and someone has to keep it.
A tuned model hears the term, so the list is a stopgap with an end: its spellings and past fixes
seed the labels of step 2, step 6 scores the new model **without** the list, and once that is no
worse than the old model with it, the list is off for that speaker. What stays is a short list of
favoured words, correct spellings only: a project named after the last training is in no weights.

## Where it trains

The phone keeps the clips and runs the result; training is a job for another machine's local-llm.
That machine runs **its own instance** with the training extra (PyTorch, which the serving app never
carries): its own port, token and state directory, so a job cannot take the serving model's memory
or read its conversations. The client's setting is that instance's address; nothing is sent until it
is set and the user starts a job, and the instance deletes the audio when the job ends.

A voice identifies its speaker and dictation holds whatever they said. A machine managed by an
employer may be backed up or inspected by them: the client says so before the first upload.

## Open

- Time and memory for a job on Apple silicon: unmeasured, and whether RNN-T's loss runs on Metal at
  all. The first thing to try, since it decides whether a Mac can be that machine.
- Whether joined parts and favoured words leave enough error to be worth a model of one's own: score
  them on the first labelled set before any training.
