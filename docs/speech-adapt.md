# Adapting a recogniser to its speaker

A design; training has run by hand only, off this repository. Any user of the dictation gets a recogniser tuned to their own voice: an
accent, two languages in one sentence, the terms they say. The recogniser is GigaAM v4; tinyasr
stays as it is, an independent second opinion.

## What decides the design

- **Labels, not audio, are the scarce part.** A client that keeps its recordings (coderote's clips:
  a WAV, each engine's words and chances) has the audio already. What the engines wrote is no label:
  trained on its own output, a model learns its mistakes.
- **GigaAM's trainer takes this model** (salute-developers/GigaAM, `train_utils`): TSV manifests of
  `path, duration, transcription_e2e`, RNN-T heads, clips of 20 s at most (the encoder itself takes
  400 s). It has full fine-tuning
  and a frozen encoder, no LoRA: the adapter layers are ours to add.
- **An adapter travels alone.** sherpa-onnx loads none, but the encoder's graph takes one: two small
  matrix products added beside each attention projection of the shipped int8 file. A speaker is 3.3 MB
  over the shared 240 MB, with no PyTorch export or new quantising, at the same speed.
- **How much speech**: with 5 minutes of read speech a speaker, a rank-8 LoRA took stock Whisper
  base.en from 0.329 to 0.202 WER on accented English; over an adapter already trained on that
  accent it gained 0.013, and 10 minutes were not reliably better than 5 (arXiv 2612.17480). GigaAM,
  Russian and spontaneous speech are untested.

## Steps

1. **Collect.** `POST /admin/adapt/<speaker>/clips`: audio and the engines' words. Stored under the
   state's `adapt/<speaker>/`, never sent anywhere by itself.
2. **Label.** Where the engines agree at high chances the text stands; a dispute needs a person, or
   a model with the conversation as context and a person's yes. Each label records which it was.
   Clips stay whole, an unsettled one is left out whole: a cut by the model's word times drops the
   first word of a piece, since a token comes 0.1-0.2 s after its sound.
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

## Rounds

One training is a round, not the end: speech keeps coming, and so do new terms. A round is a long
job (4 minutes an epoch for 54 minutes of speech on an M2 Max) that starts by itself, on a schedule
or once enough new labelled speech has gathered, on a machine that is idle and has the memory free.

- Each round starts from the shared model over all of the speaker's clips, not from the last round's
  adapter: mistakes of an old label would otherwise stay in the weights for good.
- The held-out days stay held out in every round, or the rounds cannot be compared. New days join
  them, a fifth again.
- The gate compares with the model now serving, so a worse round changes nothing.

**Any client, not only coderote.** A clip carries its source: the phone's dictation, the Yandex
Station through [alisa](../../alisa/docs/agent.md). One speaker, one pool of speech, but a score per
source: a microphone across the room is a different recording from a phone at the mouth, and a round
that helps one may hurt the other. Alisa then either shares the model or gets its own.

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

- Metal works, with three repairs GigaAM's code does not have: torchaudio's RNN-T loss has no Metal
  version, torch 2.8 multiplies by a transposed weight wrongly there without an error, and its own
  attention keeps gigabytes after a long clip. Uncapped, a 217 s clip took 50 GB and the Mac down;
  a job needs a memory cap and a watch on the machine's free memory. With both: 14 GB.
- Whether joined parts and favoured words leave enough error to be worth a model of one's own: score
  them on the first labelled set before any training.
