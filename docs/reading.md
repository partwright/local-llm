# Reading: pictures' text and names in a text

anketa (a charity coordinator's interview app) reads attachments and masks personal data before a
text leaves the phone with two small ONNX models: PP-OCRv5 for screenshots, rubert-base-pii-ner for
names, places and documents. It ran both in-process through its own JNI glue to sherpa-onnx's
onnxruntime. Here they are server routes, so anketa drops its native code and talks only to this
server on loopback, as coderote does for chat and dictation.

## Why on the server

- **One onnxruntime, no NDK in the app**: the phone's server already has a Python site; the app
  keeps HTTP only.
- **The same steps, ported line by line** from anketa's Kotlin (`ocr-paddle` Steps.kt, `mask-ner`
  WordPiece.kt, NerMasker.kt, Entities.kt): the shrinking resize that averages up to 4 samples per
  axis (as separable matrices here), DBPostProcess upright, the integer half-height line rule,
  Java's character classes for the tokenizer (a no-break space joins words), `Math.round` where
  Python would round to even. The result is the app's text exactly (measured below).
- **What stays in the app**: the mask table, placeholders and their canonical forms, and the map
  from the model's types to anketa's kinds (FIRST_NAME to NAME). The route returns the model's
  labels; product rules stay with the product.

## onnxruntime on the phone

PyPI has no musllinux onnxruntime in any release (checked 2026-12-23, through 1.32.0: manylinux and
macOS only), and Alpine 3.24's `py3-onnxruntime` is 1.24.4. So
[`wheels/onnxruntime-musl/`](../wheels/onnxruntime-musl) builds onnxruntime's own Python wheel in
the sherpa wheel's Alpine image from the sherpa wheel's pins ([sherpa-musl.md](sherpa-musl.md)): one
onnxruntime source for the phone, 1.28.2. auditwheel tags it `musllinux_1_2_aarch64`; the build then
runs a session on a test model of onnxruntime's own source. The Mac takes PyPI's 1.28.0, the
newest 1.28 there: a patch apart. The `reading` extra holds onnxruntime, numpy and Pillow; the
reading modules import numpy only at a load, so a site without the extra serves everything else.
Built 2026-12-23 on an M1 Pro (Docker, 10 jobs, cold ccache): 11 min 11 s, 22.8 MB.

## On the phone

The release ships the extra as its own asset, `site-reading-cp314-musllinux-aarch64.tar.gz`
([releases.md](releases.md)), which unpacks to `site-reading/`: onnxruntime, numpy, Pillow and their
dependencies, nothing the base site holds. A consumer checks it against `SHA256SUMS`, unpacks it
beside the base and appends it: `PYTHONPATH=<src>:<site>:<site-reading>`. Without it the server runs
and the reading routes answer 503; coderote leaves it out.

## Routes

- `POST /v1/ocr`, multipart `file` (anything Pillow decodes; alpha and EXIF orientation ignored, as
  Android's decoder does): `{"text", "boxes", "width", "height", "ms"}`. `text` is what anketa's
  `ImageReader.read` returned; each box `{left, top, right, bottom, text}` in picture pixels, right
  and bottom exclusive, in reading order, blank ones dropped.
- `POST /v1/ner`, `{"text", "skip"}`: `{"entities", "tokens", "ms"}`, each entity `{start, end,
  label, text}`. Offsets are **code points**: a JVM client converts with `String.offsetByCodePoints`
  (UTF-16 differs past the BMP). `skip`, `[start, end)` ranges, are read as context and never
  labelled: anketa's earlier maskers' finds, put back as words.
- `GET /admin/readers`, `POST /admin/readers/<ocr|ner>/download`, `DELETE /admin/readers/<name>`
  (409 while it reads). Not downloaded: 409; not a picture: 400; the reading extra not installed:
  503, naming the module.
- Models are pinned in [`platforms/reading/models.toml`](../platforms/reading/models.toml) to the
  commits of the files anketa pins, sizes and sha256, fetched like the speech models into the
  state's `reading/<model>/`. The reader's alphabet is its `inference.yml`'s `character_dict`, read
  without a YAML library (equal to PyYAML's and anketa's list, 517 items); NER's labels are
  `config.json`'s `id2label`.
- Load on demand, released 30 s idle (`[reading]`); one request at a time a reader, each at 4
  threads.

## Measured

D28's bench (anketa decisions-models.md): twelve invented messenger screenshots from anketa's
`tools/ocr/screens.py`, scored by its `score.py`; 2026-12-23, M1 Pro.

| Where                                         | CER   | Numbers | Median | Same text as the app |
|-----------------------------------------------|-------|---------|--------|----------------------|
| anketa's app code, emulator (D28, 2026-12-17) | 0.27% | 80/80   | 1.15 s | -                    |
| anketa's Python reference, Mac (D28)          | 0.43% | 79/80   | -      | -                    |
| `POST /v1/ocr`, Mac, onnxruntime 1.28.0       | 0.27% | 80/80   | 188 ms | 12/12                |
| `ocr.read`, Alpine Python 3.14.11, our 1.28.2 | 0.27% | 80/80   | 1.12 s | 12/12                |

The route reproduces the app code, not the reference, which resized with Pillow's bilinear. In the
same Docker VM PyPI's glibc 1.28.0 takes 1.23 s median: the VM is slow, not our build. Peak process
memory 499 MB on the Mac after the twelve, 426 MB in Alpine.

NER, anketa's five invented quality cases (`spoken.txt`, 3.6-4.7k chars, 880-1127 tokens): our
pieces equal Hugging Face `tokenizers` 0.x on the same `tokenizer.json` (truncation off) for all
five; 0.6-1.3 s a case on the Mac. The model loaded peaks at 1455 MB on the Mac and 1100 MB in
Alpine (fp16 weights, 356 MB on disk): mind that on the phone. Invented sentence through both hosts:
Марина, Сергеевна, Котова, Самаре with their four labels.

Commands: `.cache/local-llm/verify/reading/` in the lab (`d28.py`, `ner_check.py`, `musl_d28.py`,
`musl_ner_mem.py`); [`probes/reading.py`](../probes/reading.py) checks a live server.

## Not yet

- The phone: the wheel's import and the probe in coderote's sysroot on the emulator, then the S26.
- The entities against anketa's Kotlin masker on the same texts (only the tokenizer is compared).
