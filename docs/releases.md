# Releases: the phone's natives and the Mac's app, built by CI on a tag

coderote runs this server on the phone, which needs three things built for aarch64 musl:
llama-server, tinyasr-pipe and a Python site with sherpa-onnx and onnxruntime wheels that PyPI lacks
([sherpa-musl.md](sherpa-musl.md), [reading.md](reading.md)). local-llm owns all three, and a GitHub
release carries them, so coderote downloads pinned assets by hash. The same release carries
LocalLLM.app for the second MacBook, so a deploy downloads it instead of building again.

## The assets

The release `v<version>`, equal to `pyproject.toml`'s version, carries:

| Asset                                         | What                                                                    |
|-----------------------------------------------|-------------------------------------------------------------------------|
| `llama-server-aarch64-musl`                   | static-pie executable, no `PT_INTERP`: KleidiAI, `+i8mm`, the SME patch |
| `tinyasr-pipe-aarch64-musl`                   | static executable, `tinyasr-pipe/build.sh --phone`; GPL-3.0-or-later    |
| `site-cp314-musllinux-aarch64.tar.gz`         | `site/`: `uv.lock`'s wheels with the `asr` extra, our sherpa-onnx wheel |
| `site-reading-cp314-musllinux-aarch64.tar.gz` | `site-reading/`: what the `reading` extra adds, our onnxruntime wheel   |
| `local-llm-src.tar.gz`                        | `git archive` of `local_llm/`, `config.toml`, `platforms/`              |
| `LocalLLM-macos-arm64.tar.gz`                 | `LocalLLM.app` by `dist.sh --public`, symlinks kept, context unrendered |
| `SHA256SUMS`                                  | over the six above, `<sha256>  <name>` per line                         |

The names of llama-server, tinyasr-pipe, the base site and the source are coderote's contract:
renaming one breaks its download. coderote runs the sysroot's `python3` with
`PYTHONPATH=<src>:<site>` and `python -m local_llm --platform android --server <its llama-server>`.
The reading site is apart because coderote never reads pictures: 19.8 MB against 45.5 MB more (dry
run 2026-12-23); anketa adds it ([reading.md](reading.md#on-the-phone)). The bundled rules keep
their `{{user_context}}` placeholders: the owner's context lives outside the repository, so a public
asset cannot carry it; `ship.sh` renders it into the Mac app with `context.sh` before the rsync
([deploy](README.md#deploy)).

## How

[`publish.sh <version>`](../publish.sh), anywhere with git (the phone included), checks and tags: it
refuses a dirty tree, a branch other than master, a version `pyproject.toml` does not hold, a tag
that exists here or on GitHub, and a CHANGELOG without a `- v<version> ...` entry; then pushes an
annotated tag with master in one atomic push. `--dry-run` stops after the checks.

The tag, and only the tag, runs [`release.yml`](../.github/workflows/release.yml): `build` on
`ubuntu-24.04-arm` (`ARM64_RUNNER` names another) checks the tag against `pyproject.toml` and runs
`release.sh`; `publish` then creates the release (`gh release create --verify-tag`, that CHANGELOG
entry as notes) with the phone's five and their `SHA256SUMS`, without waiting for `mac`: macOS
runners queue for long, and v0.1.6's run was cancelled waiting. `mac` on `macos-15`
(`MACOS_ARM64_RUNNER`) runs `dist.sh --public`, and `publish-mac` adds `LocalLLM-macos-arm64.tar.gz`
and its `SHA256SUMS` line to the release when it is done. coderote can pin a release as soon as
`publish` finishes; `ship.sh` needs the Mac's line. Pushes to master build nothing, so master takes
any number of commits between releases; a manual run builds the assets as artifacts and publishes
nothing.

To release: commit to master as usual, bump `pyproject.toml` and add the `- v<version>` entry in the
last commit, then `publish.sh <version>`. One tag, one run, one release. Never tag by hand while a
master push is in flight, and never move a published tag: coderote pins the assets' hashes.

A run restores only its own ref's caches and the default branch's ([GitHub's cache
restrictions](https://docs.github.com/en/actions/reference/workflows-and-actions/dependency-caching)),
and master never runs, so every tag builds cold: the sherpa wheel took 30 minutes on the runner,
v0.1.3 37.6 min in all.

The caches below are `release.sh`'s: `.cache/release/` here, the Actions cache in CI. Each holds an
`inputs.sha256` over the files CI keys it by; one that does not match rebuilds, so a pin moved here
never ships the old build. Measured 2026-12-23, the dry run after the stamps came in, all three
caches rebuilt from warm ccache volumes: 7 min 38 s.

- **llama-server**: [`natives/llama/`](../natives/llama), moved from coderote: llama.cpp by commit
  and archive hash in `pins.env`, built by `build.sh` on an aarch64 musl host with g++, cmake and
  ninja, else by `llama.sh` in the sherpa wheel's Alpine image and toolchain (one Alpine for every
  native). Measured 2026-12-23: 3 min 14 s on the S26 in coderote's sysroot, 18.8 MB. Cached in
  `LLAMA_CACHE`, keyed by `natives/llama/` and the Alpine pins. Not byte-reproducible: two builds
  from the same inputs gave the same size and different hashes (2026-12-23).
- **tinyasr-pipe**: rustup's `rust-lld` and the musl target, no C toolchain; CI installs the phone's
  Rust version (`RUST_VERSION`). 29 s on the S26. CI caches the crates and `target/`.
- **sherpa-onnx**: `wheel.sh` in Docker, 30 minutes on the runner (v0.1.1: onnxruntime 22, the
  extension 8). Cached keyed by its `pins.env`, `build.sh` and `build-requirements.txt`. ccache
  lives in Docker's `sherpa-onnx-musl-ccache` volume here and in a host folder (`CCACHE_HOST_DIR`)
  in CI, saved after every run, a failed one too.
- **onnxruntime**: `wheels/onnxruntime-musl/wheel.sh`, onnxruntime's own Python wheel from the
  sherpa wheel's pins, cached keyed by those pins and its `build.sh` and `build-requirements.txt`;
  its ccache in the `onnxruntime-musl-ccache` volume, `ORT_CCACHE_HOST_DIR` in CI
  ([reading.md](reading.md)).
- **site**: `uv export` by hash, then `uv pip install --target --python-platform
  aarch64-unknown-linux-musl --only-binary :all:`, so wheels are picked for the phone, not the
  runner; PyPI's `sherpa-onnx`, `sherpa-onnx-core` and `onnxruntime` are left out for our wheels.
  Installed twice, with `asr` and with `asr` and `reading`: the reading site is the second's files
  not in the first, and the build fails if a file both hold differs or the second lacks one. Scripts
  (`bin/`) go: their shebangs name the build host. Archived sorted, owned by root, modes 644 and
  755, dated by the commit.
- **LocalLLM.app**: what `dist.sh` builds on the owner's Mac ([deploy](README.md#deploy)) minus the
  context, checked 2026-12-23: the app's `local_llm/` byte-identical to the commit, the
  `{{user_context?}}` placeholder kept, no identity string in our files; CI caches llama.cpp's macOS
  tarball by its build and cargo by `Cargo.lock`. Tarred with `COPYFILE_DISABLE`, so no AppleDouble
  files; no codesign, `install.sh` signs ad hoc on the host. llama.cpp's tarball is pinned by sha256
  in `dist.sh` beside its build and checked on every build, cached or not: a release asset can be
  replaced under the same URL, and our `SHA256SUMS` would vouch for whatever came.
  `tools/llama-mac-bump.sh <build>` moves both lines, taking the hash from GitHub's release metadata
  and checking it against the downloaded file.
- **Missing toolchain**: each script exits 77 (no uv, no cargo or musl target, no musl g++ and no
  Docker); `release.sh` refuses uncommitted changes in the source it archives.

## Checked, and not yet

- Here, on the phone: both natives build; `release.sh` end to end with a stand-in sherpa wheel,
  twice, every asset byte-identical; the site's `pydantic_core` (`musllinux_1_1`) imports on the
  sysroot's Python.
- On the Mac, 2026-12-23: the Mac build of every asset (the earlier `publish.sh --dry-run 0.1.5`);
  actionlint 1.7.12 passed the workflow before its publish job came back.
- Not yet: a tag's publish job since its return, and `ship.sh` against a CI-built release. After the
  first release, by hand: coderote's download on the emulator and the GigaAM probe
  ([CLAUDE.md](../CLAUDE.md)).
