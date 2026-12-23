# Releases: the phone's natives and the Mac's app, built by CI

coderote runs this server on the phone, which needs three things built for aarch64 musl:
llama-server, tinyasr-pipe and a Python site with sherpa-onnx and onnxruntime wheels that PyPI lacks
([sherpa-musl.md](sherpa-musl.md), [reading.md](reading.md)). local-llm owns all three, and a GitHub
release carries them, so coderote downloads pinned assets by hash and nobody builds a native by
hand. The same release carries LocalLLM.app for the second MacBook, so a deploy downloads it instead
of building on a Mac.

## The assets

A tag `v<version>`, equal to `pyproject.toml`'s version, publishes a release with:

| Asset                                 | What                                                                         |
|---------------------------------------|------------------------------------------------------------------------------|
| `llama-server-aarch64-musl`           | static-pie executable, no `PT_INTERP`: KleidiAI, `+i8mm`, the SME patch      |
| `tinyasr-pipe-aarch64-musl`           | static executable, `tinyasr-pipe/build.sh --phone`; GPL-3.0-or-later         |
| `site-cp314-musllinux-aarch64.tar.gz` | `site/`: `uv.lock`'s wheels, `asr` and `reading` extras, our two musl wheels |
| `local-llm-src.tar.gz`                | `git archive` of `local_llm/`, `config.toml`, `platforms/`                   |
| `LocalLLM-macos-arm64.tar.gz`         | `LocalLLM.app` by `dist.sh --public`, symlinks kept, context unrendered      |
| `SHA256SUMS`                          | over the five above, `<sha256>  <name>` per line                             |

The first four names are coderote's contract: renaming one breaks its download. coderote runs the
sysroot's `python3` with `PYTHONPATH=<src>:<site>` and `python -m local_llm --platform
android --server <its llama-server>`. The bundled rules keep their `{{user_context}}` placeholders:
the owner's context lives outside the repository, so a public asset cannot carry it; `ship.sh`
renders it into the Mac app with `context.sh` before the rsync ([deploy](README.md#deploy)).

## How

[`release.sh OUT`](../release.sh) builds everything;
[`release.yml`](../.github/workflows/release.yml) runs it on `ubuntu-24.04-arm` (a repository
variable `ARM64_RUNNER` names another), and `dist.sh --public` on `macos-15` (`MACOS_ARM64_RUNNER`),
free for a public repository. On a tag a third job waits for both, writes one `SHA256SUMS` over all
five assets and publishes them together. A manual run only uploads each job's assets as an artifact.

The caches below live on master: a run restores only its own ref's caches and the default branch's,
and a tag never sees another tag's ([GitHub's cache
restrictions](https://docs.github.com/en/actions/reference/workflows-and-actions/dependency-caching)).
Until v0.1.4 every cache sat under its tag, so each release rebuilt everything (v0.1.3: 37.6 min).
So master builds whenever `natives/`, `wheels/`, `tinyasr-pipe/`, `dist.sh` or the workflow move,
and weekly against the 7-day eviction; push such a change to master and let it finish before the
tag.

- **llama-server**: [`natives/llama/`](../natives/llama), moved from coderote: llama.cpp by commit
  and archive hash in `pins.env`, built by `build.sh` on an aarch64 musl host with g++, cmake and
  ninja, else by `llama.sh` in the sherpa wheel's Alpine image and toolchain (one Alpine for every
  native). Measured 2026-12-23: 3 min 14 s on the S26 in coderote's sysroot, 18.8 MB. CI caches it
  (`LLAMA_CACHE`) under the hash of `natives/llama/` and the Alpine pins, so a tag that moves
  neither skips the build.
- **tinyasr-pipe**: rustup's `rust-lld` and the musl target, no C toolchain; CI installs the phone's
  Rust version (`RUST_VERSION`). 29 s on the S26. CI caches the crates and `target/`.
- **sherpa-onnx**: `wheel.sh` in Docker, 30 minutes on the runner (v0.1.1: onnxruntime 22, the
  extension 8), so CI caches the wheel under the hash of its `pins.env`, `build.sh` and
  `build-requirements.txt`; a pin move rebuilds it. ccache lives in a host folder
  (`CCACHE_HOST_DIR`) that the Actions cache saves after every run, a failed one too: a fix after a
  failed wheel recompiles from hits instead of building onnxruntime again.
- **onnxruntime**: `wheels/onnxruntime-musl/wheel.sh`, onnxruntime's own Python wheel from the
  sherpa wheel's pins, cached under those pins and its `build.sh` and `build-requirements.txt`; its
  ccache in `ORT_CCACHE_HOST_DIR`, apart from the sherpa wheel's ([reading.md](reading.md)).
- **site**: `uv export` by hash, then `uv pip install --target --python-platform
  aarch64-unknown-linux-musl --only-binary :all:`, so wheels are picked for the phone, not the
  runner; PyPI's `sherpa-onnx`, `sherpa-onnx-core` and `onnxruntime` are left out for our wheels.
  Scripts (`bin/`) go: their shebangs name the build host. Archived sorted, owned by root, modes 644
  and 755, dated by the commit.
- **LocalLLM.app**: what `dist.sh` builds on the owner's Mac ([deploy](README.md#deploy)) minus the
  context; CI caches llama.cpp's macOS tarball by its build and cargo by `Cargo.lock`. Tarred with
  `COPYFILE_DISABLE`, so no AppleDouble files; no codesign, `install.sh` signs ad hoc on the host.
  llama.cpp's tarball is pinned by sha256 in `dist.sh` beside its build and checked on every build,
  cached or not: a release asset can be replaced under the same URL, and our `SHA256SUMS` would
  vouch for whatever came. `tools/llama-mac-bump.sh <build>` moves both lines, taking the hash from
  GitHub's release metadata and checking it against the downloaded file.
- **Missing toolchain**: each script exits 77 (no uv, no cargo or musl target, no musl g++ and no
  Docker); `release.sh` refuses uncommitted changes in the source it archives.

## Checked, and not yet

- Here, on the phone: both natives build; `release.sh` end to end with a stand-in sherpa wheel,
  twice, every asset byte-identical; the site's `pydantic_core` (`musllinux_1_1`) imports on the
  sysroot's Python; actionlint 1.7.12 passes the workflow.
- Only CI proves: Docker builds of llama-server and the wheel on the runner, the cache, `gh
  release`, `dist.sh --public` on the macOS runner and `ship.sh` against a real release. After the
  first release, by hand: coderote's download on the emulator and the GigaAM probe
  ([CLAUDE.md](../CLAUDE.md)).
