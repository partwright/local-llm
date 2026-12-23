# Releases: the phone's natives, built by CI

coderote runs this server on the phone, which needs three things built for aarch64 musl:
llama-server, tinyasr-pipe and a Python site with a sherpa-onnx wheel that PyPI lacks
([sherpa-musl.md](sherpa-musl.md)). local-llm owns all three, and a GitHub release carries them, so
coderote downloads pinned assets by hash and nobody builds a native by hand.

## The assets

A tag `v<version>`, equal to `pyproject.toml`'s version, publishes a release with:

| Asset                                 | What                                                                    |
|---------------------------------------|-------------------------------------------------------------------------|
| `llama-server-aarch64-musl`           | static-pie executable, no `PT_INTERP`: KleidiAI, `+i8mm`, the SME patch |
| `tinyasr-pipe-aarch64-musl`           | static executable, `tinyasr-pipe/build.sh --phone`                      |
| `site-cp314-musllinux-aarch64.tar.gz` | `site/`: `uv.lock`'s wheels with the `asr` extra, our musl sherpa-onnx  |
| `local-llm-src.tar.gz`                | `git archive` of `local_llm/`, `config.toml`, `platforms/`              |
| `SHA256SUMS`                          | over the four above                                                     |

These names are coderote's contract: renaming one breaks its download. coderote runs the sysroot's
`python3` with `PYTHONPATH=<src>:<site>` and `python -m local_llm --platform android --server <its
llama-server>`. The bundled rules keep their `{{user_context}}` placeholders: the owner's context
lives outside the repository, so a public asset cannot carry it.

## How

[`release.sh OUT`](../release.sh) builds everything;
[`release.yml`](../.github/workflows/release.yml) runs it on `ubuntu-24.04-arm` (a repository
variable `ARM64_RUNNER` names another) and publishes on a tag. A manual run only uploads the assets
as an artifact.

- **llama-server**: [`natives/llama/`](../natives/llama), moved from coderote: llama.cpp by commit
  and archive hash in `pins.env`, built by `build.sh` on an aarch64 musl host with g++, cmake and
  ninja, else by `llama.sh` in the sherpa wheel's Alpine image and toolchain (one Alpine for every
  native). Measured 2026-12-23: 3 min 14 s on the S26 in coderote's sysroot, 18.8 MB. CI caches it
  (`LLAMA_CACHE`) under the hash of `natives/llama/` and the Alpine pins, so a tag that moves
  neither skips the build.
- **tinyasr-pipe**: rustup's `rust-lld` and the musl target, no C toolchain; CI installs the phone's
  Rust version (`RUST_VERSION`). 29 s on the S26.
- **sherpa-onnx**: `wheel.sh` in Docker, about an hour, so CI caches the wheel under the hash of its
  `pins.env`, `build.sh` and `build-requirements.txt`; a pin move rebuilds it.
- **site**: `uv export` by hash, then `uv pip install --target --python-platform
  aarch64-unknown-linux-musl --only-binary :all:`, so wheels are picked for the phone, not the
  runner; PyPI's `sherpa-onnx` and `sherpa-onnx-core` are left out for our wheel. Scripts (`bin/`)
  go: their shebangs name the build host. Archived sorted, owned by root, modes 644 and 755, dated
  by the commit.
- **Missing toolchain**: each script exits 77 (no uv, no cargo or musl target, no musl g++ and no
  Docker); `release.sh` refuses uncommitted changes in the source it archives.

## Checked, and not yet

- Here, on the phone: both natives build; `release.sh` end to end with a stand-in sherpa wheel,
  twice, every asset byte-identical; the site's `pydantic_core` (`musllinux_1_1`) imports on the
  sysroot's Python; actionlint 1.7.12 passes the workflow.
- Only CI proves: Docker builds of llama-server and the wheel on the runner, the cache, `gh
  release`. After the first release, by hand: coderote's download on the emulator and the GigaAM
  probe ([CLAUDE.md](../CLAUDE.md)).
