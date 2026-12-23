# The phone: one server for the Mac and the S26

[design.md](design.md) has the Mac's shape. The phone (Galaxy S26 Ultra, coderote) runs the same
code; what differs is [`platforms/android.toml`](../platforms/android.toml) and packaging.

## Why one codebase

coderote's Kotlin `:local-server` and this proxy did the same job and drifted: two prefix cuts, two
registries, two fit checks. The drift shipped a bug: the fit asked Metal for a budget, got none off
macOS and never warned (2 slots x 128k of a 0.6B planned 18.47 GiB on a 14.7 GiB phone). Merging
into this codebase makes such a fix land once. Upstream's newer llama-server (router mode,
`--models-max`, `--sleep-idle-seconds`, experimental `--cache-disk`) covers load and unload but not
disk-parked slots, the fit, the registry or the API reshaping, and needs a newer pin than either
host runs: a candidate `prefix` or `engine` built-in later, measured against `probes/restore.py`.

- **Seams, not branches**: each difference is a seam with named built-ins picked by a config `use`
  table, or an instance from code ([code.md](code.md)). Platform is a config overlay, not a class:
  "the phone" is one TOML to diff against "the Mac". `--platform` defaults to `android` when
  `ANDROID_ROOT` is set, which reaches the server through coderote's process tree.
- **Conformance first**: [`conformance/`](../conformance/README.md) ran against both old servers
  before the merge, so the refactor had a net; `--target phone` runs it against this server there.

## Which Python

**The sysroot's own Alpine `python3`** (owner's call, 2026-12-21: "if it fires we fix, if not we are
good and no duplication"), with the site as locked musllinux aarch64 wheels on `PYTHONPATH`, the way
coderote's `scripts/build-mcp.sh` ships its MCP servers. One Python minor across the lab, held by
the root gate's `python-pin` job (`.python-version`, 3.14), so a wheel built for one app fits all.

| Option                              | Why not                                                                                                                                         |
|-------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------|
| python.org's Android build (bionic) | embedded only: `libpython3.14.so`, no executable, so a launcher in the NDK; no pydantic-core wheel for Android, so a Rust cross-build each bump |
| python-build-standalone, musl       | a second copy of what the sysroot has, for no gain                                                                                              |
| an app-owned copy of Alpine's       | isolates the server from an agent's `apk` changes, at the cost of shipping Python twice                                                         |

The cost: the server depends on the agent's sysroot, and sherpa-onnx has no musl wheel upstream,
hence [sherpa-musl.md](sherpa-musl.md). The Alpine binaries exec only through coderote's musl: their
`PT_INTERP` is `/lib/ld-musl-aarch64.so.1`, absent on Android, and coderote's loader rewrites that
on `execve`. So the tests' `sys.executable` children fail under a bare loader and pass inside the
app.

## llama-server

A static musl build (anketa's pin, KleidiAI, `+i8mm`, the SME patch), `GGML_OPENMP=OFF`, in
[`natives/llama/`](../natives/llama) since 2026-12-23 and shipped as a release asset
([releases.md](releases.md)); coderote passes it with `--server`:

- **OpenMP stays off** (owner, 2026-12-22). Static OpenMP links (`-DOpenMP_gomp_LIBRARY=
  /usr/lib/libgomp.a`, since FindOpenMP picks the `.so`; +260 KB, no `.so` to ship), but on the
  emulator it lost: prefill 145.6 against 130.1 t/s, decode 38.0 against 26.1 (2B Q4_K_M, 4 threads,
  2249-token prompt, three cold runs each); `OMP_PROC_BIND` changed nothing. vCPUs make that weak
  evidence for the S26: no measured reason to switch, not proof it is slower there.
- **Fit**: the budget is `meminfo`, 40 % of `MemTotal` (coderote's measured share). The `[fit]`
  margin is still the Mac's 3 GiB, which counts the OS twice on top of a share: the 2B warns at 4.3
  against 2.3 GiB on a 6 GB emulator. Open: a margin measured on the phone.

## Testing without the phone

An AVD shaped like the S26 (API 37, 1440x3120 at 560 dpi, 6 GB), coderote's debug APK, its smoke
receiver's `install`, `tools` and `exec` steps: the server runs in the app's process tree under its
seccomp filter, on its sysroot. Measured 2026-12-22 on an M1 Pro host:

| Check                                    | Result                                               |
|------------------------------------------|------------------------------------------------------|
| `pytest` on the sysroot's Python 3.14.11 | 173 passed                                           |
| `probes/restore.py`, 2B, 7.5k tokens     | 7538 of 7542 reused; turn 0.37 s against 70.4 s cold |
| conformance `--target phone`             | 17 passed, 5 skipped (4 Mac-only, 1 no token)        |

The M1 lacks i8mm, so coderote's llama-server dies on SIGILL there (exit -4, logged by the reap):
rates above come from a build for `armv8.2-a+dotprod+fp16`, the M1's speed, not the S26's.
