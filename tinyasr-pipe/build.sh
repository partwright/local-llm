#!/usr/bin/env bash
# Builds tinyasr-pipe, the helper the `pipe` recogniser runs (docs/speech.md).
#   build.sh                  this Mac's binary into bin/tinyasr-pipe, which mac.toml names
#   build.sh --phone OUT      a static aarch64 musl executable at OUT (coderote: jniLibs' libtinyasr.so)
# The phone build links with rustup's rust-lld and the musl target's own crt, so no C toolchain,
# and no dependency may have a build script: on the phone a static one cannot start the dynamic
# rustc. A changed source or script rebuilds; --force always does. 77 without cargo or the target.
set -euo pipefail

MUSL=aarch64-unknown-linux-musl
sha256() { if command -v sha256sum >/dev/null; then sha256sum "$@"; else shasum -a 256 "$@"; fi; }
command -v cargo >/dev/null || { echo "tinyasr-pipe: no cargo"; exit 77; }

here=$(cd "$(dirname "$0")" && pwd -P)
target="" out=$here/../bin/tinyasr-pipe force=""
while [ $# -gt 0 ]; do
  case "$1" in
    --phone) target=$MUSL; mkdir -p "$(dirname "$2")"; out=$(cd "$(dirname "$2")" && pwd -P)/$(basename "$2"); shift ;;
    --force) force=1 ;;
    *) echo "usage: build.sh [--phone OUT] [--force]"; exit 2 ;;
  esac
  shift
done

cd "$here"
hash=$(cat Cargo.toml Cargo.lock src/*.rs vendor/tinyasr/Cargo.toml vendor/tinyasr/src/*.rs build.sh | sha256 | cut -c1-12)
stamp="$out.$hash"
[ -f "$out" ] && [ -f "$stamp" ] && [ -z "$force" ] && exit 0

flags=() built=target/release/tinyasr-pipe
if [ -n "$target" ]; then
  host=$(rustc -vV | sed -n 's/^host: //p')
  if [ "$host" != "$target" ]; then
    rustup target list --installed 2>/dev/null | grep -qx "$target" \
      || { echo "tinyasr-pipe: no $target target: rustup target add $target"; exit 77; }
  fi
  flags=(--target "$target")
  built=target/$target/release/tinyasr-pipe
  export RUSTFLAGS="-C linker=rust-lld -C linker-flavor=ld.lld -C target-feature=+crt-static"
fi
cargo build --quiet --release --locked ${flags[@]+"${flags[@]}"}
mkdir -p "$(dirname "$out")"
rm -f "$out".*
install -m 755 "$built" "$out"
touch "$stamp"
