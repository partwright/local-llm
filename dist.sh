#!/usr/bin/env bash
# The build: LocalLLM.app holding Python, the locked dependencies, the proxy and a pinned
# llama-server, so a Mac needs nothing but Tailscale; and the docs. Built for arm64 macOS only.
#   dist.sh             a dev build, the owner's context rendered in by context.sh
#   dist.sh --public    the release's build (publish.sh, CI): the rules keep their placeholders
set -euo pipefail
public=""
case "${1:-}" in
  --public) public=1 ;;
  "") ;;
  *) echo "usage: dist.sh [--public]"; exit 2 ;;
esac
cd "$(dirname "$0")"
OUT="${LAB_DIST:-$(git rev-parse --show-toplevel)/dist/$(basename "$PWD")}"
mkdir -p "$OUT"

# The build every number in docs/README.md was measured on, and its macOS tarball's sha256:
# tools/llama-mac-bump.sh <build> moves both.
LLAMA_BUILD=b12977
LLAMA_SHA256=3eca6041c3a4e1a42c56136c34b88c55f5dc52028b8947f3e688548de1d7b1c9
# The lab gate keeps this file equal to the lab root's pin.
PYTHON=$(cat .python-version)
cache=$PWD/.cache/build

command -v uv >/dev/null || { echo "uv not installed"; exit 77; }
[ "$(uname -sm)" = "Darwin arm64" ] || { echo "builds on arm64 macOS only"; exit 77; }

app=$OUT/LocalLLM.app
res=$app/Contents/Resources
rm -rf "$app" "$OUT/docs"
mkdir -p "$app/Contents/MacOS" "$res/app/llama" "$cache"

# llama.cpp's own release: dylibs found through @loader_path, so it runs from any folder
tarball=$cache/llama-$LLAMA_BUILD-bin-macos-arm64.tar.gz
if [ ! -f "$tarball" ]; then
  curl -fsSL -o "$tarball.part" \
    "https://github.com/ggml-org/llama.cpp/releases/download/$LLAMA_BUILD/$(basename "$tarball")"
  mv "$tarball.part" "$tarball"
fi
# Checked on every build, cached or not: a release asset can be replaced under the same URL.
got=$(shasum -a 256 "$tarball" | cut -d' ' -f1)
[ "$got" = "$LLAMA_SHA256" ] ||
  { echo "llama.cpp $LLAMA_BUILD: tarball hashes to $got, dist.sh pins $LLAMA_SHA256"; exit 1; }
unpacked=$cache/llama-$LLAMA_BUILD
rm -rf "$unpacked" && mkdir -p "$unpacked"
tar -xzf "$tarball" -C "$unpacked" --strip-components 1
cp "$unpacked/llama-server" "$unpacked/LICENSE" "$res/app/llama/"
cp -P "$unpacked"/lib*.dylib "$res/app/llama/"

# uv's standalone CPython is relocatable; the GUI and test parts of the stdlib go
uv python install --quiet "$PYTHON"
base=$(dirname "$(dirname "$(realpath "$(UV_PYTHON_PREFERENCE=only-managed uv python find --no-project --system "$PYTHON")")")")
cp -R "$base" "$res/python"
stdlib=$(echo "$res"/python/lib/python3.*)
rm -rf "$stdlib"/{test,idlelib,tkinter,turtledemo,ensurepip} "$stdlib"/lib-dynload/_tkinter* \
  "$res"/python/lib/{libtcl,libtk}* "$res"/python/lib/{tcl,tk}* "$res/python/include" "$res/python/share"

uv export --quiet --frozen --no-dev --extra asr --extra reading --no-hashes --no-emit-project -o "$cache/requirements.txt"
uv pip install --quiet --python "$res/python/bin/python3" --target "$res/app/site" \
  -r "$cache/requirements.txt"
rsync -a --exclude __pycache__ local_llm "$res/app/"
# tinyasr's helper, which mac.toml's tinyasr recogniser runs as bin/tinyasr-pipe
tinyasr-pipe/build.sh
mkdir -p "$res/app/bin" && install -m 755 bin/tinyasr-pipe "$res/app/bin/"
cp config.toml "$res/app/"
cp -R platforms "$res/app/"
cp install.sh "$res/"
cp assets/LocalLLM.icns "$res/"  # drawn by tools/icon.py
# compiled here: the proxy must not write into its own bundle at runtime
"$res/python/bin/python3" -m compileall -q "$res/app" >/dev/null

version=$(awk -F'"' '/^version/ {print $2; exit}' pyproject.toml)
commit=$(git rev-parse --short HEAD)$(git diff --quiet HEAD -- . || echo "-dirty")
cat > "$app/Contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key><string>LocalLLM</string>
  <key>CFBundleDisplayName</key><string>LocalLLM</string>
  <key>CFBundleIdentifier</key><string>dev.partwright.local-llm</string>
  <key>CFBundleExecutable</key><string>local-llm</string>
  <key>CFBundleIconFile</key><string>LocalLLM</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>$version</string>
  <key>CFBundleVersion</key><string>$commit llama.cpp $LLAMA_BUILD</string>
  <key>LSUIElement</key><true/>
</dict>
</plist>
EOF
cat > "$app/Contents/MacOS/local-llm" <<'EOF'
#!/bin/sh
res=$(cd "$(dirname "$0")/../Resources" && pwd -P)
export PYTHONPATH="$res/app:$res/app/site" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
# exec keeps one pid, so launchd's KeepAlive and process-group kill still see the proxy
exec "$res/python/bin/python3" -m local_llm "$@"
EOF
chmod +x "$app/Contents/MacOS/local-llm"

# the owner's context lives in the lab's private config, so it is filled in last, never shipped
[ -n "$public" ] || ./context.sh "$app"

cp -R docs "$OUT/docs"
echo "local-llm: $(du -sh "$app" | cut -f1) LocalLLM.app ($commit, llama.cpp $LLAMA_BUILD) and docs/ in $OUT"
