#!/usr/bin/env bash
# The release v<version>, built on this Mac and published with gh (docs/releases.md): the phone's
# assets by release.sh, LocalLLM.app by dist.sh --public, one SHA256SUMS, an annotated tag pushed
# with master, and the GitHub release with the CHANGELOG's `- v<version> ...` entry as its notes.
#   publish.sh VERSION            refuse unless every check passes, then build, tag, push, upload
#   publish.sh --dry-run VERSION  the checks as warnings and the build; no tag, push or upload
# The builds reuse .cache/release/ (release.sh's caches); assets land in .cache/release/v<version>.
set -euo pipefail
cd "$(dirname "$0")"
REPO=partwright/local-llm
ASSETS=(llama-server-aarch64-musl tinyasr-pipe-aarch64-musl site-cp314-musllinux-aarch64.tar.gz
    site-reading-cp314-musllinux-aarch64.tar.gz local-llm-src.tar.gz LocalLLM-macos-arm64.tar.gz)

dry=""
[ "${1:-}" = "--dry-run" ] && { dry=1; shift; }
version=${1:?usage: publish.sh [--dry-run] VERSION}
tag=v$version
for tool in gh git uv; do
    command -v "$tool" >/dev/null || { echo "publish: $tool not installed"; exit 77; }
done

problems=()
[ -z "$(git status --porcelain)" ] || problems+=("uncommitted or untracked files")
[ "$(git branch --show-current)" = master ] || problems+=("not on master")
pinned=$(awk -F'"' '/^version/ {print $2; exit}' pyproject.toml)
[ "$pinned" = "$version" ] || problems+=("pyproject.toml says $pinned")
git rev-parse -q --verify "refs/tags/$tag" >/dev/null && problems+=("tag $tag exists here")
remote=$(git ls-remote --tags origin "refs/tags/$tag") || { echo "publish: origin unreachable"; exit 77; }
[ -z "$remote" ] || problems+=("tag $tag exists on GitHub")
notes=$(awk -v tag="$tag" '
    index($0, "- " tag " ") == 1 { on = 1; print; next }
    on && /^  / { print; next }
    { on = 0 }' CHANGELOG.md)
[ -n "$notes" ] || problems+=("CHANGELOG.md has no '- $tag ...' entry for the notes")
[ -n "$dry" ] || gh auth status >/dev/null 2>&1 || problems+=("gh not logged in")
if [ ${#problems[@]} -gt 0 ]; then
    printf 'publish: %s\n' "${problems[@]}"
    [ -n "$dry" ] || exit 1
    echo "publish: dry run goes on; a real run stops here"
fi

out=$PWD/.cache/release/$tag
rm -rf "$out" && mkdir -p "$out"
start=$SECONDS
./release.sh "$out"
LAB_DIST=$out/mac ./dist.sh --public
# COPYFILE_DISABLE: no AppleDouble ._ files; tar keeps the dylibs' symlinks
COPYFILE_DISABLE=1 tar -C "$out/mac" -czf "$out/LocalLLM-macos-arm64.tar.gz" LocalLLM.app
rm -rf "$out/mac"
# One SHA256SUMS over all six, "<sha>  <name>" as coderote and ship.sh read it.
(cd "$out" && shasum -a 256 "${ASSETS[@]}" >SHA256SUMS)
echo "publish: built $tag in $(((SECONDS - start) / 60)) min $(((SECONDS - start) % 60)) s"
(cd "$out" && ls -l "${ASSETS[@]}" SHA256SUMS && cat SHA256SUMS)
if [ -n "$dry" ]; then
    echo "publish: dry run, no tag, push or release; notes would be:"
    echo "$notes"
    exit 0
fi

git tag -a "$tag" -m "local-llm $tag"
git push --atomic origin master "refs/tags/$tag"
printf '%s\n\nAssets checked by SHA256SUMS ([docs/releases.md](docs/releases.md)).\n' "$notes" \
    >"$out/notes.md"
(cd "$out" && gh release create "$tag" --repo "$REPO" --verify-tag --title "$tag" \
    --notes-file notes.md "${ASSETS[@]}" SHA256SUMS)
