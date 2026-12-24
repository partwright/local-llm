#!/usr/bin/env bash
# The release v<version> (docs/releases.md): checks, then an annotated tag pushed with master in one
# atomic push; the tag runs release.yml, which builds all six assets and publishes the GitHub
# release with the CHANGELOG's `- v<version> ...` entry as its notes. Needs only git.
#   publish.sh VERSION             refuse unless every check passes, then tag and push
#   publish.sh --dry-run VERSION   the checks only
#   publish.sh --notes vVERSION    print the CHANGELOG entry (release.yml's notes)
set -euo pipefail
cd "$(dirname "$0")"

notes() {
    awk -v tag="$1" '
        index($0, "- " tag " ") == 1 { on = 1; print; next }
        on && /^  / { print; next }
        { on = 0 }' CHANGELOG.md
}

if [ "${1:-}" = "--notes" ]; then
    notes "${2:?usage: publish.sh --notes vVERSION}"
    exit 0
fi
dry=""
[ "${1:-}" = "--dry-run" ] && { dry=1; shift; }
version=${1:?usage: publish.sh [--dry-run] VERSION}
tag=v$version

problems=()
[ -z "$(git status --porcelain)" ] || problems+=("uncommitted or untracked files")
[ "$(git branch --show-current)" = master ] || problems+=("not on master")
pinned=$(awk -F'"' '/^version/ {print $2; exit}' pyproject.toml)
[ "$pinned" = "$version" ] || problems+=("pyproject.toml says $pinned")
git rev-parse -q --verify "refs/tags/$tag" >/dev/null && problems+=("tag $tag exists here")
remote=$(git ls-remote --tags origin "refs/tags/$tag") || { echo "publish: origin unreachable"; exit 77; }
[ -z "$remote" ] || problems+=("tag $tag exists on GitHub")
[ -n "$(notes "$tag")" ] || problems+=("CHANGELOG.md has no '- $tag ...' entry for the notes")
if [ ${#problems[@]} -gt 0 ]; then
    printf 'publish: %s\n' "${problems[@]}"
    exit 1
fi
if [ -n "$dry" ]; then
    echo "publish: checks pass; notes would be:"
    notes "$tag"
    exit 0
fi
git tag -a "$tag" -m "local-llm $tag"
git push --atomic origin master "refs/tags/$tag"
echo "publish: pushed $tag; release.yml builds and publishes it"
