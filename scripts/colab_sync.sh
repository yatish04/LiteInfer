#!/usr/bin/env bash
# Pushes your working copy -- uncommitted changes and new files included -- to
# a scratch branch that notebooks/colab.ipynb pulls. Your branch, index and
# history are left untouched.
#
#   scripts/colab_sync.sh              # force-pushes to origin/colab-wip
#   scripts/colab_sync.sh my-scratch   # or to another scratch branch
#
# Then in Colab: re-run "Get the code" and "Iterate".
#
# How: copies the index to a temporary file, adds every file to that copy
# (.gitignore still applies), writes a throwaway commit on top of HEAD, and
# force-pushes it. The repo is public: anything pushed is visible to everyone.
set -euo pipefail

die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

branch="${1:-colab-wip}"
remote="${COLAB_SYNC_REMOTE:-origin}"

cd "$(git rev-parse --show-toplevel)"
current="$(git rev-parse --abbrev-ref HEAD)"

# This force-pushes, so never aim it at a real branch.
case "${branch}" in
  main | master) die "refusing to force-push to '${branch}'." ;;
esac
[[ "${branch}" != "${current}" ]] || die "refusing to force-push over the branch you are on ('${current}')."

tmp_index="$(mktemp)"
trap 'rm -f "${tmp_index}"' EXIT
cp "$(git rev-parse --git-path index)" "${tmp_index}"
GIT_INDEX_FILE="${tmp_index}" git add -A
tree="$(GIT_INDEX_FILE="${tmp_index}" git write-tree)"
base="$(git rev-parse --short HEAD)"
commit="$(git commit-tree "${tree}" -p HEAD -m "colab sync: ${current} @ ${base} + working tree")"

git push --force --quiet "${remote}" "${commit}:refs/heads/${branch}"

changes="$(git diff --shortstat HEAD "${commit}")"
changes="${changes# }"
echo "Pushed ${current} @ ${base} + ${changes:-no local changes} -> ${remote}/${branch}"
echo "In Colab: BRANCH = \"${branch}\", then re-run \"Get the code\" and \"Iterate\"."
