#!/bin/sh
# Code archive for Colab: git archive of HEAD plus CODE_VERSION (commit) and CODE_DATE (commit
# time, Unix seconds). The notebook loads the archive with the newest CODE_DATE.
# Usage: scripts/code_zip.sh [output folder, default data/upload/code]
set -eu
cd "$(git rev-parse --show-toplevel)"
if [ -n "$(git status --porcelain -- src configs sql notebooks benchmarks)" ]; then
    echo 'uncommitted changes in the archived folders; commit first' >&2
    exit 1
fi
commit=$(git rev-parse HEAD)
out=${1:-data/upload/code}
zip_path="$out/tr-en-defence-mt-$(git rev-parse --short=7 HEAD).zip"
mkdir -p "$out"
git archive --format=zip -o "$zip_path" HEAD
tmp=$(mktemp -d)
echo "$commit" > "$tmp/CODE_VERSION"
git log -1 --format=%ct HEAD > "$tmp/CODE_DATE"
(cd "$tmp" && zip -q "$OLDPWD/$zip_path" CODE_VERSION CODE_DATE)
rm -rf "$tmp"
shasum -a 256 "$zip_path"
