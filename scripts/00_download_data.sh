#!/usr/bin/env bash
# Download UIT-ViSD4SA at the pinned commit and verify SHA-256 prefixes (spec §3.1).
set -euo pipefail

REPO_URL="https://github.com/kimkim00/UIT-ViSD4SA.git"
COMMIT="0a503883101dd6ead3c55a4c4a3e382d35981c6a"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/data/raw"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

git clone --quiet "$REPO_URL" "$TMP/repo"
git -C "$TMP/repo" checkout --quiet "$COMMIT"
mkdir -p "$OUT"

sha256() {
  if command -v sha256sum >/dev/null; then sha256sum "$1" | cut -c1-16
  else shasum -a 256 "$1" | cut -c1-16; fi
}

status=0
for pair in train:5c958ea9fea7ce20 dev:b6c423509120eaa3 test:81a4620c9551e699; do
  split="${pair%%:*}"; expected="${pair##*:}"
  cp "$TMP/repo/data/$split.jsonl" "$OUT/$split.jsonl"
  actual="$(sha256 "$OUT/$split.jsonl")"
  if [[ "$actual" == "$expected" ]]; then
    echo "OK   $split.jsonl ($actual)"
  else
    echo "FAIL $split.jsonl: expected $expected, got $actual" >&2
    status=1
  fi
done
exit $status
