#!/usr/bin/env bash
# The eval gate on a clean checkout of the pinned Kaavali commit (`make eval-gate`).
#
# Kaavali is an editable path dependency, so ../04-kaavali's working tree may be mid-edit. This
# script never scores with it: it clones the commit pinned in the thresholds file into a
# temporary folder and puts that copy first on the import path. The clone shares
# ../04-kaavali's git objects read-only, writes nothing there, and is removed on exit.
#
#   evals/gate.sh [--report FILE]            # the committed thresholds
#   THRESHOLDS=other.yaml evals/gate.sh      # another thresholds file, with its own pin
set -euo pipefail
cd "$(dirname "$0")/.."

thresholds="${THRESHOLDS:-evals/thresholds.yaml}"
kaavali="${KAAVALI_REPO:-../04-kaavali}"
pin=$(sed -n 's/^kaavali_commit: *//p' "$thresholds")
if [[ ! $pin =~ ^[0-9a-f]{40}$ ]]; then
  echo "$thresholds: kaavali_commit must be a full 40-character commit sha, got '$pin'" >&2
  exit 2
fi

tmp=$(mktemp -d "${TMPDIR:-/tmp}/arl-kaavali.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
git clone --quiet --shared --no-checkout "$kaavali" "$tmp/04-kaavali"
if ! git -C "$tmp/04-kaavali" checkout --quiet --detach "$pin" 2>/dev/null; then
  echo "commit $pin (kaavali_commit in $thresholds) is not in $kaavali" >&2
  exit 2
fi
echo "eval gate: Kaavali ${pin:0:7}, a clean clone of $kaavali"
PYTHONPATH="$tmp/04-kaavali/src${PYTHONPATH:+:$PYTHONPATH}" \
  uv run arl eval-gate --thresholds "$thresholds" "$@"
