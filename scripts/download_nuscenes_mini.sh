#!/usr/bin/env bash
# Download and unpack nuScenes v1.0-mini (about 4 GB).
#   NUSCENES_MINI_URL='https://...' scripts/download_nuscenes_mini.sh [target dir]
# The link comes from your own nuScenes account, after you accept the terms of use.
# Without it, this prints the manual steps and exits with an error.
set -euo pipefail

target="${1:-data/nuscenes}"
url="${NUSCENES_MINI_URL:-}"

if [[ -z "$url" ]]; then
  cat >&2 <<EOF
nuScenes needs a free account, and its terms allow non-commercial use only.

  1. Register or log in, and accept the terms: https://www.nuscenes.org/nuscenes#download
  2. Under "Full dataset (v1.0)", choose "Mini" and either
     a. copy the link and run:
          NUSCENES_MINI_URL='<link>' $0 $target
     b. or download v1.0-mini.tgz in the browser and run:
          mkdir -p $target && tar -xzf v1.0-mini.tgz -C $target
EOF
  exit 1
fi

if [[ "$url" != https://* ]]; then
  echo "NUSCENES_MINI_URL must start with https://" >&2
  exit 1
fi

archive="${target%/}.v1.0-mini.tgz"
mkdir -p "$(dirname "$archive")"
curl --fail --location --proto '=https' --retry 5 --continue-at - --output "$archive" -- "$url"
mkdir -p "$target"
tar -xzf "$archive" -C "$target"
rm -- "$archive"
echo "nuScenes-mini is ready in $target"
