#!/usr/bin/env bash
# Download and extract the T2Dv2 gold standard (Web Data Commons) into data/t2dv2/raw.
# Correspondences are Apache 2.0; see http://webdatacommons.org/webtables/goldstandardV2.html
set -euo pipefail

URL="http://webdatacommons.org/webtables/extended_instance_goldstandard.tar.gz"
SHA256="9c669627e507e21ff8c239c2ad9810ef2ebca7d3b62cb8d86e214860fed29048"
DEST="data/t2dv2"
ARCHIVE="$DEST/extended_instance_goldstandard.tar.gz"

mkdir -p "$DEST/raw"
if [ ! -f "$ARCHIVE" ]; then
  curl -fsSL --max-time 300 -o "$ARCHIVE" "$URL"
fi
echo "$SHA256  $ARCHIVE" | shasum -a 256 -c -
tar -xzf "$ARCHIVE" -C "$DEST/raw"
echo "T2Dv2 ready in $DEST/raw"
