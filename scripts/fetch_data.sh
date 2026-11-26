#!/usr/bin/env bash
# Download and verify the corrected CIC-IDS2017 dataset (Engelen et al., 2021).
set -euo pipefail
cd "$(dirname "$0")/.."
DIR=data/raw/cicids2017_corrected
URL=https://intrusion-detection.distrinet-research.be/WTMC2021/Dataset/dataset.zip
SHA=4d535da19795d85376ae1397d161329e3b06fc47d9a5a68cd9be2cd7ecee0f2a
mkdir -p "$DIR"
[ -f "$DIR/dataset.zip" ] || curl -fSL --retry 3 -o "$DIR/dataset.zip" "$URL"
echo "$SHA  $DIR/dataset.zip" | sha256sum -c -
unzip -oq "$DIR/dataset.zip" -d "$DIR"
echo "OK. Per-CSV hashes are recorded in data/MANIFEST.json"
