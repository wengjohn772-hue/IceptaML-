#!/usr/bin/env bash
# Download the official UNSW-NB15 training/testing files from the authors' public SharePoint folder
# (linked from https://research.unsw.edu.au/projects/unsw-nb15-dataset) and verify SHA-256 hashes
# recorded in data/MANIFEST.json. Uses the anonymous guest link; no account needed.
# Add --full to also fetch the four full CSVs (2.5M records, ~590 MB) and the ground-truth table.
set -euo pipefail
cd "$(dirname "$0")/.."
DST=data/raw/unsw_nb15; mkdir -p "$DST"
SHARE="https://unsw-my.sharepoint.com/:f:/g/personal/z5025758_ad_unsw_edu_au/EnuQZZn3XuNBjgfcUu4DIVMBLCHyoLHqOswirpOQifr1ag?e=gKWkLS"
BASE="https://unsw-my.sharepoint.com/personal/z5025758_ad_unsw_edu_au"
DIR="/personal/z5025758_ad_unsw_edu_au/Documents/UNSW-NB15 dataset/CSV Files"
CJ=$(mktemp); trap 'rm -f "$CJ"' EXIT
curl -sSL -A "Mozilla/5.0" -c "$CJ" -o /dev/null "$SHARE"   # obtains the guest-access cookie
get() {  # $1 = path relative to "CSV Files"
  local enc; enc=$(python3 -c "import urllib.parse,sys;print(urllib.parse.quote(sys.argv[1]))" "$DIR/$1")
  echo "downloading $1"; curl -sS -A "Mozilla/5.0" -b "$CJ" -L --retry 3 -o "$DST/$(basename "$1")" "$BASE/_layouts/15/download.aspx?SourceUrl=$enc"
}
FILES=("Training and Testing Sets/UNSW_NB15_training-set.csv" "Training and Testing Sets/UNSW_NB15_testing-set.csv"
       "NUSW-NB15_features.csv" "UNSW-NB15_LIST_EVENTS.csv" "The UNSW-NB15 description.pdf")
[[ "${1:-}" == "--full" ]] && FILES+=("NUSW-NB15_GT.csv" "UNSW-NB15_1.csv" "UNSW-NB15_2.csv" "UNSW-NB15_3.csv" "UNSW-NB15_4.csv")
for f in "${FILES[@]}"; do get "$f"; done
python3 - "$DST" <<'PY'
import hashlib, json, sys, pathlib
dst = pathlib.Path(sys.argv[1]); man = json.loads(pathlib.Path("data/MANIFEST.json").read_text())["unsw_nb15"]["files"]
ok = True
for name, meta in man.items():
    p = dst / name
    if not p.exists():
        continue
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    print(("OK  " if h == meta["sha256"] else "BAD ") + name); ok &= h == meta["sha256"]
sys.exit(0 if ok else 1)
PY
