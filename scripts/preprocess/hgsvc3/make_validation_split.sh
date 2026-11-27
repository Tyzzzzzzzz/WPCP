#!/usr/bin/env bash
# Build the HGSVC3 20/5 validation split (stability experiment) from the GRCh38 training arrays.
# Environment: wpcp. See docs/reproduction.md ("Stability experiment (validation split)").
#
#   RAW_DIR        training arrays (default $WPCP_DATA_ROOT/finetune/hgsvc3_grch38/raw_labeled_npy)
#   TRAIN_LIST     20 donors (default configs/hgsvc3_train20_samples.txt)
#   VAL_LIST       5 donors  (default configs/hgsvc3_val5_samples.txt)
#   FINETUNE_LIST  the 25 training donors (default $WPCP_DATA_ROOT/reference/hgsvc3/split_finetune_samples.txt)
#   TEST_LIST      the 7 test donors (default $WPCP_DATA_ROOT/reference/hgsvc3/split_test_samples.txt)
#   TRAIN_OUT      default $WPCP_DATA_ROOT/finetune/hgsvc3_grch38_train20/raw_labeled_npy
#   VAL_OUT        default $WPCP_DATA_ROOT/val/hgsvc3_grch38_val5/raw_labeled_npy
#   COUNTS_CSV     default $WPCP_DATA_ROOT/val/hgsvc3_grch38_val5/split_label_counts.csv
#   FORCE=1        replace existing split folders
#
# Stops if the lists overlap, do not add up to the 25 training donors, share a donor with the test list,
# or a donor has no array; stops if DEL or DUP is 0 on either side; warns if validation DUP < 150.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"

: "${WPCP_DATA_ROOT:?Set WPCP_DATA_ROOT}"
PYTHON="${PYTHON:-python}"
RAW_DIR="${RAW_DIR:-$WPCP_DATA_ROOT/finetune/hgsvc3_grch38/raw_labeled_npy}"
TRAIN_LIST="${TRAIN_LIST:-$REPO_ROOT/configs/hgsvc3_train20_samples.txt}"
VAL_LIST="${VAL_LIST:-$REPO_ROOT/configs/hgsvc3_val5_samples.txt}"
FINETUNE_LIST="${FINETUNE_LIST:-$WPCP_DATA_ROOT/reference/hgsvc3/split_finetune_samples.txt}"
TEST_LIST="${TEST_LIST:-$WPCP_DATA_ROOT/reference/hgsvc3/split_test_samples.txt}"
TRAIN_OUT="${TRAIN_OUT:-$WPCP_DATA_ROOT/finetune/hgsvc3_grch38_train20/raw_labeled_npy}"
VAL_OUT="${VAL_OUT:-$WPCP_DATA_ROOT/val/hgsvc3_grch38_val5/raw_labeled_npy}"
COUNTS_CSV="${COUNTS_CSV:-$WPCP_DATA_ROOT/val/hgsvc3_grch38_val5/split_label_counts.csv}"
FORCE="${FORCE:-0}"

echo "RAW_DIR:   $RAW_DIR"
echo "TRAIN_LIST: $TRAIN_LIST"
echo "VAL_LIST:   $VAL_LIST"

# 1. checks
"$PYTHON" - "$TRAIN_LIST" "$VAL_LIST" "$FINETUNE_LIST" "$TEST_LIST" "$RAW_DIR" <<'PY'
import sys
from pathlib import Path

def read(path):
    items = [l.split("#", 1)[0].strip() for l in Path(path).read_text().splitlines()]
    items = [i for i in items if i]
    if len(items) != len(set(items)):
        sys.exit(f"Duplicate donor IDs in {path}")
    return items

train, val, finetune, test = (read(p) for p in sys.argv[1:5])
raw_dir = Path(sys.argv[5])
errors = []
if set(train) & set(val):
    errors.append(f"train and validation lists overlap: {sorted(set(train) & set(val))}")
if set(train) | set(val) != set(finetune):
    errors.append(f"train + validation != training donors: missing {sorted(set(finetune) - set(train) - set(val))}, "
                  f"extra {sorted((set(train) | set(val)) - set(finetune))}")
if (set(train) | set(val)) & set(test):
    errors.append(f"donors also in the test list: {sorted((set(train) | set(val)) & set(test))}")
missing = [s for s in train + val if not (raw_dir / f"{s}_labeled_data.npy").is_file()]
if missing:
    errors.append(f"no array in {raw_dir} for: {missing}")
if errors:
    sys.exit("Validation split check failed:\n  " + "\n  ".join(errors))
print(f"Lists OK: {len(train)} train + {len(val)} validation = {len(finetune)} training donors; none in the test list.")
PY

# 2. folders
force_args=()
if [[ "$FORCE" == "1" ]]; then force_args=(--force); fi
"$PYTHON" "$REPO_ROOT/scripts/preprocess/make_split_folders.py" --raw_dir "$RAW_DIR" --samples "$TRAIN_LIST" \
  --out_dir "$TRAIN_OUT" --mode symlink ${force_args[@]+"${force_args[@]}"}
"$PYTHON" "$REPO_ROOT/scripts/preprocess/make_split_folders.py" --raw_dir "$RAW_DIR" --samples "$VAL_LIST" \
  --out_dir "$VAL_OUT" --mode symlink ${force_args[@]+"${force_args[@]}"}

# 3. label counts (column 5 of the arrays)
"$PYTHON" - "$TRAIN_OUT" "$VAL_OUT" "$COUNTS_CSV" <<'PY'
import csv, sys
from collections import Counter
from pathlib import Path
import numpy as np

sides = {"train20": Path(sys.argv[1]), "val5": Path(sys.argv[2])}
out = Path(sys.argv[3])
rows, totals = [], {}
for side, folder in sides.items():
    total = Counter()
    for path in sorted(folder.glob("*_labeled_data.npy")):
        labels = Counter(str(r[5]) for r in np.load(path, allow_pickle=True))
        sample = path.name.replace("_labeled_data.npy", "")
        rows.append([side, sample, labels["<DEL>"], labels["<DUP>"], labels["<NO-CALL>"], sum(labels.values())])
        total.update(labels)
    rows.append([side, "TOTAL", total["<DEL>"], total["<DUP>"], total["<NO-CALL>"], sum(total.values())])
    totals[side] = total
out.parent.mkdir(parents=True, exist_ok=True)
with out.open("w", newline="") as handle:
    writer = csv.writer(handle)
    writer.writerow(["side", "sample", "n_del", "n_dup", "n_nocall", "n_rows"])
    writer.writerows(rows)
for side, total in totals.items():
    print(f"{side}: DEL {total['<DEL>']}  DUP {total['<DUP>']}  NO-CALL {total['<NO-CALL>']}")
print(f"Wrote {out}")
bad = [f"{side} {lab}" for side, total in totals.items() for lab in ("<DEL>", "<DUP>") if total[lab] == 0]
if bad:
    sys.exit(f"No positives for: {', '.join(bad)}")
if totals["val5"]["<DUP>"] < 150:
    print(f"WARNING: validation DUP = {totals['val5']['<DUP>']} < 150; DUP metrics on the validation split will be noisy.")
PY
