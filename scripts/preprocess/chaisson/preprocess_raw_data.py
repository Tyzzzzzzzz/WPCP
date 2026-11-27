"""Build ECOLE-format class folders (front-padded) from Chaisson raw labeled arrays, for ECOLE fine-tuning.

Each kept exon is saved as the (1, 1005) ECOLE input built by ``build_ecole_input``
(src/baselines/ecole/ecole_inputs.py), front-padded with -1 exactly as ECOLE's prediction input:
[ -1 ... -1 | depth (<= 1000 values) | 0, 0, end, start, chr_int ].
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
from tqdm import tqdm

# numpy-only ECOLE input builder, found relative to this file (no torch needed).
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src" / "baselines" / "ecole"))
from ecole_inputs import EXON_SIZE, build_ecole_input  # noqa: E402


# --- Main Preprocessing Function ---
def main():
    description = "Base class-folder dataset preprocessor."
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("-i", "--input", help="Path to the directory with raw, multi-line .npy files.", required=True)
    parser.add_argument("-o", "--output", help="Path to the output directory for the base dataset.", required=True)
    parser.add_argument("--max_len", type=int, default=EXON_SIZE, help="Longest read-depth signal kept (at most 1000, ECOLE's input size).")

    args = parser.parse_args()
    if args.max_len > EXON_SIZE:
        raise SystemExit(f"--max_len {args.max_len} > {EXON_SIZE}: ECOLE's input holds at most {EXON_SIZE} depth values")

    # --- Setup Output Directories ---
    DELETION_FOLDER = os.path.join(args.output, "deletion")
    DUPLICATION_FOLDER = os.path.join(args.output, "duplication")
    NOCALL_FOLDER = os.path.join(args.output, "nocall")

    os.makedirs(args.output, exist_ok=True)
    os.makedirs(DELETION_FOLDER, exist_ok=True)
    os.makedirs(DUPLICATION_FOLDER, exist_ok=True)
    os.makedirs(NOCALL_FOLDER, exist_ok=True)
    
    print(f"[*] Creating the base training dataset in: {args.output}")
    print(f"[*] ECOLE input layout: front-padded (1, 1005); depth longer than {args.max_len} skipped")

    sample_files = [f for f in os.listdir(args.input) if f.endswith('_labeled_data.npy')]
    all_samples_names = sorted(list(set([f.split("_labeled_data.npy")[0] for f in sample_files])))

    for item in tqdm(all_samples_names, desc="Processing Samples"):
        try:
            raw_data = np.load(os.path.join(args.input, f"{item}_labeled_data.npy"), allow_pickle=True)
        except Exception as e:
            print(f"\n[!] Error loading file for sample {item}: {e}. Skipping.")
            continue

        for i, row in enumerate(raw_data):
            _, crs_str, start, end, rds_list, label = row

            # --- 1. Filter out empty or overly long signals BEFORE padding ---
            if not isinstance(rds_list, (list, np.ndarray)) or len(rds_list) == 0 or len(rds_list) > args.max_len:
                continue

            # --- 2. Build the ECOLE input exactly as at prediction time (front padding) ---
            final_data_to_save = build_ecole_input(rds_list, crs_str, start, end)

            # --- 3. Save to the correct labeled folder ---
            if label == '<NO-CALL>':
                save_path = os.path.join(NOCALL_FOLDER, f"{item}_datapoint_{i}.npy")
            elif label == '<DUP>':
                save_path = os.path.join(DUPLICATION_FOLDER, f"{item}_datapoint_{i}.npy")
            elif label == '<DEL>':
                save_path = os.path.join(DELETION_FOLDER, f"{item}_datapoint_{i}.npy")
            else:
                continue # Skip any unexpected labels

            np.save(save_path, final_data_to_save)

    print("\n[*] Base dataset creation complete.")

if __name__ == "__main__":
    main()
