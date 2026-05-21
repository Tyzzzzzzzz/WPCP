import numpy as np
import os
from tqdm import tqdm
import argparse


def pad_sequences(sequences, maxlen, dtype=np.float32, padding="post", value=-1.0):
    if padding != "post":
        raise ValueError("Only post-padding is supported.")
    out = np.full((len(sequences), maxlen), value, dtype=dtype)
    for row_idx, seq in enumerate(sequences):
        arr = np.asarray(seq, dtype=dtype)
        length = min(arr.shape[0], maxlen)
        if length:
            out[row_idx, :length] = arr[:length]
    return out


# --- Main Preprocessing Function ---
def main():
    description = "Base class-folder dataset preprocessor."
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("-i", "--input", help="Path to the directory with raw, multi-line .npy files.", required=True)
    parser.add_argument("-o", "--output", help="Path to the output directory for the base dataset.", required=True)
    parser.add_argument("--max_len", type=int, default=1000, help="Maximum sequence length of the read-depth signal to pad to.")
    
    args = parser.parse_args()

    # --- Setup Output Directories ---
    DELETION_FOLDER = os.path.join(args.output, "deletion")
    DUPLICATION_FOLDER = os.path.join(args.output, "duplication")
    NOCALL_FOLDER = os.path.join(args.output, "nocall")

    os.makedirs(args.output, exist_ok=True)
    os.makedirs(DELETION_FOLDER, exist_ok=True)
    os.makedirs(DUPLICATION_FOLDER, exist_ok=True)
    os.makedirs(NOCALL_FOLDER, exist_ok=True)
    
    print(f"[*] Creating the base training dataset in: {args.output}")
    print(f"[*] Padding read-depth signals to max length: {args.max_len}")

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

            # --- 2. Pad the RAW read-depth signal ---
            # The value -1.0 is used for padding, as read depths are non-negative.
            padded_rds = pad_sequences(
                [rds_list], 
                maxlen=args.max_len, 
                dtype=np.float32, 
                padding='post', 
                value=-1.0
            )[0] # Get the first (and only) padded sequence
            
            # --- 3. Convert Chromosome string to integer ---
            if 'Y' in crs_str: crs_int = 23
            elif 'X' in crs_str: crs_int = 24
            else: crs_int = int(crs_str.replace('chr', ''))
            
            # --- 4. Append metadata in the exact original format ---
            # The final vector will be the padded signal followed by 5 metadata values.
            # Total length will be max_len + 5.
            metadata = np.array([0, 0, float(end), float(start), float(crs_int)], dtype=np.float32)
            final_data = np.concatenate([padded_rds, metadata])
            
            # --- 5. Add the required "channel" dimension for PyTorch ---
            # This changes the shape from (1005,) to (1, 1005)
            final_data_to_save = final_data[np.newaxis, :]

            # --- 6. Save to the correct labeled folder ---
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
