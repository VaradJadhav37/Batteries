import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class OxfordDataset(Dataset):
    def __init__(self, data_dir, metadata_csv, seq_len=30):

        self.data_dir = data_dir
        self.metadata = pd.read_csv(metadata_csv)
        self.seq_len = seq_len

        # normalize RUL
        self.max_rul = self.metadata["RUL_steps"].max()

        self.indices = []

        # ---------------- BUILD SEQUENCE INDICES ----------------
        for cell_id, group in self.metadata.groupby("cell_id"):

            group = group.sort_values("sequence_idx")

            for i in range(seq_len - 1, len(group)):
                self.indices.append(group.index[i])

        print(f"? Total sequences: {len(self.indices)}")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):

        target_idx = self.indices[idx]
        row = self.metadata.iloc[target_idx]

        cell_id = row["cell_id"]
        seq_idx = row["sequence_idx"]

        # ---------------- GET SEQUENCE ----------------
        seq_rows = self.metadata[
            (self.metadata["cell_id"] == cell_id) &
            (self.metadata["sequence_idx"] > seq_idx - self.seq_len) &
            (self.metadata["sequence_idx"] <= seq_idx)
        ].sort_values("sequence_idx")

        imgs = []

        for _, r in seq_rows.iterrows():

            img_rel_path = r["img_path"]

            # ?? FIX WINDOWS PATHS
            img_rel_path = img_rel_path.replace("\\", "/")
            
            img_path = os.path.join(self.data_dir, img_rel_path)

            try:
                img = np.load(img_path)

                # safety: ensure correct shape (C,H,W)
                if img.ndim == 2:
                    img = np.expand_dims(img, axis=0)

                imgs.append(img)

            except Exception as e:
                print(f"?? Error loading {img_path}: {e}")

                # fallback: zero image
                imgs.append(np.zeros((2, 64, 64)))

        # stack ? (T, C, H, W)
        imgs = np.stack(imgs)

        # ---------------- TARGETS ----------------
        soh = row["SOH"]

        # normalize RUL
        rul = row["RUL_steps"] / self.max_rul
        raw_path = row["raw_path"].replace("\\", "/")
        # ---------------- RETURN ----------------
        return (
            torch.tensor(imgs, dtype=torch.float32),
            torch.tensor([soh], dtype=torch.float32),
            torch.tensor([rul], dtype=torch.float32),
            raw_path
        )