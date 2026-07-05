import os
import torch
import soundfile as sf
from torch.utils.data import Dataset


class LibriSpeechDataset(Dataset):
    def __init__(self, root):
        self.items = []

        root = os.path.abspath(root)
        print(f"[SCAN] {root}")

        for dirpath, _, filenames in os.walk(root):
            txt_map = {}

            for f in filenames:
                if f.endswith(".trans.txt"):
                    txt_path = os.path.join(dirpath, f)

                    with open(txt_path, "r", encoding="utf-8") as fp:
                        for line in fp:
                            parts = line.strip().split(" ", 1)
                            if len(parts) == 2:
                                utt_id, text = parts
                                txt_map[utt_id] = text.lower()

            for f in filenames:
                if not f.endswith(".flac"):
                    continue

                utt_id = f.replace(".flac", "")
                if utt_id not in txt_map:
                    continue

                self.items.append({
                    "path": os.path.join(dirpath, f),
                    "transcript": txt_map[utt_id]
                })

        print(f"[DATASET READY] {len(self.items)} samples")

        # vocab
        all_text = " ".join([x["transcript"] for x in self.items])
        chars = sorted(list(set(all_text)))

        self.blank = 0
        self.char2idx = {c: i + 1 for i, c in enumerate(chars)}
        self.idx2char = {i + 1: c for i, c in enumerate(chars)}

        self.vocab_size = len(chars) + 1

    def __len__(self):
        return len(self.items)

    def text_to_ids(self, text):
        return [self.char2idx[c] for c in text if c in self.char2idx]

    def __getitem__(self, idx):
        item = self.items[idx]

        waveform, sr = sf.read(item["path"])

        if waveform.ndim == 2:
            waveform = waveform.mean(axis=1)

        waveform = torch.tensor(waveform, dtype=torch.float32)

        return {
            "waveform": waveform,
            "transcript": item["transcript"]
        }