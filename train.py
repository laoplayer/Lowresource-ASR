import random
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.amp import autocast, GradScaler
from transformers import get_cosine_schedule_with_warmup
from jiwer import wer

from src.dataset import LibriSpeechDataset
from src.model import HubertCTC
from src.utils import collate_fn, greedy_decode, cer


def main():

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)

    dataset = LibriSpeechDataset("data/LibriSpeech/train-clean-100")
    print("Dataset size:", len(dataset))

    loader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        collate_fn=collate_fn,
    )


    model = HubertCTC(
        vocab_size=dataset.vocab_size,
        layer=6,
        freeze=False,
    ).to(device)

    optimizer = torch.optim.AdamW([
        {"params": model.hubert.parameters(), "lr": 2e-5},
        {"params": model.classifier.parameters(), "lr": 5e-4},
    ], weight_decay=0.01)

    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=500,
        num_training_steps=len(loader) * 5,
    )

    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    scaler = GradScaler(device="cuda", enabled=torch.cuda.is_available())

    os.makedirs("checkpoints", exist_ok=True)

    global_step = 0
    epochs = 1

    save_dir = "checkpoints/hubert_layer_6"
    os.makedirs(save_dir, exist_ok=True)

    for epoch in range(epochs):
        model.train()
        running = 0.0

        for waveforms, lengths, attention_mask, texts in loader:

            waveforms = waveforms.to(device)

            waveforms = waveforms - waveforms.mean(dim=1, keepdim=True)
            waveforms = waveforms / (waveforms.std(dim=1, keepdim=True) + 1e-5)

            targets = []
            target_lengths = []

            for t in texts:
                ids = dataset.text_to_ids(t)
                targets.extend(ids)
                target_lengths.append(len(ids))

            targets = torch.tensor(targets, dtype=torch.long, device=device)
            target_lengths = torch.tensor(target_lengths, dtype=torch.long, device=device)

            optimizer.zero_grad(set_to_none=True)

            with autocast(device_type="cuda", enabled=torch.cuda.is_available()):

                log_probs = model(waveforms)

                input_lengths = model.get_output_lengths(
                    torch.full(
                        (waveforms.size(0),),
                        waveforms.size(1),
                        dtype=torch.long
                    )
                ).to(device)

                loss = criterion(
                    log_probs.transpose(0, 1),
                    targets,
                    input_lengths,
                    target_lengths
                )

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            running += loss.item()

            if global_step % 20 == 0:
                print(f"Step {global_step} Loss {loss.item():.4f}")

            if global_step % 500 == 0:
                model.eval()
                with torch.no_grad():

                    idx = random.randint(0, len(dataset) - 1)
                    s = dataset[idx]

                    wav = s["waveform"].unsqueeze(0).to(device)
                    wav = (wav - wav.mean()) / (wav.std() + 1e-5)

                    pred = greedy_decode(model(wav)[0], dataset.idx2char)

                    print("\nREF:", s["transcript"])
                    print("PRED:", pred)
                    print("WER:", wer(s["transcript"], pred))
                    print("CER:", cer(s["transcript"], pred), "\n")

                model.train()

            global_step += 1

        print(f"Epoch {epoch+1} Avg Loss {running/len(loader):.4f}")

        torch.save(
            model.state_dict(),
            f"{save_dir}/epoch_{epoch+1}.pt"
        )


if __name__ == "__main__":
    main()