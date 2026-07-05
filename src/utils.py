import torch
import editdistance


def greedy_decode(logits, idx2char):
    pred_ids = logits.argmax(dim=-1).tolist()

    text = []
    prev = None

    for idx in pred_ids:
        if idx != prev and idx != 0:
            text.append(idx2char.get(idx, ""))
        prev = idx

    return "".join(text)


def cer(ref, hyp):
    if len(ref) == 0:
        return 1.0
    return editdistance.eval(ref, hyp) / len(ref)


def collate_fn(batch):

    waveforms = [x["waveform"] for x in batch]
    texts = [x["transcript"] for x in batch]

    lengths = torch.tensor(
        [len(w) for w in waveforms],
        dtype=torch.long
    )

    waveforms = torch.nn.utils.rnn.pad_sequence(
        waveforms,
        batch_first=True,
        padding_value=0.0
    )

    # attention mask
    attention_mask = torch.zeros_like(
        waveforms,
        dtype=torch.long
    )

    for i, l in enumerate(lengths):
        attention_mask[i, :l] = 1

    return waveforms, lengths, attention_mask, texts