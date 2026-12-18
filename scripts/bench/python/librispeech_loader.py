"""PyTorch twin of scripts/bench/workloads/librispeech-loader.rkt: EPOCHS
passes over LibriSpeech dev-clean, or its first SAMPLES utterances, in
utterance order and batches of BATCH, the last partial batch dropped. The
transcripts are read once up front, as librispeech-tree.rkt reads them; in
the workers each utterance is decoded from FLAC by torchaudio.load and
turned into 80 log-mel frames; the collate zero-pads the batch's frames to
the longest, and the batch is moved to the device (non_blocking from pinned
memory on CUDA) and logged as one step, the device settled first. The meta
records the first batch's shape, lengths and sum, for the test that checks
both sides build the same batches."""

import glob
import os
import sys

import torch
import torchaudio
import torchcodec.decoders  # noqa: F401  (loaded before the workers fork)
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

from cache_dirs import cache_dir
from common import StepLog, env_number, pick_device, steps_out

N_FFT = 400
HOP_LENGTH = 160
N_MELS = 80
EPS = 1e-6


def mel_filterbank(rate):
    return torchaudio.functional.melscale_fbanks(
        n_freqs=N_FFT // 2 + 1, f_min=0.0, f_max=rate / 2.0, n_mels=N_MELS,
        sample_rate=rate, norm=None, mel_scale="htk")


BANK_16K = mel_filterbank(16000)


def log_mel(x, rate):
    """torch/audio/functional.rkt's log-mel-spectrogram, spelled in torch."""
    window = torch.hann_window(N_FFT)
    frames = torch.view_as_real(
        torch.stft(x, n_fft=N_FFT, hop_length=HOP_LENGTH, window=window,
                   center=True, pad_mode="reflect", normalized=False,
                   onesided=True, return_complex=True))
    power = frames[..., 0] ** 2 + frames[..., 1] ** 2
    bank = BANK_16K if rate == 16000 else mel_filterbank(rate)
    return torch.log(bank.t() @ power + EPS)


class MelFrames(Dataset):
    def __init__(self, utterances):
        self.utterances = utterances

    def __len__(self):
        return len(self.utterances)

    def __getitem__(self, i):
        path, transcript = self.utterances[i]
        waveform, rate = torchaudio.load(path)
        return log_mel(waveform[0], rate), transcript


def padded(items):
    mels = [m for m, _ in items]
    x = pad_sequence([m.t() for m in mels], batch_first=True).transpose(1, 2).contiguous()
    return x, [m.shape[-1] for m in mels], [t for _, t in items]


def librispeech_root():
    return (os.environ.get("RKTORCH_LIBRISPEECH_ROOT")
            or os.path.join(cache_dir("RKTORCH_AUDIO_DIR", "audio"), "librispeech", "dev-clean"))


def chapter_utterances(trans):
    chapter = os.path.dirname(trans)
    with open(trans) as f:
        entries = [line.strip().split(" ", 1) for line in f if line.strip()]
    return [(uid, (os.path.join(chapter, f"{uid}.flac"), text.strip()))
            for uid, text in entries]


def utterances(root, samples):
    split = os.path.join(root, "LibriSpeech", "dev-clean")
    if not os.path.isdir(split):
        audio = os.path.normpath(os.path.join(root, "..", ".."))
        sys.exit(f"librispeech-tree: no LibriSpeech dev-clean at {split}: fetch it with "
                 f"RKTORCH_AUDIO_DIR={audio} racket -l racket/base -l torch/audio/librispeech "
                 "-e '(librispeech-root \"dev-clean\")', which extracts it to "
                 f"{os.path.join(audio, 'librispeech', 'dev-clean')}, or set "
                 "RKTORCH_LIBRISPEECH_ROOT to a directory holding LibriSpeech/dev-clean")
    pairs = sorted(pair for trans in glob.glob(os.path.join(split, "*", "*", "*.trans.txt"))
                   for pair in chapter_utterances(trans))
    return [utterance for _uid, utterance in pairs][:samples]


def main():
    out = steps_out()
    epochs = env_number("EPOCHS", 2)
    workers = env_number("WORKERS", 0)
    batch = env_number("BATCH", 16)
    samples = env_number("SAMPLES", None)
    device = pick_device()
    log = StepLog(out, device)
    ds = MelFrames(utterances(librispeech_root(), samples))
    pin = device.type == "cuda"
    loader = DataLoader(ds, batch_size=batch, shuffle=False, num_workers=workers,
                        collate_fn=padded, pin_memory=pin, drop_last=True)
    log.note(pin_memory=pin, utterances=len(ds))
    for epoch in range(epochs):
        for xb, lengths, _transcripts in loader:
            x = xb.to(device, non_blocking=pin)
            if epoch == 0 and "first_batch" not in log.extra:
                log.note(first_batch={"shape": list(xb.shape), "lengths": lengths,
                                      "sum": float(xb.double().sum())})
            log.step()
            del x
    log.finish()


if __name__ == "__main__":
    main()
