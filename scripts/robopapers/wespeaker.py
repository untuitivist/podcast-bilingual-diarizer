"""Kaldi 80-dim Mel-Fbank and WeSpeaker ResNet293-LM ONNX GPU speaker embeddings."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download

SAMPLE_RATE = 16000
FRAME_LEN = 400   # 25 ms @ 16 kHz
FRAME_HOP = 160   # 10 ms @ 16 kHz
N_FFT = 512
NUM_MELS = 80
LOW_FREQ = 20.0
HIGH_FREQ = 8000.0
KALDI_EPS = 1.1920929e-7


def _kaldi_mel_Fn(freq: np.ndarray | float) -> np.ndarray | float:
    return 1127.0 * np.log(1.0 + np.asarray(freq, dtype=np.float64) / 700.0)


def _kaldi_inv_mel_Fn(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (np.exp(mel / 1127.0) - 1.0)


def build_kaldi_mel_banks() -> np.ndarray:
    """Exact Kaldi 80-bin triangular Mel filterbank (20..8000 Hz, N_FFT=512)."""
    num_fft_bins = N_FFT // 2
    fft_bin_width = SAMPLE_RATE / N_FFT
    mel_low = float(_kaldi_mel_Fn(LOW_FREQ))
    mel_high = float(_kaldi_mel_Fn(HIGH_FREQ))
    mel_delta = (mel_high - mel_low) / (NUM_MELS + 1)

    bins = np.arange(NUM_MELS, dtype=np.float64)[:, None]
    left_mel = mel_low + bins * mel_delta
    center_mel = mel_low + (bins + 1.0) * mel_delta
    right_mel = mel_low + (bins + 2.0) * mel_delta

    fft_freqs = fft_bin_width * np.arange(num_fft_bins, dtype=np.float64)[None, :]
    mel_freqs = _kaldi_mel_Fn(fft_freqs)

    up_slope = (mel_freqs - left_mel) / (center_mel - left_mel)
    down_slope = (right_mel - mel_freqs) / (right_mel - center_mel)
    weights = np.maximum(0.0, np.minimum(up_slope, down_slope))
    # Pad nyquist bin (index 256) with zero to match rfft length 257.
    padded = np.zeros((NUM_MELS, num_fft_bins + 1), dtype=np.float32)
    padded[:, :num_fft_bins] = weights.astype(np.float32)
    return padded


_MEL_BANKS = build_kaldi_mel_banks()
# Kaldi Povey window: symmetric Hann raised to power 0.85.
_POVEY_WINDOW = np.power(
    0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(FRAME_LEN, dtype=np.float64) / (FRAME_LEN - 1)),
    0.85,
).astype(np.float32)


def compute_kaldi_fbank(samples: np.ndarray, apply_cmn: bool = True) -> np.ndarray:
    """Compute WeSpeaker-compatible 80-dim log-Mel Fbank from 16kHz float32 [-1, 1] audio."""
    if samples.size < FRAME_LEN:
        return np.empty((0, NUM_MELS), dtype=np.float32)
    # Match WeSpeaker's 16-bit PCM scale before energy floor.
    wav = samples.astype(np.float32, copy=False) * 32768.0
    num_frames = 1 + (wav.size - FRAME_LEN) // FRAME_HOP
    frames = np.lib.stride_tricks.sliding_window_view(wav, FRAME_LEN)[::FRAME_HOP][:num_frames].copy()
    # Remove per-frame DC offset, then apply Kaldi pre-emphasis (0.97) and Povey window.
    frames -= frames.mean(axis=1, keepdims=True)
    frames[:, 1:] -= 0.97 * frames[:, :-1]
    frames[:, 0] *= 0.03
    frames *= _POVEY_WINDOW[None, :]

    power_spec = np.abs(np.fft.rfft(frames, n=N_FFT, axis=1)) ** 2
    mel_energies = np.maximum(power_spec @ _MEL_BANKS.T, KALDI_EPS)
    fbank = np.log(mel_energies).astype(np.float32)
    if apply_cmn and fbank.shape[0] > 0:
        fbank -= fbank.mean(axis=0, keepdims=True)
    return fbank


class WeSpeakerEmbedder:
    """GPU batched WeSpeaker ResNet293-LM speaker embedding extractor (256-dim L2-norm)."""

    def __init__(self, use_cuda: bool = True) -> None:
        onnx_path = hf_hub_download(
            repo_id="Wespeaker/wespeaker-voxceleb-resnet293-LM",
            filename="voxceleb_resnet293_LM.onnx",
        )
        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if use_cuda
            else ["CPUExecutionProvider"]
        )
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        self.session = ort.InferenceSession(onnx_path, sess_options=opts, providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self.active_providers = self.session.get_providers()

    def embed_segments(
        self,
        audio: np.ndarray,
        intervals_sec: list[tuple[float, float]],
        batch_size: int = 48,
    ) -> tuple[np.ndarray, list[int]]:
        """Extract L2-normalized 256-d embeddings for valid intervals (>= 0.35s).

        Groups intervals of identical frame length into GPU batches when uniform,
        and pads variable-length short intervals cleanly by edge reflection.
        Returns (embeddings [M, 256], valid_indices).
        """
        fbanks: list[np.ndarray] = []
        valid_idx: list[int] = []
        total_samples = audio.size

        for idx, (start_s, end_s) in enumerate(intervals_sec):
            left = max(0, int(round(start_s * SAMPLE_RATE)))
            right = min(total_samples, int(round(end_s * SAMPLE_RATE)))
            seg = audio[left:right]
            if seg.size < int(0.32 * SAMPLE_RATE):
                continue
            # Minimum 48 frames (~0.5s) via symmetric reflection so ResNet293 TSTP std pooling never degenerates.
            min_samples = int(0.55 * SAMPLE_RATE)
            if seg.size < min_samples:
                pad = min_samples - seg.size
                seg = np.pad(seg, (pad // 2, pad - pad // 2), mode="reflect")
            fb = compute_kaldi_fbank(seg, apply_cmn=True)
            if fb.shape[0] >= 32:
                fbanks.append(fb)
                valid_idx.append(idx)

        if not fbanks:
            return np.empty((0, 256), dtype=np.float32), []

        # Group by quantized frame bucket (multiples of 20 frames = 0.2s) for fast batched GPU inference.
        order = sorted(range(len(fbanks)), key=lambda i: fbanks[i].shape[0])
        out_embs = np.zeros((len(fbanks), 256), dtype=np.float32)

        cursor = 0
        while cursor < len(order):
            batch_ids = order[cursor : cursor + batch_size]
            max_t = max(fbanks[i].shape[0] for i in batch_ids)
            batch_tensor = np.zeros((len(batch_ids), max_t, NUM_MELS), dtype=np.float32)
            for b_i, orig_i in enumerate(batch_ids):
                f = fbanks[orig_i]
                t = f.shape[0]
                if t == max_t:
                    batch_tensor[b_i] = f
                else:
                    # Tile/wrap rather than zero-pad so temporal std pooling is unaffected by zeros.
                    reps = (max_t + t - 1) // t
                    batch_tensor[b_i] = np.tile(f, (reps, 1))[:max_t]
            raw = self.session.run([self.output_name], {self.input_name: batch_tensor})[0]
            norms = np.linalg.norm(raw, axis=1, keepdims=True)
            norms = np.maximum(norms, 1e-8)
            normed = (raw / norms).astype(np.float32)
            for b_i, orig_i in enumerate(batch_ids):
                out_embs[orig_i] = normed[b_i]
            cursor += batch_size

        return out_embs, valid_idx


def load_voiceprint_bank(bank_path: Path) -> dict[str, np.ndarray]:
    if not bank_path.is_file():
        return {}
    data = np.load(bank_path, allow_pickle=False)
    return {key: data[key].astype(np.float32) for key in data.files}


def update_voiceprint_bank(
    bank_path: Path,
    new_centroids: dict[str, np.ndarray],
    ema_keep: float = 0.65,
) -> dict[str, np.ndarray]:
    """Update persistent speaker voiceprint bank with L2-normalized running centroids."""
    bank = load_voiceprint_bank(bank_path)
    for spk_id, vec in new_centroids.items():
        v = vec.astype(np.float32)
        v /= max(float(np.linalg.norm(v)), 1e-8)
        if spk_id in bank:
            merged = ema_keep * bank[spk_id] + (1.0 - ema_keep) * v
            merged /= max(float(np.linalg.norm(merged)), 1e-8)
            bank[spk_id] = merged.astype(np.float32)
        else:
            bank[spk_id] = v
    bank_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(bank_path, **bank)
    return bank
