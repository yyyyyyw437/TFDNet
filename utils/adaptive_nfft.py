"""Training-only adaptive STFT window selection for TFDNet."""

import json
from pathlib import Path

import numpy as np


def _as_2d(data):
    array = np.asarray(data, dtype=np.float64)
    if array.ndim == 1:
        array = array[:, None]
    if array.ndim != 2:
        raise ValueError(
            "Expected [time, channel] data, got shape {}".format(array.shape)
        )
    return array


def _fill_missing(series):
    valid = np.isfinite(series)
    if valid.sum() < 8:
        return None
    if valid.all():
        return series.astype(np.float64, copy=True)
    index = np.arange(series.size)
    return np.interp(index, index[valid], series[valid])


def estimate_dominant_period(train_data, min_period=4, max_period=None):
    """Estimate a dominant period in steps using training data only."""
    values = _as_2d(train_data)
    n_steps = values.shape[0]
    if n_steps < 8:
        raise ValueError("At least eight training time steps are required")

    upper = n_steps // 2 if max_period is None else int(max_period)
    upper = max(int(min_period) + 1, min(upper, n_steps // 2))

    spectra = []
    for channel in values.T:
        series = _fill_missing(channel)
        if series is None:
            continue
        series = series - series.mean()
        scale = series.std()
        if scale <= np.finfo(np.float64).eps:
            continue
        series = series / scale
        windowed = series * np.hanning(n_steps)
        power = np.abs(np.fft.rfft(windowed)) ** 2
        power[0] = 0.0
        total = power.sum()
        if total <= np.finfo(np.float64).eps:
            continue
        spectra.append(power / total)

    if not spectra:
        raise ValueError("Training data has no non-constant finite channel")

    aggregate = np.median(np.stack(spectra, axis=0), axis=0)
    frequencies = np.fft.rfftfreq(n_steps, d=1.0)
    bins = np.arange(1, aggregate.size)
    periods = 1.0 / frequencies[bins]
    valid = (periods >= float(min_period)) & (periods <= float(upper))
    if not np.any(valid):
        return float(upper)

    scores = np.where(valid, aggregate[bins], -np.inf)
    return float(periods[int(np.argmax(scores))])


def nfft_to_frames(n_fft, seq_len, hop=None):
    """Return the number of frames for center-padded STFT."""
    n_fft = int(n_fft)
    hop = int(hop) if hop is not None else max(1, n_fft // 2)
    return max(0, int(seq_len) // hop + 1)


def _even(value):
    return max(2, int(round(float(value) / 2.0)) * 2)


def _resolve_max_nfft(seq_len, min_nfft, max_nfft, min_frames):
    seq_len = int(seq_len)
    min_nfft = max(8, _even(min_nfft))
    limit = min(seq_len, max(min_nfft, seq_len // 2))
    if max_nfft is not None and int(max_nfft) > 0:
        limit = min(limit, int(max_nfft))
    limit = max(min_nfft, _even(limit))
    while limit > min_nfft and nfft_to_frames(limit, seq_len) < int(min_frames):
        limit -= 2
    return max(min_nfft, limit)


def generate_nfft_from_period(
    period,
    seq_len,
    min_nfft=8,
    max_nfft=None,
    min_frames=4,
):
    """Map one dominant period to three even short/mid/long windows."""
    seq_len = int(seq_len)
    min_nfft = max(8, _even(min_nfft))
    limit = _resolve_max_nfft(seq_len, min_nfft, max_nfft, min_frames)

    candidates = []
    for ratio in (1.0 / 3.0, 2.0 / 3.0, 4.0 / 3.0):
        value = _even(float(period) * ratio)
        candidates.append(min(limit, max(min_nfft, value)))

    unique = sorted(set(candidates))
    fill = min_nfft
    while len(unique) < 3 and fill <= limit:
        if fill not in unique:
            unique.append(fill)
            unique.sort()
        fill *= 2
    return unique


def select_adaptive_nfft(
    train_data,
    seq_len,
    min_period=4,
    min_nfft=8,
    max_nfft=None,
    min_frames=4,
):
    """Select windows from the training split and freeze the result."""
    values = _as_2d(train_data)
    period = estimate_dominant_period(
        values,
        min_period=min_period,
        max_period=values.shape[0] // 2,
    )
    resolved_max = _resolve_max_nfft(
        seq_len, min_nfft, max_nfft, min_frames
    )
    windows = generate_nfft_from_period(
        period=period,
        seq_len=seq_len,
        min_nfft=min_nfft,
        max_nfft=resolved_max,
        min_frames=min_frames,
    )
    return {
        "selection": "training_only_spectral_period",
        "dominant_period_steps": round(float(period), 6),
        "n_fft": [int(value) for value in windows],
        "seq_len": int(seq_len),
        "min_nfft": int(min_nfft),
        "max_nfft": int(resolved_max),
        "min_frames": int(min_frames),
        "training_steps": int(values.shape[0]),
    }


def save_selection(path, result):
    """Persist a selection record for reproducibility."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(result, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
