"""CPU checks for training-only adaptive STFT windows."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.adaptive_nfft import (  # noqa: E402
    generate_nfft_from_period,
    nfft_to_frames,
    select_adaptive_nfft,
)


def synthetic_series(period, length=1024, channels=3, seed=0):
    rng = np.random.default_rng(seed)
    time = np.arange(length, dtype=np.float64)
    data = []
    for channel in range(channels):
        phase = 2.0 * np.pi * time / float(period)
        signal = np.sin(phase + 0.15 * channel)
        signal += 0.2 * np.sin(2.0 * phase + 0.3)
        signal += 0.02 * time / length
        signal += 0.03 * rng.standard_normal(length)
        data.append(signal + channel)
    return np.stack(data, axis=1)


def main():
    cases = [
        ("scan-period", 6, [8, 16, 32]),
        ("daily-hourly", 24, [8, 16, 32]),
        ("daily-15min", 96, [32, 64, 128]),
    ]
    for name, period, expected in cases:
        result = select_adaptive_nfft(
            synthetic_series(period),
            seq_len=336,
            min_nfft=8,
            min_frames=4,
        )
        frames = [nfft_to_frames(value, 336) for value in result["n_fft"]]
        print("{}: period={:.2f}, n_fft={}, frames={}".format(
            name,
            result["dominant_period_steps"],
            result["n_fft"],
            frames,
        ))
        assert result["n_fft"] == expected, (name, result)
        assert all(value <= 336 for value in result["n_fft"])
        assert all(value >= 4 for value in frames)

    assert generate_nfft_from_period(
        6, 336, min_nfft=8, max_nfft=32
    ) == [8, 16, 32]
    print("adaptive n_fft checks passed")


if __name__ == "__main__":
    main()
