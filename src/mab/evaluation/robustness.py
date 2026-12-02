"""Controlled degradations for E4.

Degradations are applied to the raw signal before feature extraction, which is
the only way to measure what a noisy room or a cheap camera would actually do
to the pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

AUDIO_SNR_LEVELS_DB = (20.0, 10.0, 0.0)
VIDEO_BLUR_SIGMAS = (1.0, 2.0, 4.0)
VIDEO_SCALE_FACTORS = (0.5, 0.25, 0.125)
OCCLUSION_FRACTIONS = (0.15, 0.3)


@dataclass(frozen=True, slots=True)
class Degradation:
    """One named perturbation, recorded in the run log next to the scores."""

    kind: str
    level: float

    @property
    def name(self) -> str:
        return f"{self.kind}@{self.level:g}"


def add_white_noise(audio: np.ndarray, snr_db: float, seed: int = 0) -> np.ndarray:
    """Add Gaussian noise at a target signal-to-noise ratio in decibels."""
    audio = np.asarray(audio, dtype=np.float32)
    signal_power = float(np.mean(audio.astype(np.float64) ** 2))
    if signal_power <= 0:
        return audio

    noise_power = signal_power / (10.0 ** (snr_db / 10.0))
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, np.sqrt(noise_power), size=audio.shape)
    return (audio + noise).astype(np.float32)


def blur_frame(frame: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian blur, simulating an out-of-focus or low-quality camera."""
    from scipy.ndimage import gaussian_filter

    return gaussian_filter(np.asarray(frame, dtype=float), sigma=(sigma, sigma, 0)).astype(
        frame.dtype
    )


def downscale_frame(frame: np.ndarray, factor: float) -> np.ndarray:
    """Reduce resolution by ``factor`` and scale back up, losing detail."""
    import cv2

    h, w = frame.shape[:2]
    small = cv2.resize(frame, (max(1, int(w * factor)), max(1, int(h * factor))))
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)


def occlude_frame(frame: np.ndarray, fraction: float, *, where: str = "bottom") -> np.ndarray:
    """Black out a horizontal band, standing in for a mask, hand or bad framing."""
    out = np.array(frame, copy=True)
    h = out.shape[0]
    band = max(1, round(h * fraction))
    if where == "bottom":
        out[h - band :, ...] = 0
    elif where == "top":
        out[:band, ...] = 0
    else:
        raise ValueError(f"unknown occlusion position {where!r}")
    return out


def audio_grid(seed: int = 0) -> list[tuple[Degradation, object]]:
    """The audio degradations swept by E4, as ``(degradation, transform)`` pairs."""
    return [
        (Degradation("audio_snr_db", snr), lambda a, s=snr: add_white_noise(a, s, seed=seed))
        for snr in AUDIO_SNR_LEVELS_DB
    ]


def video_grid() -> list[tuple[Degradation, object]]:
    """The video degradations swept by E4, as ``(degradation, transform)`` pairs."""
    grid: list[tuple[Degradation, object]] = []
    grid += [
        (Degradation("video_blur_sigma", s), lambda f, v=s: blur_frame(f, v))
        for s in VIDEO_BLUR_SIGMAS
    ]
    grid += [
        (Degradation("video_scale", s), lambda f, v=s: downscale_frame(f, v))
        for s in VIDEO_SCALE_FACTORS
    ]
    grid += [
        (Degradation("video_occlusion", s), lambda f, v=s: occlude_frame(f, v))
        for s in OCCLUSION_FRACTIONS
    ]
    return grid
