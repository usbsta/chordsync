"""Synthetic chord audio with known timing, so tests need no copyrighted songs."""
import numpy as np
import soundfile as sf

SR = 22050
NOTES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
QUALITY = {"": [0, 4, 7], "m": [0, 3, 7], "7": [0, 4, 7, 10]}


def _parse(name: str) -> tuple[int, list[int]]:
    root = name[:2] if len(name) > 1 and name[1] == "#" else name[:1]
    return NOTES.index(root), QUALITY[name[len(root):]]


def _tone(midi: int, n: int, rng: np.random.Generator) -> np.ndarray:
    """Plucked-like note: 5 harmonics, exponential decay, slight detune."""
    t = np.arange(n) / SR
    f = 440 * 2 ** ((midi - 69) / 12) * (1 + 0.002 * rng.standard_normal())
    return sum((0.6 ** k) * np.sin(2 * np.pi * f * (k + 1) * t) for k in range(5)) * np.exp(-t * 1.5)


def make_song(path: str, chords: list[str], durations: list[float], shift: int = 0,
              intro_s: float = 3.0, seed: int = 0) -> list[tuple[float, float, str]]:
    """Writes triads + bass root + noise-burst 'drums'; returns [(start, end, chord)]."""
    rng = np.random.default_rng(seed)
    parts = [0.05 * rng.standard_normal(int(intro_s * SR))]
    truth, t = [], intro_s
    for name, d in zip(chords, durations):
        n = int(d * SR)
        root, intervals = _parse(name)
        root = (root + shift) % 12
        seg = sum(_tone(60 + (root + i) % 12, n, rng) for i in intervals) + 0.8 * _tone(36 + root, n, rng)
        seg += 0.05 * rng.standard_normal(n)
        for b in range(4):
            s = int(b * n / 4)
            L = min(2000, n - s)
            seg[s:s + L] += 0.6 * rng.standard_normal(L) * np.exp(-np.arange(L) / 300)
        parts.append(seg)
        truth.append((t, t + d, name))
        t += d
    y = np.concatenate(parts)
    sf.write(path, y / np.abs(y).max(), SR)
    return truth


def frame_accuracy(truth, predicted, step: float = 0.1) -> float:
    """Share of 0.1 s frames inside the truth whose predicted chord matches.
    `predicted` is [(start, end, chord)] or a sorted list of (time, chord) changes."""
    if predicted and len(predicted[0]) == 2:
        changes = predicted
        predicted = [(t, changes[i + 1][0] if i + 1 < len(changes) else 1e9, c)
                     for i, (t, c) in enumerate(changes)]
    ok = n = 0
    for t in np.arange(truth[0][0], truth[-1][1], step):
        gt = next(c for a, b, c in truth if a <= t < b) if any(a <= t < b for a, b, _ in truth) else None
        if gt is None:
            continue
        pr = next((c for a, b, c in predicted if a <= t < b), None)
        n += 1
        ok += pr == gt
    return ok / n
