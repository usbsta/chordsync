"""
Chord alignment against audio.

Every chord path in the pipeline ends here:

  - align_sequence(): a chord sequence from the web (names in order, no times)
    is aligned to the audio with a Viterbi pass over chroma/template
    similarity. Chord order is preferred, but the path may skip chords or jump
    back (repeated sections the sheet writes only once), so one wrong boundary
    no longer shifts every chord after it. Optional per-chord time windows
    (from synced lyrics) keep each chord near the line it belongs to.

  - decode_free(): no web chords; frame-wise Viterbi over the 24 major/minor
    triads plus "no chord", with a switch penalty instead of a median filter.

  - estimate_transposition(): finds the semitone shift between the sheet and
    the recording (capo, different key) so the templates match the audio.

Scores are cosine similarities in [0, 1] per frame (~0.09 s); penalties are in
the same units, so "P_ADVANCE = 0.5" means a chord change must be worth half a
frame of perfect match.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import librosa
import numpy as np

SR = 22050
HOP = 2048  # ~0.093 s per frame; a power of 2 keeps the CQT happy

P_ADVANCE = 0.5   # move to the next chord of the sequence
P_JUMP = 3.0      # skip ahead or jump back in the sequence
P_SWITCH = 1.5    # free decoding: change chord
# "No chord" scores NO_CHORD_WEIGHT x similarity to a flat chroma: noise (flat)
# gets ~0.65 and beats any triad (~0.5), a clean triad (flat sim ~0.5) gets ~0.33.
NO_CHORD_WEIGHT = 0.65
WINDOW_PENALTY = 1.0   # per frame outside a chord's allowed time window

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
_FLATS = {"Db": "C#", "Eb": "D#", "Gb": "F#", "Ab": "G#", "Bb": "A#", "Cb": "B", "Fb": "E"}

# Intervals (semitones above the root) per chord quality; extensions are
# weighted lower than the triad when the template is built.
_QUALITIES: dict[str, tuple[int, ...]] = {
    "": (0, 4, 7), "maj": (0, 4, 7), "M": (0, 4, 7),
    "m": (0, 3, 7), "min": (0, 3, 7), "-": (0, 3, 7),
    "7": (0, 4, 7, 10), "maj7": (0, 4, 7, 11), "M7": (0, 4, 7, 11),
    "m7": (0, 3, 7, 10), "min7": (0, 3, 7, 10),
    "dim": (0, 3, 6), "dim7": (0, 3, 6, 9), "m7b5": (0, 3, 6, 10),
    "aug": (0, 4, 8), "+": (0, 4, 8),
    "sus": (0, 5, 7), "sus4": (0, 5, 7), "sus2": (0, 2, 7), "7sus4": (0, 5, 7, 10),
    "5": (0, 7), "6": (0, 4, 7, 9), "m6": (0, 3, 7, 9),
    "9": (0, 4, 7, 10, 2), "m9": (0, 3, 7, 10, 2), "maj9": (0, 4, 7, 11, 2),
    "add9": (0, 4, 7, 2), "madd9": (0, 3, 7, 2), "add2": (0, 2, 4, 7),
}
_CHORD_NAME_RE = re.compile(r"^([A-G][#b]?)([^/]*)(?:/([A-G][#b]?))?$")


def _pitch_class(note: str) -> int:
    return NOTE_NAMES.index(_FLATS.get(note, note))


def chord_template(name: str, shift: int = 0) -> np.ndarray | None:
    """Unit-norm 12-bin template for a chord name, or None if it does not parse."""
    m = _CHORD_NAME_RE.match(name.strip())
    if not m:
        return None
    root, quality, bass = m.groups()
    intervals = _QUALITIES.get(quality)
    if intervals is None:  # unknown extension: fall back to its triad
        intervals = (0, 3, 7) if quality.startswith(("m", "min")) and not quality.startswith("maj") else (0, 4, 7)

    r = (_pitch_class(root) + shift) % 12
    t = np.zeros(12)
    for k, iv in enumerate(intervals):
        t[(r + iv) % 12] += 1.0 if k < 3 else 0.6
    if bass:
        t[(_pitch_class(bass) + shift) % 12] += 0.5
    return t / np.linalg.norm(t)


def compute_chroma(wav_path: str) -> tuple[np.ndarray, np.ndarray]:
    """Unit-norm chroma frames (12 x T) for the whole file and their times in seconds."""
    y, _ = librosa.load(wav_path, sr=SR, mono=True)
    chroma = librosa.feature.chroma_cqt(y=y, sr=SR, hop_length=HOP)
    chroma = chroma / (np.linalg.norm(chroma, axis=0, keepdims=True) + 1e-9)
    times = librosa.frames_to_time(np.arange(chroma.shape[1]), sr=SR, hop_length=HOP)
    return chroma, times


def _no_chord_scores(chroma: np.ndarray) -> np.ndarray:
    flat = np.full(12, 1 / np.sqrt(12))
    return NO_CHORD_WEIGHT * (flat @ chroma)


def _templates(names: list[str], shift: int) -> np.ndarray:
    """Template matrix (len(names) x 12); unparseable names get a flat template."""
    flat = np.full(12, 1 / np.sqrt(12))
    return np.array([t if (t := chord_template(n, shift)) is not None else flat for n in names])


def estimate_transposition(names: list[str], chroma: np.ndarray, margin: float = 0.02) -> int:
    """
    Semitones to add to the sheet's chords so they match the recording.

    For each of the 12 shifts, every frame is scored by its best-matching chord
    of the (shifted) song chord set; the shift with the highest mean wins, but
    only if it beats "no shift" by `margin`, so ties keep the sheet as written.
    """
    unique = sorted(set(names))
    if not unique or chroma.shape[1] == 0:
        return 0
    scores = [float(np.mean(np.max(_templates(unique, k) @ chroma, axis=0))) for k in range(12)]
    best = int(np.argmax(scores))
    return best if scores[best] > scores[0] + margin else 0


@dataclass
class AlignedChord:
    index: int    # position in the input sequence
    chord: str
    start: float  # seconds
    end: float


def align_sequence(
    names: list[str],
    chroma: np.ndarray,
    times: np.ndarray,
    shift: int = 0,
    windows: list[tuple[float, float] | None] | None = None,
) -> list[AlignedChord]:
    """
    Viterbi alignment of an ordered chord list to chroma frames.

    States: 0 = leading silence, 1..S = sequence chords, S+1 = trailing silence.
    Per frame a state may stay, advance by one (P_ADVANCE) or jump to any other
    chord (P_JUMP), which covers repeats the sheet does not write out and
    chords the recording leaves out. windows[i] = (lo, hi) in seconds softly
    confines chord i (WINDOW_PENALTY per frame outside).
    """
    S, T = len(names), chroma.shape[1]
    if S == 0 or T == 0:
        return []

    emit = np.empty((S + 2, T))
    emit[0] = emit[S + 1] = _no_chord_scores(chroma)
    emit[1:S + 1] = _templates(names, shift) @ chroma
    if windows:
        for i, w in enumerate(windows):
            if w is not None:
                outside = (times < w[0]) | (times > w[1])
                emit[i + 1, outside] -= WINDOW_PENALTY

    n = S + 2
    delta = np.full(n, -np.inf)
    delta[0] = emit[0, 0]
    delta[1] = emit[1, 0]
    back = np.zeros((T, n), dtype=np.int32)
    idx = np.arange(n)

    for t in range(1, T):
        stay = delta
        adv = np.concatenate(([-np.inf], delta[:-1] - P_ADVANCE))
        best_src = int(np.argmax(delta[1:S + 1])) + 1  # best chord state to jump from
        jump = np.full(n, delta[best_src] - P_JUMP)
        jump[0] = -np.inf  # cannot return to leading silence
        jump[S + 1] = -np.inf  # trailing silence only via the last chord or a jump from it

        cand = np.vstack((stay, adv, jump))
        choice = np.argmax(cand, axis=0)
        src = np.where(choice == 0, idx, np.where(choice == 1, idx - 1, best_src))
        delta = cand[choice, idx] + emit[:, t]
        back[t] = src

    # Trace back from the best final state
    state = int(np.argmax(delta))
    path = np.empty(T, dtype=np.int32)
    for t in range(T - 1, -1, -1):
        path[t] = state
        state = back[t, state]

    return _segments(path, times, names, offset=1, last=S)


def _segments(path: np.ndarray, times: np.ndarray, names: list[str], offset: int, last: int) -> list[AlignedChord]:
    """Collapse a state path into chord segments (silence states dropped)."""
    hop_s = HOP / SR
    out: list[AlignedChord] = []
    start = 0
    for t in range(1, len(path) + 1):
        if t == len(path) or path[t] != path[start]:
            s = int(path[start]) - offset
            if 0 <= s < last:
                out.append(AlignedChord(s, names[s], float(times[start]), float(times[t - 1] + hop_s)))
            start = t
    return out


def decode_free(chroma: np.ndarray, times: np.ndarray) -> list[AlignedChord]:
    """Viterbi over 24 major/minor triads + no-chord, with a switch penalty."""
    names = NOTE_NAMES + [n + "m" for n in NOTE_NAMES]
    T = chroma.shape[1]
    if T == 0:
        return []
    emit = np.vstack((_templates(names, 0) @ chroma, _no_chord_scores(chroma)[None, :]))
    n = emit.shape[0]

    delta = emit[:, 0].copy()
    back = np.zeros((T, n), dtype=np.int16)
    for t in range(1, T):
        best = int(np.argmax(delta))
        switch = delta[best] - P_SWITCH
        stay_better = delta >= switch
        back[t] = np.where(stay_better, np.arange(n), best)
        delta = np.where(stay_better, delta, switch) + emit[:, t]

    state = int(np.argmax(delta))
    path = np.empty(T, dtype=np.int32)
    for t in range(T - 1, -1, -1):
        path[t] = state
        state = back[t, state]
    return _segments(path, times, names, offset=0, last=len(names))


def mean_fit(segments: list[AlignedChord], chroma: np.ndarray, times: np.ndarray, shift: int = 0) -> float:
    """Mean chroma/template similarity over the frames covered by chord segments."""
    total, n = 0.0, 0
    for seg in segments:
        t = chord_template(seg.chord, shift)
        if t is None:
            continue
        mask = (times >= seg.start) & (times < seg.end)
        total += float((t @ chroma[:, mask]).sum())
        n += int(mask.sum())
    return total / n if n else 0.0
