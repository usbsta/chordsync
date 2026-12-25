"""
Chord detection service (used when no chord sheet is found on the web).

Uses madmom's DeepChroma + RNN pipeline when available (much more accurate).
madmom is optional: the PyPI release does not build on Python >= 3.10, so it
is not in requirements.txt; install it from git to enable it.

Fallback: CQT chroma over the whole song + Viterbi decoding over the 24
major/minor triads and "no chord" (services/chord_alignment.decode_free).
"""

from models.job import ChordEvent
from services.chord_alignment import compute_chroma, decode_free

# ── Try to import madmom ──────────────────────────────────────────────────────
try:
    from madmom.audio.chroma import DeepChromaProcessor
    from madmom.features.chords import DeepChromaChordRecognitionProcessor
    _MADMOM_AVAILABLE = True
except Exception:
    _MADMOM_AVAILABLE = False


# ── Public entry point ────────────────────────────────────────────────────────

def detect_chords(wav_path: str) -> list[ChordEvent]:
    """
    Detect chords from a WAV file.
    Automatically picks the best available backend.
    """
    if _MADMOM_AVAILABLE:
        print("[chord] Using madmom DeepChroma + RNN pipeline")
        return _detect_with_madmom(wav_path)
    else:
        print("[chord] madmom not available — using librosa fallback")
        return _detect_with_librosa(wav_path)


# ── madmom backend ────────────────────────────────────────────────────────────

def _detect_with_madmom(wav_path: str, tau: float = 3.0) -> list[ChordEvent]:
    """
    madmom pipeline:
      DeepChromaProcessor (CNN) → deep chroma features
      DeepChromaChordRecognitionProcessor (RNN + HMM) → chord segments

    The `tau` parameter controls the HMM transition regularization:
      - Higher tau → fewer chord changes (more stable, may miss fast changes)
      - Lower tau  → more chord changes (more responsive, may flicker on noise)
    Default madmom value is ~100; 3 tracks fast changes at the cost of some flicker.

    Returns one ChordEvent per chord segment (start time + chord label).
    """
    chroma_proc = DeepChromaProcessor()
    chord_proc = DeepChromaChordRecognitionProcessor(tau=tau)

    chroma = chroma_proc(wav_path)
    # raw_chords is an array of [start_sec, end_sec, chord_label]
    raw_chords = chord_proc(chroma)

    events: list[ChordEvent] = []
    last_chord: str | None = None

    for start, _end, label in raw_chords:
        if label == "N":
            continue  # silence segment
        normalized = _normalize_madmom_label(label)
        if normalized != last_chord:
            events.append(ChordEvent(time=round(float(start), 3), chord=normalized))
            last_chord = normalized

    return events


def _normalize_madmom_label(label: str) -> str:
    """
    Convert madmom's chord notation to guitarist-friendly format.
    Examples: "A:min" → "Am", "C:maj" → "C", "F#:min7" → "F#m7"
    """
    if ":" not in label:
        return label

    root, quality = label.split(":", 1)
    quality_map = {
        "maj": "", "min": "m", "dim": "dim", "aug": "aug",
        "maj7": "maj7", "min7": "m7", "dom7": "7", "hdim7": "m7b5",
    }
    return root + quality_map.get(quality, quality)


# ── librosa fallback ──────────────────────────────────────────────────────────

def _detect_with_librosa(wav_path: str) -> list[ChordEvent]:
    """Whole-song chroma + Viterbi decoding; consecutive duplicates are merged."""
    chroma, times = compute_chroma(wav_path)
    events: list[ChordEvent] = []
    for seg in decode_free(chroma, times):
        if not events or events[-1].chord != seg.chord:
            events.append(ChordEvent(time=round(seg.start, 3), chord=seg.chord))
    return events
