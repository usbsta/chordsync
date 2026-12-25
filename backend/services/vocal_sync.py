"""
Precise lyric sync on a GPU: Demucs isolates the vocals, then Whisper
(stable-ts forced alignment) places every word of the known LRC text.

Whisper is very accurate when it locks onto the voice but can drift by many
seconds on some songs, so it never replaces the LRC blindly: a line takes the
Whisper word times only when its first word lands within LINE_TOLERANCE of the
LRC line start. Other lines keep the LRC timing.

Optional: needs torch with CUDA, demucs and stable-ts. available() is False
otherwise and the app hides the option.
"""

from __future__ import annotations

import re
import threading
import time
from difflib import SequenceMatcher

import numpy as np

LINE_TOLERANCE = 1.5      # max seconds between the Whisper and LRC line starts
WHISPER_MODEL = "small"   # accurate enough for forced alignment, ~2 GB of VRAM
_SR_WHISPER = 16000

_lock = threading.Lock()  # one GPU job at a time
_models: dict = {}
_available: bool | None = None


def available() -> bool:
    """True when the GPU and the libraries for precise sync are present."""
    global _available
    if _available is None:
        try:
            import torch
            import demucs.pretrained  # noqa: F401
            import stable_whisper  # noqa: F401
            _available = bool(torch.cuda.is_available())
        except Exception:
            _available = False
    return _available


def _load_models() -> tuple:
    """Load Demucs and Whisper once and keep them on the GPU."""
    if not _models:
        import stable_whisper
        from demucs.pretrained import get_model
        _models["demucs"] = get_model("htdemucs").to("cuda").eval()
        _models["whisper"] = stable_whisper.load_model(WHISPER_MODEL, device="cuda")
    return _models["demucs"], _models["whisper"]


def _vocals_16k(wav_path: str) -> np.ndarray:
    """Mono vocal stem at 16 kHz."""
    import librosa
    import torch
    from demucs.apply import apply_model

    demucs, _ = _load_models()
    y, sr = librosa.load(wav_path, sr=demucs.samplerate, mono=False)
    if y.ndim == 1:
        y = np.stack([y, y])
    wav = torch.tensor(y, dtype=torch.float32, device="cuda")
    ref = wav.mean(0)
    mean, std = ref.mean(), ref.std() + 1e-8
    with torch.no_grad():
        sources = apply_model(demucs, ((wav - mean) / std)[None], device="cuda",
                              split=True, overlap=0.25, progress=False)[0]
    vocals = (sources[demucs.sources.index("vocals")] * std + mean).mean(0).cpu().numpy()
    return librosa.resample(vocals, orig_sr=sr, target_sr=_SR_WHISPER)


_SPANISH_HINTS = {"que", "de", "el", "la", "y", "en", "mi", "me", "no", "por", "con", "los", "las", "tu", "yo"}
_ENGLISH_HINTS = {"the", "and", "you", "i", "to", "a", "me", "my", "in", "it", "of", "is", "be", "your"}


def guess_language(text: str) -> str:
    """'es' or 'en' from common words (the two languages the app is used with)."""
    words = re.findall(r"[a-záéíóúñü']+", text.lower())
    es = sum(w in _SPANISH_HINTS for w in words) + 3 * len(re.findall(r"[áéíóúñ¿¡]", text.lower()))
    en = sum(w in _ENGLISH_HINTS for w in words)
    return "es" if es > en else "en"


def _norm(word: str) -> str:
    return re.sub(r"[^a-z0-9áéíóúñü]", "", word.lower())


def line_word_times(wav_path: str, lines: list[tuple[float, float, str]]) -> dict[int, list[float | None]]:
    """
    Word start times from the vocals for each LRC line that Whisper places
    within LINE_TOLERANCE of its LRC start.

    `lines` is the sung LRC lines as (t_start, t_next, text). Returns
    {line index: [start of each whitespace token of the line, or None]}.
    """
    if not lines or not available():
        return {}
    with _lock:
        t = time.time()
        vocals = _vocals_16k(wav_path)
        t_sep = time.time() - t
        _, whisper = _load_models()
        text = "\n".join(txt for _, _, txt in lines)
        result = whisper.align(vocals, text, language=guess_language(text),
                               original_split=True, verbose=None)
    segments = result.segments
    if len(segments) != len(lines):  # cannot pair segments with lines safely
        print(f"[vocal_sync] {len(segments)} segments for {len(lines)} lines — skipped")
        return {}

    out: dict[int, list[float | None]] = {}
    for k, (seg, (t0, t_next, txt)) in enumerate(zip(segments, lines)):
        words = [w for w in seg.words if _norm(w.word)]
        if not words or abs(words[0].start - t0) > LINE_TOLERANCE:
            continue
        tokens = txt.split()
        times: list[float | None] = [None] * len(tokens)
        sm = SequenceMatcher(None, [_norm(w.word) for w in words], [_norm(tok) for tok in tokens],
                             autojunk=False)
        for a, b, n in sm.get_matching_blocks():
            for i in range(n):
                times[b + i] = float(words[a + i].start)
        if times and times[0] is None:
            times[0] = float(words[0].start)
        out[k] = times
    print(f"[vocal_sync] vocals {t_sep:.1f}s + align {time.time() - t - t_sep:.1f}s; "
          f"{len(out)}/{len(lines)} lines use the vocal timing")
    return out
