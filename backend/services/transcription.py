import re

import numpy as np

try:
    import whisper as _whisper
    _WHISPER_AVAILABLE = True
except ImportError:
    _whisper = None  # type: ignore
    _WHISPER_AVAILABLE = False

from config import settings
from models.job import ChordEvent, WordEvent

# ── LRC parser ────────────────────────────────────────────────────────────────

_LRC_LINE_RE = re.compile(r'\[(\d{1,2}):(\d{2}\.\d+)\]\s*(.*)')


def parse_lrc(lrc_text: str, total_duration: float) -> list[WordEvent]:
    """
    Convert LRC-format synced lyrics into per-word WordEvents.

    LRC format:  [MM:SS.xx] lyric line text

    Each line's time window spans from its own timestamp to the next line's
    timestamp (or total_duration for the last line).  Words within a line are
    distributed uniformly across that window — this is approximate but far more
    accurate than Whisper transcription because the line-start timestamps come
    from Musixmatch/LRCLib ground truth.

    Lines whose text is empty or looks like an instrumental marker ("♪", "...",
    purely punctuation) are skipped so they don't create ghost words.
    """
    lines: list[tuple[float, str]] = []

    for match in _LRC_LINE_RE.finditer(lrc_text):
        minutes  = int(match.group(1))
        seconds  = float(match.group(2))
        text     = match.group(3).strip()
        t_start  = minutes * 60.0 + seconds

        # Skip instrumental / empty lines
        clean = re.sub(r'[♪♩…\.\-\s]', '', text)
        if not clean:
            continue

        lines.append((t_start, text))

    if not lines:
        return []

    events: list[WordEvent] = []

    for i, (t_start, text) in enumerate(lines):
        t_end  = lines[i + 1][0] if i + 1 < len(lines) else total_duration
        words  = text.split()
        n      = len(words)
        step   = (t_end - t_start) / n if n else 0.0

        for j, word in enumerate(words):
            events.append(WordEvent(
                start=round(t_start + j * step, 3),
                end=round(t_start + (j + 1) * step, 3),
                word=word,
                newline=(j == 0),   # first word of each line starts a new lyric row
            ))

    return events


# ── UG inline chords + LRC timing → events ────────────────────────────────────

# A sung line rarely needs more than this per word; caps lines that are
# followed by a long instrumental gap (LRC only gives the next line's start).
_MAX_SECONDS_PER_WORD = 0.6
_MATCH_FORWARD = 0.25   # min word overlap to accept the next UG lines
_MATCH_ANYWHERE = 0.6   # min overlap to jump back (a repeated chorus)


def _match_ug_line(lrc_line: str, lyric_rows: list[int], ug_lines: list, cursor: int) -> int | None:
    """
    Index of the UG line that best matches an LRC line, or None.

    Forward lines (from `cursor`) are preferred; a line before the cursor is
    accepted only with a strong overlap, because sheets usually write a
    chorus once and the LRC repeats it.
    """
    lrc_words = set(_normalize(lrc_line).split())
    if not lrc_words:
        return None
    best: tuple[float, int] | None = None
    for j in lyric_rows:
        ug_words = set(_normalize(" ".join(w for _, w in ug_lines[j])).split())
        score = len(lrc_words & ug_words) / len(lrc_words)
        forward = cursor <= j < cursor + 10
        if score < (_MATCH_FORWARD if forward else _MATCH_ANYWHERE):
            continue
        rank = score + (0.2 if forward else 0.0) - 0.001 * abs(j - cursor)
        if best is None or rank > best[0]:
            best = (rank, j)
    return best[1] if best else None


def build_events_from_ug_and_lrc(
    ug_pairs: list[tuple[str | None, str, bool]],
    lrc_text: str,
    total_duration: float,
    chord_audio_path: str | None = None,
) -> tuple[list[WordEvent], list[ChordEvent], int]:
    """
    Combine UG chord-word pairs (chord names + word order) with LRC line
    timestamps, then align the chords to the audio.

    Returns (words, chords, transpose). `transpose` is the semitone shift found
    between the sheet and the recording (0 when no audio is given).

    1. Each LRC line is matched to a UG lyric line (repeats allowed), and the
       chord-only UG lines between matches (intro, solos, outro) are kept.
    2. Every chord gets a time window from its line; chords are then aligned
       to the audio chroma with services.chord_alignment (windows are soft).
    3. Word times inside a line are interpolated between the aligned chord
       times, so each chord sits on the word the sheet puts it on.
    """
    lrc_lines = _parse_lrc_lines(lrc_text)
    if not lrc_lines:
        words, chords = _uniform_from_ug(ug_pairs, total_duration)
        return words, chords, 0

    ug_lines = _group_ug_lines(ug_pairs)
    is_lyric = [any(w for _, w in line) for line in ug_lines]
    lyric_rows = [j for j, ok in enumerate(is_lyric) if ok]

    # rows: (ug_line_index, t_start, t_end_words, t_next_line, is_lyric)
    rows: list[tuple[int, float, float, float, bool]] = []
    cursor, prev_t = 0, 0.0
    for i, (t_start, text) in enumerate(lrc_lines):
        t_next = lrc_lines[i + 1][0] if i + 1 < len(lrc_lines) else total_duration
        j = _match_ug_line(text, lyric_rows, ug_lines, cursor)
        if j is None:
            continue
        # chord-only lines skipped over on the way forward (intro / instrumental)
        for k in range(cursor, j):
            if not is_lyric[k]:
                rows.append((k, prev_t, t_start + 0.5, t_start + 0.5, False))
        n_words = sum(1 for _, w in ug_lines[j] if w)
        t_end = min(t_next, t_start + max(1.5, _MAX_SECONDS_PER_WORD * n_words))
        rows.append((j, t_start, t_end, t_next, True))
        cursor, prev_t = j + 1, t_start
    for k in range(cursor, len(ug_lines)):  # outro
        if not is_lyric[k]:
            rows.append((k, prev_t, total_duration, total_duration, False))

    # Chord list with a first-guess time (words spread evenly) and a window
    names: list[str] = []
    guesses: list[float] = []
    windows: list[tuple[float, float]] = []
    owner: list[tuple[int, int]] = []  # (row, word position) of each chord
    for r, (j, t0, t1, t_next, lyric) in enumerate(rows):
        pairs = ug_lines[j]
        step = (t1 - t0) / max(len(pairs), 1)
        # a chord may ring until the next line starts
        lo, hi = (t0 - 1.0, t_next + 1.0) if lyric else (t0, t1)
        for k, (chord, _) in enumerate(pairs):
            if chord:
                names.append(chord)
                guesses.append(t0 + k * step)
                windows.append((lo, hi))
                owner.append((r, k))

    times_for_chord = list(guesses)
    transpose = 0
    if chord_audio_path and names:
        from services.chord_alignment import align_sequence, compute_chroma, estimate_transposition
        chroma, frame_times = compute_chroma(chord_audio_path)
        transpose = estimate_transposition(names, chroma)
        for seg in align_sequence(names, chroma, frame_times, transpose, windows):
            i = seg.index
            if i > 0 and names[i] == names[i - 1]:
                continue  # same chord as before: the boundary is arbitrary, keep the LRC guess
            lo, hi = windows[i]
            if times_for_chord[i] == guesses[i] and lo <= seg.start <= hi:
                times_for_chord[i] = seg.start  # first placement inside its window

    # Words: interpolate inside each lyric line between its aligned chords
    chord_at: dict[tuple[int, int], int] = {o: c for c, o in enumerate(owner)}
    word_events: list[WordEvent] = []
    for r, (j, t0, t1, _, lyric) in enumerate(rows):
        if not lyric:
            continue
        pairs = ug_lines[j]
        n = len(pairs)
        # LRC line starts are ground truth: the first word stays there. Chords
        # aligned inside the line move the words they sit on (uneven phrasing).
        anchors = {0: t0, n: t1}  # word position -> time
        for k in range(1, n):
            c = chord_at.get((r, k))
            if c is not None and times_for_chord[c] != guesses[c] and t0 < times_for_chord[c] < t1:
                anchors[k] = times_for_chord[c]
        ks = np.array(sorted(anchors), dtype=float)
        ts = np.maximum.accumulate([anchors[int(k)] for k in ks])  # keep time monotonic
        starts = np.interp(np.arange(n + 1), ks, ts)
        first = True
        for k, (_, word) in enumerate(pairs):
            c = chord_at.get((r, k))
            if c is not None:
                times_for_chord[c] = float(starts[k])  # chord stays on its word
            if word:
                word_events.append(WordEvent(start=round(float(starts[k]), 3),
                                             end=round(float(starts[k + 1]), 3),
                                             word=word, newline=first))
                first = False

    chord_events = sorted(
        (ChordEvent(time=round(t, 3), chord=c) for t, c in zip(times_for_chord, names)),
        key=lambda e: e.time,
    )
    merged: list[ChordEvent] = []
    for ev in chord_events:
        if not merged or ev.chord != merged[-1].chord:
            merged.append(ev)
    return word_events, merged, transpose


def _parse_lrc_lines(lrc_text: str) -> list[tuple[float, str]]:
    """Return list of (t_seconds, line_text) from an LRC string, skipping empty/instrumental lines."""
    lines = []
    for m in _LRC_LINE_RE.finditer(lrc_text):
        t    = int(m.group(1)) * 60.0 + float(m.group(2))
        text = m.group(3).strip()
        if text and re.search(r'[A-Za-zÀ-ÿ]{2,}', text):
            lines.append((t, text))
    return lines


def _group_ug_lines(
    pairs: list[tuple[str | None, str, bool]],
) -> list[list[tuple[str | None, str]]]:
    """Split flat (chord, word, is_line_start) list back into per-line sublists."""
    lines: list[list[tuple[str | None, str]]] = []
    current: list[tuple[str | None, str]] = []
    for chord, word, is_start in pairs:
        if is_start and current:
            lines.append(current)
            current = []
        current.append((chord, word))
    if current:
        lines.append(current)
    return lines


def _normalize(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    return text.strip()


def _uniform_from_ug(
    pairs: list[tuple[str | None, str, bool]],
    total_duration: float,
) -> tuple[list[WordEvent], list[ChordEvent]]:
    """Fallback: distribute all words uniformly when no LRC is available."""
    n    = len(pairs)
    step = total_duration / n if n else 0.0
    words:  list[WordEvent]  = []
    chords: list[ChordEvent] = []
    for i, (chord, word, is_start) in enumerate(pairs):
        t = round(i * step, 3)
        if word:  # chord-only entries (intro, solos) have no word
            words.append(WordEvent(start=t, end=round(t + step, 3), word=word, newline=is_start))
        if chord:
            chords.append(ChordEvent(time=t, chord=chord))
    return words, chords


try:
    import stable_whisper
    _STABLE_TS_AVAILABLE = True
except ImportError:
    _STABLE_TS_AVAILABLE = False

_stable_model: object | None = None


def _get_stable_model() -> object:
    global _stable_model
    if _stable_model is None:
        _stable_model = stable_whisper.load_model(settings.whisper_model)
    return _stable_model


def words_from_lyrics(lyrics_text: str, vocals_path: str) -> list[WordEvent]:
    """
    Align known lyrics to audio without a full blind Whisper transcription.

    Strategy (in order of preference):
      1. stable-ts forced alignment — aligns the known text to audio using
         Whisper's cross-attention; much faster than full transcription because
         there's no beam-search decoding.
      2. Whisper with lyrics as initial_prompt — slower but guaranteed to give
         accurate word-level timestamps; used when stable-ts is not installed
         or alignment fails.

    Line breaks from the original lyrics text are preserved so the display
    matches the verse/chorus structure of the source page.
    """
    structured = _parse_lyrics_structure(lyrics_text)
    if not structured:
        return []

    # ── Option 1: stable-ts forced alignment (fast) ───────────────────────────
    if _STABLE_TS_AVAILABLE:
        try:
            return _align_with_stable_ts(structured, lyrics_text, vocals_path)
        except Exception as exc:
            print(f"[transcription] stable-ts alignment failed ({exc}), using Whisper fallback")

    # ── Option 2: Whisper with lyrics as prompt (accurate, slower) ───────────
    print("[transcription] Running Whisper with web lyrics as guide for timing...")
    whisper_words = transcribe_audio(vocals_path, lyrics_hint=lyrics_text)
    return _attach_newline_markers(whisper_words, structured)


def _parse_lyrics_structure(lyrics_text: str) -> list[tuple[str, bool]]:
    """
    Split lyrics into (word, is_line_start) pairs, preserving line structure.
    Empty lines are skipped; the first word of each non-empty line gets True.
    """
    structured: list[tuple[str, bool]] = []
    for line in lyrics_text.strip().splitlines():
        line = line.strip()
        if not line:
            continue
        for j, w in enumerate(line.split()):
            structured.append((w, j == 0))
    return structured


def _align_with_stable_ts(
    structured: list[tuple[str, bool]],
    lyrics_text: str,
    vocals_path: str,
) -> list[WordEvent]:
    """
    Use stable-ts forced alignment to get per-word timestamps.
    stable-ts aligns the given text to the audio via Whisper cross-attention.
    """
    model = _get_stable_model()
    result = model.align(vocals_path, lyrics_text)

    aligned: list[tuple[float, float]] = []
    for seg in result.segments:
        for w in seg.words:
            if w.word.strip():
                aligned.append((float(w.start), float(w.end)))

    events: list[WordEvent] = []
    for i, (word, is_line_start) in enumerate(structured):
        if i < len(aligned):
            t_start, t_end = aligned[i]
        else:
            t_start = aligned[-1][1] if aligned else 0.0
            t_end   = t_start + 0.3
        events.append(WordEvent(
            start=round(t_start, 3),
            end=round(t_end, 3),
            word=word,
            newline=is_line_start,
        ))
    return events


def _attach_newline_markers(
    whisper_words: list[WordEvent],
    structured: list[tuple[str, bool]],
) -> list[WordEvent]:
    """
    Add newline=True to the first word of each lyrics line in Whisper output.

    Whisper may output slightly different tokenization than the original text,
    so we match by position rather than by exact word text.
    """
    line_start_indices: set[int] = set()
    pos = 0
    for _, is_start in structured:
        if is_start and pos < len(whisper_words):
            line_start_indices.add(pos)
        pos += 1

    result: list[WordEvent] = []
    for i, w in enumerate(whisper_words):
        result.append(WordEvent(
            start=w.start,
            end=w.end,
            word=w.word,
            newline=(i in line_start_indices),
        ))
    return result

_whisper_model: object | None = None


def _get_model() -> object:
    global _whisper_model
    if not _WHISPER_AVAILABLE:
        raise RuntimeError("openai-whisper is not installed on this server.")
    if _whisper_model is None:
        _whisper_model = _whisper.load_model(settings.whisper_model)
    return _whisper_model


def transcribe_audio(wav_path: str, lyrics_hint: str | None = None) -> list[WordEvent]:
    """
    Transcribe audio using Whisper and extract word-level timestamps.

    When `lyrics_hint` is provided (e.g. lyrics fetched from the web), it is
    passed as Whisper's `initial_prompt`. This biases the model toward the
    correct words and dramatically improves accuracy — Whisper follows the
    provided text instead of guessing from audio alone.

    Returns an empty list when Whisper is not installed (slim deploy).
    """
    if not _WHISPER_AVAILABLE:
        print("[transcription] Whisper not available — returning empty transcript")
        return []

    model = _get_model()

    kwargs: dict = {
        "word_timestamps": True,
        "verbose": False,
    }
    if lyrics_hint:
        # Truncate to Whisper's context limit (~200 tokens ≈ 800 chars)
        kwargs["initial_prompt"] = lyrics_hint[:800]

    result = model.transcribe(wav_path, **kwargs)

    words: list[WordEvent] = []
    for segment in result.get("segments", []):
        for w in segment.get("words", []):
            word_text = w.get("word", "").strip()
            if not word_text:
                continue
            words.append(WordEvent(
                start=float(w["start"]),
                end=float(w["end"]),
                word=word_text,
            ))

    return words
