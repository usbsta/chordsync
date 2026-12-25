import re
from difflib import SequenceMatcher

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

_LRC_TAG_RE = re.compile(r'\[(\d{1,2}):(\d{2}(?:[.:]\d+)?)\]')


def lrc_entries(lrc_text: str) -> list[tuple[float, str]]:
    """
    All (t_seconds, text) entries of an LRC string, sorted by time.

    Handles several timestamps on one line ("[00:15.0][01:52.2] chorus line")
    and keeps empty entries: an empty timestamp marks where a sung line ends
    (an instrumental starts), which callers use as that line's end.
    """
    entries: list[tuple[float, str]] = []
    for raw in lrc_text.splitlines():
        raw = raw.strip()
        stamps: list[float] = []
        while (m := _LRC_TAG_RE.match(raw)):
            stamps.append(int(m.group(1)) * 60.0 + float(m.group(2).replace(":", ".")))
            raw = raw[m.end():].strip()
        entries.extend((t, raw) for t in stamps)
    return sorted(entries, key=lambda e: e[0])


# Credit lines some LRC sources add ("作词 : Name", "作曲 : Name")
_LRC_CREDIT_RE = re.compile(r'^[\u3040-\u30ff\u4e00-\u9fff]+\s*[:：]')


def is_sung_line(text: str) -> bool:
    """True for an LRC line with real words (not empty, "♪", "..." or a credit)."""
    return bool(re.search(r'[A-Za-zÀ-ÿ]{2,}', text)) and not _LRC_CREDIT_RE.match(text)


def parse_lrc(
    lrc_text: str,
    total_duration: float,
    word_times: dict[int, list[float | None]] | None = None,
) -> list[WordEvent]:
    """
    Convert LRC-format synced lyrics into per-word WordEvents.

    LRC format:  [MM:SS.xx] lyric line text

    Each line spans from its own timestamp to the next entry. Words are spread
    evenly over the line, unless `word_times` (from services.vocal_sync) gives
    their start times from the vocals for that line.
    """
    events: list[WordEvent] = []
    for k, (t_start, t_next, text) in enumerate(parse_lrc_lines(lrc_text, total_duration)):
        words = text.split()
        vocal = (word_times or {}).get(k)
        starts = _vocal_word_starts(list(range(len(words))), len(words), vocal, t_next) if vocal else None
        if starts is None:
            starts = np.linspace(t_start, t_next, len(words) + 1)
        for j, word in enumerate(words):
            events.append(WordEvent(
                start=round(float(starts[j]), 3),
                end=round(float(starts[j + 1]), 3),
                word=word,
                newline=(j == 0),   # first word of each line starts a new lyric row
            ))
    return events


def _vocal_word_starts(
    token_pos: list[int], n: int, vocal: list[float | None], t_limit: float,
) -> np.ndarray | None:
    """
    Start time of each of the n row entries (plus the row end) from the vocal
    times of its LRC tokens; entries between timed tokens are interpolated.

    token_pos[i] is the row position of LRC token i. Times that go backwards
    are dropped; the row ends 0.4 s after its last timed word (within t_limit).
    """
    anchors: dict[int, float] = {}
    last = -np.inf
    for pos, t in zip(token_pos, vocal):
        if t is not None and t > last:
            anchors[pos] = t
            last = t
    if not anchors:
        return None
    entries_left = max(n - max(anchors), 1)  # entries after the last timed word
    anchors[n] = max(min(last + 0.4 * entries_left, t_limit), last + 0.15)
    ks = np.array(sorted(anchors), dtype=float)
    return np.interp(np.arange(n + 1), ks, [anchors[int(k)] for k in ks])


# ── UG inline chords + LRC timing → events ────────────────────────────────────

# A sung line rarely needs more than this per word; caps lines that are
# followed by a long instrumental gap (LRC only gives the next line's start).
_MAX_SECONDS_PER_WORD = 0.6
_MIN_SECONDS_PER_WORD = 0.15  # a chord anchor may not squeeze words shorter than this
_MIN_MATCH = 0.5          # min word similarity to place an LRC line on the sheet
_MIN_MATCH_NEXT = 0.3     # ... when it simply continues where the last line ended


def _match_lrc_line(lrc_words: list[str], sheet_words: list[str], cursor: int) -> int | None:
    """
    Index in the sheet's word stream where an LRC line starts, or None.

    Every start position is scored by word similarity over a window as long as
    the LRC line, so an LRC line may cover half a sheet line or span two.
    Ties go to the first match at or after `cursor` (wrapping around), so a
    repeated verse or a chorus the sheet writes once both land correctly.
    """
    n, total = len(lrc_words), len(sheet_words)
    if not n or not total:
        return None
    best: tuple[float, int] | None = None
    for w in range(total):
        score = SequenceMatcher(None, lrc_words, sheet_words[w:w + n], autojunk=False).ratio()
        if score < (_MIN_MATCH_NEXT if w == cursor else _MIN_MATCH):
            continue
        rank = score + (0.25 if w == cursor else 0.0) - 0.002 * ((w - cursor) % total)
        if best is None or rank > best[0]:
            best = (rank, w)
    return best[1] if best else None


def _chords_onto_words(
    sheet_row: list[tuple[str | None, str]], lrc_tokens: list[str],
) -> list[tuple[str | None, str]]:
    """
    Put a sheet line's chords onto the LRC words of the same line.

    The karaoke shows the LRC text (what is sung, and what the timestamps
    belong to); the sheet only supplies the chords. Sheet words are aligned to
    LRC words, and each chord moves with its word: a chord on a sheet word that
    the LRC lacks goes to the next LRC word; chords between words stay loose.
    """
    sheet_idx = [k for k, (_, w) in enumerate(sheet_row) if w]
    sm = SequenceMatcher(None, [_normalize(sheet_row[k][1]) for k in sheet_idx],
                         [_normalize(t) for t in lrc_tokens], autojunk=False)
    target = [0] * len(sheet_idx)  # LRC word index each sheet word maps to
    for op, j1, j2, i1, i2 in sm.get_opcodes():
        for j in range(j1, j2):
            if op in ("equal", "replace"):
                target[j] = min(i1 + (j - j1) * max(i2 - i1, 1) // (j2 - j1), max(i2 - 1, i1))
            else:  # "delete": sheet word not sung
                target[j] = i1

    # Each chord either sits on an LRC word or is "loose", inserted before
    # LRC word i (i == len(lrc_tokens) means after the last word).
    on_word: dict[int, str] = {}
    loose: list[tuple[int, int, str]] = []  # (insert before word i, sheet order, chord)
    word_no = {k: n for n, k in enumerate(sheet_idx)}
    for k, (chord, word) in enumerate(sheet_row):
        if not chord:
            continue
        if word:
            i = target[word_no[k]]
            if i < len(lrc_tokens) and i not in on_word:
                on_word[i] = chord
            else:
                loose.append((i + 1, k, chord))  # second chord on that word: right after it
        else:
            following = next((n for n, kk in enumerate(sheet_idx) if kk > k), None)
            loose.append((target[following] if following is not None else len(lrc_tokens), k, chord))

    out: list[tuple[str | None, str]] = []
    loose.sort()
    li = 0
    for i, tok in enumerate(lrc_tokens):
        while li < len(loose) and loose[li][0] <= i:
            out.append((loose[li][2], ""))
            li += 1
        out.append((on_word.get(i), tok))
    out += [(c, "") for _, _, c in loose[li:]]
    return out


def build_events_from_ug_and_lrc(
    ug_pairs: list[tuple[str | None, str, bool]],
    lrc_text: str,
    total_duration: float,
    chord_audio_path: str | None = None,
    word_times: dict[int, list[float | None]] | None = None,
) -> tuple[list[WordEvent], list[ChordEvent], int]:
    """
    Combine UG chord-word pairs (chord names + word order) with LRC line
    timestamps, then align the chords to the audio.

    Returns (words, chords, transpose). `transpose` is the semitone shift found
    between the sheet and the recording (0 when no audio is given).

    1. Each LRC line is matched to a span of the sheet's word stream (repeats
       allowed); chord-only sheet lines passed over on the way (intro, solos,
       outro) are kept as instrumental rows.
    2. Every chord gets a time window from its row; chords are then aligned
       to the audio chroma with services.chord_alignment (windows are soft).
    3. Word times inside a line are interpolated between the aligned chord
       times, so each chord sits on the word the sheet puts it on.
       With `word_times` (services.vocal_sync) a line's words take their
       times from the vocals instead.
    """
    lrc_lines = parse_lrc_lines(lrc_text, total_duration)
    if not lrc_lines:
        words, chords = _uniform_from_ug(ug_pairs, total_duration)
        return words, chords, 0

    # Sheet lines as flat index ranges [start, end) into ug_pairs
    line_starts = [i for i, (_, _, first) in enumerate(ug_pairs) if first or i == 0]
    line_ranges = list(zip(line_starts, line_starts[1:] + [len(ug_pairs)]))
    line_of = [0] * len(ug_pairs)
    for L, (a, b) in enumerate(line_ranges):
        for i in range(a, b):
            line_of[i] = L
    word_pos = [i for i, (_, w, _) in enumerate(ug_pairs) if w]  # flat index of each word
    sheet_words = [_normalize(ug_pairs[i][1]) for i in word_pos]

    def chord_only_rows(flat_from: int, flat_to: int, t_lo: float, t_hi: float) -> list:
        """Instrumental rows for the chord-only sheet lines inside [flat_from, flat_to)."""
        found = []
        for a, b in line_ranges:
            if flat_from <= a and b <= flat_to and not any(w for _, w, _ in ug_pairs[a:b]):
                found.append(([(c, w) for c, w, _ in ug_pairs[a:b]], t_lo, t_hi, t_hi, False, None))
        return found

    # rows: (entries [(chord, word)], t_start, t_end_words, t_next_line, is_lyric, vocal_times)
    rows: list[tuple[list[tuple[str | None, str]], float, float, float, bool, list | None]] = []
    cursor_w, cursor_flat, prev_end = 0, 0, 0.0
    vocal_times = word_times or {}
    for line_no, (t_start, t_next, text) in enumerate(lrc_lines):
        lrc_tokens = text.split()
        vocal = vocal_times.get(line_no)
        if vocal and vocal[0] is not None:
            t_start = vocal[0]  # the voice, not the LRC, says when the line starts
        t_end = min(t_next, t_start + max(1.5, _MAX_SECONDS_PER_WORD * len(lrc_tokens)))
        lrc_words = _normalize(text).split()
        w = _match_lrc_line(lrc_words, sheet_words, cursor_w)
        if w is None:
            # not on the sheet: still show the sung line, without chords
            rows.append(([(None, tok) for tok in lrc_tokens], t_start, t_end, t_next, True, vocal))
            prev_end = t_end
            continue
        w_end = min(w + len(lrc_words), len(word_pos))
        a = word_pos[w]
        last = word_pos[w_end - 1]
        # the row runs to the next word if it is on the same sheet line,
        # otherwise to the end of the last word's line (trailing chords)
        if w_end < len(word_pos) and line_of[word_pos[w_end]] == line_of[last]:
            b = word_pos[w_end]
        else:
            b = line_ranges[line_of[last]][1]
        if a >= cursor_flat:
            rows += chord_only_rows(cursor_flat, a, prev_end, t_start + 0.5)
        sheet_row = [(c, wd) for c, wd, _ in ug_pairs[a:b]]
        rows.append((_chords_onto_words(sheet_row, lrc_tokens), t_start, t_end, t_next, True, vocal))
        cursor_w, cursor_flat, prev_end = w_end, b, t_end
    rows += chord_only_rows(cursor_flat, len(ug_pairs), prev_end, total_duration)  # outro

    # Chord list with a first-guess time (entries spread evenly) and a window
    names: list[str] = []
    guesses: list[float] = []
    windows: list[tuple[float, float]] = []
    owner: list[tuple[int, int]] = []  # (row, position in row) of each chord
    for r, (pairs, t0, t1, t_next, lyric, _) in enumerate(rows):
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
    for r, (pairs, t0, t1, t_next, lyric, vocal) in enumerate(rows):
        if not lyric:
            continue
        n = len(pairs)
        # LRC line starts are ground truth: the first word stays there. Chords
        # aligned inside the line move the words they sit on (uneven phrasing).
        # An aligned chord only moves words if every word keeps a plausible
        # length; otherwise the sheet and the audio disagree and the words keep
        # the even LRC spread (the chord keeps its audio time either way).
        k_first = next((k for k, (_, w) in enumerate(pairs) if w), 0)
        words_before = np.cumsum([0] + [1 if w else 0 for _, w in pairs])
        anchors = {k_first: t0, n: t1}  # position in row -> time
        last_k, last_t = k_first, t0
        for k in range(k_first + 1, n):
            c = chord_at.get((r, k))
            if c is None or times_for_chord[c] == guesses[c]:
                continue
            tc = times_for_chord[c]
            room_before = (words_before[k] - words_before[last_k]) * _MIN_SECONDS_PER_WORD
            room_after = (words_before[n] - words_before[k]) * _MIN_SECONDS_PER_WORD
            if last_t + room_before <= tc <= t1 - room_after:
                anchors[k] = tc
                last_k, last_t = k, tc
        ks = np.array(sorted(anchors), dtype=float)
        ts = [anchors[int(k)] for k in ks]
        starts = np.interp(np.arange(n + 1), ks, ts)
        if vocal:  # word times measured on the vocals win over the chord anchors
            token_pos = [k for k, (_, w) in enumerate(pairs) if w]
            measured = _vocal_word_starts(token_pos, n, vocal, t_next)
            if measured is not None:
                starts = measured
        first = True
        for k, (_, word) in enumerate(pairs):
            c = chord_at.get((r, k))
            if c is not None and times_for_chord[c] == guesses[c]:
                times_for_chord[c] = float(starts[k])  # not aligned: sits on its word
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


def parse_lrc_lines(lrc_text: str, total_duration: float) -> list[tuple[float, float, str]]:
    """
    (t_start, t_next, text) per sung LRC line.

    t_next is the next entry's time: the next sung line, or an empty entry that
    marks the end of this one. An end marker too close to fit the words
    (a typo in the LRC) is ignored and the next sung line is used instead.
    """
    entries = lrc_entries(lrc_text)
    lines = []
    for i, (t, text) in enumerate(entries):
        if not is_sung_line(text):
            continue
        later = entries[i + 1:]
        t_next = later[0][0] if later else total_duration
        if later and not is_sung_line(later[0][1]) and t_next - t < _MIN_SECONDS_PER_WORD * len(text.split()):
            t_next = next((tn for tn, txt in later if is_sung_line(txt)), total_duration)
        lines.append((t, t_next, text))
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
