"""Chord alignment on synthetic songs (run: cd backend && python -m pytest tests)."""
import numpy as np
import pytest

from services import chord_alignment as ca
from services.chord_detection import _detect_with_librosa
from tests.synth import frame_accuracy, make_song

VERSE = ["C", "G", "Am", "F"]
CHORUS = ["F", "G", "C", "Am", "F", "G7", "C", "C"]
SONG = VERSE * 4 + CHORUS * 2 + VERSE * 4 + CHORUS * 3  # ~160 s, longer than the old 2 min cap


@pytest.fixture(scope="module")
def song(tmp_path_factory):
    durations = list(np.random.default_rng(1).choice([1.5, 2.0, 2.0, 3.0], size=len(SONG)))
    path = str(tmp_path_factory.mktemp("audio") / "song.wav")
    truth = make_song(path, SONG, durations)
    chroma, times = ca.compute_chroma(path)
    return dict(path=path, durations=durations, truth=truth, chroma=chroma, times=times)


def _segments(aligned):
    return [(a.start, a.end, a.chord) for a in aligned]


def test_full_sequence(song):
    out = ca.align_sequence(SONG, song["chroma"], song["times"])
    assert frame_accuracy(song["truth"], _segments(out)) > 0.95


def test_sheet_writes_each_section_once(song):
    out = ca.align_sequence(VERSE + CHORUS, song["chroma"], song["times"])
    assert frame_accuracy(song["truth"], _segments(out)) > 0.95


def test_sequence_with_extra_and_missing_chord(song):
    # The old cyclic mapping got ~12 % right after a single extra boundary.
    bad = SONG[:10] + ["Dm"] + SONG[10:30] + SONG[31:]
    out = ca.align_sequence(bad, song["chroma"], song["times"])
    assert frame_accuracy(song["truth"], _segments(out)) > 0.95


def test_free_detection_covers_whole_song(song):
    events = _detect_with_librosa(song["path"])
    changes = [(e.time, e.chord) for e in events]
    assert events[-1].time > 140  # the old fallback stopped at 120 s
    # G7 is outside the 24 triads, so the ceiling is below 100 %
    assert frame_accuracy(song["truth"], changes) > 0.85


def test_transposition_detected(song, tmp_path):
    path = str(tmp_path / "capo2.wav")
    truth = make_song(path, SONG, song["durations"], shift=2)
    chroma, times = ca.compute_chroma(path)
    assert ca.estimate_transposition(SONG, chroma) == 2
    assert ca.estimate_transposition(SONG, song["chroma"]) == 0
    out = ca.align_sequence(SONG, chroma, times, shift=2)
    assert frame_accuracy(truth, _segments(out)) > 0.95


@pytest.mark.parametrize("name,notes", [
    ("Am", {9, 0, 4}), ("G7", {7, 11, 2, 5}), ("Bbmaj7", {10, 2, 5, 9}),
    ("D/F#", {2, 6, 9}), ("Csus4", {0, 5, 7}), ("F#m7b5", {6, 9, 0, 4}),
])
def test_chord_templates(name, notes):
    t = ca.chord_template(name)
    assert set(np.flatnonzero(t)) == notes


def test_wrong_sheet_fits_worse_than_audio(song):
    free = ca.mean_fit(ca.decode_free(song["chroma"], song["times"]), song["chroma"], song["times"])
    right = ca.mean_fit(ca.align_sequence(SONG, song["chroma"], song["times"]), song["chroma"], song["times"])
    junk = ["C#", "E", "D#", "A#", "G#", "B", "F#", "D", "A", "E", "C#", "F"] * 3
    k = ca.estimate_transposition(junk, song["chroma"])
    wrong = ca.mean_fit(ca.align_sequence(junk, song["chroma"], song["times"], k), song["chroma"], song["times"], k)
    assert right > free - 0.025  # kept (jobs.WEB_SHEET_MAX_GAP)
    assert wrong < free - 0.025  # rejected
