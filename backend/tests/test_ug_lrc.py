"""UG sheet + LRC merge on a synthetic song with an intro and a repeated chorus."""
from services.chord_lookup import parse_ug_chord_sheet
from services.transcription import build_events_from_ug_and_lrc
from tests.synth import make_song

# Sheet: intro chord line with its label, verse, chorus written once, verse 2.
UG = """[tab][Intro] [ch]Am[/ch] [ch]F[/ch][/tab]
[tab][ch]C[/ch]         [ch]G[/ch]
Walking down the empty road[/tab]
[tab][ch]Am[/ch]        [ch]F[/ch]
Looking for a place to stay[/tab]
[Chorus]
[tab][ch]F[/ch]      [ch]G[/ch]
Oh my love come home[/tab]
[tab][ch]C[/ch]       [ch]Am[/ch]
Shine on me tonight[/tab]
[tab][ch]C[/ch]         [ch]G[/ch]
Second verse is here again[/tab]"""

# Recording: intro 4 s, each line 4 s with a chord change at mid-line, chorus twice.
PLAN = [("Am", 2), ("F", 2),                                   # intro 3-7 s
        ("C", 2), ("G", 2), ("Am", 2), ("F", 2),               # verse 7-15
        ("F", 2), ("G", 2), ("C", 2), ("Am", 2),               # chorus 15-23
        ("F", 2), ("G", 2), ("C", 2), ("Am", 2),               # chorus again 23-31
        ("C", 2), ("G", 2)]                                    # verse 2 31-35
LRC = """[00:07.00] Walking down the empty road
[00:11.00] Looking for a place to stay
[00:15.00] Oh my love come home
[00:19.00] Shine on me tonight
[00:23.00] Oh my love come home
[00:27.00] Shine on me tonight
[00:31.00] Second verse is here again
"""


def test_repeated_chorus_intro_and_timing(tmp_path):
    path = str(tmp_path / "song.wav")
    truth = make_song(path, [c for c, _ in PLAN], [d for _, d in PLAN])
    words, chords, transpose = build_events_from_ug_and_lrc(
        parse_ug_chord_sheet(UG), LRC, 37.0, chord_audio_path=path)

    line_starts = [w.start for w in words if w.newline]
    assert len(line_starts) == 7  # the old merge dropped the repeated chorus (5 of 7)
    # LRC line starts are kept exactly (chord anchors must not move them)
    assert line_starts == [7.0, 11.0, 15.0, 19.0, 23.0, 27.0, 31.0]
    assert transpose == 0

    # Every chord change in the recording is found within 0.4 s with the right name.
    changes = [seg for i, seg in enumerate(truth) if i == 0 or seg[2] != truth[i - 1][2]]
    for start, _, name in changes:
        near = [c for c in chords if abs(c.time - start) < 0.4]
        assert near and near[0].chord == name, (start, name, [(c.time, c.chord) for c in chords])

    # The chord stays on the word the sheet puts it on ("G" over "down", 9 s).
    g_word = next(w for w in words if w.word == "down")
    assert abs(g_word.start - 9.0) < 0.4
