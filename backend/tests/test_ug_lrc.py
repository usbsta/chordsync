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


# ── Parsing regressions found on real songs ──────────────────────────────────

from services.chord_lookup import _match_chords_to_lyrics, _UG_CHORD_TAG
from services.lyrics_lookup import consensus_lrc, lrc_problem
from services.transcription import _chords_onto_words, parse_lrc_lines


def test_extended_chord_names_are_kept():
    # "About a Girl": E5 / Em11 / F#7sus4 were silently dropped
    tags = "[ch]E5[/ch] [ch]Em11[/ch] [ch]F#7sus4[/ch] [ch]Am7b5[/ch] [ch]C/G[/ch] [ch]Bbmaj7[/ch]"
    assert _UG_CHORD_TAG.findall(tags) == ["E5", "Em11", "F#7sus4", "Am7b5", "C/G", "Bbmaj7"]


def test_every_chord_of_a_dense_riff_is_kept_in_column_order():
    # 7 chords over 5 words; chord names take columns like the lyrics do
    chord_line = "[ch]E5[/ch] [ch]Em11[/ch] [ch]G[/ch]      [ch]Em11[/ch] [ch]E5[/ch] [ch]Em11[/ch] [ch]G[/ch]"
    pairs = _match_chords_to_lyrics(chord_line, "I    need    an    easy    friend")
    assert [c for c, _ in pairs if c] == ["E5", "Em11", "G", "Em11", "E5", "Em11", "G"]
    assert [w for _, w in pairs if w] == ["I", "need", "an", "easy", "friend"]


def test_short_lyric_line_under_chords_is_lyrics():
    sheet = "[tab][ch]Em[/ch]  [ch]G[/ch]\nI do[/tab]"
    assert [(c, w) for c, w, _ in parse_ug_chord_sheet(sheet)] == [("Em", "I"), ("G", "do")]


def test_chord_line_outside_tab_with_repeat():
    sheet = "[Solo]\n[ch]Am[/ch] [ch]F[/ch] x2\n[tab][ch]C[/ch]\nHello there[/tab]"
    chords = [c for c, w, _ in parse_ug_chord_sheet(sheet) if c and not w]
    assert chords == ["Am", "F", "Am", "F"]


def test_lrc_empty_line_does_not_swallow_the_next_one():
    lrc = "[00:10.00] First line here\n[00:14.84] \n[00:52.21] After the solo\n[00:20.00][01:00.00] Twice sung"
    lines = parse_lrc_lines(lrc, 90.0)
    assert [(t, txt) for t, _, txt in lines] == [
        (10.0, "First line here"), (20.0, "Twice sung"), (52.21, "After the solo"), (60.0, "Twice sung")]
    assert lines[0][1] == 14.84  # the empty entry ends the line before the solo


def test_karaoke_shows_lrc_words_with_sheet_chords():
    sheet = [("G", "You're"), (None, "gonna"), ("D", "be"), (None, "the"), ("Em", "one")]
    out = _chords_onto_words(sheet, "Oh you're gonna be the one".split())
    assert [w for _, w in out if w] == ["Oh", "you're", "gonna", "be", "the", "one"]
    assert dict((w, c) for c, w in out if c) == {"you're": "G", "be": "D", "one": "Em"}


def _lrc(times):
    words = ["first line goes here", "second one follows", "third line is sung", "fourth to end"]
    return "\n".join(f"[00:{t:05.2f}] {w}" for t, w in zip(times, words))


def test_consensus_fixes_a_line_most_versions_place_right():
    versions = [_lrc([15.0, 18.3, 22.0, 25.6])] * 3 + [_lrc([5.1, 18.3, 22.0, 25.6])] * 2
    merged = consensus_lrc(versions[::-1])  # bad versions first: order must not matter
    assert merged.splitlines()[0].startswith("[00:15.00]")


def test_crammed_lrc_is_flagged():
    crammed = _lrc([15.0, 15.2, 15.4, 15.6])
    assert lrc_problem(crammed, 30.0) is not None
    assert lrc_problem(_lrc([15.0, 18.3, 22.0, 25.6]), 30.0) is None


def test_chord_anchor_never_squeezes_words(tmp_path):
    # The audio changes chord at the line start, the sheet puts it on the 5th
    # word: the words must keep a plausible length (Creep, first line).
    path = str(tmp_path / "song.wav")
    make_song(path, ["C", "G"], [5.0, 6.0])
    sheet = "[tab][ch]C[/ch]\nIntro words go[/tab]\n[tab]                     [ch]G[/ch]\nWhen you were here before[/tab]"
    lrc = "[00:01.00] Intro words go\n[00:05.00] When you were here before\n[00:10.00] "
    words, _, _ = build_events_from_ug_and_lrc(parse_ug_chord_sheet(sheet), lrc, 11.0, chord_audio_path=path)
    assert min(w.end - w.start for w in words) >= 0.15


def test_vocal_word_times_override_the_even_spread():
    from services.transcription import parse_lrc
    lrc = "[00:10.00] one two three four\n[00:14.00] next line"
    plain = parse_lrc(lrc, 20.0)
    timed = parse_lrc(lrc, 20.0, word_times={0: [10.4, 10.6, None, 12.0]})
    assert [w.start for w in plain[:4]] == [10.0, 11.0, 12.0, 13.0]
    starts = [w.start for w in timed[:4]]
    assert starts[:2] == [10.4, 10.6] and starts[3] == 12.0
    assert 10.6 < starts[2] < 12.0          # untimed word interpolated
    assert timed[4].start == 14.0           # lines without vocal times keep the LRC
