import re
import unicodedata
from difflib import SequenceMatcher

import numpy as np
import requests
from bs4 import BeautifulSoup, Comment

try:
    import syncedlyrics as _syncedlyrics
    _SYNCEDLYRICS_AVAILABLE = True
except ImportError:
    _SYNCEDLYRICS_AVAILABLE = False

_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    )
}

_MIN_WORDS = 10


_LRCLIB_SEARCH = "https://lrclib.net/api/search"
_DURATION_TOLERANCE = 6.0  # seconds between an LRC's track length and the audio


def fetch_synced_lyrics(artist: str, title: str, duration: float | None = None) -> str | None:
    """
    Fetch time-synced lyrics in LRC format, or None.

    LRCLib is asked first because it lists every version of a song with its
    track length: the version whose length matches the audio (`duration`) and
    whose timestamps are plausible wins. syncedlyrics (Musixmatch, NetEase, ...)
    is the fallback; its answer is used only if it also looks plausible, unless
    nothing better exists.

    LRC format: [MM:SS.xx] line of lyrics
    """
    candidates = _lrclib_candidates(artist, title)
    if duration:
        candidates.sort(key=lambda c: abs(c[0] - duration))
        candidates = [c for c in candidates if abs(c[0] - duration) <= _DURATION_TOLERANCE]
    good = [lrc for _, lrc in candidates if not lrc_problem(lrc, duration)]
    if good:
        print(f"[lyrics] Synced LRC from LRCLib ({len(good)} versions) for: {title} — {artist}")
        return consensus_lrc(good)

    fallback = _from_syncedlyrics(artist, title)
    if fallback:
        problem = lrc_problem(fallback, duration)
        if not problem or not candidates:
            if problem:
                print(f"[lyrics] Using synced LRC despite: {problem}")
            print(f"[lyrics] Synced LRC found for: {title} — {artist}")
            return fallback
    if candidates:
        print(f"[lyrics] Using LRCLib LRC despite: {lrc_problem(candidates[0][1], duration)}")
        return candidates[0][1]
    return None


def lrc_problem(lrc: str, duration: float | None = None) -> str | None:
    """Why an LRC looks wrong (lines crammed together, runs past the audio), or None."""
    from services.transcription import is_sung_line, lrc_entries

    entries = lrc_entries(lrc)
    sung = [i for i, (_, text) in enumerate(entries) if is_sung_line(text)]
    if len(sung) < 3:
        return "fewer than 3 sung lines"
    # a sung line needs time to be sung: ~0.1 s per word at the very least
    crammed = sum(
        1 for i in sung
        if i + 1 < len(entries)
        and entries[i + 1][0] - entries[i][0] < 0.1 * len(entries[i][1].split())
    )
    if crammed >= 3:
        return f"{crammed} lines crammed together"
    if duration and entries[-1][0] > duration + 2.0:
        return "timestamps run past the end of the audio"
    return None


_SAME_SYNC = 1.0   # versions whose typical offset is below this agree with each other


def consensus_lrc(versions: list[str]) -> str:
    """
    Merge several LRC versions of the same song into one.

    Shared versions often copy each other's mistakes (one line placed 10 s
    early), so taking any single one is risky. The version closest to all the
    others is the base; each of its lines then gets the median time of that
    line across the versions that agree with the base overall (different
    edits of the song, offset by seconds everywhere, are left out).
    """
    from services.transcription import lrc_entries

    if len(versions) == 1:
        return versions[0]
    parsed = [lrc_entries(v) for v in versions]
    keys = [[_norm_line(text) for _, text in entries] for entries in parsed]

    def line_offsets(a: int, b: int) -> dict[int, float]:
        """Time of version b minus version a, per line of a that both share."""
        sm = SequenceMatcher(None, keys[a], keys[b], autojunk=False)
        out: dict[int, float] = {}
        for i, j, n in sm.get_matching_blocks():
            for k in range(n):
                if keys[a][i + k]:
                    out[i + k] = parsed[b][j + k][0] - parsed[a][i + k][0]
        return out

    def distance(a: int, b: int) -> float:
        offs = line_offsets(a, b)
        if len(offs) < 3:
            return 10.0
        return min(float(np.median(np.abs(list(offs.values())))), 10.0)

    n = len(parsed)
    base = min(range(n), key=lambda a: sum(distance(a, b) for b in range(n) if b != a))
    peers = [b for b in range(n) if b != base and distance(base, b) < _SAME_SYNC]
    shifts: dict[int, list[float]] = {}
    for b in peers:
        for i, off in line_offsets(base, b).items():
            shifts.setdefault(i, []).append(off)

    lines = []
    for i, (t, text) in enumerate(parsed[base]):
        t += float(np.median(shifts[i] + [0.0])) if i in shifts else 0.0
        lines.append((max(t, 0.0), text))
    lines.sort(key=lambda e: e[0])
    return "\n".join(f"[{int(t // 60):02d}:{t % 60:05.2f}] {text}".rstrip() for t, text in lines)


def _norm_line(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", text.lower()).strip()


def _clean_title(title: str) -> str:
    """'About A Girl (Remastered)' / "'Riptide' Official Video" -> the bare song title."""
    title = re.sub(r"[\(\[][^\)\]]*[\)\]]", " ", title)
    title = re.sub(r"\b(official|music|lyric|audio|video|remaster(ed)?|hd|4k)\b", " ", title, flags=re.IGNORECASE)
    title = re.sub(r"\s+-\s+.*$", "", title)  # "Song - 2009 Remaster"
    return re.sub(r"[\s'\"]+", " ", title).strip()


def _lrclib_candidates(artist: str, title: str) -> list[tuple[float, str]]:
    """(track_length_s, synced_lrc) for every LRCLib version of the song."""
    try:
        res = requests.get(
            _LRCLIB_SEARCH,
            params={"track_name": _clean_title(title), "artist_name": artist},
            headers=_HEADERS, timeout=10,
        )
        if not res.ok:
            return []
        return [
            (float(item.get("duration") or 0), item["syncedLyrics"])
            for item in res.json()
            if isinstance(item, dict) and item.get("syncedLyrics")
        ]
    except (requests.RequestException, ValueError) as e:
        print(f"[lyrics] LRCLib search failed: {e}")
        return []


def _from_syncedlyrics(artist: str, title: str) -> str | None:
    """Musixmatch / LRCLib / NetEase via the `syncedlyrics` library."""
    if not _SYNCEDLYRICS_AVAILABLE:
        return None
    try:
        # syncedlyrics expects the query as "{title} {artist}"
        lrc = _syncedlyrics.search(f"{title} {artist}")
        return lrc if lrc and lrc.strip() else None
    except Exception as e:
        print(f"[lyrics] syncedlyrics search failed: {e}")
        return None


def fetch_lyrics(artist: str, title: str) -> str | None:
    """
    Fetch song lyrics from multiple sources, in priority order.
    Returns the first result with enough words, or None.
    """
    for fetcher in [_from_lyrics_ovh, _from_azlyrics]:
        try:
            result = fetcher(artist, title)
            if result and len(result.split()) >= _MIN_WORDS:
                return result
        except Exception as e:
            print(f"[lyrics] {fetcher.__name__} failed: {e}")
    return None


def _from_lyrics_ovh(artist: str, title: str) -> str | None:
    """lyrics.ovh — free public API, no key required."""
    res = requests.get(
        f"https://api.lyrics.ovh/v1/{artist}/{title}",
        headers=_HEADERS,
        timeout=10,
    )
    if res.ok:
        res.encoding = res.apparent_encoding or "utf-8"
        return res.json().get("lyrics")
    return None


def _from_azlyrics(artist: str, title: str) -> str | None:
    """
    AZLyrics — very wide English-song coverage, no API key needed.

    URL pattern: azlyrics.com/lyrics/{artist_nohyphens}/{title_nohyphens}.html
    The lyrics live in an unclassed <div> that immediately follows the
    licensing comment ("Usage of azlyrics.com content by any third-party...").
    """
    slug_artist = re.sub(r"[^a-z0-9]", "", _slugify(artist))
    slug_title  = re.sub(r"[^a-z0-9]", "", _slugify(title))
    url = f"https://www.azlyrics.com/lyrics/{slug_artist}/{slug_title}.html"

    res = requests.get(url, headers=_HEADERS, timeout=10)
    if not res.ok:
        return None

    soup = BeautifulSoup(res.text, "html.parser")

    # The lyrics block follows the "Sorry about that" licensing comment
    for node in soup.find_all(string=lambda t: isinstance(t, Comment)):
        if "Sorry about that" in node:
            lyrics_div = node.find_next_sibling("div")
            if lyrics_div:
                return lyrics_div.get_text("\n").strip()

    return None


def _slugify(text: str) -> str:
    text = unicodedata.normalize("NFKD", text)
    text = text.encode("ascii", "ignore").decode("ascii")
    text = text.lower().strip()
    text = re.sub(r"[^\w\s-]", "", text)
    text = re.sub(r"[\s_]+", "-", text)
    return text.strip("-")
