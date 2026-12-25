import os
import re
import tempfile
import time
from pathlib import Path

try:
    import yt_dlp
    _YTDLP_AVAILABLE = True
except ImportError:
    _YTDLP_AVAILABLE = False


def _write_cookies_file() -> str | None:
    """
    Write YouTube cookies from the YOUTUBE_COOKIES env var to a temp file.
    yt-dlp requires cookies as a file path, not a string.
    Returns the temp file path, or None if no cookies are configured.
    """
    cookies_content = os.getenv("YOUTUBE_COOKIES", "").strip()
    if not cookies_content:
        return None
    tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False)
    tmp.write(cookies_content)
    tmp.flush()
    tmp.close()
    return tmp.name


def download_audio(artist: str, title: str, output_dir: str) -> tuple[str, str, str]:
    """
    Search YouTube for '{artist} {title}', download the best audio result,
    convert it to WAV, and return (wav_path, resolved_artist, resolved_title).

    The resolved artist/title are extracted from the actual YouTube video title,
    so typos or approximate queries are corrected automatically.
    Falls back to the original artist/title if parsing fails.

    Requires yt-dlp and ffmpeg to be installed.
    Uses 'ytsearch1:' to take the first YouTube search result automatically.
    """
    if not _YTDLP_AVAILABLE:
        raise RuntimeError("yt-dlp is not installed. Run: pip install yt-dlp")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    query = f"ytsearch1:{artist} {title} official audio"

    video_info: dict = {}

    cookies_file = _write_cookies_file()

    # mweb + cookies + bgutil PO token: the most reliable combination for cloud servers.
    # - cookies: authenticate the session so YouTube doesn't show bot-check interstitials
    # - bgutil: provides the PO token that mweb requires to access audio formats
    # Without cookies, Railway IPs get bot-checked regardless of client.
    ydl_opts: dict = {
        "format": "bestaudio/best",
        "outtmpl": str(out_dir / "upload.%(ext)s"),
        "postprocessors": [{
            "key": "FFmpegExtractAudio",
            "preferredcodec": "wav",
            "preferredquality": "0",
        }],
        # YouTube's JS challenges need a JS runtime; Node is in the Docker image.
        "js_runtimes": {"node": {}},
        "quiet": True,
        "no_warnings": True,
    }

    # Datacenter IPs (Railway) need PO tokens from the bgutil sidecar and the
    # mweb client; from a home connection yt-dlp's default clients just work.
    bgutil_url = os.getenv("BGUTIL_HTTP_API_URL", "").strip()
    if bgutil_url:
        ydl_opts["extractor_args"] = {
            "youtube": {"player_client": ["mweb"]},
            "youtubepot-bgutilhttp": {"base_url": [bgutil_url]},
        }

    if cookies_file:
        ydl_opts["cookiefile"] = cookies_file

    # One search + download pass; YouTube sometimes answers 403 on a format URL,
    # and a fresh extraction usually gets a working one.
    info: dict | None = None
    for attempt in range(1, 4):
        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(query, download=True)
            break
        except yt_dlp.utils.DownloadError as exc:
            if attempt == 3:
                raise
            print(f"[youtube] attempt {attempt} failed ({exc}), retrying")
            time.sleep(2 * attempt)
    if info and "entries" in info and info["entries"]:
        video_info = info["entries"][0] or {}
    elif info:
        video_info = info

    wav_path = out_dir / "upload.wav"
    if not wav_path.exists():
        matches = list(out_dir.glob("*.wav"))
        if not matches:
            raise RuntimeError(f"Download succeeded but no WAV found in {output_dir}")
        wav_path = matches[0]

    resolved_artist, resolved_title = _parse_video_title(
        video_info.get("title", ""),
        video_info.get("artist", ""),
        video_info.get("track", ""),
        artist,
        title,
    )
    print(f"[youtube] Resolved: '{resolved_artist}' — '{resolved_title}'")
    return str(wav_path), resolved_artist, resolved_title


def _parse_video_title(
    yt_title: str,
    yt_artist: str,
    yt_track: str,
    fallback_artist: str,
    fallback_title: str,
) -> tuple[str, str]:
    """
    Extract artist and song title from YouTube metadata.

    yt-dlp populates 'artist' and 'track' fields for music videos from
    YouTube Music metadata. When those are missing we parse the video title
    using common patterns like 'Artist - Song (Official Audio)'.
    """
    # YouTube Music metadata is the most reliable source
    if yt_artist and yt_track:
        return yt_artist.strip(), yt_track.strip()

    if yt_title:
        # Remove common suffixes: (Official Audio), (Official Video), [HD], etc.
        clean = re.sub(
            r'\s*[\(\[](official\s*(audio|video|music\s*video|lyric\s*video)?'
            r'|lyrics?|hd|hq|4k|remaster(ed)?|feat\.?.*?)\s*[\)\]]',
            '', yt_title, flags=re.IGNORECASE,
        ).strip()

        # Most common format: "Artist - Song" or "Artist – Song"
        parts = re.split(r'\s+[-–]\s+', clean, maxsplit=1)
        if len(parts) == 2:
            return parts[0].strip(), parts[1].strip()

    # Nothing parseable — return the original user query unchanged
    return fallback_artist, fallback_title
