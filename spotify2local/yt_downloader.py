"""
yt_downloader.py
~~~~~~~~~~~~~~~~
Handles searching for tracks on YouTube and downloading them as MP3 files
using yt-dlp.

Responsibilities:
- Sanitize file names to remove characters that are illegal on common
  operating systems (Windows, macOS, Linux).
- Skip the download if the target MP3 already exists (idempotent).
- Configure yt-dlp to extract the best audio and convert it to MP3.
- Return the full path of the downloaded file so callers can tag it.
"""

from __future__ import annotations

import re
from pathlib import Path


# ---------------------------------------------------------------------------
# File-name sanitization
# ---------------------------------------------------------------------------

# Characters that are forbidden in file names on Windows, macOS, or Linux.
_ILLEGAL_CHARS_RE = re.compile(r'[<>:"/\\|?*]')


def sanitize_filename(name: str) -> str:
    """
    Remove characters that are illegal in file names on major operating
    systems and strip leading/trailing whitespace.

    Illegal characters removed: ``< > : " / \\ | ? *``

    Args:
        name: The raw string to sanitize (e.g. a track title).

    Returns:
        A sanitized string safe to use as a file name.

    Examples:
        >>> sanitize_filename('AC/DC: Highway to Hell')
        'ACDC Highway to Hell'
        >>> sanitize_filename('What "is" this?')
        'What is this'
    """
    sanitized = _ILLEGAL_CHARS_RE.sub("", name)
    return sanitized.strip()


# ---------------------------------------------------------------------------
# Downloading
# ---------------------------------------------------------------------------

def _make_search_queries(
    raw_query: str, cookies_from_browser: str | None
) -> list[tuple[str, dict]]:
    """Return a list of ``(search_url, extra_ydl_opts)`` to try in order.

    When *raw_query* is a URL (starts with ``http``), it is passed through
    to yt-dlp as-is — this lets users paste YouTube Music or YouTube URLs
    directly into the search field.

    When *cookies_from_browser* is set the user has YouTube Music Premium,
    so we search YouTube Music first (where Premium-only content like
    audiobooks is indexed) and fall back to regular YouTube.  Format
    selection is handled globally by :func:`_apply_cookie_opts`, which
    removes the explicit format so yt-dlp can use its default player
    clients (TVHTML5 returns working stream URLs for Premium content).
    """
    from urllib.parse import quote_plus

    # Direct URL — pass through without search wrapping
    if raw_query.startswith("http"):
        return [(raw_query, {})]

    clean_q = re.sub(r'[\[\]:!&?()]', ' ', raw_query)
    queries: list[tuple[str, dict]] = []

    if cookies_from_browser:
        queries.append((
            f"https://music.youtube.com/search?q={quote_plus(clean_q)}",
            {
                "playlistend": 1,
                "playlist_items": "1",
            },
        ))

    queries.append((f"ytsearch1:{clean_q}", {}))
    return queries


def _apply_cookie_opts(ydl_opts: dict, cookies_from_browser: str | None) -> None:
    """Add cookie-auth and rate-limiting options when *cookies_from_browser* is set.

    The option values mirror yt-dlp's own CLI parser (verified via
    ``yt_dlp.parse_options``).  In particular:

    * ``remote_components`` **must** be a list of ``"component:source"``
      strings — a dict is silently ignored, which prevents the EJS JS
      runtime from loading and causes *all* downloads to fail with
      "Requested format is not available".
    * ``cookiesfrombrowser`` uses the full 4-tuple the CLI produces.
    * The ``format`` key is left untouched (``bestaudio/best`` from the
      caller's *base_opts*) — the same value the CLI sets with ``-x``.
    * No ``extractor_args`` / ``player_client`` override — the EJS
      runtime replaces deno, so yt-dlp's default player clients work.
    """
    if not cookies_from_browser:
        return
    ydl_opts["cookiesfrombrowser"] = (cookies_from_browser, None, None, None)
    # EJS challenge solver — must be a list, NOT a dict.
    ydl_opts["remote_components"] = ["ejs:github"]
    # Keep format as-is (bestaudio/best) — don't pop it.
    # Don't set extractor_args/player_client — defaults work with EJS.
    # Rate-limiting to avoid IP bans when authenticated
    ydl_opts["sleep_interval"] = 5
    ydl_opts["max_sleep_interval"] = 15


def download_track(
    track_name: str,
    artist: str,
    output_dir: str | Path = "downloads",
    cookies_from_browser: str | None = None,
) -> str | None:
    """
    Search YouTube for ``"{artist} {track_name} official audio"`` and
    download the first result as an MP3 file.

    The function is *idempotent*: if an MP3 with the expected file name
    already exists in ``output_dir`` it is returned immediately without
    re-downloading.

    Args:
        track_name: Title of the track (e.g. ``"Bohemian Rhapsody"``).
        artist:     Primary artist name (e.g. ``"Queen"``).
        output_dir: Directory where MP3 files are saved.
                    Defaults to ``"downloads"`` in the current working dir.

    Returns:
        The absolute path to the downloaded (or already existing) MP3 file,
        or ``None`` if the download failed.
    """
    # Lazy import so that projects that don't need yt-dlp can still import
    # the sanitize_filename helper without paying the yt-dlp import cost.
    import yt_dlp  # noqa: PLC0415

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Build a safe file name from artist + track name
    safe_name = sanitize_filename(f"{artist} - {track_name}")
    expected_mp3 = output_path / f"{safe_name}.mp3"

    # Skip if already downloaded
    if expected_mp3.exists():
        return str(expected_mp3)

    # Build search queries — YouTube Music first when cookies available
    search_queries = _make_search_queries(
        f"{artist} {track_name}", cookies_from_browser
    )

    # yt-dlp options:
    #   - format: best available audio
    #   - postprocessors: convert to MP3 via ffmpeg
    #   - outtmpl: output file name template (without extension)
    #   - quiet / no_warnings: suppress console noise (rich handles output)
    base_opts: dict = {
        "format": "bestaudio/best",
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "mp3",
                "preferredquality": "192",
            }
        ],
        # yt-dlp appends the correct extension automatically
        "outtmpl": str(output_path / f"{safe_name}.%(ext)s"),
        "quiet": True,
        "no_warnings": True,
        # Do not write any extra metadata/thumbnail files
        "writethumbnail": False,
        "writeinfojson": False,
    }

    _apply_cookie_opts(base_opts, cookies_from_browser)

    last_exc: Exception | None = None
    for search_url, extra_opts in search_queries:
        ydl_opts = {**base_opts, **extra_opts}
        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                ydl.download([search_url])
        except yt_dlp.utils.DownloadError as exc:
            last_exc = exc
            continue

        if expected_mp3.exists():
            return str(expected_mp3)

    # All search variants failed
    if last_exc is not None:
        raise RuntimeError(
            f"yt-dlp failed to download '{track_name}': {last_exc}"
        ) from last_exc

    return None


# ---------------------------------------------------------------------------
# Complete album / audiobook download (fallback)
# ---------------------------------------------------------------------------

def download_complete_album(
    artist: str,
    album: str,
    output_dir: str | Path = "downloads",
    custom_query: str | None = None,
    cookies_from_browser: str | None = None,
) -> str | None:
    """
    Search YouTube for a complete album or audiobook and download it as a
    single MP3 file.  This is intended as a fallback when individual track
    downloads fail (e.g. for audiobook chapters that don't exist as separate
    YouTube videos).

    The function tries multiple search query variants to maximise the chance
    of finding a full-length upload:

    1. ``"{artist} {album} Hörbuch komplett"``  (German audiobooks)
    2. ``"{artist} {album} full audiobook"``    (English audiobooks)
    3. ``"{artist} {album}"``                   (plain search)

    Args:
        artist:     Primary artist / author name.
        album:      Album or audiobook title.
        output_dir: Directory where the MP3 file is saved.

    Returns:
        The absolute path to the downloaded MP3 file, or ``None`` if every
        search variant failed or *album* was empty.
    """
    if not album:
        return None

    import yt_dlp  # noqa: PLC0415

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    safe_name = sanitize_filename(f"{artist} - {album}")
    expected_mp3 = output_path / f"{safe_name}.mp3"

    # Idempotent: skip if already downloaded
    if expected_mp3.exists():
        return str(expected_mp3)

    # Build search queries — custom query replaces the defaults
    if custom_query:
        raw_queries = [custom_query]
    else:
        raw_queries = [
            f"{artist} {album} Hörbuch komplett",
            f"{artist} {album} full audiobook",
            f"{artist} {album}",
        ]

    base_opts: dict = {
        "format": "bestaudio/best",
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "mp3",
                "preferredquality": "192",
            }
        ],
        "outtmpl": str(output_path / f"{safe_name}.%(ext)s"),
        "quiet": True,
        "no_warnings": True,
        "writethumbnail": False,
        "writeinfojson": False,
    }

    _apply_cookie_opts(base_opts, cookies_from_browser)

    for raw_q in raw_queries:
        for search_url, extra_opts in _make_search_queries(raw_q, cookies_from_browser):
            ydl_opts = {**base_opts, **extra_opts}
            try:
                with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                    ydl.download([search_url])
            except Exception:
                continue

            if expected_mp3.exists():
                return str(expected_mp3)

    return None
