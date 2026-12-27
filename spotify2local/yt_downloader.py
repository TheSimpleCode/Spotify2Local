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
import subprocess
import sys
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
# Title validation — prevent downloading wrong content
# ---------------------------------------------------------------------------

# Common function words that carry no meaning for title matching.
_STOPWORDS = frozenset({
    # German function words (≥ 3 chars that pass the length filter)
    "der", "die", "das", "ein", "eine", "und", "oder", "auf", "aus",
    "bei", "dem", "den", "des", "nach", "vom", "zum", "zur", "sich",
    # English function words
    "the", "and", "for", "with", "from", "not", "but", "this", "that",
    # Music / video noise words
    "official", "audio", "video", "lyrics", "music",
})


def _significant_words(text: str) -> set[str]:
    """Extract meaningful words for title comparison.

    Returns lowercase words that are either pure digits (any length, so
    chapter numbers like ``"3"`` are kept) or at least 3 characters long
    and not in :data:`_STOPWORDS`.
    """
    words = set(re.split(r"\W+", text.lower()))
    return {
        w for w in words
        if w and w not in _STOPWORDS and (w.isdigit() or len(w) >= 3)
    }


# ---------------------------------------------------------------------------
# Progress parsing — extract download progress from yt-dlp output
# ---------------------------------------------------------------------------

# Matches: [download] Downloading item 3 of 19
_RE_PLAYLIST_ITEM = re.compile(
    r"\[download\]\s+Downloading item\s+(\d+)\s+of\s+(\d+)"
)

# Matches: [download]  45.3% of ... or [download] 100% of ...
_RE_DOWNLOAD_PERCENT = re.compile(
    r"\[download\]\s+(\d+(?:\.\d+)?)%\s+of\s+"
)


def _parse_progress_line(line: str) -> dict | None:
    """Parse a single yt-dlp stdout line for progress information.

    Returns a dict with structured progress info, or ``None`` for
    non-progress lines.

    Two kinds of progress are recognised:

    - ``playlist_item``: which item in a playlist is being downloaded.
      Keys: ``type``, ``item`` (int), ``total`` (int).
    - ``download_percent``: how far the current file download is.
      Keys: ``type``, ``percent`` (float, 0–100).
    """
    m = _RE_PLAYLIST_ITEM.search(line)
    if m:
        return {
            "type": "playlist_item",
            "item": int(m.group(1)),
            "total": int(m.group(2)),
        }

    m = _RE_DOWNLOAD_PERCENT.search(line)
    if m:
        return {
            "type": "download_percent",
            "percent": float(m.group(1)),
        }

    return None


def _build_match_title(track_name: str) -> str | None:
    """Build a regex for yt-dlp's ``match_title`` / ``--match-title``.

    The regex requires **all** significant words from *track_name* to
    appear in the YouTube video title (case-insensitive look-aheads).
    This prevents downloading wrong content when metadata search returns
    a similarly named but different track — common with audiobook chapters
    from the same series (e.g. "Olchi-Detektive 5" instead of
    "Olchi-Detektive 1").

    Returns ``None`` when no significant words can be extracted, in which
    case callers should skip validation entirely.
    """
    words = _significant_words(track_name)
    if not words:
        return None
    # Sort for deterministic output (makes testing easier).
    parts = [f"(?=.*\\b{re.escape(w)}\\b)" for w in sorted(words)]
    return "".join(parts)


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
    audiobooks is indexed) and fall back to regular YouTube.  When cookies
    are set, the download functions use yt-dlp's CLI subprocess which
    handles EJS runtime setup and format selection automatically.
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


def _run_yt_dlp_cli(
    url: str,
    outtmpl: str,
    cookies_from_browser: str,
    extra_cli_args: list[str] | None = None,
    progress_callback: callable | None = None,
) -> bool:
    """Download via yt-dlp CLI subprocess.

    The CLI handles cookie authentication and JS challenges (via Node.js)
    correctly, whereas the Python API does not properly initialize the
    JS runtime.  Using the CLI guarantees the same behaviour as running
    ``yt-dlp`` from the terminal, which is known to work.

    When *progress_callback* is provided, stdout is streamed line by line
    and each progress line is parsed and forwarded.  The ``--quiet`` and
    ``--no-warnings`` flags are omitted so yt-dlp prints its progress.

    Returns ``True`` when yt-dlp exits with code 0.
    """
    cmd = [
        sys.executable, "-m", "yt_dlp",
        "--cookies-from-browser", cookies_from_browser,
        "-x", "--audio-format", "mp3", "--audio-quality", "192",
        "--sleep-interval", "5", "--max-sleep-interval", "15",
        "-o", outtmpl,
    ]

    if not progress_callback:
        cmd.extend(["--quiet", "--no-warnings"])

    if extra_cli_args:
        cmd.extend(extra_cli_args)
    cmd.append(url)

    if progress_callback:
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True,
        )
        for line in proc.stdout:
            info = _parse_progress_line(line)
            if info:
                progress_callback(info)
        return proc.wait() == 0

    result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    return result.returncode == 0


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

    outtmpl = str(output_path / f"{safe_name}.%(ext)s")

    # Title validation: require all significant words from the track name
    # to appear in the found video's title.  This prevents downloading
    # wrong content (e.g. audiobook chapters from a different volume).
    match_re = _build_match_title(track_name)

    # -------------------------------------------------------------------
    # Cookie-authenticated path: use yt-dlp CLI subprocess.
    # The CLI correctly initializes the EJS JS-runtime (--remote-components),
    # which the Python API does not.
    # -------------------------------------------------------------------
    if cookies_from_browser:
        for search_url, extra_opts in search_queries:
            cli_args: list[str] = []
            if match_re:
                cli_args.extend(["--match-title", match_re])
            if extra_opts.get("playlistend"):
                cli_args.extend(["--playlist-end", str(extra_opts["playlistend"])])
            if extra_opts.get("playlist_items"):
                cli_args.extend(["--playlist-items", extra_opts["playlist_items"]])

            _run_yt_dlp_cli(search_url, outtmpl, cookies_from_browser, cli_args)

            if expected_mp3.exists():
                return str(expected_mp3)

        raise RuntimeError(
            f"yt-dlp failed to download '{track_name}': all search variants failed"
        )

    # -------------------------------------------------------------------
    # Non-authenticated path: use yt-dlp Python API (no EJS needed).
    # -------------------------------------------------------------------
    base_opts: dict = {
        "format": "bestaudio/best",
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "mp3",
                "preferredquality": "192",
            }
        ],
        "outtmpl": outtmpl,
        "quiet": True,
        "no_warnings": True,
        "writethumbnail": False,
        "writeinfojson": False,
    }
    if match_re:
        base_opts["match_title"] = match_re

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
    progress_callback: callable | None = None,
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

    outtmpl = str(output_path / f"{safe_name}.%(ext)s")

    # -------------------------------------------------------------------
    # Direct playlist URL: download each track with its own filename.
    # This is the most reliable approach for YouTube Music Premium content
    # (audiobooks, albums behind the paywall).
    # -------------------------------------------------------------------
    if custom_query and custom_query.startswith("http"):
        playlist_outtmpl = str(output_path / "%(title)s.%(ext)s")

        if cookies_from_browser:
            _run_yt_dlp_cli(
                custom_query, playlist_outtmpl, cookies_from_browser,
                progress_callback=progress_callback,
            )
        else:
            try:
                with yt_dlp.YoutubeDL({
                    "format": "bestaudio/best",
                    "postprocessors": [{
                        "key": "FFmpegExtractAudio",
                        "preferredcodec": "mp3",
                        "preferredquality": "192",
                    }],
                    "outtmpl": playlist_outtmpl,
                    "quiet": True,
                    "no_warnings": True,
                }) as ydl:
                    ydl.download([custom_query])
            except Exception:
                pass

        mp3_files = sorted(output_path.glob("*.mp3"))
        if mp3_files:
            return str(mp3_files[0])
        return None

    # -------------------------------------------------------------------
    # Cookie-authenticated path: use yt-dlp CLI subprocess.
    # -------------------------------------------------------------------
    if cookies_from_browser:
        for raw_q in raw_queries:
            for search_url, extra_opts in _make_search_queries(raw_q, cookies_from_browser):
                cli_args: list[str] = []
                if extra_opts.get("playlistend"):
                    cli_args.extend(["--playlist-end", str(extra_opts["playlistend"])])
                if extra_opts.get("playlist_items"):
                    cli_args.extend(["--playlist-items", extra_opts["playlist_items"]])

                _run_yt_dlp_cli(search_url, outtmpl, cookies_from_browser, cli_args,
                               progress_callback=progress_callback)

                if expected_mp3.exists():
                    return str(expected_mp3)

        return None

    # -------------------------------------------------------------------
    # Non-authenticated path: use yt-dlp Python API.
    # -------------------------------------------------------------------
    base_opts: dict = {
        "format": "bestaudio/best",
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "mp3",
                "preferredquality": "192",
            }
        ],
        "outtmpl": outtmpl,
        "quiet": True,
        "no_warnings": True,
        "writethumbnail": False,
        "writeinfojson": False,
    }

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


# ---------------------------------------------------------------------------
# Direct URL download
# ---------------------------------------------------------------------------

def download_url(
    url: str,
    output_dir: str | Path,
    cookies_from_browser: str | None = None,
    progress_callback: callable | None = None,
) -> list[str]:
    """Download audio from a URL (video or playlist) into *output_dir*.

    Each track is saved with its original title as filename.  This is the
    backend for the ``^U`` shortcut in the TUI which lets the user paste
    any YouTube / YouTube Music URL and choose the target folder.

    Args:
        url:                 The URL to download (video, playlist, album).
        output_dir:          Directory where MP3 files are saved.
        cookies_from_browser: Browser name for cookie authentication, or
                              ``None`` for unauthenticated downloads.
        progress_callback:   Optional callable receiving progress dicts
                             (see :func:`_parse_progress_line`).

    Returns:
        A list of absolute paths to the downloaded MP3 files, or an empty
        list if the download failed.
    """
    import yt_dlp  # noqa: PLC0415

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    outtmpl = str(output_path / "%(title)s.%(ext)s")

    if cookies_from_browser:
        _run_yt_dlp_cli(
            url, outtmpl, cookies_from_browser,
            progress_callback=progress_callback,
        )
    else:
        try:
            with yt_dlp.YoutubeDL({
                "format": "bestaudio/best",
                "postprocessors": [{
                    "key": "FFmpegExtractAudio",
                    "preferredcodec": "mp3",
                    "preferredquality": "192",
                }],
                "outtmpl": outtmpl,
                "quiet": True,
                "no_warnings": True,
            }) as ydl:
                ydl.download([url])
        except Exception:
            pass

    mp3_files = sorted(output_path.glob("*.mp3"))
    return [str(f) for f in mp3_files]
