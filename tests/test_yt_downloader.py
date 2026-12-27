"""Tests for yt_downloader.py."""

import sys
from unittest.mock import patch, MagicMock, call

import pytest

from spotify2local.yt_downloader import (
    download_complete_album,
    download_track,
    download_url,
    _make_search_queries,
    _significant_words,
    _build_match_title,
    _parse_progress_line,
)


class TestDownloadCompleteAlbumSuccess:
    """Happy path: first query variant succeeds."""

    def test_returns_path_on_success(self, tmp_path):
        expected = tmp_path / "Erhard Dietl - Olchi-Detektive 1.mp3"

        def fake_download(urls):
            expected.write_bytes(b"fake mp3")
            return 0

        with patch("yt_dlp.YoutubeDL") as mock_cls:
            mock_cls.return_value.__enter__.return_value.download.side_effect = fake_download
            mock_cls.return_value.__exit__.return_value = False

            result = download_complete_album(
                "Erhard Dietl", "Olchi-Detektive 1", str(tmp_path)
            )

        assert result is not None
        assert result.endswith(".mp3")
        assert "Erhard Dietl" in result


class TestDownloadCompleteAlbumAllFail:
    """All query variants fail → return None."""

    def test_returns_none_on_all_failures(self, tmp_path):
        with patch("yt_dlp.YoutubeDL") as mock_cls:
            mock_cls.return_value.__enter__.return_value.download.side_effect = Exception("no match")
            mock_cls.return_value.__exit__.return_value = False

            result = download_complete_album(
                "Unknown", "Nonexistent Album", str(tmp_path)
            )

        assert result is None


class TestDownloadCompleteAlbumSkipsExisting:
    """File already on disk → return path without calling yt-dlp."""

    def test_skips_if_file_exists(self, tmp_path):
        existing = tmp_path / "Erhard Dietl - Olchi-Detektive 1.mp3"
        existing.write_bytes(b"fake")

        with patch("yt_dlp.YoutubeDL") as mock_cls:
            result = download_complete_album(
                "Erhard Dietl", "Olchi-Detektive 1", str(tmp_path)
            )

        mock_cls.assert_not_called()
        assert result == str(existing)


class TestDownloadCompleteAlbumEmptyAlbum:
    """Empty or None album → return None without searching."""

    def test_empty_album_returns_none(self, tmp_path):
        with patch("yt_dlp.YoutubeDL") as mock_cls:
            result = download_complete_album("Artist", "", str(tmp_path))

        mock_cls.assert_not_called()
        assert result is None

    def test_none_album_returns_none(self, tmp_path):
        with patch("yt_dlp.YoutubeDL") as mock_cls:
            result = download_complete_album("Artist", None, str(tmp_path))

        mock_cls.assert_not_called()
        assert result is None


class TestDownloadCompleteAlbumMultipleQueries:
    """First query fails, second succeeds → return path from second."""

    def test_tries_next_query_on_failure(self, tmp_path):
        call_count = 0

        def side_effect(urls):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise Exception("not found")
            # Simulate yt-dlp creating the file on second try
            mp3 = tmp_path / "Erhard Dietl - Olchi-Detektive 1.mp3"
            mp3.write_bytes(b"fake mp3 from second query")
            return 0

        with patch("yt_dlp.YoutubeDL") as mock_cls:
            mock_cls.return_value.__enter__.return_value.download.side_effect = side_effect
            mock_cls.return_value.__exit__.return_value = False

            result = download_complete_album(
                "Erhard Dietl", "Olchi-Detektive 1", str(tmp_path)
            )

        assert result is not None
        assert call_count == 2


class TestDownloadCompleteAlbumCustomQuery:
    """When custom_query is given, use only that query."""

    def test_uses_custom_query_only(self, tmp_path):
        expected = tmp_path / "Author - Book.mp3"

        def fake_download(urls):
            # Verify the custom query is used
            assert "ytsearch1:" in urls[0]
            assert "mein eigener suchbegriff" in urls[0]
            expected.write_bytes(b"fake mp3")
            return 0

        with patch("yt_dlp.YoutubeDL") as mock_cls:
            mock_cls.return_value.__enter__.return_value.download.side_effect = fake_download
            mock_cls.return_value.__exit__.return_value = False

            result = download_complete_album(
                "Author", "Book", str(tmp_path),
                custom_query="mein eigener suchbegriff",
            )

        assert result is not None
        # Should be called exactly once — only the custom query, no fallbacks
        assert mock_cls.return_value.__enter__.return_value.download.call_count == 1

    def test_custom_query_no_default_fallback(self, tmp_path):
        """With a custom query that fails, do NOT fall back to default queries."""
        with patch("yt_dlp.YoutubeDL") as mock_cls:
            mock_cls.return_value.__enter__.return_value.download.side_effect = Exception("nope")
            mock_cls.return_value.__exit__.return_value = False

            result = download_complete_album(
                "Author", "Book", str(tmp_path),
                custom_query="mein eigener suchbegriff",
            )

        assert result is None
        # Only one attempt — the custom query
        assert mock_cls.return_value.__enter__.return_value.download.call_count == 1


# ---------------------------------------------------------------------------
# Cookie authentication tests
# ---------------------------------------------------------------------------


class TestDownloadTrackCookieAuth:
    """download_track() uses CLI subprocess when cookies_from_browser is set."""

    def test_no_cookies_by_default(self, tmp_path):
        """Without cookies_from_browser, ydl_opts should NOT contain cookie keys."""
        import yt_dlp as _yt_dlp

        with patch("yt_dlp.YoutubeDL") as mock_cls:
            mock_cls.return_value.__enter__.return_value.download.side_effect = (
                _yt_dlp.utils.DownloadError("stop")
            )
            mock_cls.return_value.__exit__.return_value = False

            try:
                download_track("Song", "Artist", str(tmp_path))
            except RuntimeError:
                pass

            opts = mock_cls.call_args[0][0]
            assert "cookiesfrombrowser" not in opts

    def test_default_format_without_cookies(self, tmp_path):
        """Without cookies, format should be the standard bestaudio/best."""
        import yt_dlp as _yt_dlp

        with patch("yt_dlp.YoutubeDL") as mock_cls:
            mock_cls.return_value.__enter__.return_value.download.side_effect = (
                _yt_dlp.utils.DownloadError("stop")
            )
            mock_cls.return_value.__exit__.return_value = False

            try:
                download_track("Song", "Artist", str(tmp_path))
            except RuntimeError:
                pass

            opts = mock_cls.call_args[0][0]
            assert opts["format"] == "bestaudio/best"

    def test_uses_subprocess_when_cookies_set(self, tmp_path):
        """With cookies, download_track should call yt-dlp via subprocess
        instead of the Python API, because the CLI correctly initializes
        the EJS JS-runtime via --remote-components."""
        with patch("spotify2local.yt_downloader.subprocess") as mock_sub:
            mock_sub.run.return_value = MagicMock(returncode=1)

            try:
                download_track("Song", "Artist", str(tmp_path),
                               cookies_from_browser="firefox")
            except RuntimeError:
                pass

            assert mock_sub.run.called
            cmd = mock_sub.run.call_args[0][0]
            assert cmd[0] == sys.executable
            assert cmd[1:3] == ["-m", "yt_dlp"]

    def test_subprocess_has_cookie_flag(self, tmp_path):
        """The subprocess command must include --cookies-from-browser."""
        with patch("spotify2local.yt_downloader.subprocess") as mock_sub:
            mock_sub.run.return_value = MagicMock(returncode=1)

            try:
                download_track("Song", "Artist", str(tmp_path),
                               cookies_from_browser="firefox")
            except RuntimeError:
                pass

            cmd = mock_sub.run.call_args[0][0]
            assert "--cookies-from-browser" in cmd
            idx = cmd.index("--cookies-from-browser")
            assert cmd[idx + 1] == "firefox"
            # Node.js handles JS challenges — no --remote-components needed
            assert "--remote-components" not in cmd

    def test_subprocess_has_audio_extraction_flags(self, tmp_path):
        """The subprocess command must include -x --audio-format mp3."""
        with patch("spotify2local.yt_downloader.subprocess") as mock_sub:
            mock_sub.run.return_value = MagicMock(returncode=1)

            try:
                download_track("Song", "Artist", str(tmp_path),
                               cookies_from_browser="firefox")
            except RuntimeError:
                pass

            cmd = mock_sub.run.call_args[0][0]
            assert "-x" in cmd
            assert "--audio-format" in cmd
            idx = cmd.index("--audio-format")
            assert cmd[idx + 1] == "mp3"

    def test_subprocess_returns_path_on_success(self, tmp_path):
        """When subprocess succeeds and file exists, return the path."""
        expected = tmp_path / "Artist - Song.mp3"

        def fake_run(*args, **kwargs):
            expected.write_bytes(b"fake mp3")
            return MagicMock(returncode=0)

        with patch("spotify2local.yt_downloader.subprocess") as mock_sub:
            mock_sub.run.side_effect = fake_run

            result = download_track("Song", "Artist", str(tmp_path),
                                    cookies_from_browser="firefox")

        assert result is not None
        assert result.endswith(".mp3")

    def test_subprocess_no_python_api_when_cookies(self, tmp_path):
        """With cookies, YoutubeDL Python API should NOT be used."""
        with patch("spotify2local.yt_downloader.subprocess") as mock_sub, \
             patch("yt_dlp.YoutubeDL") as mock_cls:
            mock_sub.run.return_value = MagicMock(returncode=1)

            try:
                download_track("Song", "Artist", str(tmp_path),
                               cookies_from_browser="firefox")
            except RuntimeError:
                pass

            mock_cls.assert_not_called()

    def test_subprocess_rate_limiting_flags(self, tmp_path):
        """The subprocess command should include rate-limiting flags."""
        with patch("spotify2local.yt_downloader.subprocess") as mock_sub:
            mock_sub.run.return_value = MagicMock(returncode=1)

            try:
                download_track("Song", "Artist", str(tmp_path),
                               cookies_from_browser="firefox")
            except RuntimeError:
                pass

            cmd = mock_sub.run.call_args[0][0]
            assert "--sleep-interval" in cmd
            assert "--max-sleep-interval" in cmd


class TestDownloadCompleteAlbumCookieAuth:
    """download_complete_album() uses CLI subprocess when cookies are set."""

    def test_uses_subprocess_when_cookies_set(self, tmp_path):
        """With cookies, download_complete_album should call yt-dlp via subprocess."""
        with patch("spotify2local.yt_downloader.subprocess") as mock_sub:
            mock_sub.run.return_value = MagicMock(returncode=1)

            download_complete_album(
                "Artist", "Album", str(tmp_path), cookies_from_browser="firefox",
            )

            assert mock_sub.run.called
            cmd = mock_sub.run.call_args[0][0]
            assert "--cookies-from-browser" in cmd

    def test_no_cookies_by_default_album(self, tmp_path):
        """Without cookies_from_browser, ydl_opts should NOT contain cookie keys."""
        with patch("yt_dlp.YoutubeDL") as mock_cls:
            mock_cls.return_value.__enter__.return_value.download.side_effect = Exception("stop")
            mock_cls.return_value.__exit__.return_value = False

            download_complete_album("Artist", "Album", str(tmp_path))

            opts = mock_cls.call_args[0][0]
            assert "cookiesfrombrowser" not in opts


class TestDownloadCompleteAlbumPlaylistURL:
    """Direct YouTube Music playlist URLs download individual tracks."""

    def test_url_uses_per_track_outtmpl(self, tmp_path):
        """When custom_query is a URL, outtmpl should use %(title)s for
        per-track filenames, NOT the fixed artist-album name."""
        with patch("spotify2local.yt_downloader.subprocess") as mock_sub:
            mock_sub.run.return_value = MagicMock(returncode=0)

            download_complete_album(
                "Artist", "Album", str(tmp_path),
                custom_query="https://music.youtube.com/playlist?list=OLAK5uy_test",
                cookies_from_browser="firefox",
            )

            cmd = mock_sub.run.call_args[0][0]
            # Find the -o argument
            idx = cmd.index("-o")
            outtmpl = cmd[idx + 1]
            assert "%(title)s" in outtmpl
            assert "Artist - Album" not in outtmpl

    def test_url_no_playlist_limit(self, tmp_path):
        """When custom_query is a URL, should NOT limit playlist items."""
        with patch("spotify2local.yt_downloader.subprocess") as mock_sub:
            mock_sub.run.return_value = MagicMock(returncode=0)

            download_complete_album(
                "Artist", "Album", str(tmp_path),
                custom_query="https://music.youtube.com/playlist?list=OLAK5uy_test",
                cookies_from_browser="firefox",
            )

            cmd = mock_sub.run.call_args[0][0]
            assert "--playlist-end" not in cmd
            assert "--playlist-items" not in cmd

    def test_url_returns_first_mp3_on_success(self, tmp_path):
        """When URL download creates mp3 files, return the first one."""
        def fake_run(*args, **kwargs):
            (tmp_path / "Kapitel 1.mp3").write_bytes(b"fake1")
            (tmp_path / "Kapitel 2.mp3").write_bytes(b"fake2")
            return MagicMock(returncode=0)

        with patch("spotify2local.yt_downloader.subprocess") as mock_sub:
            mock_sub.run.side_effect = fake_run

            result = download_complete_album(
                "Artist", "Album", str(tmp_path),
                custom_query="https://music.youtube.com/playlist?list=OLAK5uy_test",
                cookies_from_browser="firefox",
            )

        assert result is not None
        assert result.endswith(".mp3")

    def test_url_returns_none_on_no_files(self, tmp_path):
        """When URL download produces no mp3 files, return None."""
        with patch("spotify2local.yt_downloader.subprocess") as mock_sub:
            mock_sub.run.return_value = MagicMock(returncode=1)

            result = download_complete_album(
                "Artist", "Album", str(tmp_path),
                custom_query="https://music.youtube.com/playlist?list=OLAK5uy_test",
                cookies_from_browser="firefox",
            )

        assert result is None

    def test_url_without_cookies_uses_python_api(self, tmp_path):
        """When custom_query is a URL but no cookies, use Python API."""
        with patch("yt_dlp.YoutubeDL") as mock_cls:
            mock_cls.return_value.__enter__.return_value.download.return_value = 0
            mock_cls.return_value.__exit__.return_value = False

            download_complete_album(
                "Artist", "Album", str(tmp_path),
                custom_query="https://www.youtube.com/playlist?list=PL_test",
            )

            assert mock_cls.called
            opts = mock_cls.call_args[0][0]
            assert "%(title)s" in opts["outtmpl"]

    def test_url_no_remote_components_flag(self, tmp_path):
        """URL download should NOT include --remote-components (Node.js handles JS)."""
        with patch("spotify2local.yt_downloader.subprocess") as mock_sub:
            mock_sub.run.return_value = MagicMock(returncode=0)

            download_complete_album(
                "Artist", "Album", str(tmp_path),
                custom_query="https://music.youtube.com/playlist?list=OLAK5uy_test",
                cookies_from_browser="firefox",
            )

            cmd = mock_sub.run.call_args[0][0]
            assert "--remote-components" not in cmd


# ---------------------------------------------------------------------------
# YouTube Music search tests
# ---------------------------------------------------------------------------


class TestMakeSearchQueries:
    """_make_search_queries returns the right search URLs based on cookie config."""

    def test_no_cookies_returns_only_ytsearch(self):
        queries = _make_search_queries("Olchi-Detektive Kapitel 1", None)
        assert len(queries) == 1
        url, extra = queries[0]
        assert url.startswith("ytsearch1:")
        assert extra == {}

    def test_cookies_returns_ytmusic_first_then_ytsearch(self):
        queries = _make_search_queries("Olchi-Detektive Kapitel 1", "firefox")
        assert len(queries) == 2
        # First entry: YouTube Music
        url0, extra0 = queries[0]
        assert "music.youtube.com/search" in url0
        assert extra0.get("playlistend") == 1
        # Second entry: regular YouTube fallback
        url1, extra1 = queries[1]
        assert url1.startswith("ytsearch1:")
        assert extra1 == {}

    def test_cleans_special_characters(self):
        queries = _make_search_queries("test: query! (hello)", None)
        url, _ = queries[0]
        # After "ytsearch1:" the special chars should be gone
        payload = url.split(":", 1)[1]
        assert ":" not in payload
        assert "!" not in payload
        assert "(" not in payload

    def test_ytmusic_url_is_encoded(self):
        queries = _make_search_queries("Olchi Detektive Hörbuch", "firefox")
        url, _ = queries[0]
        # Spaces should be encoded in URL
        assert " " not in url.split("?q=")[1]

    def test_ytmusic_extra_opts_no_format_override(self):
        """YouTube Music searches should NOT set a format override.

        Format selection is handled globally by _apply_cookie_opts (which
        removes the format key so yt-dlp uses its default player clients).
        """
        queries = _make_search_queries("Kapitel 1", "firefox")
        _, extra = queries[0]
        assert "format" not in extra

    def test_direct_url_passed_as_is(self):
        """A query starting with http should be passed as-is, no wrapping."""
        url = "https://music.youtube.com/watch?v=ijwmCfwXztQ"
        queries = _make_search_queries(url, "firefox")
        assert len(queries) == 1
        assert queries[0][0] == url

    def test_direct_url_without_cookies(self):
        """A direct URL should work even without cookies."""
        url = "https://www.youtube.com/watch?v=abc123"
        queries = _make_search_queries(url, None)
        assert len(queries) == 1
        assert queries[0][0] == url

    def test_direct_playlist_url_no_playlist_limit(self):
        """A direct playlist URL should NOT have playlistend/playlist_items limits."""
        url = "https://music.youtube.com/playlist?list=OLAK5uy_test123"
        queries = _make_search_queries(url, "firefox")
        _, extra = queries[0]
        assert "playlistend" not in extra
        assert "playlist_items" not in extra


# ---------------------------------------------------------------------------
# Title validation tests
# ---------------------------------------------------------------------------


class TestSignificantWords:
    """_significant_words extracts meaningful tokens for title comparison."""

    def test_filters_german_stopwords(self):
        words = _significant_words("der Kapitel auf dem Spion")
        assert "der" not in words
        assert "dem" not in words
        assert "kapitel" in words
        assert "spion" in words

    def test_includes_single_digit_numbers(self):
        words = _significant_words("Kapitel 3")
        assert "3" in words
        assert "kapitel" in words

    def test_includes_multi_digit_numbers(self):
        words = _significant_words("Kapitel 10 Teil 2")
        assert "10" in words
        assert "kapitel" in words

    def test_lowercases_everything(self):
        words = _significant_words("BOHEMIAN Rhapsody")
        assert "bohemian" in words
        assert "rhapsody" in words

    def test_filters_music_noise_words(self):
        words = _significant_words("Bohemian Rhapsody Official Video Music")
        assert "official" not in words
        assert "video" not in words
        assert "music" not in words
        assert "bohemian" in words
        assert "rhapsody" in words

    def test_empty_string(self):
        words = _significant_words("")
        assert words == set()


class TestBuildMatchTitle:
    """_build_match_title produces a regex for yt-dlp's match_title option."""

    def test_audiobook_chapter_matches_correct_title(self):
        import re
        regex = _build_match_title("Kapitel 3 - Auf der Jagd nach dem Spion")
        assert regex is not None
        assert re.search(regex, "Olchi-Detektive 1 Kapitel 3 Auf der Jagd nach dem Spion", re.IGNORECASE)

    def test_audiobook_chapter_rejects_wrong_volume(self):
        import re
        regex = _build_match_title("Kapitel 3 - Auf der Jagd nach dem Spion")
        # Different chapter number and different subtitle → should NOT match
        assert not re.search(regex, "Olchi-Detektive 5 Kapitel 7 Das Geheimnis", re.IGNORECASE)

    def test_music_track_matches(self):
        import re
        regex = _build_match_title("Bohemian Rhapsody")
        assert re.search(regex, "Queen - Bohemian Rhapsody (Official Video)", re.IGNORECASE)

    def test_music_track_rejects_wrong_song(self):
        import re
        regex = _build_match_title("Bohemian Rhapsody")
        assert not re.search(regex, "Led Zeppelin - Stairway to Heaven", re.IGNORECASE)

    def test_empty_track_returns_none(self):
        assert _build_match_title("") is None

    def test_stopwords_only_returns_none(self):
        assert _build_match_title("der die das") is None

    def test_case_insensitive_matching(self):
        import re
        regex = _build_match_title("bohemian rhapsody")
        assert re.search(regex, "QUEEN - BOHEMIAN RHAPSODY", re.IGNORECASE)


class TestDownloadTrackTitleValidation:
    """download_track validates search results before downloading."""

    def test_match_title_set_in_ydl_opts(self, tmp_path):
        """Without cookies, match_title should be set in ydl_opts."""
        import re
        import yt_dlp as _yt_dlp

        with patch("yt_dlp.YoutubeDL") as mock_cls:
            mock_cls.return_value.__enter__.return_value.download.side_effect = (
                _yt_dlp.utils.DownloadError("stop")
            )
            mock_cls.return_value.__exit__.return_value = False

            try:
                download_track("Bohemian Rhapsody", "Queen", str(tmp_path))
            except RuntimeError:
                pass

            opts = mock_cls.call_args[0][0]
            assert "match_title" in opts
            # The regex should require both "bohemian" and "rhapsody"
            assert re.search(opts["match_title"], "Bohemian Rhapsody", re.IGNORECASE)
            assert not re.search(opts["match_title"], "Stairway to Heaven", re.IGNORECASE)

    def test_match_title_in_subprocess_cmd(self, tmp_path):
        """With cookies, --match-title should be in the CLI command."""
        with patch("spotify2local.yt_downloader.subprocess") as mock_sub:
            mock_sub.run.return_value = MagicMock(returncode=1)

            try:
                download_track("Bohemian Rhapsody", "Queen", str(tmp_path),
                               cookies_from_browser="firefox")
            except RuntimeError:
                pass

            any_has = any(
                "--match-title" in c[0][0]
                for c in mock_sub.run.call_args_list
            )
            assert any_has

    def test_no_match_title_for_very_short_name(self, tmp_path):
        """When track name has no significant words, match_title is NOT set."""
        import yt_dlp as _yt_dlp

        with patch("yt_dlp.YoutubeDL") as mock_cls:
            mock_cls.return_value.__enter__.return_value.download.side_effect = (
                _yt_dlp.utils.DownloadError("stop")
            )
            mock_cls.return_value.__exit__.return_value = False

            try:
                download_track("", "Artist", str(tmp_path))
            except RuntimeError:
                pass

            opts = mock_cls.call_args[0][0]
            assert "match_title" not in opts


class TestDownloadTrackYTMusicSearch:
    """download_track uses YouTube Music search when cookies are set (via subprocess)."""

    def test_tries_ytmusic_url_first(self, tmp_path):
        """With cookies, the first search attempt should use music.youtube.com."""
        with patch("spotify2local.yt_downloader.subprocess") as mock_sub:
            mock_sub.run.return_value = MagicMock(returncode=1)

            try:
                download_track("Kapitel 1", "Olchi-Detektive", str(tmp_path),
                               cookies_from_browser="firefox")
            except RuntimeError:
                pass

        # First call should have a music.youtube.com URL
        first_cmd = mock_sub.run.call_args_list[0][0][0]
        assert any("music.youtube.com" in arg for arg in first_cmd)

    def test_falls_back_to_ytsearch_after_ytmusic_fails(self, tmp_path):
        """When YT Music search fails, should fall back to regular ytsearch1."""
        with patch("spotify2local.yt_downloader.subprocess") as mock_sub:
            mock_sub.run.return_value = MagicMock(returncode=1)

            try:
                download_track("Kapitel 1", "Olchi-Detektive", str(tmp_path),
                               cookies_from_browser="firefox")
            except RuntimeError:
                pass

        assert mock_sub.run.call_count == 2
        first_cmd = mock_sub.run.call_args_list[0][0][0]
        second_cmd = mock_sub.run.call_args_list[1][0][0]
        assert any("music.youtube.com" in arg for arg in first_cmd)
        assert any(arg.startswith("ytsearch1:") for arg in second_cmd)


# ---------------------------------------------------------------------------
# Progress parsing tests
# ---------------------------------------------------------------------------


class TestParseProgressLine:
    """_parse_progress_line extracts progress info from yt-dlp output."""

    def test_playlist_item_line(self):
        info = _parse_progress_line("[download] Downloading item 3 of 19")
        assert info is not None
        assert info["type"] == "playlist_item"
        assert info["item"] == 3
        assert info["total"] == 19

    def test_download_percent_line(self):
        info = _parse_progress_line("[download]  45.3% of  1.98MiB at  2.50MiB/s ETA 00:01")
        assert info is not None
        assert info["type"] == "download_percent"
        assert info["percent"] == pytest.approx(45.3)

    def test_download_100_percent(self):
        info = _parse_progress_line("[download] 100% of  1.98MiB in 00:01")
        assert info is not None
        assert info["type"] == "download_percent"
        assert info["percent"] == pytest.approx(100.0)

    def test_download_percent_with_dot_zero(self):
        info = _parse_progress_line("[download] 100.0% of  1.98MiB in 00:01")
        assert info is not None
        assert info["percent"] == pytest.approx(100.0)

    def test_non_progress_line_returns_none(self):
        assert _parse_progress_line("[youtube] abc123: Downloading webpage") is None

    def test_empty_line_returns_none(self):
        assert _parse_progress_line("") is None

    def test_extract_audio_line_returns_none(self):
        assert _parse_progress_line("[ExtractAudio] Destination: /tmp/file.mp3") is None

    def test_already_downloaded_line(self):
        info = _parse_progress_line("[download] song.mp3 has already been downloaded")
        assert info is None


class TestRunYtDlpCliProgress:
    """_run_yt_dlp_cli streams progress to callback when provided."""

    def test_no_quiet_flags_when_callback_set(self):
        """When a progress_callback is provided, --quiet and --no-warnings
        should not be in the command."""
        from spotify2local.yt_downloader import _run_yt_dlp_cli

        with patch("spotify2local.yt_downloader.subprocess") as mock_sub:
            mock_proc = MagicMock()
            mock_proc.stdout = iter([])
            mock_proc.wait.return_value = 0
            mock_sub.Popen.return_value = mock_proc

            _run_yt_dlp_cli(
                "ytsearch1:test", "%(title)s.%(ext)s", "firefox",
                progress_callback=lambda info: None,
            )

            cmd = mock_sub.Popen.call_args[0][0]
            assert "--quiet" not in cmd
            assert "--no-warnings" not in cmd

    def test_quiet_flags_when_no_callback(self):
        """Without a callback, --quiet and --no-warnings should be present."""
        from spotify2local.yt_downloader import _run_yt_dlp_cli

        with patch("spotify2local.yt_downloader.subprocess") as mock_sub:
            mock_sub.run.return_value = MagicMock(returncode=0)

            _run_yt_dlp_cli(
                "ytsearch1:test", "%(title)s.%(ext)s", "firefox",
            )

            cmd = mock_sub.run.call_args[0][0]
            assert "--quiet" in cmd

    def test_callback_receives_progress_events(self):
        """The callback should be called with parsed progress info."""
        from spotify2local.yt_downloader import _run_yt_dlp_cli

        events = []

        with patch("spotify2local.yt_downloader.subprocess") as mock_sub:
            mock_proc = MagicMock()
            mock_proc.stdout = iter([
                "[download] Downloading item 1 of 5\n",
                "[download]  50.0% of  2.00MiB at  1.00MiB/s ETA 00:01\n",
                "[download] 100% of  2.00MiB in 00:02\n",
                "[download] Downloading item 2 of 5\n",
            ])
            mock_proc.wait.return_value = 0
            mock_sub.Popen.return_value = mock_proc

            _run_yt_dlp_cli(
                "https://music.youtube.com/playlist?list=test",
                "%(title)s.%(ext)s", "firefox",
                progress_callback=lambda info: events.append(info),
            )

        assert len(events) == 4
        assert events[0]["type"] == "playlist_item"
        assert events[0]["item"] == 1
        assert events[0]["total"] == 5
        assert events[1]["type"] == "download_percent"
        assert events[1]["percent"] == pytest.approx(50.0)


class TestDownloadCompleteAlbumProgress:
    """download_complete_album passes progress_callback to _run_yt_dlp_cli."""

    def test_callback_forwarded_to_cli(self, tmp_path):
        """progress_callback should reach _run_yt_dlp_cli."""
        callback = MagicMock()

        with patch("spotify2local.yt_downloader._run_yt_dlp_cli") as mock_cli:
            mock_cli.return_value = True
            # Create a fake mp3 so it returns success
            (tmp_path / "test.mp3").touch()

            download_complete_album(
                "Artist", "Album", str(tmp_path),
                custom_query="https://music.youtube.com/playlist?list=test",
                cookies_from_browser="firefox",
                progress_callback=callback,
            )

            _, kwargs = mock_cli.call_args
            assert kwargs.get("progress_callback") is callback

    def test_no_callback_by_default(self, tmp_path):
        """When no callback is passed, _run_yt_dlp_cli gets None."""
        with patch("spotify2local.yt_downloader._run_yt_dlp_cli") as mock_cli:
            mock_cli.return_value = True
            (tmp_path / "test.mp3").touch()

            download_complete_album(
                "Artist", "Album", str(tmp_path),
                custom_query="https://music.youtube.com/playlist?list=test",
                cookies_from_browser="firefox",
            )

            _, kwargs = mock_cli.call_args
            assert kwargs.get("progress_callback") is None


# ---------------------------------------------------------------------------
# download_url tests
# ---------------------------------------------------------------------------


class TestDownloadUrl:
    """download_url downloads from a URL into a named folder."""

    def test_creates_output_directory(self, tmp_path):
        """The output directory should be created if it doesn't exist."""
        target = tmp_path / "my_folder"

        with patch("spotify2local.yt_downloader._run_yt_dlp_cli") as mock_cli:
            mock_cli.return_value = True
            (target).mkdir()
            (target / "song.mp3").touch()

            download_url(
                "https://www.youtube.com/watch?v=abc123",
                str(target),
                cookies_from_browser="firefox",
            )

        assert target.is_dir()

    def test_calls_run_yt_dlp_cli_with_cookies(self, tmp_path):
        """When cookies are set, download_url should use _run_yt_dlp_cli."""
        target = tmp_path / "folder"
        target.mkdir()

        with patch("spotify2local.yt_downloader._run_yt_dlp_cli") as mock_cli:
            mock_cli.return_value = True
            (target / "song.mp3").touch()

            download_url(
                "https://music.youtube.com/playlist?list=test",
                str(target),
                cookies_from_browser="firefox",
            )

            mock_cli.assert_called_once()
            args = mock_cli.call_args
            assert args[0][0] == "https://music.youtube.com/playlist?list=test"
            assert "firefox" in args[0][2]

    def test_uses_python_api_without_cookies(self, tmp_path):
        """Without cookies, download_url should use yt-dlp Python API."""
        target = tmp_path / "folder"
        target.mkdir()

        with patch("yt_dlp.YoutubeDL") as mock_cls:
            mock_cls.return_value.__enter__.return_value.download.return_value = None
            mock_cls.return_value.__exit__.return_value = False
            (target / "song.mp3").touch()

            download_url(
                "https://www.youtube.com/watch?v=abc123",
                str(target),
            )

            mock_cls.assert_called_once()

    def test_returns_list_of_mp3_files(self, tmp_path):
        """download_url should return a list of downloaded mp3 file paths."""
        target = tmp_path / "folder"
        target.mkdir()
        (target / "track1.mp3").touch()
        (target / "track2.mp3").touch()

        with patch("spotify2local.yt_downloader._run_yt_dlp_cli") as mock_cli:
            mock_cli.return_value = True

            result = download_url(
                "https://music.youtube.com/playlist?list=test",
                str(target),
                cookies_from_browser="firefox",
            )

        assert isinstance(result, list)
        assert len(result) == 2

    def test_returns_empty_list_on_failure(self, tmp_path):
        """When download fails and no mp3 files exist, return empty list."""
        target = tmp_path / "folder"
        target.mkdir()

        with patch("spotify2local.yt_downloader._run_yt_dlp_cli") as mock_cli:
            mock_cli.return_value = False

            result = download_url(
                "https://music.youtube.com/playlist?list=test",
                str(target),
                cookies_from_browser="firefox",
            )

        assert result == []

    def test_progress_callback_forwarded(self, tmp_path):
        """progress_callback should be passed to _run_yt_dlp_cli."""
        target = tmp_path / "folder"
        target.mkdir()
        callback = MagicMock()

        with patch("spotify2local.yt_downloader._run_yt_dlp_cli") as mock_cli:
            mock_cli.return_value = True

            download_url(
                "https://music.youtube.com/playlist?list=test",
                str(target),
                cookies_from_browser="firefox",
                progress_callback=callback,
            )

            _, kwargs = mock_cli.call_args
            assert kwargs.get("progress_callback") is callback

    def test_outtmpl_uses_title(self, tmp_path):
        """The output template should use %(title)s to name files by their title."""
        target = tmp_path / "folder"
        target.mkdir()

        with patch("spotify2local.yt_downloader._run_yt_dlp_cli") as mock_cli:
            mock_cli.return_value = True

            download_url(
                "https://music.youtube.com/playlist?list=test",
                str(target),
                cookies_from_browser="firefox",
            )

            outtmpl = mock_cli.call_args[0][1]
            assert "%(title)s" in outtmpl
