"""Tests for yt_downloader.py."""

from unittest.mock import patch, MagicMock, call

import pytest

from spotify2local.yt_downloader import (
    download_complete_album,
    download_track,
    _make_search_queries,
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
    """download_track() passes cookie/rate-limit opts when cookies_from_browser is set."""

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

    def test_cookies_passed_when_set(self, tmp_path):
        """With cookies_from_browser='firefox', ydl_opts should contain cookie keys."""
        import yt_dlp as _yt_dlp

        with patch("yt_dlp.YoutubeDL") as mock_cls:
            mock_cls.return_value.__enter__.return_value.download.side_effect = (
                _yt_dlp.utils.DownloadError("stop")
            )
            mock_cls.return_value.__exit__.return_value = False

            try:
                download_track("Song", "Artist", str(tmp_path), cookies_from_browser="firefox")
            except RuntimeError:
                pass

            opts = mock_cls.call_args[0][0]
            assert opts["cookiesfrombrowser"] == ("firefox", None, None, None)

    def test_rate_limiting_when_cookies_set(self, tmp_path):
        """With cookies, rate limiting should be enabled."""
        import yt_dlp as _yt_dlp

        with patch("yt_dlp.YoutubeDL") as mock_cls:
            mock_cls.return_value.__enter__.return_value.download.side_effect = (
                _yt_dlp.utils.DownloadError("stop")
            )
            mock_cls.return_value.__exit__.return_value = False

            try:
                download_track("Song", "Artist", str(tmp_path), cookies_from_browser="firefox")
            except RuntimeError:
                pass

            opts = mock_cls.call_args[0][0]
            assert "sleep_interval" in opts
            assert "max_sleep_interval" in opts

    def test_format_kept_when_cookies_set(self, tmp_path):
        """With cookies, format should stay as bestaudio/best.

        The EJS remote component provides the JS runtime yt-dlp needs to
        solve YouTube's player challenges — no format removal or player
        client override is required.
        """
        import yt_dlp as _yt_dlp

        with patch("yt_dlp.YoutubeDL") as mock_cls:
            mock_cls.return_value.__enter__.return_value.download.side_effect = (
                _yt_dlp.utils.DownloadError("stop")
            )
            mock_cls.return_value.__exit__.return_value = False

            try:
                download_track("Song", "Artist", str(tmp_path), cookies_from_browser="firefox")
            except RuntimeError:
                pass

            opts = mock_cls.call_args[0][0]
            assert opts["format"] == "bestaudio/best"

    def test_remote_components_as_list_when_cookies(self, tmp_path):
        """With cookies, remote_components must be a list of strings (CLI format).

        The yt-dlp Python API requires remote_components as ['ejs:github'],
        NOT as a dict {'ejs': 'github'}.  A dict is silently ignored and the
        EJS JS-runtime never loads, causing all formats to be missing.
        """
        import yt_dlp as _yt_dlp

        with patch("yt_dlp.YoutubeDL") as mock_cls:
            mock_cls.return_value.__enter__.return_value.download.side_effect = (
                _yt_dlp.utils.DownloadError("stop")
            )
            mock_cls.return_value.__exit__.return_value = False

            try:
                download_track("Song", "Artist", str(tmp_path), cookies_from_browser="firefox")
            except RuntimeError:
                pass

            opts = mock_cls.call_args[0][0]
            rc = opts["remote_components"]
            assert isinstance(rc, list), f"Expected list, got {type(rc)}: {rc}"
            assert "ejs:github" in rc

    def test_no_extractor_args_override_when_cookies(self, tmp_path):
        """With cookies, extractor_args should NOT be overridden.

        The EJS runtime replaces deno, so yt-dlp's default player clients
        work.  Forcing specific player clients (like tv, web_embedded) is
        counterproductive since those clients may be broken.
        """
        import yt_dlp as _yt_dlp

        with patch("yt_dlp.YoutubeDL") as mock_cls:
            mock_cls.return_value.__enter__.return_value.download.side_effect = (
                _yt_dlp.utils.DownloadError("stop")
            )
            mock_cls.return_value.__exit__.return_value = False

            try:
                download_track("Song", "Artist", str(tmp_path), cookies_from_browser="firefox")
            except RuntimeError:
                pass

            opts = mock_cls.call_args[0][0]
            assert "extractor_args" not in opts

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


class TestDownloadCompleteAlbumCookieAuth:
    """download_complete_album() passes cookie opts when cookies_from_browser is set."""

    def test_cookies_passed_when_set(self, tmp_path):
        """With cookies_from_browser='firefox', ydl_opts should contain cookie keys."""
        with patch("yt_dlp.YoutubeDL") as mock_cls:
            mock_cls.return_value.__enter__.return_value.download.side_effect = Exception("stop")
            mock_cls.return_value.__exit__.return_value = False

            download_complete_album(
                "Artist", "Album", str(tmp_path), cookies_from_browser="firefox",
            )

            opts = mock_cls.call_args[0][0]
            assert opts["cookiesfrombrowser"] == ("firefox", None, None, None)
            assert "sleep_interval" in opts

    def test_no_cookies_by_default_album(self, tmp_path):
        """Without cookies_from_browser, ydl_opts should NOT contain cookie keys."""
        with patch("yt_dlp.YoutubeDL") as mock_cls:
            mock_cls.return_value.__enter__.return_value.download.side_effect = Exception("stop")
            mock_cls.return_value.__exit__.return_value = False

            download_complete_album("Artist", "Album", str(tmp_path))

            opts = mock_cls.call_args[0][0]
            assert "cookiesfrombrowser" not in opts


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


class TestDownloadTrackYTMusicSearch:
    """download_track uses YouTube Music search when cookies are set."""

    def test_tries_ytmusic_url_first(self, tmp_path):
        """With cookies, the first search attempt should use music.youtube.com."""
        import yt_dlp as _yt_dlp

        download_urls = []

        def capture_download(urls):
            download_urls.append(urls[0])
            raise _yt_dlp.utils.DownloadError("stop")

        with patch("yt_dlp.YoutubeDL") as mock_cls:
            mock_cls.return_value.__enter__.return_value.download.side_effect = capture_download
            mock_cls.return_value.__exit__.return_value = False

            try:
                download_track("Kapitel 1", "Olchi-Detektive", str(tmp_path),
                               cookies_from_browser="firefox")
            except RuntimeError:
                pass

        assert len(download_urls) >= 1
        assert "music.youtube.com" in download_urls[0]

    def test_falls_back_to_ytsearch_after_ytmusic_fails(self, tmp_path):
        """When YT Music search fails, should fall back to regular ytsearch1."""
        import yt_dlp as _yt_dlp

        download_urls = []

        def capture_download(urls):
            download_urls.append(urls[0])
            raise _yt_dlp.utils.DownloadError("stop")

        with patch("yt_dlp.YoutubeDL") as mock_cls:
            mock_cls.return_value.__enter__.return_value.download.side_effect = capture_download
            mock_cls.return_value.__exit__.return_value = False

            try:
                download_track("Kapitel 1", "Olchi-Detektive", str(tmp_path),
                               cookies_from_browser="firefox")
            except RuntimeError:
                pass

        assert len(download_urls) == 2
        assert "music.youtube.com" in download_urls[0]
        assert download_urls[1].startswith("ytsearch1:")
