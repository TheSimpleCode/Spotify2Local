"""Tests for yt_downloader.py."""

from unittest.mock import patch, MagicMock, call

import pytest

from spotify2local.yt_downloader import download_complete_album, download_track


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
            assert opts["cookiesfrombrowser"] == ("firefox",)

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
            assert opts["cookiesfrombrowser"] == ("firefox",)
            assert "sleep_interval" in opts

    def test_no_cookies_by_default_album(self, tmp_path):
        """Without cookies_from_browser, ydl_opts should NOT contain cookie keys."""
        with patch("yt_dlp.YoutubeDL") as mock_cls:
            mock_cls.return_value.__enter__.return_value.download.side_effect = Exception("stop")
            mock_cls.return_value.__exit__.return_value = False

            download_complete_album("Artist", "Album", str(tmp_path))

            opts = mock_cls.call_args[0][0]
            assert "cookiesfrombrowser" not in opts
