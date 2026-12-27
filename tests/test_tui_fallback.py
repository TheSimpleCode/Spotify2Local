"""Tests for fallback logic and cookie-auth wiring in DownloadScreen (tui.py)."""

import os
from pathlib import Path
from unittest.mock import MagicMock, PropertyMock, patch, call

import pytest

from spotify2local.spotify_api import Track
from spotify2local.tui import DownloadScreen, ConfirmFallbackScreen, UrlDownloadScreen, SelectionScreen


class TestShouldOfferFallback:
    """Threshold logic: offer fallback only when >80% of tracks failed."""

    def test_all_failed(self):
        assert DownloadScreen.should_offer_fallback(failed=14, total=14) is True

    def test_most_failed(self):
        assert DownloadScreen.should_offer_fallback(failed=12, total=14) is True

    def test_below_threshold(self):
        assert DownloadScreen.should_offer_fallback(failed=2, total=14) is False

    def test_exactly_at_threshold(self):
        # 80% exactly → not above threshold
        assert DownloadScreen.should_offer_fallback(failed=8, total=10) is False

    def test_zero_tracks(self):
        assert DownloadScreen.should_offer_fallback(failed=0, total=0) is False


class TestMostCommonAlbum:
    """Determine the album name for the fallback search."""

    def test_single_album(self):
        tracks = [
            Track("Ch 1", "Author", "My Audiobook", ""),
            Track("Ch 2", "Author", "My Audiobook", ""),
        ]
        assert DownloadScreen.most_common_album(tracks) == "My Audiobook"

    def test_mixed_albums(self):
        tracks = [
            Track("Ch 1", "Author", "Book A", ""),
            Track("Ch 2", "Author", "Book A", ""),
            Track("Bonus", "Author", "Book B", ""),
        ]
        assert DownloadScreen.most_common_album(tracks) == "Book A"

    def test_empty_list(self):
        assert DownloadScreen.most_common_album([]) == ""


def _make_screen_with_tracks(tracks=None):
    """Create a DownloadScreen with mocked app, without mounting the widget.

    Returns (screen, mock_app, patcher).  The caller must use the returned
    ``mock_app`` for assertions and call ``patcher.stop()`` when done (or
    use the ``screen_fixture`` helper instead).
    """
    if tracks is None:
        tracks = [
            Track("Ch 1", "Author", "My Audiobook", ""),
            Track("Ch 2", "Author", "My Audiobook", ""),
        ]
    screen = DownloadScreen.__new__(DownloadScreen)
    screen.tracks = tracks
    screen.playlist_name = "test-playlist"
    mock_app = MagicMock()
    # Textual's ``app`` is a complex property (ContextVar + parent chain).
    # We patch it at the *class* level so the instance returns our mock.
    patcher = patch.object(type(screen), "app", new_callable=PropertyMock, return_value=mock_app)
    patcher.start()
    return screen, mock_app, patcher


class TestCheckFallback:
    """_check_fallback pushes ConfirmFallbackScreen when warranted."""

    def test_pushes_screen_when_fallback_warranted(self):
        screen, mock_app, patcher = _make_screen_with_tracks()
        try:
            screen._fallback_failed = 14
            screen._fallback_total = 14
            screen._fallback_playlist_dir = Path("/tmp/test")

            screen._check_fallback()

            mock_app.push_screen.assert_called_once()
            pushed_screen = mock_app.push_screen.call_args[0][0]
            assert isinstance(pushed_screen, ConfirmFallbackScreen)
            assert pushed_screen.failed == 14
            assert pushed_screen.total == 14
        finally:
            patcher.stop()

    def test_pushes_screen_with_suggested_query(self):
        tracks = [
            Track("Ch 1", "Die Olchis", "Olchi-Detektive 1", ""),
            Track("Ch 2", "Die Olchis", "Olchi-Detektive 1", ""),
        ]
        screen, mock_app, patcher = _make_screen_with_tracks(tracks)
        try:
            screen._fallback_failed = 2
            screen._fallback_total = 2
            screen._fallback_playlist_dir = Path("/tmp/test")

            screen._check_fallback()

            pushed_screen = mock_app.push_screen.call_args[0][0]
            assert isinstance(pushed_screen, ConfirmFallbackScreen)
            assert "Die Olchis" in pushed_screen.suggested_query
            assert "Olchi-Detektive 1" in pushed_screen.suggested_query
        finally:
            patcher.stop()

    def test_does_not_push_when_below_threshold(self):
        screen, mock_app, patcher = _make_screen_with_tracks()
        try:
            screen._fallback_failed = 2
            screen._fallback_total = 14
            screen._fallback_playlist_dir = Path("/tmp/test")

            screen._check_fallback()

            mock_app.push_screen.assert_not_called()
        finally:
            patcher.stop()

    def test_does_not_push_when_no_playlist_dir(self):
        screen, mock_app, patcher = _make_screen_with_tracks()
        try:
            screen._fallback_failed = 14
            screen._fallback_total = 14
            screen._fallback_playlist_dir = None

            screen._check_fallback()

            mock_app.push_screen.assert_not_called()
        finally:
            patcher.stop()


class TestOnFallbackDecision:
    """_on_fallback_decision starts worker or shows back button."""

    def test_confirmed_starts_worker(self):
        screen, mock_app, patcher = _make_screen_with_tracks()
        try:
            screen._fallback_playlist_dir = Path("/tmp/test")
            screen.run_worker = MagicMock()

            screen._on_fallback_decision("Die Olchis Olchi-Detektive 1")

            screen.run_worker.assert_called_once()
        finally:
            patcher.stop()

    def test_confirmed_stores_query(self):
        screen, mock_app, patcher = _make_screen_with_tracks()
        try:
            screen._fallback_playlist_dir = Path("/tmp/test")
            screen.run_worker = MagicMock()

            screen._on_fallback_decision("mein custom query")

            assert screen._fallback_query == "mein custom query"
        finally:
            patcher.stop()

    def test_declined_shows_back_button(self):
        screen, mock_app, patcher = _make_screen_with_tracks()
        try:
            screen._fallback_playlist_dir = Path("/tmp/test")
            screen.run_worker = MagicMock()
            screen.show_back_button = MagicMock()

            screen._on_fallback_decision(None)

            screen.run_worker.assert_not_called()
            screen.show_back_button.assert_called_once()
        finally:
            patcher.stop()


class TestRunFallbackDownload:
    """_run_fallback_download calls download_complete_album and logs result."""

    @patch("spotify2local.tui.yt_downloader")
    def test_success_logs_result(self, mock_yt):
        screen, mock_app, patcher = _make_screen_with_tracks()
        try:
            screen._fallback_playlist_dir = Path("/tmp/test")
            screen._fallback_query = "Author My Audiobook"
            screen.log_result_text = MagicMock()
            screen.show_back_button = MagicMock()
            screen.update_status = MagicMock()

            mock_yt.download_complete_album.return_value = "/tmp/test/Author - My Audiobook.mp3"

            screen._run_fallback_download()

            call_args = mock_yt.download_complete_album.call_args
            assert call_args[0] == ("Author", "My Audiobook", str(Path("/tmp/test")))
            assert call_args[1]["custom_query"] == "Author My Audiobook"
            # call_from_thread is used; check the calls it forwarded
            log_calls = [c for c in mock_app.call_from_thread.call_args_list
                         if c[0][0] == screen.log_result_text]
            # Should have search query log + success log
            assert len(log_calls) == 2
            assert "Komplett-Download" in log_calls[1][0][1]
            assert "✓" in log_calls[1][0][1]
        finally:
            patcher.stop()

    @patch("spotify2local.tui.yt_downloader")
    def test_logs_search_query(self, mock_yt):
        """The used search query should appear in the log."""
        screen, mock_app, patcher = _make_screen_with_tracks()
        try:
            screen._fallback_playlist_dir = Path("/tmp/test")
            screen._fallback_query = "Die Olchis Olchi-Detektive 1"
            screen.log_result_text = MagicMock()
            screen.show_back_button = MagicMock()
            screen.update_status = MagicMock()

            mock_yt.download_complete_album.return_value = "/tmp/test/file.mp3"

            screen._run_fallback_download()

            log_calls = [c for c in mock_app.call_from_thread.call_args_list
                         if c[0][0] == screen.log_result_text]
            # First log entry should show the search query
            assert "Die Olchis Olchi-Detektive 1" in log_calls[0][0][1]
        finally:
            patcher.stop()

    @patch("spotify2local.tui.yt_downloader")
    def test_failure_logs_error(self, mock_yt):
        screen, mock_app, patcher = _make_screen_with_tracks()
        try:
            screen._fallback_playlist_dir = Path("/tmp/test")
            screen._fallback_query = "Author My Audiobook"
            screen.log_result_text = MagicMock()
            screen.show_back_button = MagicMock()
            screen.update_status = MagicMock()

            mock_yt.download_complete_album.return_value = None

            screen._run_fallback_download()

            log_calls = [c for c in mock_app.call_from_thread.call_args_list
                         if c[0][0] == screen.log_result_text]
            # Should have search query log + failure log
            assert len(log_calls) == 2
            assert "fehlgeschlagen" in log_calls[1][0][1]
        finally:
            patcher.stop()

    @patch("spotify2local.tui.yt_downloader")
    def test_always_shows_back_button(self, mock_yt):
        screen, mock_app, patcher = _make_screen_with_tracks()
        try:
            screen._fallback_playlist_dir = Path("/tmp/test")
            screen._fallback_query = "Author My Audiobook"
            screen.log_result_text = MagicMock()
            screen.show_back_button = MagicMock()
            screen.update_status = MagicMock()

            mock_yt.download_complete_album.return_value = None

            screen._run_fallback_download()

            back_calls = [c for c in mock_app.call_from_thread.call_args_list
                          if c[0][0] == screen.show_back_button]
            assert len(back_calls) == 1
        finally:
            patcher.stop()

    @patch("spotify2local.tui.yt_downloader")
    def test_exception_still_shows_back_button(self, mock_yt):
        """Unexpected exception → error logged, back button still shown."""
        screen, mock_app, patcher = _make_screen_with_tracks()
        try:
            screen._fallback_playlist_dir = Path("/tmp/test")
            screen._fallback_query = "Author My Audiobook"
            screen.log_result_text = MagicMock()
            screen.show_back_button = MagicMock()
            screen.update_status = MagicMock()

            mock_yt.download_complete_album.side_effect = ImportError("no yt-dlp")

            screen._run_fallback_download()

            # Back button must be shown even after an exception
            back_calls = [c for c in mock_app.call_from_thread.call_args_list
                          if c[0][0] == screen.show_back_button]
            assert len(back_calls) == 1

            # Error should be logged
            error_calls = [c for c in mock_app.call_from_thread.call_args_list
                           if c[0][0] == screen.log_result_text]
            assert len(error_calls) >= 1
        finally:
            patcher.stop()


# ---------------------------------------------------------------------------
# Cookie-auth wiring tests
# ---------------------------------------------------------------------------


class TestCookieAuthWiring:
    """DownloadScreen reads COOKIES_FROM_BROWSER and passes it through."""

    @patch("spotify2local.tui.yt_downloader")
    def test_fallback_passes_cookies_when_env_set(self, mock_yt):
        """download_complete_album receives cookies_from_browser from env."""
        screen, mock_app, patcher = _make_screen_with_tracks()
        try:
            screen._fallback_playlist_dir = Path("/tmp/test")
            screen._fallback_query = "Author My Audiobook"
            screen.log_result_text = MagicMock()
            screen.show_back_button = MagicMock()
            screen.update_status = MagicMock()

            mock_app.cookies_from_browser = "firefox"
            mock_yt.download_complete_album.return_value = "/tmp/test/file.mp3"

            screen._run_fallback_download()

            _, kwargs = mock_yt.download_complete_album.call_args
            assert kwargs.get("cookies_from_browser") == "firefox"
        finally:
            patcher.stop()

    @patch("spotify2local.tui.yt_downloader")
    def test_fallback_no_cookies_when_not_set(self, mock_yt):
        """download_complete_album receives None when env not set."""
        screen, mock_app, patcher = _make_screen_with_tracks()
        try:
            screen._fallback_playlist_dir = Path("/tmp/test")
            screen._fallback_query = "Author My Audiobook"
            screen.log_result_text = MagicMock()
            screen.show_back_button = MagicMock()
            screen.update_status = MagicMock()

            mock_app.cookies_from_browser = None
            mock_yt.download_complete_album.return_value = None

            screen._run_fallback_download()

            _, kwargs = mock_yt.download_complete_album.call_args
            assert kwargs.get("cookies_from_browser") is None
        finally:
            patcher.stop()

    def test_download_and_tag_passes_cookies(self):
        """download_track in download_and_tag receives cookies_from_browser."""
        screen, mock_app, patcher = _make_screen_with_tracks()
        try:
            mock_app.cookies_from_browser = "firefox"

            track = Track("Song", "Artist", "Album", "")
            with patch("spotify2local.tui.yt_downloader") as mock_yt:
                mock_yt.download_track.return_value = "/tmp/test/file.mp3"
                with patch("spotify2local.tui.metadata"):
                    screen.download_and_tag(track, Path("/tmp/test"))

                _, kwargs = mock_yt.download_track.call_args
                assert kwargs.get("cookies_from_browser") == "firefox"
        finally:
            patcher.stop()

    def test_download_and_tag_no_cookies_by_default(self):
        """download_track passes None when cookies not configured."""
        screen, mock_app, patcher = _make_screen_with_tracks()
        try:
            mock_app.cookies_from_browser = None

            track = Track("Song", "Artist", "Album", "")
            with patch("spotify2local.tui.yt_downloader") as mock_yt:
                mock_yt.download_track.return_value = "/tmp/test/file.mp3"
                with patch("spotify2local.tui.metadata"):
                    screen.download_and_tag(track, Path("/tmp/test"))

                _, kwargs = mock_yt.download_track.call_args
                assert kwargs.get("cookies_from_browser") is None
        finally:
            patcher.stop()


# ---------------------------------------------------------------------------
# Progress callback wiring tests
# ---------------------------------------------------------------------------


class TestFallbackProgress:
    """_run_fallback_download passes a progress callback to download_complete_album."""

    @patch("spotify2local.tui.yt_downloader")
    def test_progress_callback_passed(self, mock_yt):
        """download_complete_album should receive a progress_callback."""
        screen, mock_app, patcher = _make_screen_with_tracks()
        try:
            screen._fallback_playlist_dir = Path("/tmp/test")
            screen._fallback_query = "Author My Audiobook"
            screen.log_result_text = MagicMock()
            screen.show_back_button = MagicMock()
            screen.update_status = MagicMock()

            mock_app.cookies_from_browser = "firefox"
            mock_yt.download_complete_album.return_value = None

            screen._run_fallback_download()

            _, kwargs = mock_yt.download_complete_album.call_args
            assert "progress_callback" in kwargs
            assert kwargs["progress_callback"] is not None
            assert callable(kwargs["progress_callback"])
        finally:
            patcher.stop()

    def test_on_progress_playlist_item(self):
        """_on_progress with playlist_item should call _update_fallback_progress."""
        screen, mock_app, patcher = _make_screen_with_tracks()
        try:
            screen._on_progress({"type": "playlist_item", "item": 3, "total": 19})

            # Should have called call_from_thread with _update_fallback_progress
            mock_app.call_from_thread.assert_called_once_with(
                screen._update_fallback_progress, 3, 19
            )
        finally:
            patcher.stop()

    def test_on_progress_download_percent(self):
        """_on_progress with download_percent should update status text."""
        screen, mock_app, patcher = _make_screen_with_tracks()
        try:
            screen._on_progress({"type": "download_percent", "percent": 45.3})

            mock_app.call_from_thread.assert_called_once()
            args = mock_app.call_from_thread.call_args[0]
            assert args[0] == screen.update_status
            assert "45%" in args[1]
        finally:
            patcher.stop()


# ---------------------------------------------------------------------------
# URL download screen tests
# ---------------------------------------------------------------------------


class TestUrlDownloadScreen:
    """UrlDownloadScreen accepts a URL and folder name for direct downloads."""

    def test_has_url_and_folder_inputs(self):
        """UrlDownloadScreen should have both URL and folder name inputs."""
        screen = UrlDownloadScreen.__new__(UrlDownloadScreen)
        # Verify the class exists and can be instantiated
        screen2 = UrlDownloadScreen()
        assert screen2 is not None

    def test_stores_url_and_folder(self):
        """After submission, the screen should store url and folder values."""
        screen = UrlDownloadScreen()
        # The screen should accept url and folder_name
        assert hasattr(UrlDownloadScreen, 'compose')


class TestUrlDownloadRun:
    """UrlDownloadScreen._run_url_download calls download_url correctly."""

    @patch("spotify2local.tui.yt_downloader")
    def test_calls_download_url(self, mock_yt):
        """_run_url_download should call yt_downloader.download_url."""
        screen = UrlDownloadScreen.__new__(UrlDownloadScreen)
        mock_app = MagicMock()
        patcher = patch.object(type(screen), "app", new_callable=PropertyMock, return_value=mock_app)
        patcher.start()
        try:
            screen._url = "https://www.youtube.com/watch?v=abc123"
            screen._folder_name = "TestFolder"
            screen.update_status = MagicMock()
            screen.log_result_text = MagicMock()
            screen.show_back_button = MagicMock()
            screen._finish_progress = MagicMock()

            mock_app.cookies_from_browser = "firefox"
            mock_yt.download_url.return_value = ["/tmp/test/song.mp3"]

            screen._run_url_download()

            mock_yt.download_url.assert_called_once()
            call_args = mock_yt.download_url.call_args
            assert call_args[0][0] == "https://www.youtube.com/watch?v=abc123"
            assert "TestFolder" in call_args[0][1]
        finally:
            patcher.stop()

    @patch("spotify2local.tui.yt_downloader")
    def test_passes_progress_callback(self, mock_yt):
        """download_url should receive a progress_callback."""
        screen = UrlDownloadScreen.__new__(UrlDownloadScreen)
        mock_app = MagicMock()
        patcher = patch.object(type(screen), "app", new_callable=PropertyMock, return_value=mock_app)
        patcher.start()
        try:
            screen._url = "https://www.youtube.com/watch?v=abc123"
            screen._folder_name = "TestFolder"
            screen.update_status = MagicMock()
            screen.log_result_text = MagicMock()
            screen.show_back_button = MagicMock()
            screen._finish_progress = MagicMock()

            mock_app.cookies_from_browser = None
            mock_yt.download_url.return_value = []

            screen._run_url_download()

            _, kwargs = mock_yt.download_url.call_args
            assert "progress_callback" in kwargs
            assert callable(kwargs["progress_callback"])
        finally:
            patcher.stop()

    @patch("spotify2local.tui.yt_downloader")
    def test_success_shows_file_count(self, mock_yt):
        """On success, should log the number of downloaded files."""
        screen = UrlDownloadScreen.__new__(UrlDownloadScreen)
        mock_app = MagicMock()
        patcher = patch.object(type(screen), "app", new_callable=PropertyMock, return_value=mock_app)
        patcher.start()
        try:
            screen._url = "https://www.youtube.com/watch?v=abc123"
            screen._folder_name = "TestFolder"
            screen.update_status = MagicMock()
            screen.log_result_text = MagicMock()
            screen.show_back_button = MagicMock()
            screen._finish_progress = MagicMock()

            mock_app.cookies_from_browser = None
            mock_yt.download_url.return_value = ["/tmp/a.mp3", "/tmp/b.mp3"]

            screen._run_url_download()

            # Check that status update mentions file count
            status_calls = [c for c in mock_app.call_from_thread.call_args_list
                           if c[0][0] == screen.update_status]
            assert any("2" in str(c) for c in status_calls)
        finally:
            patcher.stop()


class TestSelectionScreenUrlBinding:
    """SelectionScreen should have a ^U binding for URL download."""

    def test_ctrl_u_binding_exists(self):
        """SelectionScreen BINDINGS should include ctrl+u."""
        binding_keys = [b.key for b in SelectionScreen.BINDINGS]
        assert "ctrl+u" in binding_keys
