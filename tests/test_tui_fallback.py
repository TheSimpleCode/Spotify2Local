"""Tests for fallback logic in DownloadScreen (tui.py)."""

from pathlib import Path
from unittest.mock import MagicMock, PropertyMock, patch, call

import pytest

from spotify2local.spotify_api import Track
from spotify2local.tui import DownloadScreen, ConfirmFallbackScreen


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

            screen._on_fallback_decision(True)

            screen.run_worker.assert_called_once_with(screen._run_fallback_download, thread=True)
        finally:
            patcher.stop()

    def test_declined_shows_back_button(self):
        screen, mock_app, patcher = _make_screen_with_tracks()
        try:
            screen._fallback_playlist_dir = Path("/tmp/test")
            screen.run_worker = MagicMock()
            screen.show_back_button = MagicMock()

            screen._on_fallback_decision(False)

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
            screen.log_result_text = MagicMock()
            screen.show_back_button = MagicMock()
            screen.update_status = MagicMock()

            mock_yt.download_complete_album.return_value = "/tmp/test/Author - My Audiobook.mp3"

            screen._run_fallback_download()

            mock_yt.download_complete_album.assert_called_once_with(
                "Author", "My Audiobook", str(Path("/tmp/test"))
            )
            # call_from_thread is used; check the calls it forwarded
            status_calls = [c for c in mock_app.call_from_thread.call_args_list
                            if c[0][0] == screen.log_result_text]
            assert len(status_calls) == 1
            assert "Komplett-Download" in status_calls[0][0][1]
            assert "✓" in status_calls[0][0][1]
        finally:
            patcher.stop()

    @patch("spotify2local.tui.yt_downloader")
    def test_failure_logs_error(self, mock_yt):
        screen, mock_app, patcher = _make_screen_with_tracks()
        try:
            screen._fallback_playlist_dir = Path("/tmp/test")
            screen.log_result_text = MagicMock()
            screen.show_back_button = MagicMock()
            screen.update_status = MagicMock()

            mock_yt.download_complete_album.return_value = None

            screen._run_fallback_download()

            status_calls = [c for c in mock_app.call_from_thread.call_args_list
                            if c[0][0] == screen.log_result_text]
            assert len(status_calls) == 1
            assert "fehlgeschlagen" in status_calls[0][0][1]
        finally:
            patcher.stop()

    @patch("spotify2local.tui.yt_downloader")
    def test_always_shows_back_button(self, mock_yt):
        screen, mock_app, patcher = _make_screen_with_tracks()
        try:
            screen._fallback_playlist_dir = Path("/tmp/test")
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
            assert "no yt-dlp" in error_calls[0][0][1]
        finally:
            patcher.stop()
