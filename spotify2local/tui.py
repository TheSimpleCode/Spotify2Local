from __future__ import annotations
import os
from collections import Counter
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

from typing import Iterable
from textual.app import App, ComposeResult, SystemCommand
from textual.widgets import Input, ListView, ListItem, Footer, Label, Static, ProgressBar, Button
from textual.containers import Vertical, Horizontal, Container
from textual.binding import Binding
from textual.screen import Screen
from textual.worker import Worker, WorkerState
from rich.text import Text
import pyfiglet
from dotenv import load_dotenv

from . import spotify_api
from . import yt_downloader
from . import metadata

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

OUTPUT_DIR = Path.home() / "Downloads" / "Spotify2Local"
MAX_WORKERS = 1

# ---------------------------------------------------------------------------
# Shared Widgets
# ---------------------------------------------------------------------------

class Banner(Static):
    """A custom banner with Figlet ASCII art and a color gradient."""
    def compose(self) -> ComposeResult:
        fig = pyfiglet.Figlet(font='slant')
        ascii_art = fig.renderText('Spotify2Local')
        lines = ascii_art.splitlines()
        styled_text = Text()
        for i, line in enumerate(lines):
            color = "#1DB954" if i < len(lines) // 2 else "#1ED760"
            styled_text.append(line + "\n", style=f"bold {color}")
        yield Label(styled_text, id="app-title")
        yield Label("[dim]Turn any Spotify playlist into an offline audio library.[/dim]", id="app-subtitle")

# ---------------------------------------------------------------------------
# Screens
# ---------------------------------------------------------------------------

class PlaylistItem(ListItem):
    """A single playlist in the list."""
    def __init__(self, playlist: spotify_api.PlaylistInfo) -> None:
        super().__init__()
        self.playlist = playlist

    def compose(self) -> ComposeResult:
        yield Label(f"[bold cyan]{self.playlist.name}[/bold cyan]")
        yield Label(f"[dim]{self.playlist.track_count} tracks[/dim]", classes="track-count")

class SelectionScreen(Screen[spotify_api.PlaylistInfo | str]):
    """The main playlist selection screen."""

    BINDINGS = [
        Binding("escape", "app.quit", "Exit"),
        Binding("enter", "select", "Select"),
        Binding("ctrl+u", "url_download", "URL Download", priority=True),
        Binding("up", "cursor_up", "Up", show=False),
        Binding("down", "cursor_down", "Down", show=False),
    ]

    def __init__(self, playlists: list[spotify_api.PlaylistInfo]) -> None:
        super().__init__()
        self.all_playlists = playlists

    def compose(self) -> ComposeResult:
        yield Vertical(
            Banner(),
            Input(placeholder="Search your playlists...", id="search-input"),
            ListView(id="playlist-list"),
            Static("Enter: Select | ^U: URL Download | Esc: Exit | 0: Spotify URL", id="help-text"),
            id="container"
        )
        yield Footer()

    def on_mount(self) -> None:
        self.query_one(Input).focus()
        self.update_list("")

    def on_key(self, event: Binding) -> None:
        try:
            list_view = self.query_one(ListView)
            if event.key == "up":
                list_view.action_cursor_up()
                event.stop()
            elif event.key == "down":
                list_view.action_cursor_down()
                event.stop()
        except Exception:
            pass

    def on_input_changed(self, event: Input.Changed) -> None:
        search_term = event.value.lower()
        if search_term == "0":
            self.dismiss("manual")
            return
        self.update_list(search_term)

    def on_input_submitted(self, event: Input.Submitted) -> None:
        list_view = self.query_one(ListView)
        if list_view.highlighted_child:
            self.dismiss(list_view.highlighted_child.playlist)

    def update_list(self, filter_text: str) -> None:
        list_view = self.query_one(ListView)
        list_view.clear()
        starts_with = []
        contains = []
        for pl in self.all_playlists:
            name_lower = pl.name.lower()
            if not filter_text or name_lower.startswith(filter_text):
                starts_with.append(pl)
            elif filter_text in name_lower:
                contains.append(pl)
        for pl in (starts_with + contains):
            list_view.append(PlaylistItem(pl))
        if list_view.children:
            list_view.index = 0

    def action_select(self) -> None:
        list_view = self.query_one(ListView)
        if list_view.highlighted_child:
            self.dismiss(list_view.highlighted_child.playlist)

    def action_url_download(self) -> None:
        """Open the URL download screen (^U)."""
        self.dismiss("url_download")

class ManualUrlScreen(Screen[str]):
    """Screen for entering a manual Spotify URL."""
    def compose(self) -> ComposeResult:
        yield Vertical(
            Banner(),
            Label("[bold cyan]Enter Spotify Playlist URL:[/bold cyan]"),
            Input(placeholder="https://open.spotify.com/playlist/...", id="manual-url-input"),
            Static("Enter: Download | Esc: Back to Selection", id="help-text"),
            id="container"
        )
        yield Footer()

    def on_mount(self) -> None:
        self.query_one(Input).focus()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.value.strip():
            self.dismiss(event.value.strip())

    def on_key(self, event: Binding) -> None:
        if event.key == "escape":
            self.dismiss("")

class ConfirmFallbackScreen(Screen[str | None]):
    """Modal asking whether to attempt a complete album download.

    Dismisses with the (possibly edited) search query on *Ja*, or
    ``None`` on *Nein*.
    """

    def __init__(self, failed: int, total: int, suggested_query: str = "") -> None:
        super().__init__()
        self.failed = failed
        self.total = total
        self.suggested_query = suggested_query

    def compose(self) -> ComposeResult:
        yield Vertical(
            Label(
                f"[bold yellow]{self.failed} von {self.total} Tracks fehlgeschlagen[/bold yellow]\n\n"
                "Komplett-Download versuchen?",
                id="fallback-label",
            ),
            Label("[dim]Suchbegriff oder YouTube Music Playlist-URL:[/dim]"),
            Input(value=self.suggested_query, id="fallback-query"),
            Horizontal(
                Button("Ja", id="fallback-yes", variant="success"),
                Button("Nein", id="fallback-no", variant="error"),
                id="fallback-buttons",
            ),
            id="fallback-container",
        )

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "fallback-yes":
            query = self.query_one("#fallback-query", Input).value.strip()
            self.dismiss(query or None)
        else:
            self.dismiss(None)


class UrlDownloadScreen(Screen):
    """Screen for downloading from a direct URL with a custom folder name.

    Opened via ``^U`` from the selection screen.  The user enters a URL
    (YouTube / YouTube Music) and a folder name.  Downloads are saved to
    ``OUTPUT_DIR / folder_name`` with a progress bar.
    """

    BINDINGS = [
        Binding("escape", "back", "Back", priority=True),
    ]

    _url: str = ""
    _folder_name: str = ""

    def compose(self) -> ComposeResult:
        yield Vertical(
            Banner(),
            Label("[bold cyan]URL Download[/bold cyan]"),
            Label("[dim]YouTube / YouTube Music URL:[/dim]"),
            Input(placeholder="https://music.youtube.com/playlist?list=...", id="url-input"),
            Label("[dim]Ordnername (wird unter Downloads/Spotify2Local/ erstellt):[/dim]"),
            Input(placeholder="Mein Hörbuch", id="folder-input"),
            Button("Download starten", id="start-url-download", variant="success"),
            Label("", id="status-label"),
            ProgressBar(total=100, show_percentage=True, id="download-progress"),
            ListView(id="log-view"),
            Button("Back to Selection", id="back-btn", variant="primary"),
            Static("Enter: Start | Esc: Back", id="help-text"),
            id="container"
        )
        yield Footer()

    def on_mount(self) -> None:
        self.query_one("#download-progress").display = False
        self.query_one("#log-view").display = False
        self.query_one("#back-btn").display = False
        self.query_one("#url-input", Input).focus()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "start-url-download":
            self._start_download()
        elif event.button.id == "back-btn":
            self.dismiss()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id == "url-input":
            self.query_one("#folder-input", Input).focus()
        elif event.input.id == "folder-input":
            self._start_download()

    def _start_download(self) -> None:
        url = self.query_one("#url-input", Input).value.strip()
        folder = self.query_one("#folder-input", Input).value.strip()

        if not url:
            self.update_status("[red]Bitte eine URL eingeben.[/red]")
            return
        if not folder:
            self.update_status("[red]Bitte einen Ordnernamen eingeben.[/red]")
            return

        self._url = url
        self._folder_name = folder

        # Hide input controls, show progress
        self.query_one("#start-url-download", Button).display = False
        self.query_one("#url-input", Input).display = False
        self.query_one("#folder-input", Input).display = False
        self.query_one("#download-progress").display = True
        self.query_one("#log-view").display = True

        self.update_status(f"[yellow]Downloading to {folder}...[/yellow]")
        self.run_worker(self._run_url_download, thread=True)

    def _run_url_download(self) -> None:
        """Download from URL (runs in worker thread)."""
        try:
            target_dir = OUTPUT_DIR / self._folder_name
            self.app.call_from_thread(
                self.log_result_text,
                f"[yellow]URL:[/yellow] {self._url}",
            )
            self.app.call_from_thread(
                self.log_result_text,
                f"[yellow]Ziel:[/yellow] {target_dir}",
            )

            files = yt_downloader.download_url(
                self._url,
                str(target_dir),
                cookies_from_browser=self.app.cookies_from_browser,
                progress_callback=self._on_progress,
            )

            if files:
                self.app.call_from_thread(self._finish_progress)
                self.app.call_from_thread(
                    self.log_result_text,
                    f"[bold green]✓ {len(files)} Dateien heruntergeladen[/bold green]",
                )
                self.app.call_from_thread(
                    self.update_status,
                    f"[bold green]Done![/bold green] {len(files)} Dateien gespeichert in {target_dir}",
                )
            else:
                self.app.call_from_thread(
                    self.log_result_text,
                    "[red]✗ Download fehlgeschlagen[/red]",
                )
                self.app.call_from_thread(
                    self.update_status,
                    "[bold red]Download fehlgeschlagen.[/bold red]",
                )
        except Exception as exc:
            self.app.call_from_thread(
                self.log_result_text,
                f"[red]Fehler: {exc}[/red]",
            )
            self.app.call_from_thread(
                self.update_status,
                "[bold red]Download fehlgeschlagen.[/bold red]",
            )
        finally:
            self.app.call_from_thread(self.show_back_button)

    def _on_progress(self, info: dict) -> None:
        """Handle progress events from yt-dlp (called from worker thread)."""
        if info["type"] == "playlist_item":
            item = info["item"]
            total = info["total"]
            self.app.call_from_thread(self._update_progress, item, total)
        elif info["type"] == "download_percent":
            pct = info["percent"]
            self.app.call_from_thread(
                self.update_status,
                f"[yellow]Downloading... {pct:.0f}%[/yellow]",
            )

    def _update_progress(self, item: int, total: int) -> None:
        """Update progress bar for playlist download (called on main thread)."""
        prog = self.query_one("#download-progress", ProgressBar)
        prog.total = total
        prog.progress = item - 1
        pct = int((item - 1) / total * 100) if total else 0
        self.update_status(
            f"[yellow]Downloading {item}/{total} ({pct}%)...[/yellow]"
        )
        self.log_result_text(f"[cyan]⬇ Datei {item} von {total}[/cyan]")

    def _finish_progress(self) -> None:
        """Set the progress bar to 100%."""
        prog = self.query_one("#download-progress", ProgressBar)
        if prog.total:
            prog.progress = prog.total

    def update_status(self, text: str) -> None:
        self.query_one("#status-label", Label).update(text)

    def log_result_text(self, text: str) -> None:
        log = self.query_one("#log-view", ListView)
        log.append(ListItem(Label(text)))
        log.scroll_end()

    def show_back_button(self) -> None:
        btn = self.query_one("#back-btn", Button)
        btn.display = True
        btn.focus()

    def action_back(self) -> None:
        if self.query_one("#back-btn").display:
            self.dismiss()


class DownloadScreen(Screen):
    """Shows the progress of downloading a playlist."""

    BINDINGS = [
        Binding("enter", "back", "Back to Selection", show=False),
        Binding("escape", "back", "Back", show=False),
    ]

    def __init__(self, playlist_url: str) -> None:
        super().__init__()
        self.playlist_url = playlist_url
        self.tracks: list[spotify_api.Track] = []
        self.playlist_name: str = ""

    def compose(self) -> ComposeResult:
        yield Vertical(
            Banner(),
            Label("[yellow]Preparing download...", id="status-label"),
            ProgressBar(total=100, show_percentage=True, id="download-progress"),
            ListView(id="log-view"),
            Button("Back to Selection", id="back-btn", variant="primary"),
            id="container"
        )
        yield Footer()

    def on_mount(self) -> None:
        self.query_one("#log-view").can_focus = False
        self.query_one("#back-btn").display = False
        self.run_worker(self.start_pipeline, thread=True)

    def start_pipeline(self) -> None:
        try:
            self.app.call_from_thread(self.update_status, "[yellow]Fetching tracks from Spotify...[/yellow]")
            self.playlist_name, self.tracks = spotify_api.get_playlist_tracks(self.playlist_url)
            
            if not self.tracks:
                self.app.call_from_thread(self.update_status, "[red]Playlist is empty.[/red]")
                self.app.call_from_thread(self.show_back_button)
                return

            self.app.call_from_thread(self.update_status, f"[green]Downloading [bold]{len(self.tracks)}[/bold] tracks from [bold]{self.playlist_name}[/bold][/green]")
            self.app.call_from_thread(self.setup_progress, len(self.tracks))

            safe_name = yt_downloader.sanitize_filename(self.playlist_name)
            playlist_dir = OUTPUT_DIR / safe_name
            playlist_dir.mkdir(parents=True, exist_ok=True)

            failed_count = 0
            with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
                futures = {
                    executor.submit(self.download_and_tag, track, playlist_dir): track
                    for track in self.tracks
                }

                for future in as_completed(futures):
                    success, track, error = future.result()
                    if not success:
                        failed_count += 1
                    self.app.call_from_thread(self.log_result, success, track, error)

            # --- Fallback: complete album download ---
            self._fallback_failed = failed_count
            self._fallback_total = len(self.tracks)
            self._fallback_playlist_dir = playlist_dir

            if self.should_offer_fallback(failed_count, len(self.tracks)):
                self.app.call_from_thread(self._check_fallback)
                return

            self.app.call_from_thread(self.update_status, f"[bold green]Done![/bold green] Files saved to {playlist_dir.resolve()}")
            self.app.call_from_thread(self.show_back_button)

        except Exception as exc:
            self.app.call_from_thread(self.handle_error, exc)
            self.app.call_from_thread(self.show_back_button)

    def update_status(self, text: str) -> None:
        self.query_one("#status-label", Label).update(text)

    def setup_progress(self, total: int) -> None:
        prog = self.query_one("#download-progress", ProgressBar)
        prog.total = total
        prog.progress = 0

    def log_result(self, success: bool, track: spotify_api.Track, error: str) -> None:
        log = self.query_one("#log-view", ListView)
        if success:
            log.append(ListItem(Label(f"[green]✓[/green] {track.artist} - {track.name}")))
        else:
            log.append(ListItem(Label(f"[red]✗ {track.artist} - {track.name}[/red]: {error}")))
        self.query_one("#download-progress", ProgressBar).advance(1)
        log.scroll_end()

    def handle_error(self, exc: Exception) -> None:
        from spotipy.exceptions import SpotifyException
        status = self.query_one("#status-label", Label)
        log = self.query_one("#log-view", ListView)
        if isinstance(exc, SpotifyException) and exc.http_status == 403:
            status.update("[bold red]Access Forbidden (403)[/bold red]")
            log.append(ListItem(Label("[red]Spotify restricted access to this playlist.[/red]")))
        else:
            status.update(f"[bold red]Error:[/bold red] {exc}")

    def show_back_button(self) -> None:
        btn = self.query_one("#back-btn", Button)
        btn.display = True
        btn.focus()

    # ------------------------------------------------------------------
    # Fallback: complete album / audiobook download
    # ------------------------------------------------------------------

    _fallback_failed: int = 0
    _fallback_total: int = 0
    _fallback_playlist_dir: Path | None = None
    _fallback_query: str | None = None

    def _check_fallback(self) -> None:
        """Called on the main thread after the download worker finishes.

        If fallback is warranted, push the confirmation screen; otherwise
        the pipeline already showed the final status.
        """
        if (
            self._fallback_playlist_dir is not None
            and self.should_offer_fallback(self._fallback_failed, self._fallback_total)
        ):
            album = self.most_common_album(self.tracks)
            artist = self.tracks[0].artist if self.tracks else ""
            suggested = f"{artist} {album}".strip()
            self.app.push_screen(
                ConfirmFallbackScreen(self._fallback_failed, self._fallback_total, suggested),
                self._on_fallback_decision,
            )

    def _on_fallback_decision(self, query: str | None) -> None:
        """Callback from :class:`ConfirmFallbackScreen`.

        *query* is the (possibly edited) search string, or ``None`` when
        the user declined.
        """
        if query and self._fallback_playlist_dir is not None:
            self._fallback_query = query
            self.run_worker(self._run_fallback_download, thread=True)
        else:
            self.show_back_button()

    def _on_progress(self, info: dict) -> None:
        """Handle a progress event from yt-dlp (called from worker thread)."""
        if info["type"] == "playlist_item":
            item = info["item"]
            total = info["total"]
            self.app.call_from_thread(self._update_fallback_progress, item, total)
        elif info["type"] == "download_percent":
            # Per-file percent — update status text only
            pct = info["percent"]
            self.app.call_from_thread(
                self.update_status,
                f"[yellow]Downloading... {pct:.0f}%[/yellow]",
            )

    def _update_fallback_progress(self, item: int, total: int) -> None:
        """Update the progress bar for playlist download (called on main thread)."""
        prog = self.query_one("#download-progress", ProgressBar)
        prog.total = total
        prog.progress = item - 1  # item N starts, so N-1 are done
        pct = int((item - 1) / total * 100) if total else 0
        self.update_status(
            f"[yellow]Downloading {item}/{total} ({pct}%)...[/yellow]"
        )
        self.log_result_text(
            f"[cyan]⬇ Datei {item} von {total}[/cyan]"
        )

    def _finish_fallback_progress(self) -> None:
        """Set the progress bar to 100% (called on main thread)."""
        prog = self.query_one("#download-progress", ProgressBar)
        if prog.total:
            prog.progress = prog.total

    def _run_fallback_download(self) -> None:
        """Download the complete album as a single MP3 (runs in worker thread)."""
        try:
            playlist_dir = self._fallback_playlist_dir
            album = self.most_common_album(self.tracks)
            artist = self.tracks[0].artist if self.tracks else ""
            query = self._fallback_query

            self.app.call_from_thread(
                self.update_status,
                f"[yellow]Suche Komplett-Download...[/yellow]",
            )
            self.app.call_from_thread(
                self.log_result_text,
                f"[yellow]Suche:[/yellow] {query}",
            )

            result_path = yt_downloader.download_complete_album(
                artist, album, str(playlist_dir), custom_query=query,
                cookies_from_browser=self.app.cookies_from_browser,
                progress_callback=self._on_progress,
            )

            if result_path:
                # Mark progress as complete
                self.app.call_from_thread(self._finish_fallback_progress)
                # Count how many mp3 files were downloaded (URL playlists
                # create multiple files).
                mp3_files = list(playlist_dir.glob("*.mp3"))
                if len(mp3_files) > 1:
                    self.app.call_from_thread(
                        self.log_result_text,
                        f"[bold green]✓ Komplett-Download:[/bold green] {len(mp3_files)} Dateien",
                    )
                    self.app.call_from_thread(
                        self.update_status,
                        f"[bold green]Done![/bold green] {len(mp3_files)} Dateien gespeichert in {playlist_dir.resolve()}",
                    )
                else:
                    fname = Path(result_path).name
                    self.app.call_from_thread(
                        self.log_result_text,
                        f"[bold green]✓ Komplett-Download:[/bold green] {fname}",
                    )
                    self.app.call_from_thread(
                        self.update_status,
                        f"[bold green]Done![/bold green] {fname} saved to {playlist_dir.resolve()}",
                    )
            else:
                self.app.call_from_thread(
                    self.log_result_text,
                    "[red]✗ Komplett-Download fehlgeschlagen[/red]",
                )
                self.app.call_from_thread(
                    self.update_status,
                    "[bold red]Komplett-Download fehlgeschlagen.[/bold red]",
                )
        except Exception as exc:
            self.app.call_from_thread(
                self.log_result_text,
                f"[red]Fehler: {exc}[/red]",
            )
            self.app.call_from_thread(
                self.update_status,
                "[bold red]Komplett-Download fehlgeschlagen.[/bold red]",
            )
        finally:
            self.app.call_from_thread(self.show_back_button)

    def log_result_text(self, text: str) -> None:
        """Append a free-form text line to the log view."""
        log = self.query_one("#log-view", ListView)
        log.append(ListItem(Label(text)))
        log.scroll_end()

    # ------------------------------------------------------------------
    # Fallback helpers (static)
    # ------------------------------------------------------------------

    @staticmethod
    def should_offer_fallback(failed: int, total: int) -> bool:
        """Return ``True`` when the failure rate is **above** 80 %."""
        if total == 0:
            return False
        return (failed / total) > 0.8

    @staticmethod
    def most_common_album(tracks: list[spotify_api.Track]) -> str:
        """Return the most frequent album name among *tracks*, or ``""``."""
        if not tracks:
            return ""
        counts = Counter(t.album for t in tracks)
        return counts.most_common(1)[0][0]

    def download_and_tag(self, track: spotify_api.Track, playlist_dir: Path) -> tuple[bool, spotify_api.Track, str]:
        try:
            mp3_path = yt_downloader.download_track(
                track.name, track.artist, playlist_dir,
                cookies_from_browser=self.app.cookies_from_browser,
            )
            if not mp3_path: return False, track, "No file path"
            metadata.embed_metadata(Path(mp3_path), track.name, track.artist, track.album, track.art_url)
            return True, track, ""
        except Exception as e:
            return False, track, str(e)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "back-btn":
            self.dismiss()

    def action_back(self) -> None:
        """Handle Enter/Esc keys to return if the download is finished."""
        if self.query_one("#back-btn").display:
            self.dismiss()

class SetupScreen(Screen[bool]):
    """First-run screen to configure Spotify API credentials."""

    BINDINGS = [
        Binding("escape", "app.quit", "Exit"),
    ]

    def compose(self) -> ComposeResult:
        yield Vertical(
            Banner(),
            Label("[bold cyan]Welcome to Spotify2Local![/bold cyan]"),
            Label("To get started, you need to configure your Spotify API credentials."),
            Label("1. Go to [cyan][underline]https://developer.spotify.com/dashboard[/underline][/cyan] and log in."),
            Label("2. Click [bold]'Create app'[/bold]. Name it whatever you like."),
            Label("3. Set the Redirect URI to [bold cyan]http://127.0.0.1:9090[/bold cyan]."),
            Label("4. Copy the Client ID and Client Secret into the fields below."),
            Input(placeholder="Client ID", id="client-id", password=False),
            Input(placeholder="Client Secret", id="client-secret", password=True),
            Button("Save & Continue", id="save-btn", variant="success"),
            id="setup-container"
        )
        yield Footer()

    def on_mount(self) -> None:
        self.query_one("#client-id").focus()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "save-btn":
            client_id = self.query_one("#client-id", Input).value.strip()
            client_secret = self.query_one("#client-secret", Input).value.strip()

            if not client_id or not client_secret:
                self.app.notify("Client ID and Secret are required.", severity="error")
                return

            # Save to .env
            config_dir = Path.home() / ".spotify2local"
            config_dir.mkdir(parents=True, exist_ok=True)
            env_path = config_dir / ".env"
            env_content = (
                f"SPOTIPY_CLIENT_ID={client_id}\n"
                f"SPOTIPY_CLIENT_SECRET={client_secret}\n"
                f"SPOTIPY_REDIRECT_URI=http://127.0.0.1:9090\n"
            )
            env_path.write_text(env_content)

            # Reload env vars in current process (so spotify_api uses them)
            os.environ["SPOTIPY_CLIENT_ID"] = client_id
            os.environ["SPOTIPY_CLIENT_SECRET"] = client_secret
            os.environ["SPOTIPY_REDIRECT_URI"] = "http://127.0.0.1:9090"

            self.app.notify("Credentials saved successfully!", severity="information")
            self.dismiss(True)

class Spotify2LocalApp(App):
    """The full Spotify2Local TUI application."""

    CSS_PATH = "App.css"
    playlists: list[spotify_api.PlaylistInfo] = []
    cookies_from_browser: str | None = None

    def get_system_commands(self, screen: Screen) -> Iterable[SystemCommand]:
        yield from super().get_system_commands(screen)
        yield SystemCommand(
            "URL Download",
            "Download audio from a YouTube/YouTube Music URL",
            self._open_url_download,
        )

    def _open_url_download(self) -> None:
        """Open the URL download screen from the command palette."""
        self.push_screen(UrlDownloadScreen(), self.handle_download_finished)

    def on_mount(self) -> None:
        config_dir = Path.home() / ".spotify2local"
        load_dotenv(dotenv_path=config_dir / ".env")
        self.cookies_from_browser = os.getenv("COOKIES_FROM_BROWSER") or None
        client_id = os.getenv("SPOTIPY_CLIENT_ID")
        client_secret = os.getenv("SPOTIPY_CLIENT_SECRET")
        if not client_id or not client_secret:
            self.push_screen(SetupScreen(), self.handle_setup_finished)
        else:
            self.run_worker(self.load_initial_data, thread=True)

    def handle_setup_finished(self, success: bool | None) -> None:
        if success:
            self.run_worker(self.load_initial_data, thread=True)
        else:
            self.exit()

    def load_initial_data(self) -> None:
        try:
            self.playlists = spotify_api.get_user_playlists()
            self.call_from_thread(self.show_selection)
        except Exception as e:
            self.call_from_thread(self.notify, f"Could not fetch playlists: {e}", severity="error")
            self.call_from_thread(self.show_selection)

    def show_selection(self) -> None:
        self.push_screen(SelectionScreen(self.playlists), self.handle_selection)

    def handle_selection(self, result: spotify_api.PlaylistInfo | str | None) -> None:
        if result == "manual":
            self.push_screen(ManualUrlScreen(), self.handle_manual_url)
        elif result == "url_download":
            self.push_screen(UrlDownloadScreen(), self.handle_download_finished)
        elif isinstance(result, spotify_api.PlaylistInfo):
            self.push_screen(DownloadScreen(result.url), self.handle_download_finished)
        elif result is None:
            self.exit()

    def handle_manual_url(self, url: str | None) -> None:
        if url:
            self.push_screen(DownloadScreen(url), self.handle_download_finished)
        else:
            self.show_selection()

    def handle_download_finished(self, _) -> None:
        self.show_selection()

if __name__ == "__main__":
    app = Spotify2LocalApp()
    app.run()
