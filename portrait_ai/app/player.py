"""Video player for the Video tab: plays a list of segments (file, in, out) back to back,
with sound, optionally with a music track underneath (for previewing the timeline).

Built on Qt Multimedia (FFmpeg backend), so playback runs in real time with audio.
"""
from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtCore import Qt, QTimer, QUrl, Signal
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtMultimediaWidgets import QVideoWidget
from PySide6.QtWidgets import QCheckBox, QHBoxLayout, QLabel, QPushButton, QSlider, QVBoxLayout, QWidget


@dataclass
class Segment:
    path: str
    in_s: float
    out_s: float

    @property
    def duration(self) -> float:
        return max(0.0, self.out_s - self.in_s)


def fmt(t: float) -> str:
    t = max(0.0, t)
    return f"{int(t // 60):02d}:{t % 60:05.2f}"


class Player(QWidget):
    """Video area + transport controls. Times are seconds on the player's own timeline
    (segments laid end to end); source times are seconds inside a segment's file."""
    position_changed = Signal(float)

    def __init__(self):
        super().__init__()
        self.segments: list[Segment] = []
        self.idx = 0
        self._pending = None            # (source time, play) applied once the new file has loaded
        self._loading_seen = False
        self._want = None               # (source time, tries): re-seek if the backend dropped a seek
        self._ended = False
        self._music_gain = 1.0

        self.video = QVideoWidget()
        self.video.setMinimumSize(320, 180)
        self.video.setStyleSheet("background: black")
        self.audio = QAudioOutput(self)
        self.player = QMediaPlayer(self)
        self.player.setAudioOutput(self.audio)
        self.player.setVideoOutput(self.video)
        self.player.positionChanged.connect(self._on_position)
        self.player.mediaStatusChanged.connect(self._on_status)
        self.music_audio = QAudioOutput(self)
        self.music = QMediaPlayer(self)
        self.music.setAudioOutput(self.music_audio)

        self.play_btn = QPushButton("Play")
        self.play_btn.setToolTip("Play / pause (Space)")
        self.play_btn.clicked.connect(self.toggle)
        stop = QPushButton("Stop")
        stop.clicked.connect(self.stop)
        self.loop = QCheckBox("Loop")
        self.seek_bar = QSlider(Qt.Horizontal)
        self.seek_bar.setRange(0, 1000)
        self.seek_bar.sliderMoved.connect(lambda v: self.seek(v / 1000 * self.total()))
        self.time = QLabel("00:00.00 / 00:00.00")
        self.volume = QSlider(Qt.Horizontal)
        self.volume.setRange(0, 100)
        self.volume.setValue(80)
        self.volume.setMaximumWidth(110)
        self.volume.valueChanged.connect(self._apply_volume)
        self.label = QLabel("")
        self.label.setStyleSheet("color: gray")

        row = QHBoxLayout()
        for w in (self.play_btn, stop, self.loop):
            row.addWidget(w)
        row.addWidget(self.seek_bar, 1)
        row.addWidget(self.time)
        row.addWidget(QLabel("Volume"))
        row.addWidget(self.volume)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.video, 1)
        lay.addLayout(row)
        lay.addWidget(self.label)
        self._apply_volume()

    # ---- content ----
    def set_segments(self, segments: list[Segment], music: str | None = None, music_gain: float = 1.0,
                     label: str = ""):
        """Load new content, paused at its start (the first frame is shown)."""
        self.player.pause()
        self.music.stop()
        self.segments = [s for s in segments if s.duration > 0.01]
        self.music.setSource(QUrl.fromLocalFile(music) if music else QUrl())
        self._music_gain = music_gain
        self._apply_volume()
        self.label.setText(label)
        self._ended = False
        if self.segments:
            self._load(0, self.segments[0].in_s, False)
        else:
            self.player.setSource(QUrl())
        self._update_time(0.0)

    def set_music_gain(self, gain: float):
        self._music_gain = gain
        self._apply_volume()

    def total(self) -> float:
        return sum(s.duration for s in self.segments)

    def _offset(self, i: int) -> float:
        return sum(s.duration for s in self.segments[:i])

    def now(self) -> float:
        """Current time on the player's timeline."""
        if not self.segments:
            return 0.0
        s = self.segments[self.idx]
        return self._offset(self.idx) + min(max(self.player.position() / 1000 - s.in_s, 0.0), s.duration)

    def source_position(self) -> tuple[int, float]:
        """(segment index, seconds in that segment's file) under the playhead."""
        return self.idx, self.player.position() / 1000

    def is_playing(self) -> bool:
        return self.player.playbackState() == QMediaPlayer.PlayingState

    # ---- transport ----
    def toggle(self):
        self.pause() if self.is_playing() else self.play()

    def play(self):
        if not self.segments:
            return
        if self._ended:                              # at the end: start again from the beginning
            self._ended = False
            self.seek(0.0, play=True)
            return
        self.player.play()
        self._sync_music(True, self.now())
        self.play_btn.setText("Pause")

    def pause(self):
        self.player.pause()
        self.music.pause()
        self.play_btn.setText("Play")

    def stop(self):
        self.pause()
        self._ended = False
        if self.segments:
            self.seek(0.0)

    def seek(self, t: float, play: bool | None = None):
        """Jump to time t on the player's timeline."""
        if not self.segments:
            return
        play = self.is_playing() if play is None else play
        t = min(max(t, 0.0), self.total())
        i = 0
        while i < len(self.segments) - 1 and t >= self._offset(i + 1):
            i += 1
        s = self.segments[i]
        self._load(i, s.in_s + (t - self._offset(i)), play)
        self._update_time(t)

    def _load(self, i: int, src_t: float, play: bool):
        self.idx = i
        url = QUrl.fromLocalFile(self.segments[i].path)
        if self.player.source() != url:
            self._pending, self._loading_seen = (src_t, play), False
            self.player.setSource(url)               # applied in _on_status once the NEW file has loaded
            QTimer.singleShot(1500, self._apply_pending_fallback)
            return
        if self._pending:                            # still loading: just change the target
            self._pending = (src_t, play)
            return
        self._start(src_t, play)

    def _apply_pending_fallback(self):
        if self._pending and self.player.mediaStatus() in (QMediaPlayer.LoadedMedia, QMediaPlayer.BufferedMedia):
            src_t, play = self._pending
            self._pending = None
            self._start(src_t, play)

    def _start(self, src_t: float, play: bool):
        self._want = (src_t, 0)
        self.player.setPosition(int(src_t * 1000))
        if play:
            self.player.play()
            self.play_btn.setText("Pause")
        else:
            self.player.pause()                      # paused (not stopped) so the frame is shown
            self.play_btn.setText("Play")
        s = self.segments[self.idx]
        self._sync_music(play, self._offset(self.idx) + src_t - s.in_s)

    def _sync_music(self, play: bool, t: float):
        """Music follows the timeline; re-seek only when it has drifted (keeps cuts smooth)."""
        if self.music.source().isEmpty():
            return
        if not play or abs(self.music.position() / 1000 - t) > 0.15 or not self.music.isPlaying():
            self.music.setPosition(int(t * 1000))
        self.music.play() if play else self.music.pause()

    def _on_status(self, status):
        if status == QMediaPlayer.LoadingMedia:
            self._loading_seen = True
        if self._pending and self._loading_seen and status in (QMediaPlayer.LoadedMedia, QMediaPlayer.BufferedMedia):
            src_t, play = self._pending
            self._pending = None
            self._start(src_t, play)
        elif status == QMediaPlayer.EndOfMedia and self.segments:
            self._segment_finished()

    def _on_position(self, ms: int):
        if not self.segments or self._pending:
            return
        if self._want is not None:                   # make sure the last seek really happened
            want, tries = self._want
            if abs(ms / 1000 - want) > 0.25 and tries < 3:
                self._want = (want, tries + 1)
                self.player.setPosition(int(want * 1000))
                return
            self._want = None
        s = self.segments[self.idx]
        if self.is_playing() and ms / 1000 >= s.out_s - 0.02:
            self._segment_finished()
            return
        self._update_time(self.now())

    def _segment_finished(self):
        if self.idx + 1 < len(self.segments):        # next clip of the timeline
            nxt = self.segments[self.idx + 1]
            self._load(self.idx + 1, nxt.in_s, True)
        elif self.loop.isChecked():
            self.seek(0.0, play=True)
        else:
            self.pause()
            self._ended = True
            self._update_time(self.total())

    # ---- display ----
    def _update_time(self, t: float):
        total = self.total()
        if not self.seek_bar.isSliderDown():
            self.seek_bar.setValue(int(1000 * t / total) if total else 0)
        self.time.setText(f"{fmt(t)} / {fmt(total)}")
        self.position_changed.emit(t)

    def _apply_volume(self, *_):
        v = self.volume.value() / 100
        self.audio.setVolume(v)
        self.music_audio.setVolume(min(1.0, v * self._music_gain))
