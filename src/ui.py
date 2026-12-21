import string

from pathlib import Path

import moderngl_window
import moderngl_window.context.pyqt5.window as qtw

from PyQt5 import QtOpenGL, QtWidgets
from PyQt5.QtCore import QSize, Qt, QTimer, QRect
from PyQt5.QtGui import QScreen, QColor, QFontMetrics
from PyQt5.Qt import QPainter, QWidget, pyqtSlot, QEvent

from config import Config, ConfigVal
from state_manager import global_state_manager, global_state_mutex

from const import WINDOW_SIZE_X, WINDOW_SIZE_Y

_g_ui_widget = None
_g_boost_hud = None
_g_playback_bar = None
_g_scoreboard = None

_g_scaling_factor = 1
def update_scaling_factor(app: QtWidgets.QApplication):
    global _g_scaling_factor

    # Make a test label
    alphabet = string.ascii_lowercase[:14]
    test_label = QtWidgets.QLabel(alphabet)
    test_label.setStyleSheet(app.styleSheet())
    test_label.ensurePolished()

    font_height = test_label.fontMetrics().height()

    _g_scaling_factor = font_height / 13

    print("Scaling factor updated to", _g_scaling_factor)

def get_scaling_factor():
    return _g_scaling_factor

def set_target_size(widget: QtWidgets.QWidget):
    base_size = QSize(*widget.SIZE)
    base_size.setWidth(round(base_size.width() * get_scaling_factor()))
    base_size.setHeight(round(base_size.height() * get_scaling_factor()))
    min_size = widget.sizeHint()

    #if widget.layout() is not None:
    #    min_size = widget.layout().sizeHint()
    #    min_size += QSize(widget.layout().spacing(), widget.layout().spacing()) * 2

    size = QSize(max(base_size.width(), min_size.width()), max(base_size.height(), min_size.height()))
    widget.setFixedSize(size)
    widget.resize(size)

class QConfigVal(QWidget):
    FLOAT_SLIDER_PREC = 100

    def __init__(self, name: str, config_val: ConfigVal):
        QWidget.__init__(self)

        self.name = name
        self.config_val = config_val

        self.setAttribute(Qt.WA_StyledBackground)
        self.setAutoFillBackground(True)

        self.layout = QtWidgets.QVBoxLayout(self)
        self.layout.setAlignment(Qt.AlignTop)

        self.label = QtWidgets.QLabel("...")

        self.slider = QtWidgets.QSlider(Qt.Horizontal, self)
        self.slider.setFixedHeight(round(10 * get_scaling_factor()))

        self.float_mode = (config_val.max - config_val.min) < 10

        if self.float_mode:
            self.slider.setRange(0, self.FLOAT_SLIDER_PREC)
            val_frac = (config_val.val - config_val.min) / (config_val.max - config_val.min)
            self.slider.setValue(round(val_frac * self.FLOAT_SLIDER_PREC))
        else:
            self.slider.setRange(round(config_val.min), round(config_val.max))
            self.slider.setValue(round(config_val.val))

        self.slider.valueChanged.connect(self.on_val_changed)

        self.on_val_changed()

        self.layout.addWidget(self.label)
        self.layout.addWidget(self.slider)

    def get_beautified_name(self):
        bname = self.name.replace('_''', ' ').capitalize()
        return bname

    @pyqtSlot()
    def on_val_changed(self):
        if self.float_mode:
            slider_frac = self.slider.value() / self.FLOAT_SLIDER_PREC
            self.config_val.val = self.config_val.min + (self.config_val.max - self.config_val.min) * slider_frac
        else:
            self.config_val.val = self.slider.value()
        self.label.setText(self.get_beautified_name() + ": " + str(self.config_val.val))

class QEditConfigWidget(QWidget):
    SIZE = (300, 500)

    def __init__(self, config: Config):
        QWidget.__init__(self)

        self.setAttribute(Qt.WA_StyledBackground)
        self.setAutoFillBackground(True)

        self.setLayout(QtWidgets.QVBoxLayout(self))

        self.text_label = QtWidgets.QLabel("Settings:\n")
        self.layout().addWidget(self.text_label)

        self.config = config

        self.camera_group = QtWidgets.QGroupBox("Camera")
        self.camera_group_layout = QtWidgets.QVBoxLayout(self)
        self.camera_group.setLayout(self.camera_group_layout)
        self.layout().addWidget(self.camera_group)

        for name, obj in self.config.__dict__.items():
            if isinstance(obj, ConfigVal):
                config_val = obj # type: ConfigVal

                widget = QConfigVal(name, config_val)

                if name.startswith("camera_"):
                    self.camera_group_layout.addWidget(widget)

        self.footer_label = QtWidgets.QLabel("\n(Click outside this area to close settings)")
        # TODO: Kinda hacky, ideally use setDisabled(True) and add disabled color to stylesheet?
        self.footer_label.setStyleSheet("color: gray")
        self.layout().addWidget(self.footer_label)

        set_target_size(self)

    def update(self):
        super().update()

class QUIBarWidget(QWidget):
    SIZE = (150, 100)

    def __init__(self, parent_window):
        QWidget.__init__(self)

        self.config_edit_popup = None

        self.parent_window = parent_window

        self.setAttribute(Qt.WA_StyledBackground)
        self.setAutoFillBackground(True)

        vbox = QtWidgets.QFormLayout()

        self.text_label = QtWidgets.QLabel("...")
        vbox.addWidget(self.text_label)

        self.edit_config_button = QtWidgets.QPushButton("Edit Settings")
        self.edit_config_button.clicked.connect(self.on_edit_config)
        vbox.addWidget(self.edit_config_button)

        self.setLayout(vbox)

        self._base_size = QSize(
            round(self.SIZE[0] * get_scaling_factor()),
            round(self.SIZE[1] * get_scaling_factor())
        )
        set_target_size(self)

        global _g_ui_widget
        _g_ui_widget = self

    def update(self):
        super().update()

    @pyqtSlot()
    def on_edit_config(self):
        self.parent_window.toggle_edit_config()

    def set_text(self, text: str):
        if text == self.text_label.text():
            return
        self.text_label.setText(text)
        hint = self.sizeHint()
        target = QSize(
            max(self._base_size.width(), hint.width()),
            max(self._base_size.height(), hint.height())
        )
        if target != self.size():
            self.setFixedSize(target)
            self.resize(target)

def get_ui() -> QUIBarWidget:
    return _g_ui_widget


class QBoostHudWidget(QWidget):
    def __init__(self, parent_window):
        QWidget.__init__(self, parent_window)
        self.parent_window = parent_window
        self._last_key = None
        self._rows = []

        self.setAttribute(Qt.WA_StyledBackground)
        self.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self.setAutoFillBackground(True)
        self.setStyleSheet(
            "QBoostHudWidget { background: rgba(18, 18, 18, 220); border: 1px solid #5A5A5A; }"
            "QLabel { background: transparent; border: none; color: #DDDDDD; }"
        )

        self._layout = QtWidgets.QVBoxLayout(self)
        self._layout.setContentsMargins(10, 8, 10, 8)
        self._layout.setSpacing(6)

        self._header = QtWidgets.QLabel("Boost")
        self._header.setStyleSheet("font-weight: bold; color: #DDDDDD; background: transparent; border: none;")
        self._layout.addWidget(self._header)

        self.hide()

        global _g_boost_hud
        _g_boost_hud = self

    def _rebuild_rows(self, count: int):
        while self._rows:
            row_widget, _, _, _ = self._rows.pop()
            self._layout.removeWidget(row_widget)
            row_widget.deleteLater()

        bar_width = round(140 * get_scaling_factor())
        bar_height = round(14 * get_scaling_factor())
        label_width = round(70 * get_scaling_factor())
        val_width = round(32 * get_scaling_factor())

        for _ in range(count):
            row_widget = QtWidgets.QWidget(self)
            row_widget.setStyleSheet("background: transparent; border: none;")
            hbox = QtWidgets.QHBoxLayout(row_widget)
            hbox.setContentsMargins(0, 0, 0, 0)
            hbox.setSpacing(8)

            name_label = QtWidgets.QLabel("", row_widget)
            name_label.setFixedWidth(label_width)

            bar = QtWidgets.QProgressBar(row_widget)
            bar.setRange(0, 100)
            bar.setTextVisible(False)
            bar.setFixedSize(bar_width, bar_height)

            val_label = QtWidgets.QLabel("0", row_widget)
            val_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            val_label.setFixedWidth(val_width)

            hbox.addWidget(name_label)
            hbox.addWidget(bar)
            hbox.addWidget(val_label)
            self._layout.addWidget(row_widget)
            self._rows.append((row_widget, name_label, bar, val_label))

    def update_cars(self, car_states, spectate_idx: int, car_labels):
        items = []
        for idx, car in enumerate(car_states):
            pct = max(0, min(100, round(float(car.boost_amount) * 100.0)))
            items.append((car.team_num, pct, bool(car.is_demoed), idx == spectate_idx, car_labels[idx]))

        key = tuple(items)
        if key == self._last_key:
            return
        self._last_key = key

        if not items:
            self.hide()
            return

        if len(self._rows) != len(items):
            self._rebuild_rows(len(items))

        if 0 <= spectate_idx < len(items):
            self._header.setText(f"Boost  (Cam: {car_labels[spectate_idx]})")
        else:
            self._header.setText("Boost  (Click car or press P to spectate)")

        for idx, (team_num, pct, is_demoed, is_spec, label) in enumerate(items):
            _, name_label, bar, val_label = self._rows[idx]
            team_color = "#4C9AFF" if team_num == 0 else "#FFA033"
            bar_color = "#777777" if is_demoed else team_color
            border_color = "#FFFFFF" if is_spec else "#5A5A5A"

            name_label.setText(f"> {label}" if is_spec else label)
            name_label.setStyleSheet(
                f"color: {team_color}; font-weight: {'bold' if is_spec else 'normal'}; "
                "background: transparent; border: none;"
            )
            bar.setValue(pct)
            bar.setStyleSheet(
                f"QProgressBar {{ background: #262626; border: 1px solid {border_color}; }}"
                f"QProgressBar::chunk {{ background-color: {bar_color}; width: 1px; }}"
            )
            val_label.setText("DEMO" if is_demoed else str(pct))
            val_label.setStyleSheet(
                f"color: {'#FF5555' if is_demoed else '#FFFFFF' if is_spec else '#DDDDDD'}; "
                "font-weight: bold; background: transparent; border: none;"
            )

        self.adjustSize()
        self.show()
        self.raise_()
        self.parent_window.position_boost_hud()


def get_boost_hud() -> QBoostHudWidget:
    return _g_boost_hud


class QPlaybackWidget(QWidget):
    def __init__(self, parent_window):
        QWidget.__init__(self, parent_window)
        self.parent_window = parent_window
        self._updating_slider = False
        self._last_ui_key = None

        self.setAttribute(Qt.WA_StyledBackground)
        self.setAutoFillBackground(True)
        self.setStyleSheet(
            "QPlaybackWidget { background: rgba(18, 18, 18, 228); border: 1px solid #5A5A5A; }"
            "QLabel { background: transparent; border: none; color: #DDDDDD; }"
        )

        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(10, 6, 10, 8)
        outer.setSpacing(5)

        controls_row = QtWidgets.QHBoxLayout()
        controls_row.setContentsMargins(0, 0, 0, 0)
        controls_row.setSpacing(6)

        def make_btn(text: str, tooltip: str, handler):
            btn = QtWidgets.QPushButton(text, self)
            btn.setToolTip(tooltip)
            btn.setFocusPolicy(Qt.NoFocus)
            btn.clicked.connect(handler)
            controls_row.addWidget(btn)
            return btn

        self.btn_rewind_2s = make_btn("<< 2s", "Rewind ~2 seconds", lambda: self._step_action(-30))
        self.btn_step_back = make_btn("< Step", "Step back 1 frame (Left Arrow)", lambda: self._step_action(-1))
        self.btn_play_pause = make_btn("Pause", "Pause / Play (Space)", self._toggle_pause)
        self.btn_step_fwd = make_btn("Step >", "Step forward 1 frame (Right Arrow)", lambda: self._step_action(1))
        self.btn_live = make_btn("Live >>", "Jump back to live match", self._go_live)

        self.speed_combo = QtWidgets.QComboBox(self)
        self.speed_combo.setFocusPolicy(Qt.NoFocus)
        for label, val in (("0.25x", 0.25), ("0.5x", 0.5), ("1.0x", 1.0), ("2.0x", 2.0)):
            self.speed_combo.addItem(label, val)
        self.speed_combo.setCurrentIndex(2)
        self.speed_combo.currentIndexChanged.connect(self._on_speed_changed)
        controls_row.addWidget(self.speed_combo)

        self.status_label = QtWidgets.QLabel("LIVE  0:00.0")
        self.status_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.status_label.setMinimumWidth(round(125 * get_scaling_factor()))
        controls_row.addWidget(self.status_label)

        outer.addLayout(controls_row)

        self.timeline_slider = QtWidgets.QSlider(Qt.Horizontal, self)
        self.timeline_slider.setFocusPolicy(Qt.NoFocus)
        self.timeline_slider.setRange(0, 0)
        self.timeline_slider.valueChanged.connect(self._on_slider_changed)
        outer.addWidget(self.timeline_slider)

        self.adjustSize()

        global _g_playback_bar
        _g_playback_bar = self

    def _toggle_pause(self):
        with global_state_mutex:
            global_state_manager.toggle_pause()

    def _step_action(self, delta: int):
        with global_state_mutex:
            global_state_manager.step_frames(delta)

    def _go_live(self):
        with global_state_mutex:
            global_state_manager.go_live()

    def _on_speed_changed(self, idx: int):
        val = self.speed_combo.itemData(idx)
        if val is not None:
            with global_state_mutex:
                global_state_manager.set_speed(float(val))

    def _on_slider_changed(self, value: int):
        if self._updating_slider:
            return
        with global_state_mutex:
            global_state_manager.seek_index(value)

    @staticmethod
    def _fmt_time(seconds: float) -> str:
        seconds = max(0.0, seconds)
        mins = int(seconds // 60)
        secs = seconds % 60
        return f"{mins}:{secs:04.1f}"

    def update_from_snapshot(self, snapshot):
        max_idx = max(0, snapshot.frame_count - 1)
        state_tag = "PAUSED" if snapshot.is_paused else ("LIVE" if snapshot.is_live else "REPLAY")
        key = (
            snapshot.is_paused,
            snapshot.is_live,
            snapshot.frame_idx,
            max_idx,
            round(snapshot.cur_sim_time, 1),
            round(snapshot.total_sim_time, 1),
        )
        if key == self._last_ui_key:
            return
        self._last_ui_key = key

        self.btn_play_pause.setText("Play" if snapshot.is_paused else "Pause")
        self.btn_live.setEnabled(not snapshot.is_live or snapshot.is_paused)
        self.btn_step_back.setEnabled(snapshot.frame_idx > 0)
        self.btn_rewind_2s.setEnabled(snapshot.frame_idx > 0)

        if snapshot.is_live and not snapshot.is_paused:
            self.status_label.setText(f"{state_tag}  {self._fmt_time(snapshot.total_sim_time)}")
        else:
            self.status_label.setText(
                f"{state_tag}  {self._fmt_time(snapshot.cur_sim_time)} / {self._fmt_time(snapshot.total_sim_time)}"
            )

        self._updating_slider = True
        try:
            if self.timeline_slider.maximum() != max_idx:
                self.timeline_slider.setRange(0, max_idx)
            if not self.timeline_slider.isSliderDown():
                self.timeline_slider.setValue(snapshot.frame_idx)
        finally:
            self._updating_slider = False


def get_playback_bar() -> QPlaybackWidget:
    return _g_playback_bar


class QScoreboardWidget(QWidget):
    def __init__(self, parent_window):
        QWidget.__init__(self, parent_window)
        self.parent_window = parent_window
        self._last_ui_key = None

        self.setAttribute(Qt.WA_StyledBackground)
        self.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self.setAutoFillBackground(True)
        self.setStyleSheet(
            "QScoreboardWidget { background: rgba(16, 18, 22, 235); border: 1px solid #4E5560; border-radius: 3px; }"
            "QLabel { border: none; }"
        )

        s = get_scaling_factor()
        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self.blue_label = QtWidgets.QLabel("0", self)
        self.blue_label.setAlignment(Qt.AlignCenter)
        self.blue_label.setMinimumWidth(round(48 * s))
        self.blue_label.setMinimumHeight(round(36 * s))
        self.blue_label.setStyleSheet(
            f"background: #1A6CD8; color: #FFFFFF; font-weight: bold; font-size: {round(18 * s)}px; "
            "padding: 2px 10px; border-top-left-radius: 2px; border-bottom-left-radius: 2px;"
        )

        self.clock_label = QtWidgets.QLabel("0:00", self)
        self.clock_label.setAlignment(Qt.AlignCenter)
        self.clock_label.setMinimumWidth(round(78 * s))
        self.clock_label.setMinimumHeight(round(36 * s))
        self.clock_label.setStyleSheet(
            f"background: #14161A; color: #F2F4F8; font-weight: bold; font-size: {round(16 * s)}px; "
            "padding: 2px 12px;"
        )

        self.orange_label = QtWidgets.QLabel("0", self)
        self.orange_label.setAlignment(Qt.AlignCenter)
        self.orange_label.setMinimumWidth(round(48 * s))
        self.orange_label.setMinimumHeight(round(36 * s))
        self.orange_label.setStyleSheet(
            f"background: #DE7A18; color: #FFFFFF; font-weight: bold; font-size: {round(18 * s)}px; "
            "padding: 2px 10px; border-top-right-radius: 2px; border-bottom-right-radius: 2px;"
        )

        layout.addWidget(self.blue_label)
        layout.addWidget(self.clock_label)
        layout.addWidget(self.orange_label)
        self.adjustSize()

        global _g_scoreboard
        _g_scoreboard = self

    @staticmethod
    def _fmt_clock(seconds: float) -> str:
        total = max(0, int(seconds))
        mins = total // 60
        secs = total % 60
        return f"{mins}:{secs:02d}"

    def update_from_snapshot(self, snapshot):
        elapsed = max(0, int(snapshot.cur_sim_time))
        key = (snapshot.blue_score, snapshot.orange_score, elapsed)
        if key == self._last_ui_key:
            return
        self._last_ui_key = key

        self.blue_label.setText(str(snapshot.blue_score))
        self.orange_label.setText(str(snapshot.orange_score))
        self.clock_label.setText(self._fmt_clock(elapsed))
        self.adjustSize()
        self.parent_window.position_overlays()


def get_scoreboard() -> QScoreboardWidget:
    return _g_scoreboard

class QRSVWindow(QtWidgets.QMainWindow):
    def __init__(self, gl_widget):
        super().__init__()

        self.setWindowTitle("RocketSimVis")

        path = Path(__file__).parent.resolve() / "qt_style_sheet.css"
        self.setStyleSheet(path.read_text())

        # Set the central widget of the Window.
        self.gl_widget = gl_widget
        self.setCentralWidget(self.gl_widget)

        self.base_layout = QtWidgets.QVBoxLayout(self)

        self.bar_widget = QUIBarWidget(self)
        self.layout().addWidget(self.bar_widget)

        self.edit_config_widget = QEditConfigWidget(self.gl_widget.config)
        self.layout().addWidget(self.edit_config_widget)
        self.edit_config_widget.hide()

        self.boost_hud = QBoostHudWidget(self)
        self.playback_bar = QPlaybackWidget(self)
        self.scoreboard = QScoreboardWidget(self)

        self.resize(WINDOW_SIZE_X, WINDOW_SIZE_Y)
        self.position_overlays()

        self.installEventFilter(self)
        self.centralWidget().installEventFilter(self)

    def position_overlays(self):
        margin = round(14 * get_scaling_factor())
        if self.scoreboard is not None:
            self.scoreboard.adjustSize()
            sb_x = max(0, (self.width() - self.scoreboard.width()) // 2)
            sb_y = round(10 * get_scaling_factor())
            self.scoreboard.move(sb_x, sb_y)
            self.scoreboard.raise_()

        if self.playback_bar is not None:
            self.playback_bar.adjustSize()
            pb_x = margin
            pb_y = max(margin, self.height() - self.playback_bar.height() - margin)
            self.playback_bar.move(pb_x, pb_y)
            self.playback_bar.raise_()

        if self.boost_hud is not None:
            bh_x = max(margin, self.width() - self.boost_hud.width() - margin)
            bh_y = max(margin, self.height() - self.boost_hud.height() - margin)
            if self.playback_bar is not None and (margin + self.playback_bar.width() + margin) > bh_x:
                bh_y = max(margin, self.playback_bar.y() - self.boost_hud.height() - margin)
            self.boost_hud.move(bh_x, bh_y)

    def position_boost_hud(self):
        self.position_overlays()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.position_overlays()

    def eventFilter(self, obj, event):
        if event.type() == QEvent.MouseButtonPress:
            if event.button() == Qt.LeftButton:
                press_pos = event.pos()

                # Close config window if we click outside of it
                if self.edit_config_widget.isVisible():
                    if not (press_pos in self.edit_config_widget.geometry()):
                        self.toggle_edit_config()
        elif event.type() == QEvent.KeyPress and obj is self:
            self.gl_widget.keyPressEvent(event)
            if event.isAccepted():
                return True

        return super().eventFilter(obj, event)

    def toggle_edit_config(self):
        if not self.edit_config_widget.isVisible():
            self.edit_config_widget.show()

            size = self.edit_config_widget.size()

            # Don't exceed our window size
            size.setWidth(min(size.width(), self.width()))
            size.setHeight(min(size.height(), self.height()))

            self.edit_config_widget.setFixedSize(size)

            self.edit_config_widget.setGeometry(
                0, self.bar_widget.height() + 20,
                size.width(), size.width()
            )
        else:
            self.edit_config_widget.hide()