import sys
import cv2
import chess

from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout,
    QHBoxLayout, QGridLayout, QPushButton, QLabel,
    QTextEdit, QLineEdit, QMessageBox, QInputDialog,
    QFrame, QComboBox, QCheckBox, QFileDialog
)

from chess_analyzer import analyze_position
from screen_capture import (
    capture_all_monitors,
    capture_monitor,
    capture_window_bgr,
    find_browser_windows,
    get_window_physical_rect,
    save_capture_image,
)
from board_detector import BoardDetector, detect_board_bbox


def _local_exclude_rect(global_rect, monitor_info):
    """Translate a global physical-pixel rect into a monitor's local image coordinates."""
    if global_rect is None:
        return None
    gx, gy, gw, gh = global_rect
    lx1 = max(0, gx - monitor_info["left"])
    ly1 = max(0, gy - monitor_info["top"])
    lx2 = min(monitor_info["width"], gx + gw - monitor_info["left"])
    ly2 = min(monitor_info["height"], gy + gh - monitor_info["top"])
    if lx2 <= lx1 or ly2 <= ly1:
        return None
    return (lx1, ly1, lx2 - lx1, ly2 - ly1)


def _friendly_browser_label(title):
    lower = title.lower()
    if "chrome" in lower:
        return "Chrome"
    if "edge" in lower:
        return "Edge"
    if "firefox" in lower:
        return "Firefox"
    if "brave" in lower:
        return "Brave"
    if "opera" in lower:
        return "Opera"
    return "Browser"


PIECES = {
    "K": "♔", "Q": "♕", "R": "♖",
    "B": "♗", "N": "♘", "P": "♙",
    "k": "♚", "q": "♛", "r": "♜",
    "b": "♝", "n": "♞", "p": "♟"
}


class AnalysisWorker(QThread):
    finished_analysis = Signal(dict)
    failed = Signal(str)

    def __init__(self, fen):
        super().__init__()
        self.fen = fen

    def run(self):
        try:
            result = analyze_position(self.fen, depth=15)
            self.finished_analysis.emit(result)
        except Exception as error:
            self.failed.emit(str(error))


class WatchPollWorker(QThread):
    detected = Signal(dict)
    not_found = Signal(str)

    def __init__(self, detector, flipped, turn, exclude_rect, self_hwnd, known_source, known_bbox):
        super().__init__()
        self.detector = detector
        self.flipped = flipped
        self.turn = turn
        self.exclude_rect = exclude_rect
        self.self_hwnd = self_hwnd
        self.known_source = known_source
        self.known_bbox = known_bbox

    def _try_detect(self, image, exclude_rect=None, known_bbox=None):
        try:
            return self.detector.detect_position(
                image,
                flipped=self.flipped,
                turn=self.turn,
                exclude_rect=exclude_rect,
                known_bbox=known_bbox,
            )
        except Exception:
            return None

    def run(self):
        try:
            # Fast path: re-poll the previously locked monitor or browser window first
            if self.known_source is not None:
                kind = self.known_source[0]
                if kind == "monitor":
                    mon_idx = self.known_source[1]
                    mon_info, img = capture_monitor(monitor_index=mon_idx)
                    local_excl = _local_exclude_rect(self.exclude_rect, mon_info)
                    result = self._try_detect(img, exclude_rect=local_excl, known_bbox=self.known_bbox)
                    if result is not None:
                        result["source"] = ("monitor", mon_idx)
                        result["source_label"] = f"Monitor {mon_idx}"
                        self.detected.emit(result)
                        return
                elif kind == "window":
                    hwnd = self.known_source[1]
                    label = self.known_source[2]
                    win_img = capture_window_bgr(hwnd)
                    if win_img is not None:
                        result = self._try_detect(win_img, exclude_rect=None, known_bbox=self.known_bbox)
                        if result is not None:
                            result["source"] = ("window", hwnd, label)
                            result["source_label"] = label
                            self.detected.emit(result)
                            return

            # Pass 1: Scan all physical monitors (primary first)
            for mon in capture_all_monitors():
                local_excl = _local_exclude_rect(self.exclude_rect, mon)
                result = self._try_detect(mon["image"], exclude_rect=local_excl, known_bbox=None)
                if result is not None:
                    result["source"] = ("monitor", mon["index"])
                    result["source_label"] = f"Monitor {mon['index']}"
                    self.detected.emit(result)
                    return

            # Pass 2: Fallback to direct browser window capture (works even when covered!)
            for win in find_browser_windows(exclude_hwnd=self.self_hwnd):
                win_img = capture_window_bgr(win["hwnd"])
                if win_img is None:
                    continue
                result = self._try_detect(win_img, exclude_rect=None, known_bbox=None)
                if result is not None:
                    label = _friendly_browser_label(win["title"])
                    result["source"] = ("window", win["hwnd"], label)
                    result["source_label"] = label
                    self.detected.emit(result)
                    return

            self.not_found.emit("No chessboard found on any monitor or open browser window.")
        except Exception as error:
            self.not_found.emit(str(error))


class ChessAnalyzerApp(QMainWindow):

    def __init__(self):
        super().__init__()

        self.setWindowTitle("Visual Chess Analyzer")
        self.setMinimumSize(780, 580)
        self.resize(980, 720)

        self.board = chess.Board()
        self.detector = BoardDetector()
        self.history = []
        self.selected_square = None
        self.legal_targets = []
        self.best_move_squares = (None, None)
        self.board_flipped = False
        self.grid_buttons = {}

        self.worker = None
        self.pending_analysis = False

        # Live Watch state
        self.watching = False
        self.watch_source = None
        self.watch_bbox = None
        self.watch_poll_worker = None
        self.last_applied_placement = None
        self.pending_placement = None
        self.pending_placement_hits = 0

        self.watch_timer = QTimer(self)
        self.watch_timer.setInterval(500)
        self.watch_timer.timeout.connect(self._poll_live_board)

        self.setStyleSheet("""
            QMainWindow, QWidget {
                background-color: #171923;
                color: #f1f5f9;
                font-family: Segoe UI;
                font-size: 13px;
            }

            QPushButton {
                border: none;
                border-radius: 5px;
                padding: 8px 11px;
            }

            QPushButton:disabled {
                color: #777777;
            }

            QLineEdit, QTextEdit, QComboBox {
                background-color: #252a38;
                color: white;
                border: 1px solid #41485a;
                border-radius: 6px;
                padding: 6px 8px;
            }

            QCheckBox {
                spacing: 6px;
                color: #e2e8f0;
            }
        """)

        self.build_ui()
        self.refresh_board()

    def build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)

        root = QVBoxLayout(central)
        root.setContentsMargins(18, 14, 18, 14)

        title = QLabel("♟  VISUAL CHESS ANALYZER")
        title.setStyleSheet("font-size: 22px; font-weight: bold;")

        subtitle = QLabel("Live Browser Board Watcher & Stockfish Engine")
        subtitle.setStyleSheet("color: #94a3b8;")

        root.addWidget(title)
        root.addWidget(subtitle)
        root.addSpacing(8)

        # Row 1: Action buttons
        action_bar = QHBoxLayout()

        self.watch_button = QPushButton("▶  START LIVE WATCH")
        self.watch_button.setStyleSheet("background-color: #16a34a; font-weight: bold;")
        self.watch_button.clicked.connect(self.toggle_live_watch)

        self.capture_button = QPushButton("CAPTURE ONCE")
        self.capture_button.setStyleSheet("background-color: #2563eb; font-weight: bold;")
        self.capture_button.clicked.connect(self.capture_and_detect)

        load_img_button = QPushButton("LOAD IMAGE")
        load_img_button.setStyleSheet("background-color: #374151;")
        load_img_button.clicked.connect(self.load_image_and_detect)

        calibrate_button = QPushButton("CALIBRATE (START POS)")
        calibrate_button.setStyleSheet("background-color: #4b5563;")
        calibrate_button.clicked.connect(self.calibrate_from_screen)

        action_bar.addWidget(self.watch_button)
        action_bar.addWidget(self.capture_button)
        action_bar.addWidget(load_img_button)
        action_bar.addWidget(calibrate_button)
        root.addLayout(action_bar)

        # Row 2: Settings
        settings_bar = QHBoxLayout()

        self.orientation_combo = QComboBox()
        self.orientation_combo.addItems(["Playing: White (Bottom)", "Playing: Black (Bottom)"])
        self.orientation_combo.currentIndexChanged.connect(self.on_orientation_changed)

        self.turn_combo = QComboBox()
        self.turn_combo.addItems(["Turn: White", "Turn: Black"])

        self.auto_analyze_checkbox = QCheckBox("Auto-Analyze")
        self.auto_analyze_checkbox.setChecked(True)

        self.always_on_top_checkbox = QCheckBox("Always on Top")
        self.always_on_top_checkbox.toggled.connect(self.toggle_always_on_top)

        settings_bar.addWidget(self.orientation_combo)
        settings_bar.addWidget(self.turn_combo)
        settings_bar.addSpacing(8)
        settings_bar.addWidget(self.auto_analyze_checkbox)
        settings_bar.addWidget(self.always_on_top_checkbox)
        settings_bar.addStretch()
        root.addLayout(settings_bar)

        root.addSpacing(10)

        content = QHBoxLayout()
        root.addLayout(content)

        # Chessboard
        board_frame = QFrame()
        board_layout = QGridLayout(board_frame)
        board_layout.setSpacing(1)
        board_layout.setContentsMargins(0, 0, 0, 0)

        for row in range(8):
            for col in range(8):
                button = QPushButton()
                button.setMinimumSize(48, 48)
                button.setMaximumSize(84, 84)

                button.clicked.connect(
                    lambda checked=False, r=row, c=col: self.cell_clicked(r, c)
                )

                board_layout.addWidget(button, row, col)
                self.grid_buttons[(row, col)] = button

        content.addWidget(board_frame, 3)

        # Analysis panel
        panel = QVBoxLayout()
        content.addLayout(panel, 2)

        heading = QLabel("POSITION ANALYSIS")
        heading.setStyleSheet("font-size: 16px; font-weight: bold;")
        panel.addWidget(heading)

        self.watch_status_label = QLabel("Live Watch: OFF")
        self.watch_status_label.setStyleSheet("color: #94a3b8; font-size: 13px;")
        panel.addWidget(self.watch_status_label)

        self.status_label = QLabel("White to move")
        self.status_label.setStyleSheet("color: #86efac; font-size: 15px;")
        panel.addWidget(self.status_label)

        panel.addSpacing(10)

        self.move_label = QLabel("Best Move: —")
        self.move_label.setStyleSheet("font-size: 22px; font-weight: bold; color: #38bdf8;")

        self.eval_label = QLabel("Evaluation: —")
        self.depth_label = QLabel("Depth: —")

        panel.addWidget(self.move_label)
        panel.addWidget(self.eval_label)
        panel.addWidget(self.depth_label)

        panel.addSpacing(10)

        self.analysis_output = QTextEdit()
        self.analysis_output.setReadOnly(True)
        self.analysis_output.setPlaceholderText("Engine analysis will appear here...")
        panel.addWidget(self.analysis_output, 1)

        panel.addWidget(QLabel("Move History"))

        self.history_output = QTextEdit()
        self.history_output.setReadOnly(True)
        self.history_output.setMaximumHeight(110)
        panel.addWidget(self.history_output)

        # Controls
        root.addSpacing(10)

        controls = QHBoxLayout()

        self.analyze_button = QPushButton("ANALYZE POSITION")
        self.analyze_button.setStyleSheet("background-color: #238636; font-weight: bold;")
        self.analyze_button.clicked.connect(self.analyze)

        undo_button = QPushButton("UNDO")
        undo_button.setStyleSheet("background-color: #374151;")
        undo_button.clicked.connect(self.undo_move)

        reset_button = QPushButton("RESTART")
        reset_button.setStyleSheet("background-color: #374151;")
        reset_button.clicked.connect(self.reset_board)

        controls.addWidget(self.analyze_button)
        controls.addWidget(undo_button)
        controls.addWidget(reset_button)

        root.addLayout(controls)

        # FEN input
        fen_layout = QHBoxLayout()

        self.fen_input = QLineEdit()
        self.fen_input.setPlaceholderText("Enter FEN position")

        load_button = QPushButton("LOAD FEN")
        load_button.setStyleSheet("background-color: #374151;")
        load_button.clicked.connect(self.load_fen)

        fen_layout.addWidget(self.fen_input, 1)
        fen_layout.addWidget(load_button)

        root.addLayout(fen_layout)

        tpl_status = "Templates loaded" if self.detector.has_templates() else "Not calibrated — click CALIBRATE on a starting board"
        self.statusBar().showMessage(f"Ready | {tpl_status}")

    def toggle_always_on_top(self, checked):
        was_visible = self.isVisible()
        self.setWindowFlag(Qt.WindowStaysOnTopHint, checked)
        if was_visible:
            self.show()

    def _get_self_exclude_rect(self):
        """
        Return this window's bounding box in physical virtual-desktop screen pixels
        so Live Watch ignores our own PySide6 chessboard across all monitors.
        """
        phys_rect = get_window_physical_rect(int(self.winId()))
        if phys_rect is not None:
            return phys_rect
        geom = self.frameGeometry()
        dpr = self.devicePixelRatioF()
        return (
            int(geom.x() * dpr),
            int(geom.y() * dpr),
            int(geom.width() * dpr),
            int(geom.height() * dpr),
        )

    def toggle_live_watch(self):
        if self.watching:
            self.stop_live_watch()
        else:
            self.start_live_watch()

    def start_live_watch(self):
        if not self.detector.has_templates():
            QMessageBox.information(
                self,
                "Calibration Needed",
                "No piece templates found yet. Open a starting-position board and click 'CALIBRATE (START POS)' first."
            )
            return

        self.watching = True
        self.watch_source = None
        self.watch_bbox = None
        self.last_applied_placement = None
        self.pending_placement = None
        self.pending_placement_hits = 0

        self.watch_button.setText("■  STOP LIVE WATCH")
        self.watch_button.setStyleSheet("background-color: #dc2626; font-weight: bold;")
        self.watch_status_label.setText("Live Watch: SCANNING monitors & Chrome...")
        self.watch_status_label.setStyleSheet("color: #facc15; font-size: 13px; font-weight: bold;")
        self.statusBar().showMessage(
            "Live Watch active — scanning all monitors & browser windows (keep Chrome unminimized)"
        )

        self.watch_timer.start()
        self._poll_live_board()

    def stop_live_watch(self):
        self.watching = False
        self.watch_timer.stop()
        self.watch_source = None
        self.watch_bbox = None

        self.watch_button.setText("▶  START LIVE WATCH")
        self.watch_button.setStyleSheet("background-color: #16a34a; font-weight: bold;")
        self.watch_status_label.setText("Live Watch: OFF")
        self.watch_status_label.setStyleSheet("color: #94a3b8; font-size: 13px;")
        self.statusBar().showMessage("Live Watch stopped")

    def _poll_live_board(self):
        if not self.watching:
            return
        if self.watch_poll_worker is not None and self.watch_poll_worker.isRunning():
            return

        flipped = (self.orientation_combo.currentIndex() == 1)
        turn = "w" if self.turn_combo.currentIndex() == 0 else "b"
        exclude_rect = self._get_self_exclude_rect()
        self_hwnd = int(self.winId())

        self.watch_poll_worker = WatchPollWorker(
            self.detector,
            flipped=flipped,
            turn=turn,
            exclude_rect=exclude_rect,
            self_hwnd=self_hwnd,
            known_source=self.watch_source,
            known_bbox=self.watch_bbox,
        )
        self.watch_poll_worker.detected.connect(self._on_watch_detected)
        self.watch_poll_worker.not_found.connect(self._on_watch_not_found)
        self.watch_poll_worker.start()

    def _on_watch_not_found(self, _error):
        if not self.watching:
            return
        self.watch_source = None
        self.watch_bbox = None
        self.watch_status_label.setText("Live Watch: Waiting for chessboard (keep Chrome open)...")
        self.watch_status_label.setStyleSheet("color: #facc15; font-size: 13px;")

    def _on_watch_detected(self, result):
        if not self.watching:
            return

        bbox = result["bbox"]
        placement = result["placement"]
        conf = result["confidence"]
        source_label = result.get("source_label", "Screen")
        self.watch_source = result.get("source")
        self.watch_bbox = bbox

        self.watch_status_label.setText(
            f"Live Watch: LOCKED [{source_label}] ({bbox[2]}×{bbox[3]}px | {conf:.0%})"
        )
        self.watch_status_label.setStyleSheet("color: #4ade80; font-size: 13px; font-weight: bold;")

        if placement == self.last_applied_placement:
            self.pending_placement = None
            self.pending_placement_hits = 0
            return

        # Debounce: require 2 consecutive matching frames so mid-drag pieces are ignored
        if placement == self.pending_placement:
            self.pending_placement_hits += 1
        else:
            self.pending_placement = placement
            self.pending_placement_hits = 1

        if self.pending_placement_hits < 2 and self.last_applied_placement is not None:
            return

        self.last_applied_placement = placement
        self.pending_placement = None
        self.pending_placement_hits = 0

        self._apply_live_position(result)

    def _find_matching_legal_move(self, target_placement):
        """
        Check if a single legal move from the current board produces target_placement.
        Checks current side-to-move first, then opposite side as fallback.
        """
        for flip_turn in (False, True):
            test_board = self.board.copy()
            if flip_turn:
                test_board.turn = not test_board.turn
            for move in test_board.legal_moves:
                test_board.push(move)
                if test_board.board_fen() == target_placement:
                    return flip_turn, move
                test_board.pop()
        return None

    def _apply_live_position(self, result):
        placement = result["placement"]
        fen = result["fen"]
        conf = result["confidence"]

        matched = self._find_matching_legal_move(placement)
        if matched is not None:
            flip_turn, move = matched
            if flip_turn:
                self.board.turn = not self.board.turn
            self.history.append(self.board.copy())
            self.board.push(move)
            # Keep turn dropdown synced with the inferred turn
            self.turn_combo.setCurrentIndex(0 if self.board.turn == chess.WHITE else 1)
        else:
            try:
                new_board = chess.Board(fen)
                self.board = new_board
                self.history.clear()
            except Exception:
                return

        self.selected_square = None
        self.legal_targets = []
        self.best_move_squares = (None, None)
        self.refresh_board()

        self.statusBar().showMessage(
            f"Live Watch updated board (confidence: {conf:.1%})"
        )

        if self.auto_analyze_checkbox.isChecked() and not self.board.is_game_over():
            if self.board.is_valid():
                self.analyze()

    def _square_for_cell(self, row, col):
        if self.board_flipped:
            return chess.square(7 - col, row)
        return chess.square(col, 7 - row)

    def on_orientation_changed(self, index):
        self.board_flipped = (index == 1)
        self.last_applied_placement = None
        self.refresh_board()

    def refresh_board(self):
        best_from, best_to = self.best_move_squares

        for (row, col), button in self.grid_buttons.items():
            square = self._square_for_cell(row, col)
            piece = self.board.piece_at(square)
            symbol = PIECES[piece.symbol()] if piece else ""

            rank = chess.square_rank(square)
            file_idx = chess.square_file(square)
            light = (rank + file_idx) % 2 == 1

            background = "#f0d9b5" if light else "#b58863"
            color = "#ffffff" if piece and piece.color else "#171717"

            if square == best_from:
                background = "#7dd3fc"
            elif square == best_to:
                background = "#38bdf8"

            if square == self.selected_square:
                background = "#eab308"
            elif square in self.legal_targets:
                background = "#86b96b"

            button.setText(symbol)
            button.setStyleSheet(f"""
                QPushButton {{
                    background-color: {background};
                    color: {color};
                    font-family: Segoe UI Symbol;
                    font-size: 36px;
                    border-radius: 0px;
                    padding: 0px;
                }}
            """)

        turn = "White" if self.board.turn else "Black"

        if self.board.is_checkmate():
            self.status_label.setText("Checkmate!")
        elif self.board.is_stalemate():
            self.status_label.setText("Draw — Stalemate")
        elif self.board.is_check():
            self.status_label.setText(f"{turn} is in check")
        else:
            self.status_label.setText(f"{turn} to move")

        self.fen_input.setText(self.board.fen())
        self.update_history()

    def cell_clicked(self, row, col):
        square = self._square_for_cell(row, col)
        self.square_clicked(square)

    def square_clicked(self, square):
        if self.board.is_game_over():
            return

        piece = self.board.piece_at(square)

        if self.selected_square is None:
            if piece and piece.color == self.board.turn:
                self.select_piece(square)
            return

        if piece and piece.color == self.board.turn:
            self.select_piece(square)
            return

        moves = [
            move for move in self.board.legal_moves
            if move.from_square == self.selected_square
            and move.to_square == square
        ]

        if not moves:
            self.selected_square = None
            self.legal_targets = []
            self.refresh_board()
            return

        move = moves[0]

        if move.promotion:
            choice, accepted = QInputDialog.getItem(
                self,
                "Promotion",
                "Choose promotion:",
                ["Queen", "Rook", "Bishop", "Knight"],
                0,
                False
            )
            if not accepted:
                return

            promotion_map = {
                "Queen": chess.QUEEN,
                "Rook": chess.ROOK,
                "Bishop": chess.BISHOP,
                "Knight": chess.KNIGHT
            }
            move = chess.Move(
                move.from_square,
                move.to_square,
                promotion=promotion_map[choice]
            )

        self.history.append(self.board.copy())
        self.board.push(move)

        self.selected_square = None
        self.legal_targets = []
        self.best_move_squares = (None, None)

        self.refresh_board()

    def select_piece(self, square):
        self.selected_square = square
        self.legal_targets = [
            move.to_square
            for move in self.board.legal_moves
            if move.from_square == square
        ]
        self.refresh_board()

    def update_history(self):
        moves = [f"{i + 1}. {move.uci()}" for i, move in enumerate(self.board.move_stack)]
        self.history_output.setPlainText("\n".join(moves))

    def undo_move(self):
        if not self.board.move_stack:
            return

        self.board.pop()
        if self.history:
            self.history.pop()

        self.selected_square = None
        self.legal_targets = []
        self.best_move_squares = (None, None)
        self.refresh_board()

    def reset_board(self):
        self.board.reset()
        self.history.clear()

        self.selected_square = None
        self.legal_targets = []
        self.best_move_squares = (None, None)
        self.last_applied_placement = None

        self.move_label.setText("Best Move: —")
        self.eval_label.setText("Evaluation: —")
        self.depth_label.setText("Depth: —")
        self.analysis_output.clear()

        self.refresh_board()

    def load_fen(self):
        try:
            new_board = chess.Board(self.fen_input.text().strip())
            if not new_board.is_valid():
                raise ValueError("Invalid chess position.")

            self.board = new_board
            self.history.clear()
            self.selected_square = None
            self.legal_targets = []
            self.best_move_squares = (None, None)

            self.refresh_board()
        except Exception as error:
            QMessageBox.warning(self, "Invalid FEN", str(error))

    def _apply_detected_image(self, image, source_label="screen"):
        try:
            flipped = (self.orientation_combo.currentIndex() == 1)
            turn = "w" if self.turn_combo.currentIndex() == 0 else "b"

            result = self.detector.detect_position(image, flipped=flipped, turn=turn)
            fen = result["fen"]
            conf = result["confidence"]

            new_board = chess.Board(fen)
            self.board = new_board
            self.last_applied_placement = result["placement"]
            self.history.clear()
            self.selected_square = None
            self.legal_targets = []
            self.best_move_squares = (None, None)
            self.refresh_board()

            self.statusBar().showMessage(
                f"Detected board from {source_label} (confidence: {conf:.1%})"
            )

            if self.auto_analyze_checkbox.isChecked() and not self.board.is_game_over():
                if self.board.is_valid():
                    self.analyze()
                else:
                    self.statusBar().showMessage(
                        f"Board detected ({conf:.1%}), but position is not a legal chess state — check orientation/pieces."
                    )
        except Exception as error:
            QMessageBox.warning(self, "Board Detection Failed", str(error))
            self.statusBar().showMessage("Board detection failed")

    def capture_and_detect(self):
        if not self.detector.has_templates():
            QMessageBox.information(
                self,
                "Calibration Needed",
                "No piece templates found yet. Open a starting-position board and click 'CALIBRATE (START POS)' first."
            )
            return

        self.statusBar().showMessage("Minimizing to capture screen...")
        self.showMinimized()
        QTimer.singleShot(350, self._finish_screen_capture)

    def _capture_best_board_image(self, save=False):
        """
        Scan all physical monitors and open browser windows to find an image
        containing a chessboard. Returns (bgr_image_or_None, source_label).
        """
        monitors = capture_all_monitors()
        for mon in monitors:
            if detect_board_bbox(mon["image"]) is not None:
                if save:
                    save_capture_image(mon["image"])
                return mon["image"], f"Monitor {mon['index']}"

        self_hwnd = int(self.winId())
        for win in find_browser_windows(exclude_hwnd=self_hwnd):
            win_img = capture_window_bgr(win["hwnd"])
            if win_img is not None and detect_board_bbox(win_img) is not None:
                if save:
                    save_capture_image(win_img)
                return win_img, _friendly_browser_label(win["title"])

        if monitors:
            if save:
                save_capture_image(monitors[0]["image"])
            return monitors[0]["image"], f"Monitor {monitors[0]['index']}"
        return None, "screen"

    def _finish_screen_capture(self):
        try:
            image, source_label = self._capture_best_board_image(save=True)
        finally:
            self.showNormal()
            self.raise_()
            self.activateWindow()

        if image is None:
            QMessageBox.warning(self, "Capture Failed", "Could not capture any monitor or browser window.")
            return
        self._apply_detected_image(image, source_label=source_label)

    def load_image_and_detect(self):
        filepath, _ = QFileDialog.getOpenFileName(
            self,
            "Select Chessboard Screenshot",
            "captures",
            "Images (*.png *.jpg *.jpeg *.bmp)"
        )
        if not filepath:
            return

        image = cv2.imread(filepath)
        if image is None:
            QMessageBox.warning(self, "Load Error", "Could not read the selected image file.")
            return

        self._apply_detected_image(image, source_label=filepath)

    def calibrate_from_screen(self):
        if self.watching:
            self.stop_live_watch()
        self.statusBar().showMessage("Minimizing to capture starting position for calibration...")
        self.showMinimized()
        QTimer.singleShot(350, self._finish_calibration)

    def _finish_calibration(self):
        try:
            image, source_label = self._capture_best_board_image(save=False)
        finally:
            self.showNormal()
            self.raise_()
            self.activateWindow()

        try:
            if image is None:
                raise ValueError("Could not capture any monitor or browser window.")
            bbox, detected_flipped = self.detector.calibrate_from_starting_position(image)
            self.orientation_combo.setCurrentIndex(1 if detected_flipped else 0)
            side_text = "Black at bottom" if detected_flipped else "White at bottom"
            QMessageBox.information(
                self,
                "Calibration Successful",
                f"Piece templates saved from {source_label}!\nDetected board: {bbox[2]}x{bbox[3]} px ({side_text})."
            )
            self.statusBar().showMessage("Calibration complete — ready to watch")
        except Exception as error:
            QMessageBox.warning(self, "Calibration Failed", str(error))
            self.statusBar().showMessage("Calibration failed")

    def analyze(self):
        if self.board.is_game_over():
            if not self.watching:
                QMessageBox.information(
                    self,
                    "Game Finished",
                    "This position is already finished."
                )
            return

        if not self.board.is_valid():
            if not self.watching:
                QMessageBox.warning(
                    self,
                    "Invalid Position",
                    "The current board is not a valid chess position. Check that both kings are present and side-to-move is correct."
                )
            return

        if self.worker is not None and self.worker.isRunning():
            # Queue a fresh analysis as soon as the current one finishes
            self.pending_analysis = True
            return

        self.pending_analysis = False
        self.analyze_button.setEnabled(False)
        self.move_label.setText("Best Move: Calculating...")
        self.statusBar().showMessage("Stockfish is analyzing...")

        self.worker = AnalysisWorker(self.board.fen())
        self.worker.finished_analysis.connect(self.analysis_completed)
        self.worker.failed.connect(self.analysis_failed)
        self.worker.start()

    def analysis_completed(self, data):
        self.move_label.setText(f"Best Move: {data['best_move']}")
        self.eval_label.setText(f"Evaluation: {data['evaluation']}")
        self.depth_label.setText(f"Depth: {data['depth']}")

        uci = data.get("best_move_uci")
        if uci and len(uci) >= 4:
            move = chess.Move.from_uci(uci)
            self.best_move_squares = (move.from_square, move.to_square)
            self.refresh_board()

        self.analysis_output.setPlainText(
            f"Engine: Stockfish\n\n"
            f"Best move: {data['best_move']} ({uci})\n"
            f"Evaluation: {data['evaluation']}\n"
            f"Depth: {data['depth']}\n\n"
            f"Position:\n{data['position']}"
        )

        self.analyze_button.setEnabled(True)
        self.statusBar().showMessage("Analysis completed")

        if self.pending_analysis:
            self.pending_analysis = False
            self.analyze()

    def analysis_failed(self, error):
        self.analyze_button.setEnabled(True)
        if not self.watching:
            QMessageBox.critical(self, "Engine Error", error)
        self.statusBar().showMessage(f"Analysis failed: {error}")

    def closeEvent(self, event):
        self.stop_live_watch()
        super().closeEvent(event)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = ChessAnalyzerApp()
    window.show()
    sys.exit(app.exec())
