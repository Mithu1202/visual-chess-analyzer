import os
import json
import cv2
import numpy as np
import chess


TEMPLATES_DIR = "templates"
SQUARE_SIZE = 64

# Standard starting position rows (rank 8 down to rank 1, files a to h)
STARTING_GRID_WHITE_BOTTOM = [
    ["r", "n", "b", "q", "k", "b", "n", "r"],
    ["p", "p", "p", "p", "p", "p", "p", "p"],
    [".", ".", ".", ".", ".", ".", ".", "."],
    [".", ".", ".", ".", ".", ".", ".", "."],
    [".", ".", ".", ".", ".", ".", ".", "."],
    [".", ".", ".", ".", ".", ".", ".", "."],
    ["P", "P", "P", "P", "P", "P", "P", "P"],
    ["R", "N", "B", "Q", "K", "B", "N", "R"],
]

# Starting position when board is flipped (Black at bottom: rank 1 down to rank 8, files h to a)
STARTING_GRID_BLACK_BOTTOM = [
    ["R", "N", "B", "K", "Q", "B", "N", "R"],
    ["P", "P", "P", "P", "P", "P", "P", "P"],
    [".", ".", ".", ".", ".", ".", ".", "."],
    [".", ".", ".", ".", ".", ".", ".", "."],
    [".", ".", ".", ".", ".", ".", ".", "."],
    [".", ".", ".", ".", ".", ".", ".", "."],
    ["p", "p", "p", "p", "p", "p", "p", "p"],
    ["r", "n", "b", "k", "q", "b", "n", "r"],
]


def _find_1d_grid_candidates(edge_map, axis, min_square=28, max_square=180):
    """
    Find candidate 1D evenly-spaced 9-line grids (7 internal + 2 outer boundaries)
    along the given axis (axis=0 finds y-lines, axis=1 finds x-lines).
    Returns a list of (start, square_size, score) tuples sorted by score descending.
    """
    if axis == 0:
        # Horizontal lines: project across x
        profile = edge_map.sum(axis=1).astype(np.float32)
    else:
        # Vertical lines: project across y
        profile = edge_map.sum(axis=0).astype(np.float32)

    length = len(profile)
    # Smooth slightly (+/-1 px) to handle sub-pixel antialiasing
    kernel = np.array([0.25, 0.5, 0.25], dtype=np.float32)
    smooth = np.convolve(profile, kernel, mode="same")

    # Local peak enhancement
    mean_val = float(smooth.mean()) + 1e-5
    norm = smooth / mean_val

    candidates = []
    max_s = min(max_square, length // 8)
    for sq in range(min_square, max_s + 1):
        board_span = sq * 8
        # Evaluate internal grid lines (offsets 1..7)
        # Use vectorized slicing across all valid start positions
        max_start = length - board_span
        if max_start <= 0:
            continue

        internal_sum = np.zeros(max_start, dtype=np.float32)
        for k in range(1, 8):
            offset = k * sq
            internal_sum += norm[offset : offset + max_start]

        # Include outer board edges (k=0 and k=8) so we prefer the full 9-line span
        outer_sum = 0.5 * (norm[0:max_start] + norm[board_span : board_span + max_start])

        # Penalize mid-square edges (offsets 0.5, 1.5, ..., 7.5) so we lock onto true grid lines
        mid_sum = np.zeros(max_start, dtype=np.float32)
        half = sq // 2
        for k in range(8):
            offset = k * sq + half
            mid_sum += norm[offset : offset + max_start]

        score_arr = internal_sum + outer_sum - 0.5 * mid_sum
        best_start = int(np.argmax(score_arr))
        best_score = float(score_arr[best_start])
        candidates.append((best_start, sq, best_score))

    candidates.sort(key=lambda item: item[2], reverse=True)
    return candidates


def _square_background_bgr(square_img):
    """
    Estimate the background BGR color of a square from corners that avoid
    both piece silhouettes (center) and coordinate labels (top-left, bottom-right).
    """
    h, w = square_img.shape[:2]
    ch = max(3, int(h * 0.14))
    cw = max(3, int(w * 0.14))
    m = max(1, int(min(h, w) * 0.04))

    # Top-right corner and bottom-left corner are clean background on Chess.com & Lichess
    tr = square_img[m : m + ch, w - m - cw : w - m].reshape(-1, 3)
    bl = square_img[h - m - ch : h - m, m : m + cw].reshape(-1, 3)
    samples = np.vstack([tr, bl])
    return np.median(samples, axis=0).astype(np.float32)


def _checkerboard_score(image, x, y, size):
    """
    Score how closely the region (x, y, size, size) matches an 8x8 alternating
    two-color checkerboard. Higher is better; returns <= 0 if invalid.
    """
    h, w = image.shape[:2]
    if x < 0 or y < 0 or x + size > w or y + size > h or size < 160:
        return -1.0

    crop = image[y : y + size, x : x + size]
    sq_f = size / 8.0

    bg_grid = np.zeros((8, 8, 3), dtype=np.float32)
    even_colors = []
    odd_colors = []
    for r in range(8):
        y1 = int(round(r * sq_f))
        y2 = int(round((r + 1) * sq_f))
        for c in range(8):
            x1 = int(round(c * sq_f))
            x2 = int(round((c + 1) * sq_f))
            sq = crop[y1:y2, x1:x2]
            bg = _square_background_bgr(sq)
            bg_grid[r, c] = bg
            if (r + c) % 2 == 0:
                even_colors.append(bg)
            else:
                odd_colors.append(bg)

    even_arr = np.array(even_colors, dtype=np.float32)
    odd_arr = np.array(odd_colors, dtype=np.float32)

    even_med = np.median(even_arr, axis=0)
    odd_med = np.median(odd_arr, axis=0)

    # Distance between light and dark square colors
    between_dist = float(np.linalg.norm(even_med - odd_med))
    if between_dist < 20.0:
        return -1.0

    # Per-square color deviation from its expected parity color
    err_grid = np.zeros((8, 8), dtype=np.float32)
    for r in range(8):
        for c in range(8):
            target = even_med if (r + c) % 2 == 0 else odd_med
            err_grid[r, c] = float(np.linalg.norm(bg_grid[r, c] - target))

    # Ensure all 4 outer edges belong to the checkerboard (prevents 1-row/1-col shifts)
    tol = max(24.0, between_dist * 0.35)
    matched = err_grid <= tol
    if (
        int(matched[0, :].sum()) < 6
        or int(matched[7, :].sum()) < 6
        or int(matched[:, 0].sum()) < 6
        or int(matched[:, 7].sum()) < 6
        or int(matched.sum()) < 58
    ):
        return -1.0

    # Consistency within each parity (90th percentile tolerates 2-3 highlighted move squares)
    even_err = np.linalg.norm(even_arr - even_med, axis=1)
    odd_err = np.linalg.norm(odd_arr - odd_med, axis=1)
    within_err = float(np.percentile(even_err, 90) + np.percentile(odd_err, 90)) * 0.5

    # Ratio of between-class contrast to within-class noise, weighted by clean square coverage
    match_weight = (float(matched.sum()) / 64.0) ** 2
    return (between_dist / (within_err + 4.0)) * match_weight


def _refine_board_bbox(image, x, y, size):
    """
    Fine-tune (x, y, size) within +/- 6 pixels to snap precisely onto the
    board's internal 7x7 grid lines.
    """
    h, w = image.shape[:2]
    # Compute color gradient maps inside a padded region around the candidate
    pad = 16
    rx1 = max(0, x - pad)
    ry1 = max(0, y - pad)
    rx2 = min(w, x + size + pad)
    ry2 = min(h, y + size + pad)

    roi = image[ry1:ry2, rx1:rx2].astype(np.int16)
    dx = np.max(np.abs(np.diff(roi, axis=1)), axis=2)
    dy = np.max(np.abs(np.diff(roi, axis=0)), axis=2)

    v_edge = (dx > 18).astype(np.float32)
    h_edge = (dy > 18).astype(np.float32)

    best_score = -1.0
    best_box = (x, y, size)

    # First refine size and x, y independently in small steps
    for ds in range(-8, 9, 1):
        cand_size = size + ds
        if cand_size < 160:
            continue
        sq = cand_size / 8.0

        # Evaluate x alignment along the 7 internal vertical grid lines
        best_x = x
        best_vx = -1.0
        y_local_1 = max(0, y - ry1)
        y_local_2 = min(v_edge.shape[0], y + cand_size - ry1)
        if y_local_2 - y_local_1 < 80:
            continue
        v_prof = v_edge[y_local_1:y_local_2, :].mean(axis=0)

        for dx_off in range(-8, 9):
            cx = x + dx_off
            if cx < rx1 or cx + cand_size > rx2 - 1:
                continue
            sc = 0.0
            for k in range(1, 8):
                lx = int(round(cx - rx1 + k * sq))
                if 0 <= lx < len(v_prof):
                    sc += float(v_prof[lx])
            if sc > best_vx:
                best_vx = sc
                best_x = cx

        # Evaluate y alignment along the 7 internal horizontal grid lines
        best_y = y
        best_hy = -1.0
        x_local_1 = max(0, best_x - rx1)
        x_local_2 = min(h_edge.shape[1], best_x + cand_size - rx1)
        if x_local_2 - x_local_1 < 80:
            continue
        h_prof = h_edge[:, x_local_1:x_local_2].mean(axis=1)

        for dy_off in range(-8, 9):
            cy = y + dy_off
            if cy < ry1 or cy + cand_size > ry2 - 1:
                continue
            sc = 0.0
            for k in range(1, 8):
                ly = int(round(cy - ry1 + k * sq))
                if 0 <= ly < len(h_prof):
                    sc += float(h_prof[ly])
            if sc > best_hy:
                best_hy = sc
                best_y = cy

        total_score = best_vx + best_hy
        if total_score > best_score:
            best_score = total_score
            best_box = (best_x, best_y, cand_size)

    return best_box


def detect_board_bbox(image, exclude_rect=None):
    """
    Automatically locate an 8x8 chessboard in a BGR screenshot.
    If exclude_rect=(x, y, w, h) is provided, that region is masked out so
    the detector ignores our own application window.
    Returns (x, y, size, size) or None if no board is found.
    """
    if image is None or image.size == 0:
        return None

    h, w = image.shape[:2]
    work_img = image
    if exclude_rect is not None:
        ex, ey, ew, eh = exclude_rect
        x1 = max(0, int(ex))
        y1 = max(0, int(ey))
        x2 = min(w, int(ex + ew))
        y2 = min(h, int(ey + eh))
        if x2 > x1 and y2 > y1:
            work_img = image.copy()
            work_img[y1:y2, x1:x2] = 0

    # Compute color-channel max gradient (works on any board theme)
    img16 = work_img.astype(np.int16)
    dx = np.max(np.abs(np.diff(img16, axis=1)), axis=2)
    dy = np.max(np.abs(np.diff(img16, axis=0)), axis=2)

    v_edges = (dx > 18).astype(np.uint8)
    h_edges = (dy > 18).astype(np.uint8)

    # Keep only sustained straight lines using morphological opening
    # (filters out text, icons, and piece curves while preserving board grid lines)
    line_len = max(40, min(h, w) // 16)
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (line_len, 1))
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, line_len))

    h_lines = cv2.morphologyEx(h_edges, cv2.MORPH_OPEN, h_kernel)
    v_lines = cv2.morphologyEx(v_edges, cv2.MORPH_OPEN, v_kernel)

    # Also blend a small weight of raw edges so thin/antialiased lines are preserved
    h_map = h_lines.astype(np.float32) * 3.0 + h_edges.astype(np.float32) * 0.25
    v_map = v_lines.astype(np.float32) * 3.0 + v_edges.astype(np.float32) * 0.25

    y_cands = _find_1d_grid_candidates(h_map, axis=0)
    x_cands = _find_1d_grid_candidates(v_map, axis=1)

    best_score = 0.0
    best_bbox = None
    tested = set()

    # Pair top horizontal & vertical candidates that have matching square sizes
    for yi, (y0, sq_y, _) in enumerate(y_cands[:25]):
        for xi, (x0, sq_x, _) in enumerate(x_cands[:25]):
            if abs(sq_y - sq_x) > 4:
                continue
            sq_avg = (sq_y + sq_x) * 0.5
            size = int(round(sq_avg * 8))
            step = int(round(sq_avg))
            # Check +/-1 square shifts on top pairs in case a 1D peak latched onto a strong outer border
            shifts = (0, -1, 1) if (yi < 12 and xi < 12) else (0,)
            for dy_sq in shifts:
                cy = y0 + dy_sq * step
                for dx_sq in shifts:
                    cx = x0 + dx_sq * step
                    key = (cx, cy, size)
                    if key in tested:
                        continue
                    tested.add(key)
                    cb_score = _checkerboard_score(work_img, cx, cy, size)
                    if cb_score > best_score:
                        best_score = cb_score
                        best_bbox = (cx, cy, size)

    if best_bbox is None or best_score < 3.0:
        return None

    # Refine bounding box to pixel-accurate grid alignment
    rx, ry, rsize = _refine_board_bbox(work_img, *best_bbox)
    if _checkerboard_score(work_img, rx, ry, rsize) >= best_score * 0.85:
        return (rx, ry, rsize, rsize)
    return (best_bbox[0], best_bbox[1], best_bbox[2], best_bbox[2])


def extract_square_features(square_bgr):
    """
    Extract background-invariant features from a single square image:
      - occupied: bool
      - is_white_piece: bool or None
      - fg_mask: float32 (SQUARE_SIZE x SQUARE_SIZE) in [0, 1]
      - fg_gray: float32 (SQUARE_SIZE x SQUARE_SIZE) normalized foreground grayscale
      - fg_ratio: float
    """
    sq = cv2.resize(square_bgr, (SQUARE_SIZE, SQUARE_SIZE), interpolation=cv2.INTER_AREA)
    bg_bgr = _square_background_bgr(sq)

    diff = np.linalg.norm(sq.astype(np.float32) - bg_bgr, axis=2)

    # Inner ROI avoids border seams and corner coordinate text (e.g., '1'..'8', 'a'..'h')
    inner_mask_region = np.zeros((SQUARE_SIZE, SQUARE_SIZE), dtype=np.uint8)
    inner_mask_region[6:58, 6:58] = 1

    raw_mask = ((diff > 28.0) & (inner_mask_region == 1)).astype(np.uint8)

    # Clean tiny noise specks
    kernel = np.ones((3, 3), np.uint8)
    clean_mask = cv2.morphologyEx(raw_mask, cv2.MORPH_OPEN, kernel)

    fg_ratio = float(clean_mask.sum()) / float(inner_mask_region.sum())

    if fg_ratio < 0.06:
        return {
            "occupied": False,
            "is_white_piece": None,
            "fg_mask": clean_mask.astype(np.float32),
            "fg_gray": np.zeros((SQUARE_SIZE, SQUARE_SIZE), dtype=np.float32),
            "fg_ratio": fg_ratio,
        }

    gray = cv2.cvtColor(sq, cv2.COLOR_BGR2GRAY).astype(np.float32)

    # Determine piece color (White vs Black) from interior foreground brightness
    eroded = cv2.erode(clean_mask, kernel, iterations=1)
    sample_mask = eroded if eroded.sum() > 25 else clean_mask
    fg_pixels = gray[sample_mask == 1]

    # 75th percentile reliably separates white pieces (>190) from black pieces (<135)
    # even though white pieces have dark outlines
    p75 = float(np.percentile(fg_pixels, 75))
    is_white_piece = p75 > 160.0

    # Build normalized foreground grayscale (background set to 0, piece pixels normalized)
    fg_gray = np.zeros_like(gray)
    fg_gray[clean_mask == 1] = gray[clean_mask == 1] / 255.0

    # Soft silhouette mask normalized to [0, 1]
    soft_mask = np.clip((diff - 18.0) / 40.0, 0.0, 1.0) * inner_mask_region.astype(np.float32)

    return {
        "occupied": True,
        "is_white_piece": is_white_piece,
        "fg_mask": soft_mask,
        "fg_gray": fg_gray,
        "fg_ratio": fg_ratio,
    }


def slice_board_squares(board_bgr):
    """
    Slice a cropped chessboard BGR image into an 8x8 list of square BGR images.
    """
    h, w = board_bgr.shape[:2]
    sq_h = h / 8.0
    sq_w = w / 8.0
    grid = []
    for r in range(8):
        row = []
        y1 = int(round(r * sq_h))
        y2 = int(round((r + 1) * sq_h))
        for c in range(8):
            x1 = int(round(c * sq_w))
            x2 = int(round((c + 1) * sq_w))
            row.append(board_bgr[y1:y2, x1:x2])
        grid.append(row)
    return grid


class BoardDetector:
    """
    Detects a chessboard in a screenshot and recognizes the position as a FEN string
    using background-invariant piece silhouette & grayscale templates.
    """

    def __init__(self, templates_dir=TEMPLATES_DIR):
        self.templates_dir = templates_dir
        self.templates = {}  # piece_symbol -> list of {"fg_mask": arr, "fg_gray": arr}
        self.load_templates()

    def has_templates(self):
        required = set("KQRBNPkqrbnp")
        return required.issubset(set(self.templates.keys()))

    def load_templates(self):
        self.templates = {}
        npz_path = os.path.join(self.templates_dir, "piece_templates.npz")
        meta_path = os.path.join(self.templates_dir, "meta.json")
        if not os.path.exists(npz_path) or not os.path.exists(meta_path):
            return False

        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)

        data = np.load(npz_path)
        for symbol, count in meta.get("pieces", {}).items():
            entries = []
            for idx in range(count):
                mask_key = f"{symbol}_{idx}_mask"
                gray_key = f"{symbol}_{idx}_gray"
                if mask_key in data and gray_key in data:
                    entries.append({
                        "fg_mask": data[mask_key].astype(np.float32),
                        "fg_gray": data[gray_key].astype(np.float32),
                    })
            if entries:
                self.templates[symbol] = entries

        return self.has_templates()

    def save_templates(self):
        os.makedirs(self.templates_dir, exist_ok=True)
        arrays = {}
        meta = {"square_size": SQUARE_SIZE, "pieces": {}}
        for symbol, entries in self.templates.items():
            meta["pieces"][symbol] = len(entries)
            for idx, entry in enumerate(entries):
                arrays[f"{symbol}_{idx}_mask"] = entry["fg_mask"].astype(np.float32)
                arrays[f"{symbol}_{idx}_gray"] = entry["fg_gray"].astype(np.float32)

        np.savez_compressed(os.path.join(self.templates_dir, "piece_templates.npz"), **arrays)
        with open(os.path.join(self.templates_dir, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

    def calibrate_from_starting_position(self, image, flipped=None):
        """
        Extract and save piece templates from a screenshot showing the standard
        starting chess position. If flipped is None, orientation is auto-detected
        from whether row 0 contains White (flipped=True) or Black (flipped=False) pieces.
        Returns (bbox, detected_flipped).
        """
        bbox = detect_board_bbox(image)
        if bbox is None:
            raise ValueError("Could not detect an 8x8 chessboard in the image.")

        x, y, w, h = bbox
        board_crop = image[y : y + h, x : x + w]
        squares = slice_board_squares(board_crop)

        if flipped is None:
            # Check average piece color on top rank (row 0)
            white_votes = 0
            for c in range(8):
                feat = extract_square_features(squares[0][c])
                if feat["occupied"] and feat["is_white_piece"]:
                    white_votes += 1
            flipped = white_votes >= 4

        grid = STARTING_GRID_BLACK_BOTTOM if flipped else STARTING_GRID_WHITE_BOTTOM

        new_templates = {}
        for r in range(8):
            for c in range(8):
                symbol = grid[r][c]
                if symbol == ".":
                    continue
                feat = extract_square_features(squares[r][c])
                if not feat["occupied"]:
                    continue
                new_templates.setdefault(symbol, []).append({
                    "fg_mask": feat["fg_mask"],
                    "fg_gray": feat["fg_gray"],
                })

        # Average duplicates (e.g. light-square and dark-square versions of the same piece)
        # while also keeping individual samples for maximum matching robustness
        self.templates = new_templates
        if not self.has_templates():
            missing = sorted(set("KQRBNPkqrbnp") - set(self.templates.keys()))
            raise ValueError(f"Calibration failed; missing templates for: {missing}")

        self.save_templates()
        return bbox, flipped

    def _classify_square(self, square_bgr):
        feat = extract_square_features(square_bgr)
        if not feat["occupied"]:
            return ".", 1.0

        candidate_symbols = "KQRBNP" if feat["is_white_piece"] else "kqrbnp"
        best_symbol = None
        best_score = -1.0

        sq_mask = feat["fg_mask"]
        sq_gray = feat["fg_gray"]

        for symbol in candidate_symbols:
            entries = self.templates.get(symbol, [])
            symbol_best = -1.0
            for tpl in entries:
                # Normalized cross-correlation on silhouette + foreground grayscale
                m_corr = float(cv2.matchTemplate(sq_mask, tpl["fg_mask"], cv2.TM_CCOEFF_NORMED)[0, 0])
                g_corr = float(cv2.matchTemplate(sq_gray, tpl["fg_gray"], cv2.TM_CCOEFF_NORMED)[0, 0])
                score = 0.55 * m_corr + 0.45 * g_corr
                if score > symbol_best:
                    symbol_best = score

            if symbol_best > best_score:
                best_score = symbol_best
                best_symbol = symbol

        return best_symbol or ".", best_score

    def detect_position(self, image, flipped=False, turn="w", exclude_rect=None, known_bbox=None):
        """
        Detect the chessboard and classify all 64 squares from a BGR screenshot.
        Args:
            image: BGR numpy array of the full screen (or cropped board).
            flipped: True if Black is at the bottom of the board, False if White is at the bottom.
            turn: 'w' or 'b' for the side to move in the resulting FEN.
            exclude_rect: Optional (x, y, w, h) region to ignore (e.g., our own app window).
            known_bbox: Optional cached (x, y, w, h) board region for fast live polling.
        Returns dict with keys: fen, placement, bbox, grid, confidence, board_crop
        """
        if not self.has_templates():
            raise RuntimeError(
                "Piece templates are not calibrated yet. "
                "Please run calibration on a starting-position board first."
            )

        bbox = None
        if known_bbox is not None:
            kx, ky, kw, kh = known_bbox
            overlaps_excluded = False
            if exclude_rect is not None:
                ex, ey, ew, eh = exclude_rect
                if kx < ex + ew and kx + kw > ex and ky < ey + eh and ky + kh > ey:
                    overlaps_excluded = True
            if not overlaps_excluded and kw == kh and _checkerboard_score(image, kx, ky, kw) >= 3.0:
                bbox = known_bbox

        if bbox is None:
            bbox = detect_board_bbox(image, exclude_rect=exclude_rect)

        if bbox is None:
            raise ValueError("Could not detect an 8x8 chessboard in the image.")

        x, y, w, h = bbox
        board_crop = image[y : y + h, x : x + w]
        squares = slice_board_squares(board_crop)

        visual_grid = []
        confidences = []
        for r in range(8):
            row_symbols = []
            for c in range(8):
                symbol, conf = self._classify_square(squares[r][c])
                row_symbols.append(symbol)
                if symbol != ".":
                    confidences.append(conf)
            visual_grid.append(row_symbols)

        # Convert visual grid to standard FEN orientation (rank 8 -> rank 1, file a -> file h)
        if flipped:
            std_grid = [list(reversed(row)) for row in reversed(visual_grid)]
        else:
            std_grid = visual_grid

        fen = self._grid_to_fen(std_grid, turn=turn)
        placement = fen.split(" ")[0]
        avg_conf = float(np.mean(confidences)) if confidences else 1.0

        return {
            "fen": fen,
            "placement": placement,
            "bbox": bbox,
            "grid": std_grid,
            "confidence": avg_conf,
            "board_crop": board_crop,
        }

    @staticmethod
    def _grid_to_fen(std_grid, turn="w"):
        ranks = []
        for row in std_grid:
            empty = 0
            parts = []
            for cell in row:
                if cell == ".":
                    empty += 1
                else:
                    if empty:
                        parts.append(str(empty))
                        empty = 0
                    parts.append(cell)
            if empty:
                parts.append(str(empty))
            ranks.append("".join(parts))

        placement = "/".join(ranks)

        # Infer plausible castling rights from king/rook home squares
        castling = ""
        if std_grid[7][4] == "K":
            if std_grid[7][7] == "R":
                castling += "K"
            if std_grid[7][0] == "R":
                castling += "Q"
        if std_grid[0][4] == "k":
            if std_grid[0][7] == "r":
                castling += "k"
            if std_grid[0][0] == "r":
                castling += "q"
        if not castling:
            castling = "-"

        side = "b" if str(turn).lower().startswith("b") else "w"
        fen = f"{placement} {side} {castling} - 0 1"

        # Validate FEN structure using python-chess
        board = chess.Board(fen)
        if not board.is_valid():
            # Fallback: strip castling rights if validation complained, otherwise return raw fen
            fallback_fen = f"{placement} {side} - - 0 1"
            return fallback_fen
        return board.fen()


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python board_detector.py <screenshot_path> [--calibrate] [--flipped]")
        sys.exit(1)

    img_path = sys.argv[1]
    img = cv2.imread(img_path)
    if img is None:
        print(f"Failed to load image: {img_path}")
        sys.exit(1)

    detector = BoardDetector()

    if "--calibrate" in sys.argv:
        bbox, detected_flipped = detector.calibrate_from_starting_position(img)
        print(f"Calibrated templates! BBox: {bbox}, Flipped (Black bottom): {detected_flipped}")

    flipped = "--flipped" in sys.argv
    result = detector.detect_position(img, flipped=flipped)
    print("Detected BBox:", result["bbox"])
    print("Confidence:", f"{result['confidence']:.4f}")
    print("FEN:", result["fen"])
    print(chess.Board(result["fen"]))
