import os
import sys
import ctypes
from ctypes import wintypes
import cv2
import mss
import numpy as np
import time
from datetime import datetime


CAPTURE_DIR = "captures"

BROWSER_TITLE_KEYWORDS = (
    "chrome",
    "edge",
    "firefox",
    "brave",
    "opera",
    "vivaldi",
    "chess.com",
    "lichess",
    "play chess",
)

CHESS_PRIORITY_KEYWORDS = (
    "chess.com",
    "lichess",
    "play chess",
    "chess",
)


def _create_mss():
    """Return an mss screen capture context (handles mss v10+ deprecation)."""
    if hasattr(mss, "MSS"):
        return mss.MSS()
    return mss.mss()


def capture_monitor(monitor_index=1):
    """
    Capture a single physical monitor by 1-based index.
    Returns (monitor_info_dict, bgr_image).
    """
    with _create_mss() as screen:
        monitors = screen.monitors
        idx = monitor_index if 1 <= monitor_index < len(monitors) else 1
        monitor = dict(monitors[idx])
        monitor["index"] = idx
        screenshot = screen.grab(monitors[idx])

        image = np.array(screenshot)
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)

    return monitor, image


def capture_all_monitors():
    """
    Capture every physical monitor individually.
    Returns a list of dicts:
        {"index": int, "left": int, "top": int, "width": int, "height": int,
         "is_primary": bool, "image": np.ndarray (BGR)}
    Primary monitor is ordered first so single/dual-monitor detection locks quickly.
    """
    results = []
    with _create_mss() as screen:
        monitors = screen.monitors
        for idx in range(1, len(monitors)):
            mon = monitors[idx]
            screenshot = screen.grab(mon)
            image = np.array(screenshot)
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
            results.append({
                "index": idx,
                "left": int(mon["left"]),
                "top": int(mon["top"]),
                "width": int(mon["width"]),
                "height": int(mon["height"]),
                "is_primary": bool(mon.get("is_primary", idx == 1)),
                "image": image,
            })

    # Prefer primary monitor first, then secondary monitors in index order
    results.sort(key=lambda m: (not m["is_primary"], m["index"]))
    return results


def capture_screen_now(save=False, monitor_index=1):
    """
    Immediately capture the specified monitor and return (filepath_or_None, bgr_image).
    """
    _, image = capture_monitor(monitor_index=monitor_index)

    filepath = None
    if save:
        os.makedirs(CAPTURE_DIR, exist_ok=True)
        filename = datetime.now().strftime("chess_capture_%Y%m%d_%H%M%S.png")
        filepath = os.path.join(CAPTURE_DIR, filename)
        cv2.imwrite(filepath, image)

    return filepath, image


def save_capture_image(image):
    """Save a BGR numpy image into CAPTURE_DIR and return its filepath."""
    os.makedirs(CAPTURE_DIR, exist_ok=True)
    filename = datetime.now().strftime("chess_capture_%Y%m%d_%H%M%S.png")
    filepath = os.path.join(CAPTURE_DIR, filename)
    cv2.imwrite(filepath, image)
    return filepath


# ---------------------------------------------------------------------------
# Windows direct window capture (allows reading Chrome even when occluded)
# ---------------------------------------------------------------------------

if sys.platform == "win32":
    _user32 = ctypes.windll.user32
    _gdi32 = ctypes.windll.gdi32

    _WNDENUMPROC = ctypes.WINFUNCTYPE(ctypes.c_bool, wintypes.HWND, wintypes.LPARAM)

    class _BITMAPINFOHEADER(ctypes.Structure):
        _fields_ = [
            ("biSize", wintypes.DWORD),
            ("biWidth", wintypes.LONG),
            ("biHeight", wintypes.LONG),
            ("biPlanes", wintypes.WORD),
            ("biBitCount", wintypes.WORD),
            ("biCompression", wintypes.DWORD),
            ("biSizeImage", wintypes.DWORD),
            ("biXPelsPerMeter", wintypes.LONG),
            ("biYPelsPerMeter", wintypes.LONG),
            ("biClrUsed", wintypes.DWORD),
            ("biClrImportant", wintypes.DWORD),
        ]

    class _BITMAPINFO(ctypes.Structure):
        _fields_ = [
            ("bmiHeader", _BITMAPINFOHEADER),
            ("bmiColors", wintypes.DWORD * 3),
        ]

    _user32.EnumWindows.argtypes = [_WNDENUMPROC, wintypes.LPARAM]
    _user32.EnumWindows.restype = wintypes.BOOL
    _user32.IsWindow.argtypes = [wintypes.HWND]
    _user32.IsWindow.restype = wintypes.BOOL
    _user32.IsWindowVisible.argtypes = [wintypes.HWND]
    _user32.IsWindowVisible.restype = wintypes.BOOL
    _user32.IsIconic.argtypes = [wintypes.HWND]
    _user32.IsIconic.restype = wintypes.BOOL
    _user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
    _user32.GetWindowTextLengthW.restype = ctypes.c_int
    _user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    _user32.GetWindowTextW.restype = ctypes.c_int
    _user32.GetClassNameW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    _user32.GetClassNameW.restype = ctypes.c_int
    _user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
    _user32.GetWindowRect.restype = wintypes.BOOL
    _user32.GetWindowDC.argtypes = [wintypes.HWND]
    _user32.GetWindowDC.restype = wintypes.HDC
    _user32.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
    _user32.ReleaseDC.restype = ctypes.c_int
    _user32.PrintWindow.argtypes = [wintypes.HWND, wintypes.HDC, wintypes.UINT]
    _user32.PrintWindow.restype = wintypes.BOOL

    _gdi32.CreateCompatibleDC.argtypes = [wintypes.HDC]
    _gdi32.CreateCompatibleDC.restype = wintypes.HDC
    _gdi32.CreateCompatibleBitmap.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int]
    _gdi32.CreateCompatibleBitmap.restype = wintypes.HBITMAP
    _gdi32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
    _gdi32.SelectObject.restype = wintypes.HGDIOBJ
    _gdi32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
    _gdi32.DeleteObject.restype = wintypes.BOOL
    _gdi32.DeleteDC.argtypes = [wintypes.HDC]
    _gdi32.DeleteDC.restype = wintypes.BOOL
    _gdi32.GetDIBits.argtypes = [
        wintypes.HDC,
        wintypes.HBITMAP,
        wintypes.UINT,
        wintypes.UINT,
        ctypes.c_void_p,
        ctypes.POINTER(_BITMAPINFO),
        wintypes.UINT,
    ]
    _gdi32.GetDIBits.restype = ctypes.c_int


def get_window_physical_rect(hwnd):
    """
    Return a window's physical virtual-desktop rect (left, top, width, height)
    using Win32 GetWindowRect, or None on non-Windows / failure.
    """
    if sys.platform != "win32" or not hwnd:
        return None
    rect = wintypes.RECT()
    if not _user32.GetWindowRect(wintypes.HWND(int(hwnd)), ctypes.byref(rect)):
        return None
    w = rect.right - rect.left
    h = rect.bottom - rect.top
    if w <= 0 or h <= 0:
        return None
    return (int(rect.left), int(rect.top), int(w), int(h))


def find_browser_windows(exclude_hwnd=None):
    """
    Enumerate visible, non-minimized browser windows on Windows.
    Returns list of dicts [{"hwnd": int, "title": str, "priority": int}] sorted
    with Chess.com / Lichess windows first.
    """
    if sys.platform != "win32":
        return []

    found = []

    def _callback(hwnd, _lparam):
        if exclude_hwnd is not None and int(hwnd) == int(exclude_hwnd):
            return True
        if not _user32.IsWindowVisible(hwnd) or _user32.IsIconic(hwnd):
            return True

        length = _user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return True

        title_buf = ctypes.create_unicode_buffer(length + 1)
        _user32.GetWindowTextW(hwnd, title_buf, length + 1)
        title = title_buf.value.strip()
        if not title:
            return True

        lower_title = title.lower()
        if "visual chess analyzer" in lower_title:
            return True

        class_buf = ctypes.create_unicode_buffer(256)
        _user32.GetClassNameW(hwnd, class_buf, 256)
        class_name = class_buf.value

        is_browser_class = class_name in ("Chrome_WidgetWin_1", "MozillaWindowClass")
        is_browser_title = any(kw in lower_title for kw in BROWSER_TITLE_KEYWORDS)
        if not (is_browser_class or is_browser_title):
            return True

        rect = wintypes.RECT()
        if not _user32.GetWindowRect(hwnd, ctypes.byref(rect)):
            return True
        if (rect.right - rect.left) < 250 or (rect.bottom - rect.top) < 250:
            return True

        has_chess = any(kw in lower_title for kw in CHESS_PRIORITY_KEYWORDS)
        priority = 0 if has_chess else 1
        found.append({
            "hwnd": int(hwnd),
            "title": title,
            "priority": priority,
        })
        return True

    _user32.EnumWindows(_WNDENUMPROC(_callback), 0)
    found.sort(key=lambda item: item["priority"])
    return found


def capture_window_bgr(hwnd):
    """
    Capture a specific Win32 window's contents directly (works even when covered
    by another window, as long as the target window is not minimized).
    Returns BGR numpy array or None.
    """
    if sys.platform != "win32" or not hwnd:
        return None

    h_wnd = wintypes.HWND(int(hwnd))
    if not _user32.IsWindow(h_wnd) or not _user32.IsWindowVisible(h_wnd) or _user32.IsIconic(h_wnd):
        return None

    rect = wintypes.RECT()
    if not _user32.GetWindowRect(h_wnd, ctypes.byref(rect)):
        return None
    width = int(rect.right - rect.left)
    height = int(rect.bottom - rect.top)
    if width < 200 or height < 200:
        return None

    hwnd_dc = None
    mem_dc = None
    bitmap = None
    old_obj = None
    try:
        hwnd_dc = _user32.GetWindowDC(h_wnd)
        if not hwnd_dc:
            return None
        mem_dc = _gdi32.CreateCompatibleDC(hwnd_dc)
        if not mem_dc:
            return None
        bitmap = _gdi32.CreateCompatibleBitmap(hwnd_dc, width, height)
        if not bitmap:
            return None
        old_obj = _gdi32.SelectObject(mem_dc, bitmap)

        # PW_RENDERFULLCONTENT = 2 captures hardware-accelerated Chrome/Edge windows
        ok = _user32.PrintWindow(h_wnd, mem_dc, 2)
        if not ok:
            ok = _user32.PrintWindow(h_wnd, mem_dc, 0)
        if not ok:
            return None

        bmi = _BITMAPINFO()
        bmi.bmiHeader.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
        bmi.bmiHeader.biWidth = width
        bmi.bmiHeader.biHeight = -height  # top-down DIB
        bmi.bmiHeader.biPlanes = 1
        bmi.bmiHeader.biBitCount = 32
        bmi.bmiHeader.biCompression = 0  # BI_RGB

        buf_size = width * height * 4
        buf = (ctypes.c_ubyte * buf_size)()
        lines = _gdi32.GetDIBits(mem_dc, bitmap, 0, height, buf, ctypes.byref(bmi), 0)
        if lines == 0:
            return None

        bgra = np.frombuffer(buf, dtype=np.uint8).reshape((height, width, 4))
        bgr = bgra[:, :, :3].copy()

        # Reject completely black frames (some protected/minimized surfaces)
        if bgr.max() == 0:
            return None
        return bgr
    except Exception:
        return None
    finally:
        if mem_dc and old_obj:
            _gdi32.SelectObject(mem_dc, old_obj)
        if bitmap:
            _gdi32.DeleteObject(bitmap)
        if mem_dc:
            _gdi32.DeleteDC(mem_dc)
        if hwnd_dc:
            _user32.ReleaseDC(h_wnd, hwnd_dc)


def capture_screen(delay=5):
    os.makedirs(CAPTURE_DIR, exist_ok=True)

    print("\nPreparing screen capture...")
    print("Switch to Chrome and display your chessboard.")
    print(f"Capturing in {delay} seconds...")

    for remaining in range(delay, 0, -1):
        print(f"{remaining}...")
        time.sleep(1)

    filepath, image = capture_screen_now(save=True)

    print("\nScreenshot captured!")
    print("Saved:", os.path.abspath(filepath))
    print("Dimensions:", image.shape)

    return filepath, image


if __name__ == "__main__":
    filepath, image = capture_screen()

    cv2.imshow("Captured Screen", image)
    print("\nPress any key to close preview.")

    cv2.waitKey(0)
    cv2.destroyAllWindows()
