import os
import cv2
import mss
import numpy as np
import time
from datetime import datetime


CAPTURE_DIR = "captures"


def capture_screen_now(save=False, monitor_index=1):
    """
    Immediately capture the specified monitor and return (filepath_or_None, bgr_image).
    """
    with mss.mss() as screen:
        monitors = screen.monitors
        idx = monitor_index if monitor_index < len(monitors) else 1
        monitor = monitors[idx]
        screenshot = screen.grab(monitor)

        image = np.array(screenshot)
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)

    filepath = None
    if save:
        os.makedirs(CAPTURE_DIR, exist_ok=True)
        filename = datetime.now().strftime("chess_capture_%Y%m%d_%H%M%S.png")
        filepath = os.path.join(CAPTURE_DIR, filename)
        cv2.imwrite(filepath, image)

    return filepath, image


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
