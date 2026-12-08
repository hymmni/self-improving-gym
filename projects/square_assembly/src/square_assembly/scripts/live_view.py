"""수집기(--live)가 덮어쓰는 PNG 여러 개를 한 창에 나란히 띄운다(2026-12-08). q로 닫는다.

사용(컨테이너, DISPLAY 필요): python -m square_assembly.scripts.live_view a.png b.png
"""

import sys

import cv2
import numpy as np


def main():
    paths, blank = sys.argv[1:], np.zeros((336, 336, 3), np.uint8)
    while True:
        tiles = [img if (img := cv2.imread(p)) is not None else blank for p in paths]
        cv2.imshow("live collect", np.hstack(tiles))
        if cv2.waitKey(50) & 0xFF == ord("q"):
            break


if __name__ == "__main__":
    main()
