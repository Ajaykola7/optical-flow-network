"""Where in the KITTI test frames are the pixels that move 15 pixels or more? Uses the same 150 pairs as evaluate.py."""
import argparse
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evaluate import KITTI                                                          # noqa: E402
from flow import kitti                                                              # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kitti", type=pathlib.Path, default=KITTI)
    parser.add_argument("--fast", type=float, default=15.0, help="pixels of motion that count as fast")
    arguments = parser.parse_args()
    drive = kitti.Drive(arguments.kitti / "kitti-raw/2011_09_30/2011_09_30_drive_0027_sync", arguments.kitti / "kitti-raw-calib/2011_09_30",
                        arguments.kitti / "kitti-poses/dataset/poses/07.txt")
    known_count, rows, columns = 0, [], []
    for index in range(100, 1000, 6):                                                # as in evaluate.py
        _, _, flow, known = drive.pair(index)
        y, x = np.nonzero(known & (np.linalg.norm(flow, axis=-1) >= arguments.fast))
        known_count += int(known.sum())
        rows.append(y)
        columns.append(x)
    rows, columns = np.concatenate(rows), np.concatenate(columns)
    height, width = flow.shape[:2]
    print(f"{100 * len(rows) / known_count:.1f}% of the scored pixels move {arguments.fast:g} pixels or more")
    print(f"of those, {100 * (rows >= height / 2).mean():.1f}% are in the lower half of the frame "
          f"and {100 * ((columns < 0.2 * width) | (columns >= 0.8 * width)).mean():.1f}% in its outer fifths (left or right)")


if __name__ == "__main__":
    main()
