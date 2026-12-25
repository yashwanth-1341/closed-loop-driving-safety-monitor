"""Photo gallery of the CARLA roads: the same spot in every weather. Reads the pictures written by stills.py.

    python -m adpipe.carla_sim.gallery docs
"""
import sys
from pathlib import Path

import cv2
import numpy as np

from .. import config as K

PLACES = [("City centre", "Town10HD", 2), ("City, roundabout", "Town03", 2), ("Highway", "Town06", 0),
          ("Motorway", "Town04", 0), ("Small town", "Town01", 0), ("Countryside", "Town07", 0)]  # name, map, seed
# No fog: CARLA 1.0 accepts the setting but hardly draws any.
SKIES = [("Noon", "noon"), ("Afternoon", "afternoon"), ("Overcast", "overcast"), ("Sunset", "sunset"),
         ("Rain, day", "rain_day"), ("Rain, dusk", "rain_dusk"), ("Wet night", "wet_night")]
CELL, SIDE, HEAD = (400, 240), 170, 44


def main() -> None:
    docs = Path(sys.argv[1])
    out = docs / "gallery"
    out.mkdir(parents=True, exist_ok=True)
    page = np.full((HEAD + len(PLACES) * CELL[1], SIDE + len(SKIES) * CELL[0], 3), 24, np.uint8)
    write = lambda words, x, y, size, grey: cv2.putText(page, words, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, (grey,) * 3, 1,
                                                        cv2.LINE_AA)
    md = ["# CARLA photo gallery", "", "Every road type at one fixed spot in seven conditions, rendered by CARLA 1.0 with the "
          "camera used for the demo videos. The network sees a 320x192 version of this view.", ""]
    for c, (sky, _) in enumerate(SKIES):
        write(sky, SIDE + c * CELL[0] + 10, 29, 0.65, 235)
    for r, (place, town, seed) in enumerate(PLACES):
        top = HEAD + r * CELL[1]
        write(place, 10, top + CELL[1] // 2, 0.55, 235)
        write(town, 10, top + CELL[1] // 2 + 26, 0.5, 160)
        md += [f"## {place} ({town})", ""]
        cells = []
        for c, (sky, key) in enumerate(SKIES):
            photo = cv2.imread(str(K.RUNS / "carla_stills" / f"{town}_Opt_{key}_{seed}.png"))
            name = f"{town}_{key}.jpg"
            cv2.imwrite(str(out / name), cv2.resize(photo, (1280, 768), interpolation=cv2.INTER_AREA),
                        [cv2.IMWRITE_JPEG_QUALITY, 85])
            x = SIDE + c * CELL[0]
            page[top:top + CELL[1], x:x + CELL[0]] = cv2.resize(photo, CELL, interpolation=cv2.INTER_AREA)
            cells.append(f"**{sky}**<br>![{place}, {sky.lower()}](gallery/{name})")
        cells += [""] * (-len(cells) % 2)
        md += ["| | |", "|---|---|"] + [f"| {a} | {b} |" for a, b in zip(cells[::2], cells[1::2])] + [""]
    cv2.imwrite(str(docs / "carla_gallery.jpg"), page, [cv2.IMWRITE_JPEG_QUALITY, 85])
    (docs / "gallery.md").write_text("\n".join(md))


if __name__ == "__main__":
    main()
