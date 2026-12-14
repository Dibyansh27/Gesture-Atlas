"""Render a wrist landmark trace for the selected observation."""
import numpy as np
from PIL import Image, ImageDraw

from .search import DISPLAY

CHAINS = ((0, 1, 2, 3, 4), (0, 5, 6, 7, 8), (5, 9, 10, 11, 12),
          (9, 13, 14, 15, 16), (13, 17, 18, 19, 20), (17, 0))


def skeleton(sample):
    width, height = 760, 350
    canvas = Image.new("RGB", (width, height), "#102027")
    draw = ImageDraw.Draw(canvas)
    for x in range(0, width, 28):
        for y in range(0, height, 28):
            draw.point((x, y), fill="#547278")
    if sample.points is not None:
        hand = np.asarray(sample.points)
        extent = np.ptp(hand, axis=0)
        centered = hand - (hand.min(axis=0) + extent / 2)
        coords = centered * (245 / max(extent.max(), 1e-6)) + [width / 2, height / 2]
        xy = [tuple(point) for point in coords]
        for chain in CHAINS:
            draw.line([xy[i] for i in chain], fill="#61e6bd", width=4)
        for x, y in xy:
            draw.ellipse((x-4, y-4, x+4, y+4), fill="#f0fff7")
    else:
        draw.text((width / 2, height / 2), "No hand detected", anchor="mm", fill="#e6efee")
    draw.text((18, 16), DISPLAY[sample.label].upper(), fill="#adf9dc")
    draw.text((18, height-30), f"{sample.start:05.2f} s", fill="#d3e5e0")
    return canvas
