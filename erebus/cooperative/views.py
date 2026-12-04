"""Known crop geometry in one reference image, never metric robot poses."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class View:
    agent: int
    width: int
    height: int
    crop: tuple[int, int, int, int]

    def __post_init__(self):
        x0, y0, x1, y1 = self.crop
        if not (0 <= self.agent < 3 and 0 < self.width <= 65535 and 0 < self.height <= 65535
                and 0 <= x0 < x1 <= self.width and 0 <= y0 < y1 <= self.height):
            raise ValueError("Invalid agent, reference dimensions or crop.")

    def to_reference(self, box):
        if len(box) != 4 or not all(math.isfinite(x) for x in box):
            raise ValueError("Non-finite or invalid local box.")
        x0, y0, x1, y1 = self.crop
        a, b, c, d = box
        if not (0 <= a < c <= x1-x0+1e-4 and 0 <= b < d <= y1-y0+1e-4):
            raise ValueError("Local detection lies outside its crop.")
        return (a+x0, b+y0, min(c+x0, x1), min(d+y0, y1))


def make_views(width, height, fractions):
    if len(fractions) != 3:
        raise ValueError("Exactly three crop views are required.")
    views = []
    for agent, row in enumerate(fractions):
        if len(row) != 4 or not all(math.isfinite(v) for v in row):
            raise ValueError("Crop fractions must be four finite numbers.")
        x0, y0, x1, y1 = row
        if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
            raise ValueError("Invalid normalized crop.")
        views.append(View(agent, width, height, tuple(round(v*s) for v,s in zip(row,(width,height,width,height)))))
    return views


def area(box):
    return max(0., box[2]-box[0])*max(0., box[3]-box[1])


def intersection(a, b):
    return (max(a[0],b[0]), max(a[1],b[1]), min(a[2],b[2]), min(a[3],b[3]))


def iou(a, b):
    common = area(intersection(a,b))
    return common / max(area(a)+area(b)-common, 1e-12)
