"""Generate a synthetic land record image for testing: python scripts/make_sample.py [out.png] [--skew] [--noisy]"""
import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

LINES = [
    "RECORD OF RIGHTS, TENANCY AND CROPS (RTC)",
    "",
    "District: Bengaluru Urban    Taluk: Bengaluru North",
    "Village: Jakkur",
    "Survey Number: 45/2",
    "Khata Number: 118/3",
    "Name of Owner: Ramesh Gowda",
    "Total Extent: 2 acres 10 guntas",
    "Land Classification: Dry",
    "Ownership: Absolute owner",
    "Mutation Number: MR 17/2019",
    "Mutation Date: 14/03/2019",
    "Registration Number: 2231/2018",
    "Registration Date: 02/11/2018",
]


def find_font(size):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/dejavu/DejaVuSans.ttf",
              "C:/Windows/Fonts/arial.ttf", "/Library/Fonts/Arial.ttf",
              "/System/Library/Fonts/Supplemental/Arial.ttf", "/System/Library/Fonts/Helvetica.ttc"):
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default(size=size)


def make(out: str = "sample_rtc.png", skew: bool = False, noisy: bool = False, lines=LINES):
    img = Image.new("RGB", (1500, 1100), "white")
    d = ImageDraw.Draw(img)
    font, bold = find_font(34), find_font(40)
    y = 70
    for i, ln in enumerate(lines):
        d.text((90, y), ln, fill="black", font=bold if i == 0 else font)
        y += 62
    if noisy:
        px = img.load()
        for _ in range(9000):
            px[random.randrange(img.width), random.randrange(img.height)] = (random.randint(90, 200),) * 3
    if skew:
        img = img.rotate(2.5, expand=True, fillcolor="white")
    img.save(out)
    return out


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    make(args[0] if args else "sample_rtc.png", "--skew" in sys.argv, "--noisy" in sys.argv)
    print("written", args[0] if args else "sample_rtc.png")
