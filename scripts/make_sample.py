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


SALE_DEED_LINES = [
    "ABSOLUTE SALE DEED",
    "",
    "Registration Number: BNG-1-04521-2024",
    "Registration Date: 18/06/2024",
    "Sub-Registrar Office: Sub-Registrar Yelahanka",
    "Book No: Book 1, Vol 14",
    "Seller Name: Mahesh Kumar",
    "Buyer Name: Anita Rao",
    "Survey Number: 78/4",
    "Village: Yelahanka",
    "Taluk: Bengaluru North",
    "District: Bengaluru Urban",
    "Total Area: 1 acre 20 guntas",
    "Sale Consideration: Rs. 45,00,000/-",
    "Stamp Duty: Rs. 2,25,000/-",
    "Boundaries: East: Road, West: Sy 78/3, North: Canal, South: Sy 79",
    "Witnesses: Suresh Babu, Kavitha Devi",
]

REG_AGREEMENT_LINES = [
    "INDIA NON JUDICIAL - AGREEMENT OF SALE",
    "",
    "Document No: REG-2025-8821",
    "Date of Execution: 12/01/2025",
    "Office of the Sub-Registrar: Sub-Registrar Devanahalli",
    "Executant: Prakash Shetty",
    "Claimant: Divya Nair",
    "Survey Number: 102/1",
    "Village: Devanahalli",
    "District: Bengaluru Rural",
    "Plot Area: 2400 sq ft",
    "Consideration Amount: Rs. 18,50,000/-",
    "Stamp Duty: Rs. 18,500/-",
]


def make(out: str = "sample_rtc.png", skew: bool = False, noisy: bool = False, lines=LINES):
    height = max(1100, 140 + len(lines) * 62)
    img = Image.new("RGB", (1600, height), "white")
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


def make_sale_deed(out: str = "sample_sale_deed.png", skew: bool = False, noisy: bool = False):
    return make(out, skew=skew, noisy=noisy, lines=SALE_DEED_LINES)


def make_registration_agreement(out: str = "sample_reg_agreement.png", skew: bool = False, noisy: bool = False):
    return make(out, skew=skew, noisy=noisy, lines=REG_AGREEMENT_LINES)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if "--sale-deed" in sys.argv:
        target = args[0] if args else "sample_sale_deed.png"
        make_sale_deed(target, "--skew" in sys.argv, "--noisy" in sys.argv)
    elif "--agreement" in sys.argv:
        target = args[0] if args else "sample_reg_agreement.png"
        make_registration_agreement(target, "--skew" in sys.argv, "--noisy" in sys.argv)
    else:
        target = args[0] if args else "sample_rtc.png"
        make(target, "--skew" in sys.argv, "--noisy" in sys.argv)
    print("written", target)
