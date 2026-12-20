"""Small vector primitives for the overnight lab report. Coordinates start at top left."""
from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

W, H = 720, 960
INK = "#102D36"
TEXT = "#244451"
MUTED = "#496570"
FINE = "#CBDBDB"
PAPER = "#FAFBF7"
WHITE = "#FFFFFF"
MINT = "#B5EFCA"
JADE = "#007560"
BLUE = "#3658AF"
ORANGE = "#B74E24"
PALE = "#E6F2EA"
WARM = "#F7EBDD"
NAMES = ("Arithmetic and logic", "Conditionals", "Function bodies", "Slices and loops",
         "Option and Result", "Compiler repair", "Combinations")


def setup():
    fonts = Path("/usr/share/fonts/truetype/liberation")
    for key, filename in (("reg", "Sans-Regular"), ("bold", "Sans-Bold"),
                          ("mono", "Mono-Regular"), ("code", "Mono-Bold")):
        pdfmetrics.registerFont(TTFont(key, str(fonts / ("Liberation"+filename+".ttf"))))


def percent(s):
    return 100*s["passed"]/s["n"]


def ratio(s):
    return f"{s['passed']}/{s['n']}"


def clock(seconds):
    minutes = int(seconds+30)//60
    return f"{minutes//60}h {minutes%60:02d}m" if minutes >= 60 else f"{minutes} min"


class Book:
    def __init__(self, path, preview=False, pages=7, *, run_date):
        self.run_date = run_date
        setup()
        self.c = Canvas(str(path), pagesize=(W, H), pageCompression=1)
        self.c.setTitle("Rust overnight | Training report")
        self.c.setAuthor("tnsr local experiments")
        self.p = 0
        self.pages = pages
        self.preview = preview

    def rect(self, x, y, w, h, col):
        self.c.setFillColor(HexColor(col))
        self.c.rect(x, H-y-h, w, h, fill=1, stroke=0)

    def dot(self, x, y, r, col):
        self.c.setFillColor(HexColor(col))
        self.c.circle(x, H-y, r, fill=1, stroke=0)

    def line(self, x, y, end, bottom, col=FINE, width=1):
        self.c.setStrokeColor(HexColor(col))
        self.c.setLineWidth(width)
        self.c.line(x, H-y, end, H-bottom)

    def text(self, x, y, val, size=13, color=INK, face="reg", right=False, limit=None):
        txt = str(val)
        if limit:
            while pdfmetrics.stringWidth(txt, face, size) > limit and size > 8:
                size -= .25
        w = pdfmetrics.stringWidth(txt, face, size)
        if x-w < -1 and right or x+w > W+1 and not right or limit and w > limit+.5:
            raise ValueError(f"overflow on page {self.p} at {x}, {y}: {txt}")
        self.c.setFillColor(HexColor(color))
        self.c.setFont(face, size)
        draw = self.c.drawRightString if right else self.c.drawString
        draw(x, H-y, txt)

    def para(self, x, y, value, width=618, size=14, leading=20, color=TEXT, face="reg", max_lines=6):
        lines = simpleSplit(value, face, size, width)
        if len(lines) > max_lines:
            raise ValueError(f"page {self.p} overflow ({len(lines)} lines) at {y}: {value}")
        for line in lines:
            self.text(x, y, line, size, color, face)
            y += leading
        return y

    def label(self, x, y, value, col=JADE):
        self.text(x, y, value.upper(), 10.5, col, "code")

    def page(self, title, headline, dark=False):
        if self.p:
            self.c.showPage()
        self.p += 1
        self.c.bookmarkPage(str(self.p))
        self.c.addOutlineEntry(title, str(self.p))
        self.rect(0, 0, W, H, PAPER)
        if dark:
            self.rect(0, 0, W, 360, INK)
        color = MINT if dark else JADE
        self.rect(50, 35, 8, 16, color)
        self.text(66, 49, "tnsr", 18, WHITE if dark else INK, "bold")
        self.label(126, 48, "Rust    /    " + title, color)
        self.text(670, 48, f"RUST     /     {self.run_date}", 10, color, "code", True)
        self.line(50, 67, 670, 67, MUTED if dark else FINE)
        self.text(50, 119, headline, 35, WHITE if dark else INK, "bold", limit=620)
        self.line(50, 902, 670, 902)
        self.text(50, 926, "DESIGN PROOF" if self.preview else "LOCAL TRAINING     /     RUST ONLY     /     GREEDY PASS@1",
                  10, MUTED, "mono")
        self.text(670, 926, f"{self.p:02d}     /     {self.pages:02d}", 10, INK, "code", True)

    def note(self, y, label, value, height=92, warn=False):
        col = ORANGE if warn else JADE
        self.rect(50, y, 620, height, WARM if warn else PALE)
        self.rect(50, y, 3, height, col)
        self.label(66, y+23, label, col)
        self.para(66, y+46, value, 580, 13.5, 18, max_lines=int((height-38)//18))

    def header(self, y, labels):
        for x, val in labels:
            self.text(x, y, val.upper(), 10.5, MUTED, "code", x != 50)
        self.line(50, y+10, 670, y+10)

    def plot(self, y, title, lines, xmax, high, ticks, ylabel, height=145, log=False):
        import math
        self.label(50, y, title)
        left, right, top, bottom = 104, 650, y+27, y+27+height
        sx = lambda x: left + (right-left)*x/xmax
        def sy(v):
            frac = (math.log10(max(1e-5, v))+5)/6 if log else v/high
            return bottom-height*min(1, max(0, frac))
        for t in ticks:
            self.text(91, sy(t)+3, f"{t:g}"+ylabel, 10, MUTED, "mono", True)
            self.line(left, sy(t), right, sy(t))
        for i in range(4):
            x = xmax*i/3
            self.text(sx(x)+6, bottom+17, f"{x:g}m", 10, MUTED, "mono", True)
        for color, points in lines:
            prev = None
            for x, value in points:
                coord = (sx(x), sy(value))
                if prev is not None:
                    self.line(*prev, *coord, color, 2)
                self.dot(*coord, 3.5, color)
                prev = coord
