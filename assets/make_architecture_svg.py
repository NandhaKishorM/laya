"""Draw assets/laya-architecture.svg: how the original laya model decides, as a short looping animation.

    python assets/make_architecture_svg.py

One example, left to right. Each option keeps its own colour and its own row from the input to the
answer, so the eye can follow it: the question and its options and the message become one sequence
with a [M] marker before each option, the encoder reads it all at once, the decision head refines it,
each marker gets a score, and the act head answers or escalates. The probabilities are what the
released `convaiinnovations/laya` checkpoint returns for this message (laya 0.6, 2026-12-22). Plain SVG
with CSS keyframes: no script, no web fonts, so GitHub shows it as an image.
"""
import os

W, H, T = 1240, 500, 11.0  # canvas and loop length in seconds
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "laya-architecture.svg")

SANS = "-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif"
BG0, BG1 = "#0b1020", "#131b30"
CARD, EDGE = "#151d33", "#2a3654"
INK, MUTED, FAINT = "#e8edf7", "#93a0bd", "#5f6b88"
GREY, AMBER, GREEN = "#7d8aa8", "#f5b454", "#34d399"

MESSAGE = ["We were billed twice for March.", "Refund it today or we cancel."]
QUESTION = "Which department?"
# option, colour, probability from convaiinnovations/laya on MESSAGE (act probability 1.00)
OPTIONS = [("billing", "#5aa2ff", 0.9931), ("technical", "#b197fc", 0.0043), ("sales", "#2dd4bf", 0.0025)]
ROW_Q, ROWS_OPT, ROW_MSG = 150, [212, 262, 312], 374  # one row per sequence part
ROWS = [ROW_Q] + ROWS_OPT + [ROW_MSG]

css, body, n = [], [], [0]


def pct(s):
    return "%.2f%%" % (100.0 * max(0.0, min(T, s)) / T)


def kf(frames):
    n[0] += 1
    name = "k%d" % n[0]
    css.append("@keyframes %s{%s}" % (name, "".join("%s{%s}" % (pct(t), v) for t, v in frames)))
    return name


OFF = 9.6  # everything fades out here and the loop starts again


def anim(name, ease="ease-out"):
    return "animation:%s %.1fs %s infinite" % (name, T, ease)


def appear(t, dur=0.4, dx=0):
    a = "opacity:0;transform:translateX(%gpx)" % dx
    b = "opacity:1;transform:translateX(0px)"
    return anim(kf([(0, a), (t, a), (t + dur, b), (OFF, b), (OFF + 0.5, "opacity:0;transform:translateX(0px)"),
                    (T, "opacity:0;transform:translateX(0px)")]))


def lit(t, low=0.0, peak=1.0, rest=0.6):
    return anim(kf([(0, "opacity:%g" % low), (t, "opacity:%g" % low), (t + 0.25, "opacity:%g" % peak),
                    (t + 0.9, "opacity:%g" % rest), (OFF, "opacity:%g" % rest), (OFF + 0.5, "opacity:%g" % low),
                    (T, "opacity:%g" % low)]), "linear")


def draw(t, dur=0.8):
    return "stroke-dasharray:1;" + anim(kf([(0, "stroke-dashoffset:1"), (t, "stroke-dashoffset:1"),
                                             (t + dur, "stroke-dashoffset:0"), (OFF, "stroke-dashoffset:0"),
                                             (OFF + 0.5, "stroke-dashoffset:1"), (T, "stroke-dashoffset:1")]),
                                        "ease-in-out")


def grow(t, dur=0.8):
    return "transform-box:fill-box;transform-origin:0 50%;" + anim(kf([
        (0, "transform:scaleX(0)"), (t, "transform:scaleX(0)"), (t + dur, "transform:scaleX(1)"),
        (OFF, "transform:scaleX(1)"), (OFF + 0.5, "transform:scaleX(0)"), (T, "transform:scaleX(0)")]))


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def text(x, y, s, size=14, fill=INK, weight=400, anchor="start"):
    body.append('<text x="%g" y="%g" font-family="%s" font-size="%g" font-weight="%d" fill="%s" text-anchor="%s">%s</text>'
                % (x, y, SANS, size, weight, fill, anchor, esc(s)))


def rect(x, y, w, h, fill, stroke="none", r=10, sw=1.5, style="", opacity=None):
    o = ' opacity="%g"' % opacity if opacity is not None else ""
    st = ' style="%s"' % style if style else ""
    body.append('<rect x="%g" y="%g" width="%g" height="%g" rx="%g" fill="%s" stroke="%s" stroke-width="%g"%s%s/>'
                % (x, y, w, h, r, fill, stroke, sw, o, st))


def line(x1, y1, x2, y2, color, width=2, style="", opacity=1):
    body.append('<path d="M%g %gL%g %g" pathLength="1" stroke="%s" stroke-width="%g" stroke-opacity="%g" '
                'stroke-linecap="round" fill="none" style="%s"/>' % (x1, y1, x2, y2, color, width, opacity, style))


def group(style):
    body.append('<g style="%s">' % style)


def end():
    body.append("</g>")


def step(x, num, label):
    body.append('<circle cx="%g" cy="96" r="11" fill="none" stroke="%s" stroke-width="1.5"/>' % (x + 11, FAINT))
    text(x + 11, 101, str(num), size=12, fill=MUTED, weight=700, anchor="middle")
    text(x + 30, 101, label, size=13, fill=MUTED, weight=600)


row_color = [GREY] + [c for _, c, _ in OPTIONS] + [AMBER]

# -- title ------------------------------------------------------------------------------------------
text(40, 50, "How laya decides", size=26, weight=700)
text(1200, 50, "one forward pass · no text generated", size=14, fill=MUTED, anchor="end")

# -- 1. input ---------------------------------------------------------------------------------------
step(40, 1, "The input")
group(appear(0.2))
rect(40, 122, 250, 74, "#2a2416", "#6b5526", r=14)
for i, l in enumerate(MESSAGE):
    text(56, 152 + 22 * i, l, size=14, fill="#f6deb0")
end()
group(appear(0.6))
rect(40, 214, 250, 96, CARD, EDGE, r=14)
text(56, 244, QUESTION, size=16, weight=700)
x = 56
for name, col, _ in OPTIONS:
    w = 16 + 7.4 * len(name)
    rect(x, 262, w, 28, "none", col, r=14)
    text(x + w / 2, 281, name, size=13, fill=col, weight=600, anchor="middle")
    x += w + 8
end()
# the winning option lights up in the question at the end
w0 = 16 + 7.4 * len(OPTIONS[0][0])
rect(56, 262, w0, 28, OPTIONS[0][1], "none", r=14, style=lit(7.3, rest=0.28, peak=0.5))

# -- 2. one sequence ---------------------------------------------------------------------------------
SX, SW = 330, 176
step(SX, 2, "One sequence")
parts = [("Q", QUESTION, GREY)] + [("[M]", name, col) for name, col, _ in OPTIONS] + [("", "We were billed twice…", AMBER)]
for i, ((tag, label, col), y) in enumerate(zip(parts, ROWS)):
    group(appear(1.2 + 0.22 * i, dx=-24))
    rect(SX, y - 17, SW, 34, CARD, col, r=9, opacity=None)
    if tag == "[M]":
        rect(SX + 6, y - 11, 34, 22, col, "none", r=6)
        text(SX + 23, y + 5, "[M]", size=12, fill="#0b1020", weight=800, anchor="middle")
        text(SX + 50, y + 5, label, size=14, fill=col, weight=600)
    elif tag == "Q":
        text(SX + 14, y + 5, label, size=13.5, fill=INK)
    else:
        text(SX + 14, y + 5, label, size=13.5, fill=col)
    end()
text(SX + SW / 2, 418, "a [M] marker before each option", size=12, fill=FAINT, anchor="middle")

# -- 3. encoder ---------------------------------------------------------------------------------------
EX, EW = 556, 170
step(EX, 3, "Encoder")
rect(EX, 122, EW, 276, CARD, EDGE, r=14)
rect(EX, 122, EW, 276, "#1d3a6b", "none", r=14, style=lit(2.6, rest=0.35, peak=0.7))
for i, y in enumerate(ROWS):  # sequence -> encoder
    line(SX + SW, y, EX, y, row_color[i], 2, draw(2.4, 0.3), 0.9)
# every position reads every other, in both directions
k = 0
for i, ya in enumerate(ROWS):
    for j, yb in enumerate(ROWS):
        if i == j:
            continue
        a, b = (EX + 16, ya), (EX + EW - 16, yb)
        if k % 2:
            a, b = b, a
        line(a[0], a[1], b[0], b[1], row_color[i] if k % 2 == 0 else row_color[j], 1.1, draw(2.7 + 0.04 * k, 0.6), 0.45)
        k += 1
for y, col in zip(ROWS, row_color):
    for xx in (EX + 16, EX + EW - 16):
        body.append('<circle cx="%g" cy="%g" r="4.5" fill="%s"/>' % (xx, y, col))
text(EX + EW / 2, 418, "reads it all at once, both ways", size=12, fill=FAINT, anchor="middle")

# -- 4. decision head ---------------------------------------------------------------------------------
HX, HW = 760, 92
step(HX - 8, 4, "Head")
for i, y in enumerate(ROWS):
    line(EX + EW, y, HX, y, row_color[i], 2, draw(3.8, 0.3), 0.9)
rect(HX, 122, HW, 276, CARD, EDGE, r=14)
rect(HX, 122, HW, 276, "#3a2d6b", "none", r=14, style=lit(4.1, rest=0.35, peak=0.7))
for i in range(2):
    rect(HX + 14 + 36 * i, 140, 28, 240, "none", "#4b4f86", r=8, sw=1.2)
text(HX + HW / 2, 418, "2 small layers", size=12, fill=FAINT, anchor="middle")

# -- 5. one score per [M] -------------------------------------------------------------------------------
BX, BW = 882, 126
step(BX, 5, "Score each [M]")
for i, ((name, col, p), y) in enumerate(zip(OPTIONS, ROWS_OPT)):
    line(HX + HW, y, BX, y, col, 2, draw(4.9, 0.3), 0.9)
    rect(BX, y - 9, BW, 18, "#1c2847", "none", r=5)
    rect(BX, y - 9, max(3, BW * p), 18, col, "none", r=5, style=grow(5.2 + 0.15 * i, 0.9))
    group(appear(5.8 + 0.15 * i))
    text(BX + BW + 10, y + 5, "%.1f%%" % (100 * p), size=14,
         fill=col if i == 0 else MUTED, weight=700 if i == 0 else 400)
    end()

# -- 6. answer or escalate --------------------------------------------------------------------------------
AX = 1090
step(AX, 6, "Answer")
group(appear(7.0, dx=-16))
rect(AX, 190, 118, 44, "#14284a", OPTIONS[0][1], r=22, sw=2)
text(AX + 59, 218, "billing", size=17, fill=OPTIONS[0][1], weight=700, anchor="middle")
text(AX + 59, 262, "✓ sure enough", size=13, fill=GREEN, weight=600, anchor="middle")
end()
group(appear(7.6))
text(AX + 59, 300, "if unsure, it", size=12, fill=FAINT, anchor="middle")
text(AX + 59, 318, "escalates instead", size=12, fill=AMBER, anchor="middle")
end()

# -- bottom line ----------------------------------------------------------------------------------------
text(40, 466, "The encoder is ModernBERT-large; every question in a call goes through the same pass.", size=13,
     fill=MUTED)
text(1200, 466, "real output of convaiinnovations/laya", size=12, fill=FAINT, anchor="end")

svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" '
       'aria-label="How laya decides: the message and the question with its options become one sequence with a marker '
       'before each option; a ModernBERT encoder reads it all at once in both directions; a small decision head '
       'refines it; each marker gets a score (billing 99.3 percent); the answer is billing, or it escalates when '
       'unsure. One forward pass, no text generated.">\n<title>How laya decides</title>\n'
       '<defs><linearGradient id="bg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="{BG0}"/>'
       '<stop offset="1" stop-color="{BG1}"/></linearGradient></defs>\n<style>{css}</style>\n'
       '<rect width="{W}" height="{H}" rx="18" fill="url(#bg)"/>\n{body}\n</svg>\n').format(
    W=W, H=H, BG0=BG0, BG1=BG1, css="".join(css), body="\n".join(body))
with open(OUT, "w", encoding="utf-8") as f:
    f.write(svg)
print("wrote %s (%d bytes)" % (OUT, len(svg)))
