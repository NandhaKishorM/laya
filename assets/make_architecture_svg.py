"""Draw assets/laya-architecture.svg: how the original laya model decides, as a looping animation.

    python assets/make_architecture_svg.py

The token row is the real `build_sequence` layout for the department question (subword pieces joined
into words), and every probability is what the released `convaiinnovations/laya` checkpoint returns
for this message (laya 0.6, 2026-12-22). Plain SVG with CSS keyframes: no script, no web fonts, so
GitHub renders it as an image.
"""
import os

W, H, T = 1280, 620, 14.0  # canvas and loop length in seconds
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "laya-architecture.svg")

SANS = "-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif"
MONO = "ui-monospace,SFMono-Regular,Menlo,Consolas,monospace"
BG0, BG1 = "#0b1020", "#131b30"
CARD, EDGE = "#151d33", "#27324f"
INK, MUTED = "#e6ecf7", "#8d9ab8"
BLUE, BLUE_HI = "#2a78d6", "#5aa2ff"
VIOLET, GREEN, AMBER = "#a78bfa", "#34d399", "#f5b454"

MESSAGE = ["We were billed twice for March.", "Refund it today or we cancel."]
# (kind, text): kind is special | question | mask | option | state
TOKENS = (
    [("special", "[CLS]"), ("question", "choice"), ("question", "question:")]
    + [("question", w) for w in "Which department should handle this?".split()]
    + [("special", "[SEP]")]
    + [("mask", "[MASK]"), ("option", "billing:"), ("option", "invoices,"), ("option", "refunds")]
    + [("mask", "[MASK]"), ("option", "technical:"), ("option", "bugs,"), ("option", "outages")]
    + [("mask", "[MASK]"), ("option", "sales:"), ("option", "new"), ("option", "plans,"), ("option", "upgrades")]
    + [("special", "[SEP]")]
    + [("state", w) for w in " ".join(MESSAGE).split()]
    + [("special", "[SEP]")]
)
# from convaiinnovations/laya on this message, one call with the three questions (act 1.00 on each)
RESULTS = [
    ("department", "billing", BLUE_HI, [("billing", 0.9931), ("technical", 0.0043), ("sales", 0.0025)]),
    ("urgency", "today", VIOLET, [("can wait", 0.0021), ("this week", 0.0051), ("today", 0.8248), ("right now", 0.1679)]),
    ("refund", "yes", GREEN, [("no", 0.0853), ("yes", 0.9147)]),
]
INPUT_TOKENS = 149

css, body, n_kf = [], [], [0]


def pct(s: float) -> str:
    return "%.2f%%" % (100.0 * max(0.0, min(T, s)) / T)


def kf(frames) -> str:
    """A keyframes rule from [(seconds, 'css')]; returns its name."""
    n_kf[0] += 1
    name = "k%d" % n_kf[0]
    css.append("@keyframes %s{%s}" % (name, "".join("%s{%s}" % (pct(t), v) for t, v in frames)))
    return name


def appear(t: float, fade: float = 0.35, off: float = 13.2) -> str:
    name = kf([(0, "opacity:0"), (t, "opacity:0"), (t + fade, "opacity:1"), (off, "opacity:1"),
               (off + 0.5, "opacity:0"), (T, "opacity:0")])
    return "animation:%s %.1fs linear infinite" % (name, T)


def glow(t: float, hold: float = 0.5, base: float = 0.0) -> str:
    """Brighten at `t`, settle to a lit level, go dark at the end of the loop."""
    name = kf([(0, "opacity:%g" % base), (t, "opacity:%g" % base), (t + 0.2, "opacity:1"), (t + hold, "opacity:.55"),
               (13.2, "opacity:.55"), (13.7, "opacity:%g" % base), (T, "opacity:%g" % base)])
    return "animation:%s %.1fs linear infinite" % (name, T)


def grow(t: float, dur: float = 0.7) -> str:
    name = kf([(0, "transform:scaleX(0)"), (t, "transform:scaleX(0)"), (t + dur, "transform:scaleX(1)"),
               (13.2, "transform:scaleX(1)"), (13.7, "transform:scaleX(0)"), (T, "transform:scaleX(0)")])
    return "transform-box:fill-box;transform-origin:0 50%%;animation:%s %.1fs ease-out infinite" % (name, T)


def draw(t: float, dur: float = 0.6) -> str:
    name = kf([(0, "stroke-dashoffset:1"), (t, "stroke-dashoffset:1"), (t + dur, "stroke-dashoffset:0"),
               (13.2, "stroke-dashoffset:0"), (13.7, "stroke-dashoffset:1"), (T, "stroke-dashoffset:1")])
    return "stroke-dasharray:1;animation:%s %.1fs ease-in-out infinite" % (name, T)


def travel(t: float, dx: float, dy: float = 0.0, dur: float = 0.7) -> str:
    name = kf([(0, "transform:translate(0,0);opacity:0"), (t, "transform:translate(0,0);opacity:0"),
               (t + 0.08, "opacity:1"), (t + dur - 0.08, "opacity:1"),
               (t + dur, "transform:translate(%gpx,%gpx);opacity:0" % (dx, dy)),
               (T, "transform:translate(%gpx,%gpx);opacity:0" % (dx, dy))])
    return "animation:%s %.1fs ease-in-out infinite" % (name, T)


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def text(x, y, s, size=13, fill=INK, weight=400, anchor="start", font=SANS, style="", spacing=None):
    sp = ' letter-spacing="%s"' % spacing if spacing else ""
    st = ' style="%s"' % style if style else ""
    body.append('<text x="%g" y="%g" font-family="%s" font-size="%g" font-weight="%d" fill="%s" text-anchor="%s"%s%s>%s</text>'
                % (x, y, font, size, weight, fill, anchor, sp, st, esc(s)))


def rect(x, y, w, h, fill, stroke="none", r=10, style="", opacity=None, sw=1):
    op = ' opacity="%g"' % opacity if opacity is not None else ""
    st = ' style="%s"' % style if style else ""
    body.append('<rect x="%g" y="%g" width="%g" height="%g" rx="%g" fill="%s" stroke="%s" stroke-width="%g"%s%s/>'
                % (x, y, w, h, r, fill, stroke, sw, op, st))


def card(x, y, w, h, label=None):
    rect(x, y, w, h, CARD, EDGE, r=12)
    if label:
        text(x + 16, y + 22, label, size=11, fill=MUTED, weight=600, spacing="1.2")


def arrow(x1, y, x2, t):
    body.append('<path d="M%g %gH%g" stroke="%s" stroke-width="2" fill="none"/>' % (x1, y, x2 - 6, EDGE))
    body.append('<path d="M%g %gl-7 -5v10z" fill="%s"/>' % (x2, y, EDGE))
    body.append('<circle cx="%g" cy="%g" r="4" fill="%s" style="%s"/>' % (x1, y, BLUE_HI, travel(t, x2 - x1 - 6)))


# -- header -----------------------------------------------------------------------------------------
text(40, 50, "How laya decides", size=26, weight=700)
text(40, 78, "Each question, its options and the message go in as one sequence. A bidirectional encoder reads it once, "
             "and every option is scored where it sits.", size=14, fill=MUTED)
rect(1004, 30, 236, 28, "#16233f", BLUE, r=14)
text(1122, 49, "one forward pass · 0 tokens generated", size=12, fill=BLUE_HI, weight=600, anchor="middle")

# -- column A: the inputs ---------------------------------------------------------------------------
card(40, 100, 280, 96, "MESSAGE")
for i, line in enumerate(MESSAGE):
    body.append('<g style="%s">' % appear(0.2 + 0.15 * i))
    text(56, 150 + 22 * i, line, size=15)
    body.append("</g>")
card(40, 212, 280, 212, "QUESTIONS")
QROWS = [("choice", BLUE_HI, "department", "billing · technical · sales"),
         ("score", VIOLET, "urgency", "can wait · this week · today · right now"),
         ("noul", GREEN, "refund", "Does the customer ask for a refund?")]
for i, (kind, col, name, sub) in enumerate(QROWS):
    y = 262 + 60 * i
    body.append('<g style="%s">' % appear(0.8 + 0.3 * i))
    w = 12 + 7.2 * len(kind)
    rect(56, y - 15, w, 20, "none", col, r=10)
    text(56 + w / 2, y - 1, kind, size=11, fill=col, weight=600, anchor="middle", font=MONO)
    text(56 + w + 10, y, name, size=15, weight=600)
    text(56, y + 22, sub, size=12.5, fill=MUTED)
    body.append("</g>")

arrow(322, 262, 348, 1.7)

# -- column B: one sequence per question ------------------------------------------------------------
for k in (2, 1):  # the other two questions' sequences, stacked behind: one batch
    body.append('<g style="%s">' % appear(4.4 + 0.15 * (2 - k)))
    rect(350 + 7 * k, 100 + 7 * k, 300, 324, CARD, EDGE, r=12, opacity=0.55)
    body.append("</g>")
card(350, 100, 300, 324, "SEQUENCE PER QUESTION")
body.append('<g style="%s">' % appear(4.6))
text(634, 122, "×3, batched", size=11, fill=BLUE_HI, weight=600, anchor="end")
body.append("</g>")

KIND = {  # fill, stroke, ink
    "special": ("#1d2742", "#3a4766", MUTED),
    "question": ("#1a2340", "#33405f", INK),
    "mask": (BLUE, BLUE_HI, "#ffffff"),
    "option": ("#14284a", "#2f5a96", "#cfe2ff"),
    "state": ("#2a2416", "#6b5526", "#f6deb0"),
}
CW, PAD, CH, GAP, LINE = 7.0, 5.0, 18, 4, 24
x0, x1, y = 366, 636, 136
x = x0
masks = []
for i, (kind, word) in enumerate(TOKENS):
    w = 2 * PAD + CW * len(word)
    if x + w > x1:
        x, y = x0, y + LINE
    fill, stroke, ink = KIND[kind]
    t = 2.0 + 0.062 * i
    body.append('<g style="%s">' % appear(t, fade=0.18))
    rect(x, y, w, CH, fill, stroke, r=4)
    text(x + w / 2, y + 13, word, size=11.5, fill=ink, anchor="middle", font=MONO,
         weight=700 if kind == "mask" else 400)
    body.append("</g>")
    if kind == "mask":
        masks.append((x, y, w))
    x += w + GAP
for mx, my, mw in masks:  # the markers light up again when the scorer reads them
    rect(mx - 3, my - 3, mw + 6, CH + 6, "none", BLUE_HI, r=6, sw=2, style=glow(8.2, base=0.0))
legend_y = 392
for i, (kind, label) in enumerate([("question", "question"), ("mask", "[MASK] + option"), ("state", "message")]):
    fill, stroke, _ = KIND[kind]
    lx = 366 + [0, 86, 214][i]
    rect(lx, legend_y - 10, 12, 12, fill, stroke, r=3)
    text(lx + 18, legend_y, label, size=11.5, fill=MUTED)
text(366, 412, "Real token layout, subword pieces joined.", size=10.5, fill="#66738f")

arrow(652, 205, 678, 4.9)

# -- column C: encoder, type embedding, decision head -------------------------------------------------
card(680, 100, 250, 210)
text(696, 124, "ModernBERT-large encoder", size=15, weight=700)
text(696, 143, "bidirectional · 28 layers · fine-tuned", size=12, fill=MUTED)
for i in range(6):  # six drawn layers stand for 28
    ly = 240 - 17 * i
    rect(700, ly, 210, 11, "#1c2847", "#2b3a5e", r=4)
    rect(700, ly, 210, 11, BLUE, "none", r=4, style=glow(5.0 + 0.28 * i, base=0.0))
dots = [712 + 26 * j for j in range(8)]
for j, dx in enumerate(dots):
    body.append('<circle cx="%g" cy="288" r="4" fill="#3a4766"/>' % dx)
    body.append('<circle cx="%g" cy="288" r="4" fill="%s" style="%s"/>' % (dx, BLUE_HI, glow(4.9 + 0.04 * j, base=0.0)))
# attention in both directions: every arc starts at one end and draws toward the other
for n, (a, b) in enumerate([(0, 5), (7, 2), (1, 6), (6, 0), (3, 7), (4, 1), (2, 4), (5, 3)]):
    xa, xb = dots[a], dots[b]
    h = 10 + 4.2 * abs(b - a)
    body.append('<path d="M%g 284 Q%g %g %g 284" pathLength="1" fill="none" stroke="%s" stroke-width="1.4" '
                'stroke-opacity=".8" style="%s"/>' % (xa, (xa + xb) / 2, 284 - 2 * h, xb, VIOLET if n % 2 else BLUE_HI,
                                                     draw(5.1 + 0.2 * n, 0.7)))
text(805, 304, "every token attends to every other", size=10.5, fill="#66738f", anchor="middle")

rect(680, 318, 250, 22, "#16233f", "#2b3a5e", r=11)
rect(680, 318, 250, 22, "none", BLUE_HI, r=11, sw=1.5, style=glow(6.9, base=0.0))
text(805, 333, "+ type embedding (choice / score / noul)", size=11, fill="#cfe2ff", anchor="middle")

card(680, 348, 250, 76)
text(696, 370, "Decision head", size=15, weight=700)
text(696, 388, "2 layers, trained from scratch", size=12, fill=MUTED)
for i in range(2):
    ly = 410 - 12 * i
    rect(700, ly - 4, 210, 8, "#1c2847", "#2b3a5e", r=3)
    rect(700, ly - 4, 210, 8, VIOLET, "none", r=3, style=glow(7.4 + 0.3 * i, base=0.0))

arrow(932, 386, 958, 8.0)

# -- column D: scored at each [MASK] ----------------------------------------------------------------
card(960, 100, 280, 324, "SCORED AT EACH [MASK]")
y = 148
BAR_X, BAR_W = 1046, 128
for qi, (name, answer, col, rows) in enumerate(RESULTS):
    t0 = 8.4 + 0.65 * qi
    text(976, y, name, size=13.5, weight=700)
    body.append('<g style="%s">' % appear(t0 + 0.55))
    text(1224, y, "→ " + answer, size=13.5, fill=col, weight=700, anchor="end")
    body.append("</g>")
    y += 18
    best = max(p for _, p in rows)
    for label, p in rows:
        text(976, y + 4, label, size=11.5, fill=INK if p == best else MUTED)
        rect(BAR_X, y - 5, BAR_W, 10, "#1c2847", "none", r=3)
        if p * BAR_W >= 1:
            rect(BAR_X, y - 5, BAR_W * p, 10, col, "none", r=3, opacity=1 if p == best else 0.55, style=grow(t0, 0.6))
        else:
            rect(BAR_X, y - 5, 1.5, 10, col, "none", r=1, opacity=0.55, style=grow(t0, 0.6))
        body.append('<g style="%s">' % appear(t0 + 0.4))
        text(1224, y + 4, "%.3f" % p, size=11.5, fill=INK if p == best else MUTED, anchor="end", font=MONO)
        body.append("</g>")
        y += 17
    y += 22
text(976, 410, "logits → ÷ temperature → softmax over options", size=10.5, fill="#66738f")

# -- bottom row -------------------------------------------------------------------------------------
card(40, 440, 610, 128, "WHY ONE PASS IS ENOUGH")
for i, line in enumerate([
        "Each option is scored at its own [MASK], so a new schema needs no retraining.",
        "All questions in a call share one batched forward pass: %d tokens in, 0 out." % INPUT_TOKENS,
        "Trained with RLCD: proper scoring rules reward honest probabilities.",
]):
    body.append('<circle cx="62" cy="%g" r="3" fill="%s"/>' % (481 + 26 * i, BLUE_HI))
    text(74, 486 + 26 * i, line, size=13)

card(680, 440, 560, 128, "ACT HEAD")
text(696, 486, "[CLS] + top-1, margin, entropy, option count  →  act or escalate", size=12.5, fill=INK)
GX, GW, GY = 700, 380, 512
rect(GX, GY, GW, 10, "#1c2847", "none", r=5)
rect(GX + GW * 0.5, GY, GW * 0.5, 10, GREEN, "none", r=5, opacity=0.22)
rect(GX, GY, GW * 0.5, 10, AMBER, "none", r=5, opacity=0.22)
body.append('<path d="M%g %gv18" stroke="%s" stroke-width="1.5" stroke-dasharray="3 3"/>' % (GX + GW * 0.5, GY - 4, MUTED))
text(GX + GW * 0.25, GY + 28, "escalate", size=11, fill=AMBER, anchor="middle")
text(GX + GW * 0.75, GY + 28, "act", size=11, fill=GREEN, anchor="middle")
text(GX + GW * 0.5, GY + 28, "0.5", size=10.5, fill=MUTED, anchor="middle", font=MONO)
needle = kf([(0, "transform:translateX(0px)"), (10.2, "transform:translateX(0px)"),
             (11.0, "transform:translateX(%gpx)" % GW), (13.2, "transform:translateX(%gpx)" % GW),
             (13.7, "transform:translateX(0px)"), (T, "transform:translateX(0px)")])
body.append('<g style="animation:%s %.1fs ease-out infinite">' % (needle, T))
body.append('<circle cx="%g" cy="%g" r="8" fill="#ffffff" stroke="%s" stroke-width="3"/>' % (GX, GY + 5, GREEN))
body.append("</g>")
body.append('<g style="%s">' % appear(11.0))
text(1224, GY + 10, "1.00 on all three", size=13, fill=GREEN, weight=700, anchor="end")
text(1224, GY + 28, "→ decide", size=12, fill=GREEN, anchor="end")
body.append("</g>")
text(696, 556, "Under 0.5 it escalates instead: “I should not decide.”", size=12, fill=MUTED)

text(W / 2, 600, "convaiinnovations/laya: ModernBERT-large + decision head, 421M parameters. "
                 "Probabilities are the released checkpoint's on this message.", size=11.5, fill="#66738f",
     anchor="middle")

svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" '
       'aria-label="How laya decides: each question, its options and the message form one sequence; a bidirectional '
       'ModernBERT encoder and a two-layer decision head read it once; each option is scored at its own mask token and '
       'softmaxed into calibrated probabilities; an act head decides or escalates.">\n'
       '<title>How laya decides</title>\n'
       '<defs><linearGradient id="bg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="{BG0}"/>'
       '<stop offset="1" stop-color="{BG1}"/></linearGradient></defs>\n'
       '<style>{css}</style>\n'
       '<rect width="{W}" height="{H}" rx="18" fill="url(#bg)"/>\n{body}\n</svg>\n').format(
    W=W, H=H, BG0=BG0, BG1=BG1, css="".join(css), body="\n".join(body))
with open(OUT, "w", encoding="utf-8") as f:
    f.write(svg)
print("wrote %s (%d bytes, %d keyframes)" % (OUT, len(svg), n_kf[0]))
