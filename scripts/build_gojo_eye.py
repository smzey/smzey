#!/usr/bin/env python3
"""Gojo Satoru Six Eyes ASCII blinking banner. Needs numpy + Pillow and macOS Menlo.
usage: build_gojo_eye.py out.svg [--static-stage 0..4]"""
import sys
import argparse
import numpy as np
from xml.sax.saxutils import escape
from PIL import Image, ImageDraw, ImageFont, ImageFilter

W, H, FS, CW, CH = 840, 320, 8, 8 * 0.60205, 8
COLS, ROWS = int(W / CW), H // CH
SX, SY = 5, 8  # sub-samples per cell
CX0 = (W - COLS * CW) / 2
BASE = 6.4
xs = CX0 + (np.arange(COLS * SX) + 0.5) * CW / SX
ys = (np.arange(ROWS * SY) + 0.5) * CH / SY
X, Y = np.meshgrid(xs, ys)


# ---------- sub-pixel glyph matching (tuned for macOS Menlo) ----------
def glyphs():
    k = 16
    f = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", FS * k)
    out = {}
    for c in " .'`,:;-_~=+/\\|()<>^\"!ilrvxcozsLJTYVXUOCQ0ZmwqpdbkhaeunNMWB8&%$#@*17":
        im = Image.new("L", (round(CW * k), CH * k))
        ImageDraw.Draw(im).text((0, BASE * k), c, font=f, fill=255, anchor="ls")
        im = im.filter(ImageFilter.GaussianBlur(k * 0.55)).resize((SX, SY), Image.BOX)
        out[c] = np.asarray(im, float) / 255
    return out


G = glyphs()
CHARS = list(G)
GM = np.array([G[c].ravel() for c in CHARS])
GM /= np.percentile(GM.sum(1), 97) / (SX * SY)
TONE = GM.mean(1)


def match(img, shape=1.0, tone=1.6):
    t = img.reshape(ROWS, SY, COLS, SX).transpose(0, 2, 1, 3).reshape(ROWS, COLS, -1)
    d = ((t[:, :, None, :] - GM[None, None]) ** 2).mean(-1) * shape + tone * (
        t.mean(-1)[:, :, None] - TONE
    ) ** 2
    ix = d.argmin(-1)
    ix[t.mean(-1) < 0.035] = 0
    return np.array(CHARS)[ix], t.mean(-1)


# ---------- anatomy helpers ----------
ss = lambda a, b, v: (lambda t: t * t * (3 - 2 * t))(np.clip((v - a) / (b - a), 0, 1))


def spline(pts):
    p = np.array(pts, float)
    x, y = p.T
    h = np.diff(x)
    s = np.diff(y) / h
    m = np.zeros(len(x))
    m[1:-1] = (s[:-1] * h[1:] + s[1:] * h[:-1]) / (h[:-1] + h[1:])
    m[0] = 1.5 * s[0] - 0.5 * m[1]
    m[-1] = 1.5 * s[-1] - 0.5 * m[-2]

    def f(v):
        v = np.asarray(v, float)
        i = np.clip(np.searchsorted(x, v) - 1, 0, len(x) - 2)
        t = (v - x[i]) / h[i]
        return (
            (2 * t**3 - 3 * t * t + 1) * y[i]
            + (t**3 - 2 * t * t + t) * h[i] * m[i]
            + (-2 * t**3 + 3 * t * t) * y[i + 1]
            + (t**3 - t * t) * h[i] * m[i + 1]
        )

    return f


# Gojo Satoru eye: calm, sharp JJK manga almond contour (balanced slant, wide open gaze)
XI, XO = 190, 646
up = spline([(190, 206), (236, 168), (308, 122), (402, 102), (496, 102), (576, 122), (646, 158)])
lo = spline([(190, 206), (248, 224), (332, 246), (424, 254), (516, 242), (590, 206), (646, 158)])
shut = spline([(190, 206), (248, 222), (332, 236), (424, 240), (516, 228), (590, 198), (646, 164)])


def lids(t):
    u = lambda x: up(x) * (1 - t) + shut(x) * t
    l = lambda x: lo(x) * (1 - t * 0.9) + shut(x) * t * 0.9
    return u, l


def stroke(pts, w0, w1, wm=None, n=64):
    """Tapered quadratic stroke -> coverage mask."""
    a, b, c = [np.array(p, float) for p in pts]
    img = np.zeros_like(X)
    for t in np.linspace(0, 1, n):
        p = (1 - t) ** 2 * a + 2 * t * (1 - t) * b + t * t * c
        r = (
            (w0 * (1 - t) + w1 * t)
            if wm is None
            else (w0 * (1 - t) ** 2 + 2 * wm * t * (1 - t) + w1 * t * t)
        )
        img = np.maximum(img, np.clip(r + 0.5 - np.hypot(X - p[0], Y - p[1]), 0, 1))
    return img


def band(f, th, x0, x1, above=True):
    y = f(X)
    w = th(X)
    top, bot = (y - w, y) if above else (y, y + w)
    return (
        np.clip(Y - top + 0.5, 0, 1)
        * np.clip(bot - Y + 0.5, 0, 1)
        * (X >= x0)
        * (X <= x1)
        * np.clip(w, 0, 1)
    )


def lash(t):
    u, l = lids(t)
    hv = np.zeros_like(X)

    # Thick iconic Gojo snow-white upper eyelash band
    th = lambda x: 5.0 + 11.5 * ss(202, 520, x) * (1 - 0.30 * ss(585, 650, x))
    hv = np.maximum(hv, band(u, th, XI - 1, XO + 1))

    # Elegant upturned snow-white eyelashes sweeping along the arch & outer corner
    yo = float(u(XO))
    lift = 1 - t
    hv = np.maximum(
        hv, stroke([(620, float(u(620)) - 6), (670, yo - 4 + 9 * t), (718, yo - 44 * lift + 18 * t)], 7.2, 0.4)
    )
    for x0, dx, dy, w in [
        (606, 66, -54, 5.2),
        (572, 52, -52, 4.8),
        (534, 38, -46, 4.2),
        (492, 24, -38, 3.6),
        (448, 12, -30, 3.1),
        (402, 2, -23, 2.6),
        (354, -8, -18, 2.2),
        (308, -16, -15, 1.9),
    ]:
        y0 = float(u(x0)) - 8
        e = dy * (1 - 1.12 * t)
        hv = np.maximum(hv, stroke([(x0 - 5, y0), (x0 + dx * 0.38, y0 + e * 0.30), (x0 + dx, y0 + e)], w, 0.3))

    if t == 1:
        # Serene closed snow-white lashes resting gracefully downward
        for x0, dx, dy, w in [
            (296, -10, 15, 2.0),
            (342, -5, 19, 2.4),
            (390, 2, 22, 2.8),
            (438, 10, 24, 3.1),
            (486, 18, 25, 3.4),
            (534, 28, 25, 3.6),
            (578, 38, 22, 3.7),
            (612, 46, 16, 3.5),
        ]:
            y0 = float(u(x0)) - 1
            hv = np.maximum(hv, stroke([(x0, y0), (x0 + dx * 0.3, y0 + dy * 0.72), (x0 + dx, y0 + dy)], w, 0.3))

    # Crisp delicate lower rim + subtle outer white lower lash ticks
    th2 = lambda x: 2.2 + 1.3 * ss(330, 560, x)
    lw = band(l, th2, 206, XO, False) * (1 if t < 1 else 0)
    if t < 0.8:
        for x0, dx, dy in [(506, 9, 13), (542, 14, 14), (576, 19, 12)]:
            y0 = float(l(x0)) + 1
            lw = np.maximum(lw, stroke([(x0, y0), (x0 + dx * 0.35, y0 + dy * 0.7), (x0 + dx, y0 + dy)], 2.0, 0.3))

    # Clean inner tear-duct line
    duct = stroke([(208, 198 + 6 * t), (194, 206), (176, 218)], 2.2, 0.45)

    # Double-eyelid crease: relaxes gently as lid lowers
    cr = lambda x: up(x) * (1 - 0.22 * t) + shut(x) * 0.22 * t - (25 - 7 * t) + 8 * ss(560, 650, x)
    fold = band(cr, lambda x: 1.0 + 1.9 * ss(265, 400, x) * (1 - ss(525, 645, x)), 258, 646) * (1 - 0.35 * t)

    # Soft cast shadow from upper lid on eyeball sclera
    d = Y - u(X)
    inside = (Y > u(X) + 1) & (Y < l(X) - 1) & (X > XI + 10) & (X < XO - 6)
    sh = (
        0.30 * np.exp(-np.clip(d, 0, None) / 11) * inside
        + 0.14 * ss(565, 636, X) * inside
        + 0.12 * ss(255, 208, X) * inside
    )
    return hv, lw, duct, fold, sh


def brow():
    """Sleek, unbroken silver-white Gojo eyebrow (no notch)."""
    f = spline([(204, 102), (298, 60), (420, 38), (542, 34), (642, 50), (706, 78)])
    img = np.zeros_like(X)
    rng = np.random.default_rng(7)
    for x in np.arange(208, 692, 5.2):
        s = (x - 208) / 484
        w = 11.5 * np.sin(np.pi * min(1, 0.20 + s * 0.80)) ** 0.78 + 1.6
        y = float(f(x))
        sl = float(f(x + 4) - f(x - 4)) / 8
        L = 20 + rng.uniform(-2.5, 3.5)
        img = np.maximum(
            img,
            stroke(
                [(x, y + w * 0.48), (x + L * 0.45, y - w * 0.12 + sl * L * 0.3), (x + L, y - w * 0.42 + sl * L)],
                2.5,
                0.45,
                n=24,
            )
            * (0.78 + 0.22 * rng.random()),
        )
    return img


# ---------- Six Eyes crystalline iris & round pupil ----------
IX, IY, IR = 424, 174, 73
R = np.hypot(X - IX, Y - IY)
TH = np.arctan2(Y - IY, X - IX)


def iris():
    r = R / IR
    disk = np.clip((IR - R) / 1.5 + 0.5, 0, 1)
    # Fine crystalline ice facets radiating outward (Six Eyes signature sky-crystal look)
    rays1 = 0.5 + 0.5 * np.cos(TH * 18 + 0.22 * np.sin(r * 6))
    rays2 = 0.5 + 0.5 * np.sin(TH * 36 + 2.8 * np.sin(TH * 6) + r * 8)
    hexring = 0.5 + 0.5 * np.cos(TH * 6 + 0.5)

    v = 0.30 + 0.34 * rays1 * ss(0.98, 0.45, r) + 0.14 * rays2
    # Luminous crystalline ring around pupil
    v += 0.44 * np.exp(-((r - 0.38) / 0.08) ** 2)
    # Subtle mid-iris depth ring for glass-like refraction
    v -= 0.24 * np.exp(-((r - 0.72) / 0.06) ** 2)
    # Crisp dark-sky limbal ring framing the Six Eyes
    v += 0.42 * ss(0.86, 0.95, r)
    # Subtle hexagonal sky-crystal glint in the mid ring
    v += 0.09 * hexring * np.exp(-((r - 0.55) / 0.16) ** 2)
    # Upper-lid cast shadow across the top edge of the iris
    v *= 1 - 0.46 * ss(IY - 22, IY - 70, Y)
    # Iconic bright translucent sky-blue lower crescent
    v += 0.28 * ss(-0.05, 0.85, (Y - IY) / IR) * ss(0.98, 0.35, r)
    return np.clip(v, 0.06, 1.06) * disk, r


def round_pupil(rad):
    return np.clip((rad - R) * 0.55 + 0.5, 0, 1)


# ---------- SVG builders ----------
def cell(a):
    return a.reshape(ROWS, SY, COLS, SX).mean((1, 3))


def rows(ch, cl, default):
    out = []
    for r in range(ROWS):
        ln = "".join(ch[r])
        if not ln.strip():
            continue
        a = len(ln) - len(ln.lstrip())
        b = len(ln.rstrip())
        s = ""
        c = a
        while c < b:
            k = cl[r][c]
            e = c + 1
            while e < b and (cl[r][e] == k or ln[e] == " "):
                e += 1
            seg = ln[c:e]
            tail = ""
            if e < b:
                tail = seg[len(seg.rstrip()) :]
                seg = seg.rstrip()
            s += (escape(seg) if k == default else f'<tspan class="{k}">{escape(seg)}</tspan>') + tail
            c = e
        out.append(f'<text x="{CX0 + a * CW:.1f}" y="{r * CH + BASE:.1f}">{s}</text>')
    return "\n".join(out)


def region(mask):
    """Cell-aligned path so no glyph is ever sliced."""
    d = ""
    for r in range(ROWS):
        c = 0
        while c < COLS:
            if mask[r, c]:
                e = c
                while e < COLS and mask[r, e]:
                    e += 1
                d += f"M{CX0 + c * CW:.1f} {r * CH}h{(e - c) * CW:.1f}v{CH}h-{(e - c) * CW:.1f}z"
                c = e
            else:
                c += 1
    return d


STAGES = [0, 0.32, 0.62, 0.86, 1.0]


def frame(t):
    hv, lw, du, fo, sh = lash(t)
    img = np.maximum.reduce([hv, lw * 0.82, du * 0.65, fo * 0.58, sh])
    ch, v = match(img)
    a, b, c, d, e = [cell(q) for q in (hv, lw, du, fo, sh)]
    cl = np.full((ROWS, COLS), "m", object)
    cl[(e > 0.02) & (a < 0.1) & (b < 0.1)] = "d"
    cl[c > 0.08] = "m"
    cl[b > 0.09] = "l"   # bright crisp lower rim & lower lash ticks
    cl[a > 0.06] = "l"   # snow-white lash outer edge
    cl[a > 0.24] = "w"   # signature Gojo pure white upper eyelashes!

    # Opening cells where the iris layer shows cleanly
    u, l = lids(t)
    cx = CX0 + (np.arange(COLS) + 0.5) * CW
    cy = (np.arange(ROWS) + 0.5) * CH
    QX, QY = np.meshgrid(cx, cy)
    op = (QY > u(QX) + 2) & (QY < l(QX) - 2) & (QX > XI) & (QX < XO) & (t < 1)
    soft = op & (np.hypot(QX - IX, QY - IY) < IR + 16) & (a < 0.12) & (b < 0.12)
    ch[soft] = " "

    # Smooth lid-shaped cover: hides iris AND stacked bloom outside the eye opening
    if t == 1:
        # Fully cover the entire canvas so zero blue glow/iris ever leaks on closed frame
        mask_d = f"M0 0H{W}V{H}H0z"
    else:
        x0, x1, y0, y1 = 0, W, 0, H
        q = np.arange(float(XI), float(XO) + 1.0, 12.0)
        if q[-1] < XO:
            q = np.append(q, float(XO))
        P = lambda f, o, vals: "L".join(f"{px:.0f} {float(f(px)) + o:.1f}" for px in vals)
        # Upper mask above upper lid, lower mask below lower lid, side masks outside corners
        mask_d = (
            f"M{P(u, 0, q)}V{y0}H{q[0]:.0f}z"
            f"M{P(l, 1, q)}V{y1}H{q[0]:.0f}z"
            f"M{x0} {y0}H{XI}V{y1}H{x0}z"
            f"M{XO} {y0}H{x1}V{y1}H{XO}z"
        )
    return f'<path class="k" d="{mask_d}"/>\n' + rows(ch, cl, "w")


def build_svg(static_stage=None):
    iv, r = iris()
    ich, v = match(iv, tone=2.2)
    rc = cell(r)

    # Strict Six Eyes ice-blue palette (dark limbal ring -> vibrant cyan -> bright ice -> white-ice)
    icl = np.full((ROWS, COLS), "b2", object)
    icl[(rc >= 0.87) | (v < 0.38)] = "b1"
    icl[v > 0.64] = "b3"
    icl[(v > 0.86) & (rc < 0.68)] = "b4"

    # Crystalline 3-phase rotating shimmer across radial facets
    thc = cell(np.cos(TH)), cell(np.sin(TH))
    ang = np.arctan2(thc[1], thc[0])
    sec = np.floor((ang + np.pi) / (2 * np.pi) * 18).astype(int) % 18 % 3
    sh = ""
    if static_stage is None:
        for k in range(3):
            m = (sec == k) & (rc < 0.90) & (rc > 0.34) & (v > 0.44)
            q = np.where(m, ich, " ")
            sh += f'<g class="z z{k} b4">\n{rows(q, np.full((ROWS, COLS), "x", object), "x")}\n</g>\n'

    def bloom(ws, rad):
        # Zero filters, zero gradients: stacked translucent strokes breathing behind the iris
        n = max(12, int(2 * np.pi * rad / 9))
        pts = [(IX + rad * np.cos(a), IY + rad * np.sin(a)) for a in np.linspace(0, 2 * np.pi, n, False)]
        d = "M" + "L".join(f"{x:.0f} {y:.0f}" for x, y in pts) + "z"
        return "".join(f'<path d="{d}" stroke-width="{w}" stroke-opacity="{o:.3f}"/>' for w, o in ws)

    def pup(rad):
        s = round_pupil(rad)
        m = cell(s) > 0.5
        # Deep clean obsidian round pupil (no leftover vertical slit bars)
        rim = m & (cell(R) > rad - 4.2)
        q = np.where(rim, ":", " ")
        return f'<path class="k" d="{region(m)}"/>\n<g class="p">{rows(q, np.full((ROWS, COLS), "x", object), "x")}</g>'

    def spark(cx, cy, rx, ry):
        s = np.clip((1 - ((X - cx) / rx) ** 2 - ((Y - cy) / ry) ** 2) * 5, 0, 1)
        ch, vv = match(s)
        m = vv > 0.3
        return f'<path class="k" d="{region(m)}"/>\n' + rows(
            np.where(m, ch, " "), np.full((ROWS, COLS), "x", object), "x"
        )

    T = 8.0
    ev = []
    # Relaxed blink at 3.0s, quick double blink at 6.3s and 6.86s
    for s0, dt in [
        (3.0, (0.05, 0.05, 0.05, 0.12, 0.07, 0.08, 0.10)),
        (6.3, (0.04, 0.04, 0.04, 0.08, 0.05, 0.06, 0.07)),
        (6.86, (0.04, 0.04, 0.04, 0.08, 0.06, 0.07, 0.09)),
    ]:
        t = s0
        for st, d in zip((1, 2, 3, 4, 3, 2, 1), dt):
            ev.append((t, st))
            t += d
        ev.append((t, 0))

    css = ""
    for k in range(5):
        css += f"@keyframes f{k}{{0%{{opacity:{int(k == 0)}}}"
        on = k == 0
        for t, st in ev:
            if (st == k) != on:
                on = not on
                css += f"{t / T * 100:.3f}%{{opacity:{int(on)}}}"
        css += f"100%{{opacity:{int(k == 0)}}}}}\n"
    css += "\n".join(f".f{k}{{opacity:{int(k == 0)};animation:f{k} {T}s steps(1,end) infinite}}" for k in range(5))
    p = lambda s: f"{s / T * 100:.2f}%"
    g = CW

    if static_stage is not None:
        frames_markup = f'<g class="w">\n{frame(STAGES[static_stage])}\n</g>\n'
        anim_css = ""
    else:
        frames_markup = "".join(f'<g class="f{k} w">\n{frame(t)}\n</g>\n' for k, t in enumerate(STAGES))
        anim_css = f"""
.h1{{animation:br 4s ease-in-out infinite}}.h2{{stroke:#bae6fd;animation:br 4s ease-in-out -.5s infinite}}
@keyframes br{{0%,100%{{opacity:.38}}50%{{opacity:1}}}}
.z{{opacity:0;animation:z 2.4s ease-in-out infinite}}.z1{{animation-delay:-1.6s}}.z2{{animation-delay:-.8s}}
@keyframes z{{0%,60%,100%{{opacity:0}}30%{{opacity:.85}}}}
.g{{animation:g {T}s steps(1,end) infinite}}
@keyframes g{{0%{{transform:none}}{p(1.2)}{{transform:translateX(-{g:.2f}px)}}{p(1.24)}{{transform:translateX(-{3 * g:.2f}px)}}{p(2.3)}{{transform:translateX(-{g:.2f}px)}}{p(2.34)}{{transform:none}}{p(4.5)}{{transform:translateX({2 * g:.2f}px)}}{p(4.54)}{{transform:translateX({4 * g:.2f}px)}}{p(5.7)}{{transform:translateX({2 * g:.2f}px)}}{p(5.74)}{{transform:none}}}}
.n{{animation:n {T}s steps(1,end) infinite}}.o{{opacity:0;animation:o {T}s steps(1,end) infinite}}
@keyframes n{{0%{{opacity:1}}{p(3.15)}{{opacity:0}}{p(3.95)}{{opacity:1}}}}
@keyframes o{{0%{{opacity:0}}{p(3.15)}{{opacity:1}}{p(3.95)}{{opacity:0}}}}
.b{{animation:b {T}s steps(1,end) infinite}}
@keyframes b{{0%{{transform:none}}{p(3.05)}{{transform:translateY(2px)}}{p(3.45)}{{transform:none}}{p(4.5)}{{transform:translateY(-2px)}}{p(5.74)}{{transform:none}}{p(6.34)}{{transform:translateY(2px)}}{p(7.2)}{{transform:none}}}}
{css}
@media (prefers-reduced-motion:reduce){{*{{animation:none!important}}}}"""

    bc, bv = match(brow() * 0.98)
    # Bright silver-white Gojo eyebrow (no dim gray muddiness)
    bcl = np.where(bv > 0.36, "w", "l").astype(object)

    if static_stage == 4:
        # Static closed frame sanity: omit iris/bloom/sparks cleanly too (and mask already hides them)
        iris_markup = ""
    else:
        iris_markup = f"""<g class="g">
<g class="h h1">
{bloom([(6 * k, 0.036 - 0.0013 * k) for k in range(1, 15)], IR)}
</g>
<g class="h h2">
{bloom([(5 * k, 0.030) for k in range(1, 7)], IR * 0.40)}
</g>
<g class="b2">
{rows(ich, icl, "b2")}
</g>
{sh}<g class="n">{pup(18.0)}</g>
<g class="o">{pup(23.0)}</g>
</g>
<g class="w">{spark(393, 145, 16, 14)}
{spark(456, 211, 8, 7)}</g>"""

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="smzey — Gojo Six Eyes ASCII">
<style>
text{{font:{FS}px Menlo,'DejaVu Sans Mono','Courier New',monospace;white-space:pre}}
.k{{fill:#0d1117}}.d{{fill:#30363d}}.m{{fill:#6e7681}}.l{{fill:#c9d1d9}}.w{{fill:#f0f6fc}}
.b1{{fill:#0284c7}}.b2{{fill:#38bdf8}}.b3{{fill:#7dd3fc}}.b4{{fill:#e0f2fe}}.p{{fill:#082f49}}
.h{{fill:none;stroke:#38bdf8;stroke-linejoin:round}}{anim_css}
</style>
<rect x=".5" y=".5" width="{W - 1}" height="{H - 1}" rx="10" fill="#0d1117" stroke="#21262d"/>
{iris_markup}
{frames_markup}<g class="b">
<g class="w">{rows(bc, bcl, "w")}</g>
</g>
</svg>
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--static-stage", type=int, choices=range(5), default=None)
    args = ap.parse_args()
    svg = build_svg(static_stage=args.static_stage)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(svg)
    print(f"Wrote {args.out} ({len(svg.encode('utf-8')):,} bytes)")


if __name__ == "__main__":
    main()
