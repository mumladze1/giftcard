#!/usr/bin/env python3
"""Paints the lily picture from the reference photo.

Hot-pink stargazer lilies with crimson spots and yellow throats, a peach lily,
white fuzzy petal edges, stamens with orange anthers, a yellow-green bud, green
stems with leaves, a hatched dark background and a soft glow.

Requirements:  pip install numpy pillow
Run:           python lily_art.py                       -> lily_art.png (1000 px wide)
               python lily_art.py --width 1600 --seed 4 --out lilies_big.png
"""
import argparse
import math
import random

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

REF_W, REF_H = 285.0, 472.0   # layout units, matching the proportions of the reference photo

PALETTES = {
    'hot': dict(stops=[0.0, 0.18, 0.5, 0.8, 1.0],
                cols=['#3d0012', '#8c0a2e', '#e0154f', '#ff2a6b', '#ff6f96'],
                throat='#ffb62e', spot='#4f0015', streak=0.28),
    'peach': dict(stops=[0.0, 0.2, 0.55, 1.0],
                  cols=['#6a2a0e', '#d9662e', '#ffa54d', '#ffd9a0'],
                  throat='#ffe36a', spot='#7a2a10', streak=0.22),
    'bud': dict(stops=[0.0, 0.35, 0.75, 1.0],
                cols=['#2f5a1a', '#6fa038', '#c4e35e', '#f4ffb4'],
                throat='#3f7a22', spot='#2f5a1a', streak=0.08),
}

# Flowers: centre (x, y), radius, rotation of the first petal, vertical squash, palette.
# Listed back to front.
FLOWERS = [
    dict(c=(160, 250), r=44, a=1.0, sy=0.90, pal='hot'),
    dict(c=(118, 150), r=60, a=-0.35, sy=0.86, pal='hot'),
    dict(c=(74, 302), r=70, a=0.75, sy=0.80, pal='hot'),
    dict(c=(204, 206), r=80, a=0.20, sy=0.92, pal='hot'),
    dict(c=(166, 372), r=52, a=-0.15, sy=0.90, pal='peach'),
]

# Stems run from the bottom edge to a flower centre. Leaves: (position along stem, side, length).
STEMS = [
    dict(p0=(100, 472), p1=(92, 400), p2=(74, 302), leaves=[(.55, -1, 44)]),
    dict(p0=(118, 472), p1=(142, 410), p2=(166, 372), leaves=[(.5, 1, 38)]),
    dict(p0=(128, 472), p1=(152, 330), p2=(204, 206), leaves=[(.6, 1, 40), (.35, -1, 30)]),
    dict(p0=(132, 330), p1=(126, 250), p2=(118, 150), leaves=[(.45, -1, 36)]),
    dict(p0=(150, 320), p1=(178, 220), p2=(196, 122), leaves=[]),
]

BUD = dict(base=(196, 122), a=-1.25, L=34, Wd=11)


def hex2rgb(h):
    h = h.lstrip('#')
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], np.float32) / 255.0


def bez(p0, p1, p2, t):
    u = 1 - t
    return (u * u * p0[0] + 2 * u * t * p1[0] + t * t * p2[0],
            u * u * p0[1] + 2 * u * t * p1[1] + t * t * p2[1])


def half_width(t, wd):
    """Half-width of a petal at position t (0 at the base and the tip, widest in the middle)."""
    s = np.sin(np.pi * np.clip(t, 1e-3, 1.0) ** 0.75)
    return wd * np.maximum(s, 0.0) ** 0.9   # clamp: float32 rounding can make sin(pi) slightly negative


def composite(img, layer):
    """Alpha-composite a PIL RGBA layer onto the float RGB canvas."""
    arr = np.asarray(layer, dtype=np.float32) / 255.0
    a = arr[..., 3:4]
    img[:] = img * (1 - a) + arr[..., :3] * a


def ellipse_pts(x, y, rx, ry, ang, n=14):
    pts = []
    for i in range(n):
        q = 2 * math.pi * i / n
        ex, ey = rx * math.cos(q), ry * math.sin(q)
        pts.append((x + ex * math.cos(ang) - ey * math.sin(ang),
                    y + ex * math.sin(ang) + ey * math.cos(ang)))
    return pts


def shape_points(x, y, ang, L, Wd, curl=0.0, sy=1.0, n=24):
    """Outline of a petal-like shape, returned as a closed polygon in image coordinates."""
    ca, sa = math.cos(ang), math.sin(ang)

    def P(t, side):
        v = side * float(half_width(t, Wd)) + curl * L * t * t
        u = t * L
        return (x + u * ca - v * sa, y + (u * sa + v * ca) * sy)

    right = [P(i / n, 1.0) for i in range(n + 1)]
    left = [P(i / n, -1.0) for i in range(n, -1, -1)]
    return right + left


def paint_petal(img, g, pal_name, spots, rng):
    """Shade one tepal (or the bud) with an analytic mask, so its edges are anti-aliased."""
    H, W = img.shape[:2]
    pal = PALETTES[pal_name]
    cx, cy, a, L, Wd, curl, sy = (g[k] for k in ('cx', 'cy', 'a', 'L', 'Wd', 'curl', 'sy'))
    r = L + 6
    x0, x1 = max(0, int(cx - r)), min(W, int(cx + r) + 2)
    y0, y1 = max(0, int(cy - r * sy) - 2), min(H, int(cy + r * sy) + 3)
    if x1 <= x0 or y1 <= y0:
        return
    ys, xs = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    ca, sa = math.cos(a), math.sin(a)
    dx, dy = xs - cx, (ys - cy) / sy
    u = dx * ca + dy * sa          # along the petal
    v = -dx * sa + dy * ca         # across the petal
    t = np.clip(u / L, 0, 1)
    vv = v - curl * L * t * t      # bend the midline so the tip curls back
    half = half_width(t, Wd) + 1e-3
    f = 0.9
    alpha = (np.clip((half - np.abs(vv)) / f + .5, 0, 1)
             * np.clip(u / f + .5, 0, 1) * np.clip((L - u) / f + .5, 0, 1))
    if alpha.max() <= 0:
        return

    cols = np.array([hex2rgb(c) for c in pal['cols']])
    col = np.stack([np.interp(t, pal['stops'], cols[:, k]) for k in range(3)], -1)
    ed = np.clip(np.abs(vv) / half, 0, 1)
    col *= (1 - 0.22 * ed ** 2)[..., None]                       # darker towards the edges
    streak = np.exp(-(vv / (0.10 * half + 0.6)) ** 2) * ((t > .15) & (t < .95)) * pal['streak']
    col *= (1 - streak)[..., None]                               # central stripe
    thr = np.clip(1 - t / 0.30, 0, 1) * np.exp(-(vv / (0.55 * half + 0.6)) ** 2) * 0.9
    col = col * (1 - thr[..., None]) + hex2rgb(pal['throat']) * thr[..., None]   # throat colour
    edge = np.exp(-((half - np.abs(vv)) / 1.4) ** 2) * 0.35
    col = col * (1 - edge[..., None]) + np.array([1.0, 0.8, 0.84], np.float32) * edge[..., None]
    spot_rgb = hex2rgb(pal['spot'])
    for st, sv, sr in spots:
        su = st * L
        svv = sv * float(half_width(st, Wd))
        d = np.sqrt((u - su) ** 2 + (vv - svv) ** 2)
        m = (np.clip((sr - d) / 0.8 + .5, 0, 1) * 0.85)[..., None]
        col = col * (1 - m) + spot_rgb * m
    A = alpha[..., None]
    img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1 - A) + col * A


def fuzz(img, geos, rng, S):
    """White hair-like fibres that leave the petal edges, the fuzzy look from the photo."""
    H, W = img.shape[:2]
    layer = Image.new('RGBA', (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    for g in geos:
        ca, sa = math.cos(g['a']), math.sin(g['a'])
        for _ in range(g['fibers']):
            t = rng.uniform(0.03, 0.98) ** 0.85
            side = 1.0 if rng.random() < .5 else -1.0
            u = t * g['L']
            v = side * float(half_width(t, g['Wd'])) + g['curl'] * g['L'] * t * t
            x = g['cx'] + u * ca - v * sa
            y = g['cy'] + (u * sa + v * ca) * g['sy']
            du, dv = rng.uniform(.05, .5), side * rng.uniform(.5, 1.0)
            wx = du * ca - dv * sa
            wy = (du * sa + dv * ca) * g['sy']
            m = math.hypot(wx, wy) + 1e-6
            ln = rng.uniform(4, 13) * S * .55
            d.line([(x, y), (x + wx / m * ln, y + wy / m * ln)],
                   fill=(255, 238, 244, int(rng.uniform(110, 220))), width=1)
    composite(img, layer.filter(ImageFilter.GaussianBlur(0.35)))


def stamens(img, cx, cy, a, R, sy, rng, S):
    """Yellow filaments with orange anthers, a pale pistil and a green centre."""
    H, W = img.shape[:2]
    layer = Image.new('RGBA', (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    for k in range(6):
        th = a + math.pi / 6 + k * math.pi / 3
        ln = R * rng.uniform(.66, .78)
        ex, ey = cx + math.cos(th) * ln, cy + math.sin(th) * ln * sy
        mx, my = cx + math.cos(th) * ln * .55, cy + math.sin(th) * ln * .55 * sy
        d.line([(cx, cy), (mx, my), (ex, ey)], fill=(255, 214, 40, 255), width=max(1, int(S * .8)))
        d.polygon(ellipse_pts(ex, ey, S * 2.3, S * 1.4, th), fill=(255, 140, 30, 255))
    th = a - math.pi / 2 + .25
    px, py = cx + math.cos(th) * R * .72, cy + math.sin(th) * R * .72 * sy
    d.line([(cx, cy), (px, py)], fill=(214, 242, 170, 255), width=max(1, int(S * .9)))
    d.ellipse([px - S * 1.1, py - S * 1.1, px + S * 1.1, py + S * 1.1], fill=(230, 255, 190, 255))
    d.ellipse([cx - S * 1.4, cy - S * 1.4, cx + S * 1.4, cy + S * 1.4], fill=(160, 200, 80, 255))
    composite(img, layer)


def draw_flower(img, fl, rng, S):
    cx, cy = fl['c'][0] * S, fl['c'][1] * S
    R = fl['r'] * S
    geos = {}
    for k in range(6):
        outer = k % 2 == 1
        geos[k] = dict(cx=cx, cy=cy, a=fl['a'] + k * math.pi / 3 + rng.uniform(-.04, .04),
                       L=R * (.92 if outer else 1.0) * rng.uniform(.96, 1.04),
                       Wd=R * (.34 if outer else .44),
                       curl=(.22 if outer else rng.uniform(-.12, .14)),
                       sy=fl['sy'], fibers=70)
    order = [geos[k] for k in (1, 3, 5, 0, 2, 4)]          # outer tepals first, inner on top
    for g in order:
        spots = [(rng.uniform(.15, .85), rng.uniform(-.6, .6), rng.uniform(.8, 2.2) * S * .6)
                 for _ in range(9)]
        paint_petal(img, g, fl['pal'], spots, rng)
    fuzz(img, order, rng, S)
    stamens(img, cx, cy, fl['a'], R, fl['sy'], rng, S)


def draw_bud(img, rng, S):
    bx, by = BUD['base'][0] * S, BUD['base'][1] * S
    g = dict(cx=bx, cy=by, a=BUD['a'], L=BUD['L'] * S, Wd=BUD['Wd'] * S, curl=.05, sy=1.0)
    paint_petal(img, g, 'bud', [], rng)
    fuzz(img, [dict(g, fibers=90)], rng, S)


def draw_stems(img, rng, S):
    H, W = img.shape[:2]
    layer = Image.new('RGBA', (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    for st in STEMS:
        pts = [(x * S, y * S) for x, y in (bez(st['p0'], st['p1'], st['p2'], i / 40) for i in range(41))]
        d.line(pts, fill=(12, 40, 22, 255), width=max(2, int(S * 2.6)), joint='curve')
        d.line(pts, fill=(44, 122, 60, 255), width=max(1, int(S * 1.7)), joint='curve')
        d.line(pts, fill=(130, 200, 120, 150), width=max(1, int(S * .5)), joint='curve')
        for i in range(1, len(pts) - 1, 2):                  # fine hairs along the stem
            (x, y), (x2, y2) = pts[i - 1], pts[i + 1]
            nx, ny = -(y2 - y), x2 - x
            m = math.hypot(nx, ny) + 1e-6
            side = 1 if rng.random() < .5 else -1
            ln = rng.uniform(2, 5) * S * .5
            d.line([pts[i], (pts[i][0] + side * nx / m * ln, pts[i][1] + side * ny / m * ln)],
                   fill=(235, 245, 235, 110), width=1)
        for t, side, ln in st['leaves']:
            bx, by = bez(st['p0'], st['p1'], st['p2'], t)
            ang = -math.pi / 2 + side * .75
            d.polygon(shape_points(bx * S, by * S, ang, ln * S, ln * S * .16), fill=(40, 120, 58, 255))
            mid = [(bx * S + math.cos(ang) * q * ln * S, by * S + math.sin(ang) * q * ln * S)
                   for q in (0, .3, .6, .85)]
            d.line(mid, fill=(150, 210, 130, 220), width=max(1, int(S * .5)))
    composite(img, layer)


def hatch(img, rng, S):
    """Dense diagonal hatching behind the bouquet, fading toward its edge."""
    H, W = img.shape[:2]
    layer = Image.new('RGBA', (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    cx, cy, rx, ry = 122 * S, 232 * S, 105 * S, 150 * S
    for _ in range(2600):
        th = rng.uniform(0, 2 * math.pi)
        rr = math.sqrt(rng.random())
        x = cx + rx * rr * math.cos(th)
        y = cy + ry * rr * math.sin(th)
        ang = math.radians(-62 + rng.uniform(-6, 6))
        ln = rng.uniform(12, 34) * S * .55
        a = int(255 * (1 - rr ** 1.6) * rng.uniform(.25, .7))
        d.line([(x, y), (x + math.cos(ang) * ln, y + math.sin(ang) * ln)], fill=(205, 205, 215, a), width=1)
    composite(img, layer.filter(ImageFilter.GaussianBlur(0.3)))


def main():
    ap = argparse.ArgumentParser(description='Paint the lily picture to a PNG.')
    ap.add_argument('--out', default='lily_art.png')
    ap.add_argument('--width', type=int, default=1000, help='output width in pixels')
    ap.add_argument('--seed', type=int, default=7, help='change for a different arrangement of fibres')
    args = ap.parse_args()

    rng = random.Random(args.seed)
    W = args.width
    S = W / REF_W
    H = int(round(REF_H * S))
    img = np.zeros((H, W, 3), np.float32)
    img[:] = hex2rgb('#060304')

    hatch(img, rng, S)
    draw_stems(img, rng, S)
    for fl in FLOWERS:
        draw_flower(img, fl, rng, S)
    draw_bud(img, rng, S)

    # soft bloom on the brightest areas, then a gentle vignette
    bright = np.clip(img - 0.45, 0, 1)
    glow = np.asarray(Image.fromarray((bright * 255).astype(np.uint8))
                      .filter(ImageFilter.GaussianBlur(max(3, W / 110))), np.float32) / 255.0
    img = img + glow * 0.4
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    dist = np.sqrt(((xx - W / 2) / (W * .62)) ** 2 + ((yy - H * .5) / (H * .62)) ** 2)
    img *= (1 - np.clip(dist - .7, 0, 1) * .55)[..., None]
    img = np.clip(img, 0, 1)

    Image.fromarray((img * 255).astype(np.uint8)).save(args.out)
    print(f'saved {args.out} ({W}x{H})')


if __name__ == '__main__':
    main()
