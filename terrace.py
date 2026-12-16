#!/usr/bin/env python3
"""
Terrace - the second dot-matrix scene of the screensaver (it takes turns with Lakeside).

We stand on the porch of an old stone house and look along it. The rough
fieldstone wall runs down the right side, with an old arched wooden door, a
small window with a flower box and a lantern under the eaves. The porch of
small, uneven flagstones runs away from us; a weathered plank railing with
potted plants runs along its left edge, and beyond it the valley drops away to
forests and drifting mist, with big snow-capped mountains behind. On the porch
stands a round tea table with two chairs, a pot of tea, two cups and biscuits.

The year turns as in Lakeside: summer, autumn, winter, spring.

  python terrace.py --video terrace_preview.mp4    a silent preview video
  python terrace.py --shot terrace.png --at 12     one picture
  python terrace.py --sheet seasons.png            the four seasons in one picture
  python terrace.py [--window]                     watch it live, with its song from music/terrace

It borrows the box renderer and the helpers from lakeside.py and changes nothing there.
"""
import argparse
import math
import os
import shutil
import subprocess
import sys

import numpy as np

import lakeside as L
from lakeside import (W, H, f32, XX, YY, smooth, col, mix, ramp, noise_table, vnoise, fbm,
                      box_blur, roll_smooth, wind, Season)

# ----------------------------------------------------------------------------
# the view: a perspective along the porch, measured in metres
# ----------------------------------------------------------------------------
HZ = 86.0                 # eye level (the horizon), in boxes from the top
VPX = 232.0               # straight ahead, where the porch lines meet
F = 130.0                 # boxes per metre at 1 m away
EYE = 1.55                # eye height above the porch floor
RAIL_X = -3.2             # the railing, along the left edge of the porch
WALL_X = 1.4              # the house wall, along the right
EAVE_X = 0.65             # the outer edge of the roof overhang
WALL_TOP = 3.0
ZEND = 9.0                # where the porch ends
SUN = (58.0, 16.0)        # over the valley, to the left
SUN_DX, SUN_DZ = 0.50, -0.35       # shadows fall to the right and towards us
TABLE_X, TABLE_Z, TABLE_R, TABLE_H = -1.0, 3.6, 0.45, 0.75
DOOR = (4.3, 5.1)         # the door, along the wall (m)
WINDOW = (6.2, 6.8)


def to_screen(X, Yh, z):
    k = F / np.asarray(z, f32)
    return VPX + np.asarray(X, f32) * k, HZ + (EYE - np.asarray(Yh, f32)) * k


def on_level(h):
    """Where each box's line of sight meets the level plane at height h: X, z, ok."""
    d = YY - HZ
    z = F * (EYE - h) / np.where(np.abs(d) < 1e-3, 1e-3, d)
    ok = (z > 0.05) & (z < 400)
    z = np.where(ok, z, 1.0)
    return ((XX - VPX) * z / F).astype(f32), z.astype(f32), ok


def on_side(X):
    """Where each box's line of sight meets the upright plane at X (along the porch): z, height, ok."""
    d = XX - VPX
    z = X * F / np.where(np.abs(d) < 1e-3, 1e-3, d)
    ok = (z > 0.05) & (z < 400)
    z = np.where(ok, z, 1.0)
    return z.astype(f32), (EYE - (YY - HZ) * z / F).astype(f32), ok


def on_front(z):
    """The upright plane across the view at distance z: X, height."""
    return ((XX - VPX) * z / F).astype(f32), (EYE - (YY - HZ) * z / F).astype(f32)


def hash2(a, b):
    v = np.sin(np.asarray(a, np.float64) * 12.9898 + np.asarray(b, np.float64) * 78.233) * 43758.5453
    return (v - np.floor(v)).astype(f32)


def seams(key):
    """One-box lines where a pattern of pieces changes from the box above or to the left."""
    e = np.zeros(key.shape, bool)
    e[1:] |= key[1:] != key[:-1]
    e[:, 1:] |= key[:, 1:] != key[:, :-1]
    return e


def down(m, n=1):
    out = np.zeros_like(m)
    out[n:] = m[:-n]
    return out


def voronoi(u, v, su, sv, seed):
    """Irregular stones: which stone each point lies in, and where in the stone."""
    cu, cv = np.floor(u / su), np.floor(v / sv)
    best = np.full(u.shape, 9.0, f32)
    second = np.full(u.shape, 9.0, f32)
    bid = np.zeros(u.shape, np.float64)
    bx = np.zeros(u.shape, f32)
    by = np.zeros(u.shape, f32)
    for du in (-1, 0, 1):
        for dv in (-1, 0, 1):
            cx, cy = cu + du, cv + dv
            px = (cx + 0.1 + 0.8 * hash2(cx, cy + seed)) * su
            py = (cy + 0.1 + 0.8 * hash2(cx + seed * 1.7, cy)) * sv
            ox, oy = (u - px) / su, (v - py) / sv
            d = ox * ox + oy * oy
            closer = d < best
            second = np.where(closer, best, np.minimum(second, d))
            best = np.where(closer, d, best)
            bid = np.where(closer, cx * 7919 + cy, bid)
            bx = np.where(closer, ox, bx)
            by = np.where(closer, oy, by)
    return bid, np.sqrt(best), np.sqrt(second), bx, by


def sprite(rows, pal):
    h, w = len(rows), max(len(r) for r in rows)
    rgb = np.zeros((h, w, 3), f32)
    on = np.zeros((h, w), bool)
    for j, r in enumerate(rows):
        for i, ch in enumerate(r):
            if ch in pal:
                rgb[j, i] = pal[ch]
                on[j, i] = True
    return rgb, on


def flip(spr):
    return spr[0][:, ::-1], spr[1][:, ::-1]


class Layer:
    """Things drawn box by box: their colour, where they are, how much snow they catch."""

    def __init__(self):
        self.rgb = np.zeros((H, W, 3), f32)
        self.on = np.zeros((H, W), bool)
        self.snow = np.zeros((H, W), f32)

    def put(self, m, c, s=0.0):
        m = np.broadcast_to(m, (H, W))
        self.rgb[m] = c if np.ndim(c) == 1 else c[m]
        self.on[m] = True
        self.snow[m] = s if np.ndim(s) == 0 else s[m]

    def paste(self, spr, x, y, s=0.0):
        rgb, on = spr
        ys, xs = np.nonzero(on)
        yy, xx = ys + int(y), xs + int(x)
        k = (xx >= 0) & (xx < W) & (yy >= 0) & (yy < H)
        self.rgb[yy[k], xx[k]] = rgb[ys[k], xs[k]]
        self.on[yy[k], xx[k]] = True
        self.snow[yy[k], xx[k]] = s

    def draw(self, img, light, snow):
        c = self.rgb * light
        if snow > 0:
            c = mix(c, col(.94, .96, 1.0), self.snow * snow * 0.9)
        return np.where(self.on[..., None], c, img)


class Bits:
    """Little things drifting through the air: leaves, snowflakes, petals."""
    FIELDS = ("x0", "y", "vx", "vy", "amp", "freq", "ph", "age", "land", "kind", "r", "g", "b")

    def __init__(self):
        for f in self.FIELDS:
            setattr(self, f, np.zeros(0, f32))

    def add(self, **kw):
        n = len(kw["x0"])
        for f in self.FIELDS:
            v = kw.get(f, np.zeros(n, f32))
            setattr(self, f, np.concatenate([getattr(self, f), np.asarray(v, f32)]))

    def keep(self, m):
        for f in self.FIELDS:
            setattr(self, f, getattr(self, f)[m])

    def x(self, t):
        return self.x0 + self.vx * self.age + self.amp * np.sin(self.freq * self.age + self.ph) + wind(t) * self.age * 1.2


# ----------------------------------------------------------------------------
# the tea things, box by box
# ----------------------------------------------------------------------------
TEAPOT = sprite([
    "....kk.....",
    "...LLLL....",
    ".hhLLLLL..s",
    "h.BBBBBB.s.",
    "h.BHBBBBbs.",
    ".hBHBBBBb..",
    "..BBBBBBb..",
    "...bbbbb...",
], {"k": col(.16, .34, .34), "L": col(.30, .58, .57), "h": col(.20, .44, .44), "s": col(.24, .50, .50),
    "B": col(.28, .60, .59), "H": col(.70, .92, .88), "b": col(.17, .40, .40)})
CUP = sprite([
    ".rttr.",
    ".cCCCh",
    ".cCCC.",
    "sSSSSs",
], {"r": col(.99, .82, .74), "t": col(.56, .30, .12), "C": col(.94, .58, .52), "c": col(.80, .44, .40),
    "h": col(.88, .52, .46), "S": col(.96, .96, .94), "s": col(.76, .76, .74)})
PLATE = sprite([
    "...cCc....",
    ".ccCcccCc.",
    "PPPPPPPPPP",
    ".pppppppp.",
], {"c": col(.88, .68, .40), "C": col(.56, .36, .18), "P": col(.96, .96, .94), "p": col(.76, .76, .74)})
LANTERN = sprite([
    "..d..",
    ".ddd.",
    "ddddd",
    "dLLLd",
    "dLGLd",
    "dLGLd",
    "dLLLd",
    "ddddd",
    "..d..",
], {"d": col(.20, .17, .15), "L": col(1.0, .84, .54), "G": col(1.0, .97, .84)})


# ----------------------------------------------------------------------------
# the scene
# ----------------------------------------------------------------------------
class Terrace:
    def __init__(self, seed=11, year=40.0):
        self.year = year
        rng = np.random.default_rng(seed)
        self.rng = rng
        self.N = [noise_table(128, rng) for _ in range(6)]
        self.T = [noise_table(16, rng) for _ in range(3)]      # small tables: fields that wrap round the width
        self.h1, self.h2, self.h3 = (rng.random((H, W)).astype(f32) for _ in range(3))
        self.tw_speed = (0.9 + 1.8 * self.h3).astype(f32)
        self.tw_phase = (self.h1 * 6.2832).astype(f32)
        self.swing_deg = 0.0                     # (the Lakeside player shows this)
        self.pile = np.full((H, W), 9.0, f32)    # snow that settles on top of things
        self.shadow = np.zeros((H, W), f32)
        self.back = Layer()                      # the railing and the pots
        self.front = Layer()                     # the table, the chairs, the tea
        self.house = Layer()

        self._sky()
        self._land()
        self._floor()
        self._house()
        self._railing()
        self._plants(rng)
        self._table()
        self._shadows()
        self._light()

        self.pile_c = mix(col(.84, .89, .98), col(.98, .99, 1.0), self.h1)
        self.vign = (1 - 0.15 * smooth(np.hypot((XX - W / 2) / W, (YY - H / 2) / H) * 1.7 - 0.25)).astype(f32)
        self.leaves, self.flakes, self.petals = Bits(), Bits(), Bits()

    # ------------------------------------------------------------------ sky
    def _sky(self):
        T = self.T
        g = smooth(YY / HZ * 1.05)
        self.SKY_s = mix(col(.56, .80, .86), col(.90, .97, .95), g)
        self.SKY_a = mix(col(.62, .80, .84), col(.97, .95, .86), g)
        self.SKY_w = mix(col(.68, .78, .86), col(.90, .93, .95), g)
        k = 16.0 / W                           # these fields wrap round, so they can drift for ever
        c = fbm(T[0], XX * k, YY / 6.0, 4)
        self.CLOUD = (smooth((c - 0.56) / 0.18) * (1 - smooth((YY - 16) / 22))).astype(f32)
        b = fbm(T[1], XX * k * 2, YY / 2.5, 3)
        self.BAND = (smooth((b - 0.45) / 0.3) * np.exp(-((YY - 60) / 6.0) ** 2)).astype(f32)
        m = fbm(T[2], XX * k * 1.5, YY / 2.0, 3)
        self.MIST = (smooth((m - 0.30) / 0.4) * (0.8 * np.exp(-((YY - 84) / 4.0) ** 2)
                                                 + 1.1 * np.exp(-((YY - 104) / 6.0) ** 2)) + 0.25 * smooth((YY - 100) / 30)).astype(f32)

        sea = fbm(T[0], XX * k * 2.5, YY / 3.0 + 7.0, 4)
        top = 103 + 4 * (fbm(T[1], XX * k * 1.2, XX * 0 + 3.0, 3) - 0.5)
        self.SEA = np.clip(smooth((YY - top) / 4.0) * (1 - smooth((YY - top - 12) / 8.0))
                           * smooth((sea - 0.48) / 0.16), 0, 1).astype(f32)
        self.SEA_lit = (0.88 + 0.16 * smooth((sea - 0.5) / 0.3)).astype(f32)

    # ------------------------------------------------------------------ mountains, valley and forests
    def _land(self):
        N = self.N
        xs = np.arange(W, dtype=f32)

        def ridge_of(peaks, jag, tab):
            lines = np.stack([py + np.where(xs < px, (px - xs) * sl, (xs - px) * sr) for px, py, sl, sr in peaks])
            r = -2.0 * np.log(np.sum(np.exp(-lines / 2.0), 0))           # a soft minimum: rounded saddles
            r = r + jag * (1 - np.abs(2 * fbm(tab, xs / 6.0, xs * 0 + 3.3, 3) - 1) - 0.5)
            r = r + 0.9 * (vnoise(tab, xs / 2.0, xs * 0 + 9.0) - 0.5)
            return r.astype(f32)

        def faces(peaks, tab, depth):
            """Which peak each box belongs to, its sunny left face, its ribs and gullies."""
            best = np.full((H, W), 1e9, f32)
            opx = np.zeros((H, W), f32)
            opy = np.zeros((H, W), f32)
            for px, py, sl, sr in peaks:
                a = np.abs(XX - px) / np.maximum(YY - py, 0.5) / (0.5 * (sl + sr))
                m = a < best
                best = np.where(m, a, best)
                opx = np.where(m, px, opx)
                opy = np.where(m, py, opy)
            wob = (fbm(tab, XX / 8.0, YY / 8.0, 2) - 0.5) * 0.7 * (YY - opy)
            side = XX - opx - wob
            lit = smooth(-side / 2.0 + 0.5)              # the sun is on the left
            sgn = np.where(side > 0, 1.0, -1.0)
            b = XX - opx - sgn * 0.45 * (YY - opy)
            rib = 1 - np.abs(2 * fbm(tab, b / 2.6 + 40.0, YY / 11.0, 3) - 1)
            deep = 0.5 * (YY - opy) / depth + 0.5 * (YY - 12) / 70.0
            return lit.astype(f32), rib.astype(f32), deep.astype(f32)

        haze_c = col(.86, .94, .94)

        # far range: high peaks, always with snow on top
        pA = [(96, 10, .80, .95), (156, 30, .92, .80), (36, 29, .66, .92), (214, 42, .7, .7), (-24, 46, .6, .8)]
        rA = ridge_of(pA, 6.0, N[1])
        lit, rib, deep = faces(pA, N[2], 60.0)
        light = (0.42 + 0.58 * lit) * (0.80 + 0.40 * rib * (0.4 + 0.6 * lit))
        rockA = ramp(np.clip(light, 0, 1.2) / 1.2, col(.26, .33, .48), col(.40, .46, .56), col(.56, .56, .57), col(.70, .67, .62))
        snowA = mix(col(.62, .72, .90), col(.99, 1.0, 1.0), np.clip(lit * 0.9 + 0.2 * rib, 0, 1) ** 1.3)
        hz = (0.07 + 0.26 * smooth((YY - 25) / 60))
        rockA, snowA = mix(rockA, haze_c, hz), mix(snowA, haze_c, hz * 0.8)
        orderA = deep - 0.42 + 0.36 * (rib - 0.5) + 0.10 * (fbm(N[3], XX / 5, YY / 5, 2) - 0.5)
        glintA = lit * (0.6 + 0.4 * rib)
        inA = YY >= rA[None, :]

        # middle range: rock above, forest below
        pB = [(70, 64, .72, .55), (14, 70, .48, .62), (138, 67, .58, .62), (204, 74, .5, .5)]
        rB = ridge_of(pB, 3.5, N[3])
        lit, rib, deep = faces(pB, N[4], 40.0)
        light = (0.45 + 0.55 * lit) * (0.82 + 0.36 * rib)
        rockB = ramp(np.clip(light, 0, 1.2) / 1.2, col(.26, .34, .40), col(.40, .48, .52), col(.58, .60, .60), col(.70, .70, .66))
        snowB = mix(col(.66, .76, .90), col(.97, .99, 1.0), np.clip(lit * 0.85 + 0.2 * rib, 0, 1))
        orderB = deep - 0.06 + 0.30 * (rib - 0.5) + 0.1 * (fbm(N[5], XX / 5, YY / 5, 2) - 0.5)
        treeB = deep > 0.62 + 0.25 * (fbm(N[0], XX / 9, YY / 4, 2) - 0.5)
        inB = YY >= rB[None, :]

        # foothills, and the near slope dropping away below the porch
        base = (99 + 5 * fbm(N[5], xs / 28.0, xs * 0 + 1.5, 3) - 6 * np.exp(-((xs - 60) / 40) ** 2)
                + 3 * np.exp(-((xs - 180) / 30) ** 2))
        cell = np.floor(xs / 4)
        u = xs / 4 - cell
        rC = (base - (1.5 + 3.0 * hash2(cell, 2.0)) * (1 - np.abs(u - 0.5) * 2)).astype(f32)
        inC = YY >= rC[None, :]
        baseD = 118 + 0.12 * (VPX - xs) + 4 * fbm(N[2], xs / 20, xs * 0 + 4, 3)
        cell = np.floor(xs / 6)
        u = xs / 6 - cell
        rD = (baseD - (2 + 5 * hash2(cell, 5.0)) * (1 - np.abs(u - 0.5) * 2)).astype(f32)
        inD = YY >= rD[None, :]

        def forest(top, rs, tw, larch, haze):
            rowf = (YY - top[None, :] + 0.5) / rs
            row = np.floor(rowf)
            v = rowf - row
            colf = (XX + hash2(row, 7.0) * tw) / tw
            c = np.floor(colf)
            uu = colf - c
            h = hash2(row, c)
            half = 0.5 * np.clip(0.15 + 0.95 * v, 0, 1)
            tree = np.abs(uu - 0.5) < half
            lt = np.clip(0.5 - (uu - 0.5) / (2 * half + 0.05), 0, 1)
            shade = ((0.70 + 0.42 * lt) * (0.88 + 0.24 * h))[..., None]
            lr = (h < larch)[..., None]
            tr = tree[..., None]
            pine = col(.15, .38, .30) * shade
            gap_s = col(.09, .22, .18)
            out = {}
            out["s"] = np.where(tr, np.where(lr, col(.24, .54, .28) * shade, pine), gap_s)
            out["a"] = np.where(tr, np.where(lr, ramp(h / max(larch, 1e-3), col(.80, .22, .10), col(.94, .46, .12),
                                                        col(.98, .70, .22), col(.96, .82, .36)) * shade, pine),
                                col(.16, .22, .15))
            spring = np.where((h < larch * 0.35)[..., None], mix(col(.98, .76, .86), col(1.0, .92, .96), lt) * shade,
                              col(.56, .84, .42) * shade)
            out["sp"] = np.where(tr, np.where(lr, spring, pine * 1.1), gap_s * 1.15)
            snowy = (v < 0.55) | (hash2(row * 3 + np.floor(v * 4), c) < 0.25)
            wtree = np.where(lr, col(.46, .44, .42) * shade, col(.12, .30, .26) * shade)
            wtree = np.where((snowy & tree)[..., None], mix(col(.80, .86, .94), col(.97, .98, 1.0), lt), wtree)
            out["w"] = np.where(tr, wtree, mix(col(.70, .77, .86), col(.86, .90, .96), self.h1))
            for k in out:
                out[k] = mix(out[k], haze_c, haze)
            order = (0.35 + 0.45 * fbm(N[1], XX / 6, YY / 3, 2) + 0.15 * self.h3).astype(f32)
            return out, order

        fB, oB = forest(rB, 2.6, 3.0, 0.45, 0.16)
        fC, oC = forest(rC, 3.6, 4.0, 0.55, 0.05)
        fD, oD = forest(rD, 5.0, 6.0, 0.6, 0.0)

        self.L_on = inA | inB | inC | inD
        Ls, La, Lsp, Lw = (np.zeros((H, W, 3), f32) for _ in range(4))
        order = np.full((H, W), 9.0, f32)
        glint = np.zeros((H, W), f32)

        def lay(m, s, a, sp, w, o, g=0.0):
            m3 = m[..., None]
            for dst, src in ((Ls, s), (La, a), (Lsp, sp), (Lw, w)):
                dst[:] = np.where(m3, src, dst)
            order[:] = np.where(m, o, order)
            glint[:] = np.where(m, g, glint)

        lay(inA, rockA, rockA, rockA, snowA, orderA, glintA)
        lay(inB & ~treeB, rockB, rockB, rockB, snowB, orderB, 0.6)
        lay(inB & treeB, fB["s"], fB["a"], fB["sp"], fB["w"], oB, 0.15)
        lay(inC, fC["s"], fC["a"], fC["sp"], fC["w"], oC, 0.15)
        lay(inD, fD["s"], fD["a"], fD["sp"], fD["w"], oD, 0.15)
        self.L_s, self.L_a, self.L_sp, self.L_w = Ls, La, Lsp, Lw
        self.L_order = order
        self.L_glint = glint
        self.inA_only = inA & ~inB & ~inC
        cs = fbm(self.T[1], XX * (16.0 / W) * 1.3, YY / 7.0 + 30.0, 3)
        self.CSH = (smooth((cs - 0.52) / 0.12) * self.L_on * smooth((YY - 60) / 10)).astype(f32)

    # ------------------------------------------------------------------ the flagstone floor
    def _floor(self):
        N = self.N
        FX, FZ, ok = on_level(0.0)
        ok = ok & (YY > HZ)
        self.FX, self.FZ = FX, FZ
        self.floor = ok & (FX >= RAIL_X - 0.05) & (FX <= WALL_X) & (FZ <= ZEND)
        sid, d1, d2, bx, by = voronoi(np.where(ok, FX, 0), np.where(ok, FZ, 0), 0.24, 0.22, 3.0)
        # how many boxes one stone covers; far away the joints fade into texture
        rows = 0.22 * F * EYE / np.maximum(FZ, 0.1) ** 2
        cols = 0.24 * F / np.maximum(FZ, 0.1)
        sharp = smooth((np.minimum(rows, cols) - 1.2) / 2.5)
        joint = seams(sid) & self.floor
        tone = hash2(sid, 1.0)
        stone = ramp(tone, col(.50, .50, .46), col(.60, .59, .54), col(.70, .68, .62), col(.56, .56, .54), col(.64, .60, .54))
        tex = fbm(N[3], FX * 9, FZ * 9, 3)
        bevel = 1 + 0.16 * (-bx * 0.8 - by * 0.4) - 0.22 * smooth((d1 - 0.35) / 0.4)   # rounded, worn edges
        wear = 0.88 + 0.22 * tex + 0.05 * (self.h1 - 0.5)
        stone = stone * (np.clip(bevel * wear, 0.6, 1.3) * (0.9 + 0.1 * hash2(sid, 2.0)))[..., None]
        stone = mix(col(.60, .59, .55) * (0.9 + 0.2 * tex)[..., None], stone, 0.35 + 0.65 * sharp)
        # a worn stone step at the door, and a doormat on it
        step = self.floor & (FX > WALL_X - 0.32) & (FZ > DOOR[0] - 0.1) & (FZ < DOOR[1] + 0.1)
        stone = np.where(step[..., None], col(.72, .70, .64) * (0.9 + 0.2 * tex)[..., None], stone)
        joint &= ~step
        mat = self.floor & (FX > WALL_X - 0.75) & (FX < WALL_X - 0.34) & (FZ > DOOR[0] + 0.05) & (FZ < DOOR[1] - 0.05)
        weave = ((np.floor(FX / 0.05) + np.floor(FZ / 0.05)) % 2 == 0)[..., None]
        stone = np.where(mat[..., None], np.where(weave, col(.52, .38, .24), col(.42, .30, .19)), stone)
        joint &= ~mat
        self.FL_stone = stone.astype(f32)
        self.FL_joint = joint
        self.FL_jk = (0.25 + 0.45 * sharp).astype(f32)
        self.mat = mat
        shelter = smooth((FX - EAVE_X + 0.1) / 0.35)
        under = (FX - TABLE_X) ** 2 + (FZ - TABLE_Z) ** 2 < TABLE_R ** 2
        self.FL_sorder = (0.25 + 0.35 * fbm(N[4], FX * 3, FZ * 3, 3) + 0.2 * self.h1
                          + 0.8 * shelter + 0.5 * under + 2.0 * mat).astype(f32)
        self.FL_snow = ramp(fbm(N[5], FX * 4, FZ * 4, 3), col(.78, .84, .94), col(.92, .95, 1.0), col(.98, .99, 1.0))
        edge = smooth((RAIL_X + 0.55 - FX) / 0.4) + smooth((FX - WALL_X + 0.5) / 0.3)
        self.FL_patch = np.clip(smooth((fbm(N[0], FX * 2, FZ * 2, 3) - 0.42) / 0.25) * 0.6 + 0.6 * edge, 0, 1).astype(f32)
        self.LITTER = ramp(self.h3, col(.48, .16, .06), col(.78, .26, .08), col(.92, .46, .10), col(.97, .66, .18),
                           col(.66, .44, .22))

    # ------------------------------------------------------------------ the old stone house
    def _house(self):
        N = self.N
        hs = self.house
        WZ, WY, okw = on_side(WALL_X)
        okw = okw & (XX > VPX)
        wall = okw & (WZ <= ZEND) & (WY >= 0) & (WY <= WALL_TOP)

        # rough fieldstone, laid in mortar
        sid, d1, d2, bx, by = voronoi(np.where(okw, WZ, 0), np.where(okw, WY, 0), 0.34, 0.21, 7.0)
        along = 0.34 * WALL_X * F / np.maximum(WZ, 0.1) ** 2
        up = 0.21 * F / np.maximum(WZ, 0.1)
        size = np.minimum(along, up)
        sharp = smooth((size - 1.2) / 2.5)
        tone = hash2(sid, 4.0)
        stone = ramp(tone, col(.42, .40, .36), col(.54, .51, .45), col(.64, .60, .52), col(.50, .49, .47),
                     col(.60, .55, .47), col(.46, .43, .38))
        tex = fbm(N[2], WZ * 7, WY * 7, 3)
        bevel = 1 + 0.22 * (bx * 0.3 - by * 0.9) - 0.28 * smooth((d1 - 0.3) / 0.45)   # light from above-left
        stone = stone * np.clip(bevel * (0.86 + 0.26 * tex), 0.5, 1.35)[..., None]
        mortar = col(.34, .32, .28) * (0.9 + 0.2 * tex)[..., None]
        joints = seams(sid) | ((d2 - d1) < 0.10 * 6 / np.maximum(size, 3))
        face = mix(mix(col(.54, .51, .46), col(.60, .57, .51), tex), stone, 0.3 + 0.7 * sharp)
        face = np.where(joints[..., None], mix(face, mortar, 0.85 * (0.3 + 0.7 * sharp)), face)
        # age: dark streaks under the eaves, uneven weathering (moss is added in the warm months)
        moss = smooth((0.55 - WY) / 0.4 + (fbm(N[0], WZ * 3, WY * 3, 2) - 0.5) * 1.6)
        streak = smooth((WY - 2.2) / 0.6) * (0.6 + 0.6 * fbm(N[5], WZ * 14, WY * 0.8, 2))
        face = face * (1 - 0.35 * streak)[..., None] * (0.92 + 0.1 * self.h1)[..., None]
        hs.put(wall, face)
        self.wall = wall
        self.moss = (moss * wall).astype(f32)

        # big corner stones where the wall ends
        qrow = np.floor(WY / 0.3)
        quoin = wall & (((qrow % 2 == 0) & (WZ > ZEND - 0.34)) | (WZ > ZEND - 0.2))
        hs.put(quoin, col(.66, .62, .55) * (0.88 + 0.2 * tex)[..., None])
        hs.put(quoin & seams(qrow), col(.36, .34, .30))

        # the old door, under a stone arch
        z0, z1 = DOOR
        zc, hw = (z0 + z1) / 2, (z1 - z0) / 2
        u = (WZ - zc) / hw
        arch = 1.80 + 0.26 * np.sqrt(np.clip(1 - u * u, 0, 1))
        door = wall & (np.abs(u) <= 1) & (WY <= arch)
        jamb = wall & ~door & (np.abs(u) <= 1 + 0.15 / hw) & (WY <= 1.82)
        jrow = np.floor(WY / 0.28)
        jlong = (jrow % 2 == 0) | (np.abs(u) <= 1 + 0.07 / hw)
        hs.put(jamb & jlong, col(.68, .64, .57) * (0.86 + 0.22 * tex)[..., None])
        hs.put(jamb & jlong & seams(jrow), col(.36, .34, .30))
        ang = np.arctan2(WY - 1.80, (WZ - zc) / hw * 0.26)
        ring = wall & ~door & (WY > 1.76) & (np.abs(u) <= 1 + 0.17 / hw) & (WY <= arch + 0.17)
        vous = np.floor(ang / 0.24)
        hs.put(ring, col(.70, .66, .58) * (0.86 + 0.22 * tex)[..., None])
        hs.put(ring & seams(vous), col(.36, .34, .30))
        # weathered planks of uneven widths
        edges = [z0]
        rr = np.random.default_rng(5)
        while edges[-1] < z1:
            edges.append(edges[-1] + rr.uniform(0.11, 0.19))
        plank = np.searchsorted(np.array(edges), WZ)
        ph = hash2(plank, 3.0)
        grain = fbm(N[5], WZ * 40, WY * 2.2, 3)
        dw = mix(col(.36, .29, .22), col(.56, .47, .37), grain * 0.7 + ph * 0.3)
        dw = dw * (1 - 0.35 * smooth((0.30 - WY) / 0.25) * (0.6 + 0.4 * grain))[..., None]    # darker, rotting bottom
        inner = door & (np.abs(u) < 1 - 0.05 / hw) & (WY < arch - 0.04)
        hs.put(door, col(.16, .12, .09))                       # the deep reveal
        hs.put(inner, dw)
        hs.put(inner & seams(plank), col(.18, .13, .09))
        crack = inner & (hash2(plank, np.floor(WY / 0.5)) < 0.3) & (np.abs(((WZ - z0) * 37) % 1 - 0.5) < 0.05)
        hs.put(crack, dw * 0.55)
        # rusty iron straps with rivets, and a ring handle
        rust = mix(col(.30, .18, .12), col(.50, .30, .18), fbm(N[1], WZ * 30, WY * 30, 2))
        strap = inner & (WZ < z0 + 0.62) & ((np.abs(WY - 0.42) < 0.035) | (np.abs(WY - 1.50) < 0.035))
        hs.put(strap, rust)
        hs.put(strap & (((WZ - z0) * 12) % 1 < 0.18), col(.62, .42, .28))
        hs.put(inner & (np.abs(WZ - (z1 - 0.12)) < 0.045) & (np.abs(WY - 1.0) < 0.07), rust * 0.8)
        hs.put(inner & (np.abs(WZ - (z1 - 0.12)) < 0.02) & (np.abs(WY - 0.95) < 0.02), col(.10, .08, .07))
        r = np.hypot(WZ - zc, WY - 1.45)
        self.wreath = inner & (np.abs(r - 0.12) < 0.045)
        self.wreath_c = np.where((self.wreath & (self.h2 < 0.22))[..., None], col(.86, .16, .14),
                                 mix(col(.10, .34, .22), col(.22, .50, .32), self.h1))

        # a small deep-set window: old frame, little panes, a peeling shutter, a stone sill
        w0, w1 = WINDOW
        win = wall & (WZ >= w0) & (WZ <= w1) & (WY >= 1.0) & (WY <= 1.85)
        hs.put(win, col(.16, .13, .10))
        fz, fy = WZ - w0, WY - 1.0
        frame = win & ((fz < 0.07) | (fz > (w1 - w0) - 0.05) | (fy < 0.06) | (fy > 0.80)
                       | (np.abs(fz - (w1 - w0) / 2) < 0.022) | (np.abs(fy - 0.29) < 0.02) | (np.abs(fy - 0.56) < 0.02))
        glass = win & ~frame & (fz >= 0.07)
        refl = mix(col(.30, .40, .44), col(.74, .86, .88), smooth(fy / 0.8))
        glare = np.abs(((WZ * 3.0 + WY * 1.3) % 1.0) - 0.5) < 0.07
        hs.put(glass, refl + 0.10 * glare[..., None])
        hs.put(frame & (fz >= 0.04), mix(col(.48, .40, .30), col(.62, .54, .42), fbm(N[4], WZ * 30, WY * 30, 2)))
        self.glass = glass
        hs.put(wall & (WZ >= w0 - 0.08) & (WZ <= w1 + 0.08) & (WY >= 1.85) & (WY < 1.98), col(.64, .60, .54))
        hs.put(wall & (WZ >= w0 - 0.08) & (WZ <= w1 + 0.08) & (WY >= 0.93) & (WY < 1.0), col(.68, .65, .58), 1.0)
        fbox = wall & (WZ >= w0 - 0.04) & (WZ <= w1 + 0.04) & (WY >= 0.76) & (WY < 0.93)
        bw = mix(col(.40, .29, .19), col(.54, .40, .27), fbm(N[4], WZ * 30, WY * 3, 2))
        hs.put(fbox, bw)
        hs.put(fbox & (WY > 0.90), bw * 1.15)
        shut = wall & (WZ > w1 + 0.02) & (WZ <= w1 + 0.30) & (WY >= 1.0) & (WY <= 1.85)
        slat = np.floor((WY - 1.0) / 0.07)
        peel = fbm(N[3], WZ * 25, WY * 12, 3) > 0.62
        paint = np.where(peel[..., None], col(.52, .44, .34), col(.36, .52, .46))
        hs.put(shut, paint * np.where(slat % 2 == 0, 1.0, 0.82)[..., None])
        hs.put(shut & ((WZ > w1 + 0.27) | (WZ < w1 + 0.05) | (WY < 1.04) | (WY > 1.81)), col(.30, .40, .36))

        # the underside of the roof's overhang: old dark rafters and boards
        SX, SZ, oks = on_level(WALL_TOP)
        soff = oks & (YY < HZ) & (SZ <= ZEND + 0.3) & (SX <= WALL_X) & (SX >= EAVE_X) & ~wall
        sb = mix(col(.30, .22, .15), col(.42, .32, .22), fbm(N[4], SX * 22, SZ * 2, 2))
        hs.put(soff, sb * 0.75)
        hs.put(soff & ((SZ % 0.55) < 0.14), col(.20, .14, .09))
        hs.put(soff & (SZ > ZEND + 0.18), col(.26, .19, .12))
        # the roof edge: a fascia board and old slates above it
        FZ2, FY2, okf = on_side(EAVE_X)
        rok = okf & (XX > VPX) & (FZ2 <= ZEND + 0.3)
        hs.put(rok & (FY2 >= WALL_TOP) & (FY2 <= WALL_TOP + 0.22), col(.36, .26, .17) * (0.9 + 0.15 * self.h1)[..., None])
        slate_edge = WALL_TOP + 0.30 + 0.03 * (hash2(np.floor(FZ2 / 0.2), 1.0) - 0.5)
        hs.put(rok & (FY2 > WALL_TOP + 0.22) & (FY2 <= slate_edge), col(.30, .32, .34) * (0.85 + 0.25 * self.h2)[..., None])
        self.roof_y, self.roof_ok, self.slate_edge = FY2, rok, slate_edge
        self.roof_n = fbm(N[1], FZ2 * 6, FY2 * 6, 2)
        ic = np.floor(FZ2 / 0.10)
        self.ice_len = (0.05 + 0.22 * hash2(ic, 5.0)) * (hash2(ic, 9.0) < 0.6)
        self.ice_below = WALL_TOP - FY2
        self.ice_frac = np.abs(FZ2 / 0.10 - ic - 0.5)

        # a lantern on an iron bracket, by the door
        lz = DOOR[1] + 0.30
        lx, ly = to_screen(WALL_X - 0.18, 2.32, lz)
        wx, _ = to_screen(WALL_X, 2.32, lz)
        lx, ly, wx = int(round(float(lx))) - 2, int(round(float(ly))), int(round(float(wx)))
        iron = col(.20, .17, .15)
        hs.put((XX >= lx + 2) & (XX <= wx) & (YY == ly - 1), iron)
        hs.put((XX == wx - 1) & (YY == ly + 1), iron)
        hs.put((XX == wx - 2) & (YY == ly), iron)
        hs.paste(LANTERN, lx, ly)
        d = np.hypot(XX - (lx + 2), (YY - (ly + 4.5)) * 1.1)
        self.lamp_glow = (np.exp(-d / 2.2) * 0.7 + np.exp(-d / 10.0) * 0.25).astype(f32)
        self.win_glow = glass.astype(f32)

    # ------------------------------------------------------------------ the railing
    def _railing(self):
        b = self.back
        N = self.N
        posts = np.arange(0.9, ZEND + 0.01, 1.35)
        posts[-1] = ZEND
        self.posts = posts
        self.rails = ((1.02, 1.10), (0.56, 0.64), (0.14, 0.22))      # three planks: bottom and top

        def wood(a, b_, scale):
            g = fbm(N[5], a * scale, b_ * 2.0, 3)
            c = mix(col(.42, .36, .29), col(.62, .54, .44), g)          # old, silvered wood
            return c * (0.9 + 0.12 * fbm(N[1], a * 2, b_ * 9, 2))[..., None]

        def sag(z, k):
            """Old planks are not quite straight."""
            between = np.sin(np.pi * np.clip(((z - 0.9) / 1.35) % 1.0, 0, 1))
            return -0.018 * between + 0.01 * np.sin(z * 2.1 + k * 1.7)

        # posts: a face towards us and a face towards the porch
        pz, py, okp = on_side(RAIL_X + 0.07)
        for zp in posts:
            Xf, Yf = on_front(zp - 0.06)
            fface = (Xf >= RAIL_X - 0.07) & (Xf <= RAIL_X + 0.07) & (Yf >= 0) & (Yf <= 1.18)
            iface = okp & (XX < VPX) & (np.abs(pz - zp) <= 0.06) & (py >= 0) & (py <= 1.18)
            b.put(iface, wood(pz, py, 8) * 0.72)
            b.put(fface, wood(Xf * 4, Yf, 8) * 0.95)
            b.put(fface & (Yf > 1.14), wood(Xf * 4, Yf, 8) * 1.1, 1.0)
            self._pile((Xf >= RAIL_X - 0.08) & (Xf <= RAIL_X + 0.08) & (Yf > 1.18) & (Yf < 1.30), (Yf - 1.18) / 0.10)

        # three planks running along the porch, on the porch side of the posts
        RZ, RY, okr = on_side(RAIL_X + 0.10)
        along = okr & (XX < VPX) & (RZ >= 0.3) & (RZ <= ZEND)
        n = fbm(N[0], RZ * 3, RY, 2) - 0.5
        for k, (lo, hi) in enumerate(self.rails):
            s = sag(RZ, k)
            band = along & (RY >= lo + s) & (RY <= hi + s)
            w = wood(RZ, RY, 10)
            b.put(band, w)
            b.put(band & (RY <= lo + s + 0.02), w * 0.7)
            TX, TZ, okt = on_level(hi)
            topf = okt & (YY > HZ) & (TX >= RAIL_X + 0.04) & (TX <= RAIL_X + 0.12) & (TZ >= 0.3) & (TZ <= ZEND)
            b.put(topf, mix(wood(TZ, TX, 10), col(.86, .82, .72), 0.3), 1.0)
            self._pile(along & (RY > hi + s) & (RY < hi + s + 0.12), (RY - hi - s) / (0.07 + 0.05 * n))
        # the short railing across the end of the porch
        Xe, Ye = on_front(ZEND)
        for lo, hi in self.rails:
            band = (Xe >= RAIL_X) & (Xe <= WALL_X) & (Ye >= lo) & (Ye <= hi)
            b.put(band, wood(Xe * 3, Ye, 10) * 0.9)
            self._pile((Xe >= RAIL_X) & (Xe <= WALL_X) & (Ye > hi) & (Ye < hi + 0.12), (Ye - hi) / 0.08)
        fface = (Xe >= 0.04) & (Xe <= 0.16) & (Ye >= 0) & (Ye <= 1.18)
        b.put(fface, wood(Xe * 4, Ye, 8) * 0.95)

    def _pile(self, m, order):
        self.pile = np.where(m, np.minimum(self.pile, order), self.pile).astype(f32)

    # ------------------------------------------------------------------ the plants
    def _plants(self, rng):
        N = self.N
        b = self.back
        cols = {k: [] for k in ("x", "y", "hf", "kind", "c1", "c2", "c3", "order", "turn", "snow", "sway", "ph", "grp")}
        group = [0]

        def add(x, y, hf, kind, c1, c2=None, c3=None, order=0.0, turn=0.0, snow=9.0, sway=1.0, ph=0.0):
            n = len(x)
            c2 = c1 if c2 is None else c2
            c3 = c1 if c3 is None else c3
            vals = dict(x=x, y=y, hf=hf, kind=np.full(n, kind), c1=c1, c2=c2, c3=c3, order=order, turn=turn,
                        snow=snow, sway=sway, ph=ph, grp=group[0])
            for k, v in vals.items():
                v = np.asarray(v, f32)
                v = np.broadcast_to(v, (n, 3)) if k in ("c1", "c2", "c3") else np.broadcast_to(v, (n,))
                cols[k].append(np.array(v))

        def grid(cx, base, w, h):
            gy, gx = np.mgrid[0:h, -(w // 2):w // 2 + 1]
            return gx.astype(f32), gy.astype(f32), (cx + gx).astype(f32), (base - 1 - gy).astype(f32)

        def tops(inside):
            above = np.zeros_like(inside)
            above[:-1] = inside[1:]
            return inside & ~above

        leaf_s = lambda r: ramp(r, col(.18, .42, .26), col(.30, .58, .32), col(.48, .74, .40))
        leaf_a = lambda r: ramp(r, col(.64, .18, .08), col(.90, .40, .10), col(.98, .70, .22))
        leaf_sp = lambda r: ramp(r, col(.34, .62, .32), col(.50, .80, .40), col(.70, .90, .50))
        summer_fl = np.array([(1, 1, 1), (1, .42, .44), (1, .86, .32), (.74, .62, 1), (1, .62, .80)], f32)
        spring_fl = np.array([(1, .74, .86), (1, 1, 1), (1, .90, .45), (.86, .70, 1)], f32)

        def conifer(cx, base, w, h, flame, ph):
            gx, gy, X, Y = grid(cx, base, w, h)
            u = gy / (h - 1)
            width = (w / 2.0) * (1 - u) ** flame + 0.4
            jag = (fbm(N[1], X / 1.2, Y / 1.2, 2) - 0.5) * 1.8
            inside = np.abs(gx) < width + jag * (0.2 + 0.8 * (1 - u))
            lit = np.clip(0.5 - gx / (2 * width + 1), 0, 1)
            shade = (0.68 + 0.48 * lit) * np.where(gy % 3 == 0, 0.84, 1.0) * (0.92 + 0.16 * rng.random(gx.shape))
            top = tops(inside)
            sorder = np.where(top, 0.1 + 0.5 * rng.random(gx.shape), np.where(rng.random(gx.shape) < 0.25, 0.6, 9.0))
            c = col(.15, .40, .30) * shade[..., None]
            add(X[inside], Y[inside], u[inside], 1, c[inside], snow=sorder[inside], sway=0.5, ph=ph)

        def shrub(cx, base, w, h, ph, flowers, cluster=False, slant=0.0, evergreen=False):
            gx, gy, X, Y = grid(cx, base, w, h)
            Y = Y + np.round(slant * gx)
            e = (gx / (w / 2.0)) ** 2 + ((gy - h * 0.48) / (h * 0.52)) ** 2
            n = fbm(N[2], X / 1.6, Y / 1.6, 2)
            inside = e < 0.85 + 0.8 * (n - 0.45)
            u = gy / max(h - 1, 1)
            lit = np.clip(0.5 - 0.5 * gx / (w / 2.0) + 0.3 * (u - 0.5), 0, 1)
            shade = (0.66 + 0.46 * lit)[..., None]
            r = rng.random(gx.shape)
            sorder = np.where(tops(inside), 0.15 + 0.5 * rng.random(gx.shape), 9.0)
            if not evergreen:
                for k in range(5):
                    a = -0.9 + 1.8 * k / 4 + rng.uniform(-0.2, 0.2)
                    j = np.arange(int(h * rng.uniform(0.6, 0.95)))
                    tx = cx + np.round(np.sin(a) * j * (w / (2.0 * h)) * 1.3)
                    add(tx, base - 1 - j + np.round(slant * (tx - cx)), j / h, 0, col(.40, .30, .22) * 0.9, sway=1.0,
                        ph=ph, snow=np.where(rng.random(len(j)) < 0.3, 0.4, 9.0))
            m = inside
            if evergreen:
                add(X[m], Y[m], u[m], 1, (leaf_s(r) * 0.8 * shade)[m], snow=sorder[m], sway=0.8, ph=ph)
            else:
                add(X[m], Y[m], u[m], 2, (leaf_s(r) * shade)[m], (leaf_a(r) * shade)[m], (leaf_sp(r) * shade)[m],
                    order=rng.random(m.sum()), turn=(0.7 * r + 0.3 * (1 - u))[m], snow=sorder[m], sway=1.0, ph=ph)
            if cluster:
                fm = np.zeros_like(inside)
                fc_s = np.zeros(gx.shape + (3,), f32)
                fc_sp = np.zeros(gx.shape + (3,), f32)
                for i in range(int(flowers)):
                    fx, fy = cx + rng.uniform(-w / 2.5, w / 2.5), base - 1 - rng.uniform(h * 0.35, h * 0.9)
                    near = inside & (np.hypot(X - fx, (Y - fy) * 1.2) < max(1.9, w / 8))
                    fm |= near
                    tone = rng.random(near.shape)
                    c = (mix(col(.62, .78, 1.0), col(.86, .92, 1.0), tone) if i % 2
                         else mix(col(1.0, .64, .82), col(1.0, .84, .92), tone))
                    fc_s = np.where(near[..., None], c, fc_s)
                    fc_sp = np.where(near[..., None], mix(col(.78, .92, .70), col(.92, .98, .86), tone), fc_sp)
            else:
                fm = inside & (rng.random(gx.shape) < flowers) & (e > 0.25)
                fc_s = summer_fl[rng.integers(0, len(summer_fl), gx.shape)]
                fc_sp = spring_fl[rng.integers(0, len(spring_fl), gx.shape)]
            add(X[fm], Y[fm], u[fm], 4, fc_s[fm], fc_s[fm], fc_sp[fm], order=rng.random(fm.sum()), sway=1.0, ph=ph)

        def grass(cx, base, w, h, ph):
            for k in range(int(w * 1.8)):
                bx = cx + rng.uniform(-w / 2, w / 2)
                bh = int(h * rng.uniform(0.45, 1.0))
                lean = rng.uniform(-0.45, 0.45)
                j = np.arange(bh).astype(f32)
                x = np.round(bx + lean * j * j / max(bh, 1))
                r = rng.random()
                add(x, base - 1 - j, j / h, 3, leaf_s(np.full(bh, 0.3 + 0.5 * r)) * (0.8 + 0.3 * j / h)[:, None],
                    ramp(np.full(bh, r), col(.78, .60, .30), col(.94, .80, .46)),
                    leaf_sp(np.full(bh, 0.4 + 0.5 * r)),
                    snow=np.where(j >= bh - 2, 0.3 + 0.4 * r, 9.0), sway=1.5, ph=ph + k)

        def pot(X, z, wt, wb, hm):
            """A clay pot standing on the porch at (X, z); sizes in metres. Returns its rim (x, y) and scale."""
            k = F / z
            cx, base = to_screen(X, 0.0, z)
            cx, base = float(cx), int(round(float(base))) + 1
            h = max(3, int(round(hm * k)))
            j = (base - 1 - YY) / max(h - 1, 1)
            half = (wb * k + (wt - wb) * k * j) / 2
            m = (YY >= base - h) & (YY < base) & (np.abs(XX - cx + 0.5) <= half)
            sh = np.clip(0.5 - (XX - cx) / np.maximum(2 * half + 1, 1), 0, 1)
            age = fbm(N[3], XX / 2, YY / 2, 2)
            c = mix(col(.58, .32, .22), col(.84, .54, .38), sh) * (0.85 + 0.2 * age)[..., None]
            c = mix(c, col(.56, .58, .50), smooth((age - 0.6) / 0.2) * 0.5)      # old clay, a little lichen
            b.put(m, c)
            rim = (YY >= base - h - 1) & (YY <= base - h) & (np.abs(XX - cx + 0.5) <= wt * k / 2 + 1)
            b.put(rim, c * 1.1 + 0.03, 1.0)
            self._pile((YY == base - h - 2) & (np.abs(XX - cx + 0.5) <= wt * k / 2 + 1), 0.3 + 0.3 * self.h1)
            for hh in np.linspace(0, hm + 0.3, 10):
                self._cast(np.linspace(X - wt / 2, X + wt / 2, 10), hh, z)
            return int(round(cx)), base - h - 1, k

        PX = RAIL_X + 0.30
        # the farther things first, so nearer ones are drawn over them
        x, y, k = pot(PX, 8.0, 0.30, 0.22, 0.28)                # a little pine
        conifer(x, y, int(0.36 * k) | 1, int(0.65 * k), 1.0, 1.1)
        z0, z1 = 5.9, 7.4                                       # a long planter of flowers and herbs
        BZ, BY, okb = on_side(PX + 0.14)
        boxm = okb & (XX < VPX) & (BZ >= z0) & (BZ <= z1) & (BY >= 0) & (BY <= 0.30)
        bw = mix(col(.40, .30, .21), col(.56, .43, .30), fbm(N[4], BZ * 8, BY * 30, 2))
        b.put(boxm, bw * np.where((np.floor(BY / 0.1) % 2) == 0, 1.0, 0.86)[..., None])
        Xf, Yf = on_front(z0)
        b.put((Xf >= PX - 0.14) & (Xf <= PX + 0.14) & (Yf >= 0) & (Yf <= 0.30), bw * 1.1)
        self._pile(okb & (XX < VPX) & (BZ >= z0) & (BZ <= z1) & (BY > 0.30) & (BY < 0.38), (BY - 0.30) / 0.06)
        for i, z in enumerate(np.linspace(z1 - 0.2, z0 + 0.2, 5)):
            cx, cy = to_screen(PX, 0.30, z)
            kk = F / z
            shrub(int(round(float(cx))), int(round(float(cy))), max(5, int(0.34 * kk)), max(4, int(0.28 * kk)),
                  0.5 + i, 0.28 if i != 2 else 0.0, evergreen=(i == 2))
        for hh in np.linspace(0, 0.5, 8):
            self._cast(np.full(20, PX), hh, np.linspace(z0, z1, 20))
        x, y, k = pot(PX, 5.2, 0.30, 0.22, 0.30)               # a tall slim cypress
        conifer(x, y, int(0.34 * k) | 1, int(1.0 * k), 0.65, 0.3)
        x, y, k = pot(PX + 0.02, 4.35, 0.26, 0.20, 0.26)       # a pot of grass
        grass(x, y, int(0.34 * k), int(0.55 * k), 3.0)
        x, y, k = pot(PX, 2.95, 0.42, 0.32, 0.36)              # a flowering hydrangea, close to us
        shrub(x, y, int(0.62 * k), int(0.48 * k), 2.0, 7, cluster=True)

        # flowers in the window box (along the wall, so they slant with the perspective)
        group[0] = 1
        wa, wb_ = WINDOW
        xa, ya = to_screen(WALL_X - 0.12, 0.93, wa - 0.02)
        xb, yb = to_screen(WALL_X - 0.12, 0.93, wb_ + 0.02)
        xa, ya, xb, yb = float(xa), float(ya), float(xb), float(yb)
        kk = F / ((wa + wb_) / 2)
        shrub(int(round((xa + xb) / 2)), int(round((ya + yb) / 2)), int(abs(xa - xb)) | 1, max(5, int(0.20 * kk)),
              4.0, 0.30, slant=(ya - yb) / (xa - xb))

        self.P = {k: np.concatenate(v) for k, v in cols.items()}
        self.P_x = np.round(self.P["x"]).astype(np.int32)
        self.P_y = np.round(self.P["y"]).astype(np.int32)
        self.leafy_x = self.P["x"][self.P["kind"] == 2]

    # ------------------------------------------------------------------ the table and chairs
    def _table(self):
        f = self.front
        N = self.N

        def leg(X, z, h0, h1, wide, c):
            x, yt = to_screen(X, h1, z)
            _, yb = to_screen(X, h0, z)
            w = max(1, int(round(wide * F / z)))
            x0 = int(round(float(x) - w / 2))
            m = (XX >= x0) & (XX < x0 + w) & (YY >= float(yt)) & (YY <= float(yb))
            k = (0.55 + 0.45 * smooth((YY - float(yt)) / 6))[..., None]
            f.put(m, c * k)
            if w > 1:
                f.put(m & (XX == x0), c * k * 1.2)

        wood = col(.58, .44, .30)
        cwood = col(.50, .37, .25)

        def chair(x0, x1, xb):
            z0, z1 = TABLE_Z - 0.21, TABLE_Z + 0.21
            CX, CZ, ok = on_level(0.45)
            seat = ok & (YY > HZ) & (CX >= x0) & (CX <= x1) & (CZ >= z0) & (CZ <= z1)
            KX, KZ, ok2 = on_level(0.51)
            cush = ok2 & (YY > HZ) & (KX >= x0 + 0.03) & (KX <= x1 - 0.03) & (KZ >= z0 + 0.03) & (KZ <= z1 - 0.03)
            plaid = ((np.floor(KX / 0.07) + np.floor(KZ / 0.07)) % 2 == 0)[..., None]
            cc = np.where(plaid, col(.58, .74, .62), col(.90, .88, .80))
            BZ, BY, okb = on_side(xb)
            okb = okb & ((XX < VPX) if xb < 0 else (XX > VPX))
            back = okb & (BZ >= z0 + 0.01) & (BZ <= z1 - 0.01) & (BY >= 0.45) & (BY <= 0.96)
            posts = back & ((BZ < z0 + 0.065) | (BZ > z1 - 0.065))
            rail = back & (BY > 0.86)
            slats = back & ~posts & ~rail & (((BZ - z0) / 0.075) % 1.0 < 0.5) & (BY > 0.5)
            grain = (0.9 + 0.18 * fbm(N[5], XX / 2, YY * 2, 2))[..., None]
            f.put(posts | slats, cwood * grain)
            f.put(rail, cwood * grain * 1.15, 0.9)
            for X in (x0 + 0.03, x1 - 0.03):
                for z in (z1 - 0.03, z0 + 0.03):
                    leg(X, z, 0.0, 0.43, 0.04, cwood)
            f.put((down(seat) | down(seat, 2)) & ~seat, cwood * 0.62)
            f.put(seat, cwood * grain * 1.05, 0.6)
            f.put(down(cush) & ~cush & seat, cc * 0.7)
            f.put(cush, cc * (0.95 + 0.08 * self.h1)[..., None], 0.5)
            g = np.linspace(0, 1, 18)
            gx, gz = np.meshgrid(x0 + (x1 - x0) * g, z0 + (z1 - z0) * g)
            self._cast(gx.ravel(), 0.45, gz.ravel())
            for hh in np.linspace(0.45, 0.96, 14):
                self._cast(np.full(18, xb), hh, z0 + (z1 - z0) * g)
            for X in (x0 + 0.03, x1 - 0.03):
                for z in (z1 - 0.03, z0 + 0.03):
                    self._cast(np.full(10, X), np.linspace(0, 0.45, 10), np.full(10, z))

        chair(TABLE_X - TABLE_R - 0.60, TABLE_X - TABLE_R - 0.18, TABLE_X - TABLE_R - 0.60)
        chair(TABLE_X + TABLE_R + 0.18, TABLE_X + TABLE_R + 0.60, TABLE_X + TABLE_R + 0.60)

        # the round table: four legs, and a gingham cloth hanging over the edge
        for dx, dz in ((-0.28, 0.28), (0.28, 0.28), (-0.28, -0.28), (0.28, -0.28)):
            leg(TABLE_X + dx, TABLE_Z + dz, 0.0, TABLE_H - 0.10, 0.05, wood * 0.85)
            self._cast(np.full(12, TABLE_X + dx), np.linspace(0, TABLE_H, 12), np.full(12, TABLE_Z + dz))
        TX, TZ, ok = on_level(TABLE_H)
        r = np.hypot(TX - TABLE_X, TZ - TABLE_Z)
        top = ok & (YY > HZ) & (r <= TABLE_R)
        x0, _ = to_screen(TABLE_X, TABLE_H, TABLE_Z)
        drop = int(round(0.13 * F / TABLE_Z))
        hang = np.zeros_like(top)
        for k in range(1, drop + 1):
            hang |= down(top, k)
        hang &= ~top
        fold = 0.86 + 0.14 * np.sin((XX - float(x0)) * 1.3)
        gx = (np.floor((TX - TABLE_X) / 0.06) % 2 == 0)
        gz = (np.floor((TZ - TABLE_Z) / 0.06) % 2 == 0)
        check = (gx.astype(f32) + gz.astype(f32)) / 2
        cloth = mix(col(.82, .84, .78), col(.42, .62, .54), check) * (0.96 + 0.06 * self.h1)[..., None]
        hx = (np.floor((XX - float(x0)) / 2) % 2 == 0)[..., None]
        f.put(hang, np.where(hx, col(.70, .78, .72), col(.52, .68, .60)) * 0.85 * fold[..., None])
        f.put(hang & (np.roll(hang, -2, 0) == False), col(.44, .62, .54) * fold[..., None])
        f.put(top, cloth, 0.75)
        a = np.linspace(0, 2 * np.pi, 160)
        for rr in np.linspace(0, TABLE_R, 12):
            self._cast(TABLE_X + rr * np.cos(a), TABLE_H, TABLE_Z + rr * np.sin(a))

        # the tea: a teapot, two cups, a plate of biscuits
        def place(spr, X, z, flipx=False):
            x, y = to_screen(X, TABLE_H, z)
            s = flip(spr) if flipx else spr
            h, w = s[1].shape
            x0_, y0_ = int(round(float(x) - w / 2)), int(round(float(y))) - h + 1
            f.paste(s, x0_, y0_, 0.0)
            return x0_, y0_, w

        px, py, pw = place(TEAPOT, TABLE_X + 0.05, TABLE_Z + 0.22)
        c1x, c1y, _ = place(CUP, TABLE_X - 0.30, TABLE_Z + 0.02, flipx=True)
        c2x, c2y, _ = place(CUP, TABLE_X + 0.31, TABLE_Z + 0.06)
        place(PLATE, TABLE_X - 0.02, TABLE_Z - 0.22)
        self.steam = [(c1x + 2.5, c1y - 1, 0.0), (c2x + 2.5, c2y - 1, 0.37), (px + 10, py + 1, 0.71), (px + 4.5, py - 1, 0.2)]

    def _cast(self, X, h, z):
        """Mark the floor where the sun can't reach behind something at (X, h, z)."""
        X, h, z = np.broadcast_arrays(np.asarray(X, f32), np.asarray(h, f32), np.asarray(z, f32))
        sx, sy = to_screen(X + SUN_DX * h, 0.0, np.maximum(z + SUN_DZ * h, 0.3))
        xi, yi = np.round(sx).astype(np.int32), np.round(sy).astype(np.int32)
        m = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
        self.shadow[yi[m], xi[m]] = 1.0

    def _shadows(self):
        FX, FZ = self.FX, self.FZ
        # the railing's shadow: follow the sunlight back from the floor to the railing
        h = (FX - RAIL_X) / SUN_DX
        zr = FZ - SUN_DZ * h
        band = np.zeros(FX.shape, bool)
        for lo, hi in self.rails:
            band |= (h >= lo) & (h <= hi)
        posts = np.zeros_like(band)
        for zp in self.posts:
            posts |= (np.abs(zr - zp) < 0.06) & (h <= 1.18)
        rail = (FX > RAIL_X) & (zr <= ZEND) & (zr >= 0.3) & (band | posts)
        self.shadow = np.maximum(self.shadow, rail.astype(f32))
        self.shadow = (np.clip(box_blur(self.shadow, 1) * 1.6, 0, 1) * self.floor).astype(f32)

    # ------------------------------------------------------------------ the sun
    def _light(self):
        sx, sy = SUN
        d = np.hypot(XX - sx, (YY - sy) * 1.2)
        self.glow = (np.exp(-d / 3.0) * 0.8 + np.exp(-d / 20.0) * 0.18).astype(f32)
        ang = np.arctan2(XX - sx, YY - sy)
        self.ray_idx = np.clip((ang + math.pi) / (2 * math.pi) * 2047, 0, 2047).astype(np.int32)
        self.cone = (np.exp(-((ang - 0.85) / 0.55) ** 2) * smooth((d - 10) / 30)
                     * (1 - 0.65 * smooth((YY - 85) / 40))).astype(f32)

    # ------------------------------------------------------------------ the year
    @staticmethod
    def snow_level(p):
        """How far down the mountains the snow reaches (0 in summer)."""
        up = 0.25 * smooth((p - 1.2) / 0.6) + 1.3 * smooth((p - 1.8) / 0.35)
        return float(up * (1 - smooth((p - 3.0) / 0.75)))

    @staticmethod
    def spring(p):
        return float(smooth((p - 3.05) / 0.35) * (1 - smooth((p - 3.85) / 0.15)))

    def season(self, t):
        """Lakeside's year, but snow builds up on the porch slowly through the winter, and
        fallen leaves pile up through the autumn the same way."""
        S = Season(t, self.year)
        p = S.phase
        S.snowfall = float(smooth((p - 1.75) / 0.2) * (1 - smooth((p - 2.8) / 0.25)))
        S.snow = float(smooth((p - 1.85) / 0.95) * (1 - smooth((p - 3.0) / 0.4)))
        S.litter = float(smooth((p - 0.95) / 1.0) * (1 - smooth((p - 2.25) / 0.35)))
        S.falling = float(smooth((p - 0.85) / 0.3) * (1 - smooth((p - 2.0) / 0.15)))
        S.flake_fade = float(1 - smooth((p - 2.95) / 0.25))
        return S

    # ------------------------------------------------------------------ motion
    def step(self, t, dt):
        S = self.season(t)
        rng = self.rng
        n = rng.poisson(34 * S.falling * dt)
        if n:
            hue = rng.random(n)
            plant = rng.random(n) < 0.35
            x0 = np.where(plant, rng.choice(self.leafy_x, n), rng.uniform(-30, 0, n))
            y0 = np.where(plant, rng.uniform(100, 130, n), rng.uniform(25, 120, n))
            self.leaves.add(x0=x0, y=y0, vx=rng.uniform(10, 26, n), vy=rng.uniform(4, 9, n),
                            amp=rng.uniform(1.5, 4.0, n), freq=rng.uniform(1.1, 2.3, n), ph=rng.uniform(0, 6.28, n),
                            land=rng.uniform(112, H, n), r=0.80 + 0.2 * hue, g=0.25 + 0.45 * hue, b=0.05 + 0.12 * hue)
        n = rng.poisson(240 * S.snowfall * dt)
        if n:
            kind = rng.choice(3, n, p=[0.5, 0.38, 0.12])
            vy = np.choose(kind, [rng.uniform(7, 11, n), rng.uniform(12, 18, n), rng.uniform(24, 32, n)])
            land = np.choose(kind, [rng.uniform(60, 115, n), rng.uniform(105, H + 2, n), np.full(n, H + 3.0)])
            self.flakes.add(x0=rng.uniform(-25, W + 5, n), y=np.full(n, -2.0), vy=vy,
                            amp=rng.uniform(0.8, 3.0, n), freq=rng.uniform(0.6, 1.5, n),
                            ph=rng.uniform(0, 6.28, n), land=land, kind=kind.astype(f32))
        n = rng.poisson(14 * self.spring(S.phase) * dt)
        if n:
            tone = rng.random(n)
            self.petals.add(x0=rng.uniform(-30, 140, n), y=rng.uniform(-5, 50, n), vx=rng.uniform(8, 18, n),
                            vy=rng.uniform(3, 7, n), amp=rng.uniform(1, 3, n), freq=rng.uniform(1, 2.5, n),
                            ph=rng.uniform(0, 6.28, n), land=rng.uniform(112, H, n),
                            r=np.full(n, 1.0), g=0.76 + 0.22 * tone, b=0.86 + 0.12 * tone)
        for p in (self.leaves, self.flakes, self.petals):
            p.age = p.age + dt
            p.y = p.y + p.vy * dt
            p.keep((p.y < p.land) & (p.x(t) < W + 8))
        if S.leaf_fade <= 0:
            self.leaves.keep(np.zeros(len(self.leaves.y), bool))
        if S.flake_fade <= 0:
            self.flakes.keep(np.zeros(len(self.flakes.y), bool))

    # ------------------------------------------------------------------ the picture
    def frame(self, t):
        S = self.season(t)
        p = S.phase
        wd = wind(t)
        grey, sun = S.grey, S.sun
        aut = S.autumn
        spr = self.spring(p)
        lev = self.snow_level(p)
        light = 0.62 + 0.38 * sun

        # sky and drifting clouds
        img = self.SKY_s * (1 - grey) + self.SKY_w * grey
        img = img + (self.SKY_a - self.SKY_s) * (aut * (1 - grey) * 0.7)
        ccol = mix(col(.97, .99, .98), col(.84, .88, .92), grey)
        img = mix(img, ccol, roll_smooth(self.CLOUD, -t * 1.1) * (0.8 + 0.2 * grey))

        # mountains, valley and forests: autumn colours, then the snow line comes down and goes back up
        wa = aut * (1 - S.snow)
        wsp = spr * (1 - wa)
        land = self.L_s * (1 - wa - wsp) + self.L_a * wa + self.L_sp * wsp
        cover = smooth((lev - self.L_order) * 5.0)
        land = mix(land, self.L_w, cover) * (0.82 + 0.18 * sun)
        img = np.where(self.L_on[..., None], land, img)
        tw = smooth((np.sin(t * self.tw_speed + self.tw_phase) - 0.5) / 0.5)
        glint = (self.h2 < 0.06 * cover * self.L_glint) * tw * (0.3 + 0.7 * sun)
        img = img + col(1, 1, .96) * (0.75 * glint)[..., None]
        img = img * (1 - 0.24 * sun * roll_smooth(self.CSH, t * 1.6))[..., None]   # cloud shadows
        self._birds(img, t)
        band = roll_smooth(self.BAND, -t * 0.7) * self.inA_only
        img = mix(img, ccol, band * 0.4)
        mist = roll_smooth(self.MIST, t * 0.9)
        img = mix(img, col(.92, .97, .96), mist * (0.42 + 0.25 * grey))
        sea = roll_smooth(self.SEA, t * 0.5)
        seac = mix(col(.90, .96, .96), col(.86, .90, .95), grey) * roll_smooth(self.SEA_lit, t * 0.5)[..., None]
        img = mix(img, seac, sea * 0.8)
        self._eagle(img, t)

        # the flagstone floor
        f0 = int(HZ) + 1
        fl = self.FL_stone[f0:]
        jc = mix(col(.30, .44, .30), col(.34, .33, .30), max(S.dry, grey))
        fl = np.where(self.FL_joint[f0:, :, None], mix(fl, jc, self.FL_jk[f0:]), fl)
        sh = self.shadow[f0:]
        shade = 1 - 0.34 * sh * (0.3 + 0.7 * sun)
        fl = fl * (shade * light)[..., None]
        if S.litter > 0:
            lit = (self.h2[f0:] < S.litter * (0.10 + 0.85 * self.FL_patch[f0:])) & ~self.mat[f0:]
            fl = np.where(lit[..., None], self.LITTER[f0:] * (shade * light)[..., None], fl)
        if S.snow > 0:
            c = smooth((S.snow * 1.3 - self.FL_sorder[f0:]) * 4)
            fl = mix(fl, self.FL_snow[f0:] * (1 - 0.25 * sh)[..., None], c)
        img[f0:] = np.where(self.floor[f0:, :, None], fl, img[f0:])

        # the house, with moss that greens in the warm months
        self._smoke(img, t, S)
        img = self.house.draw(img, 0.80 + 0.17 * sun, S.snow)
        green = (1 - S.snow) * (0.5 + 0.5 * max(1 - S.dry, spr))
        img = mix(img, col(.34, .48, .28) * light, self.moss * (green * 0.45))
        wr = smooth((p - 1.9) / 0.1) * (1 - smooth((p - 2.95) / 0.1))
        if wr > 0:
            img = np.where(self.wreath[..., None], mix(img, self.wreath_c * light, wr), img)
        if S.snow > 0:
            y = self.roof_y
            snowy = self.roof_ok & (y > self.slate_edge) & (y < self.slate_edge + (0.30 + 0.08 * self.roof_n) * S.snow)
            img = np.where(snowy[..., None], self.pile_c * (0.8 + 0.2 * sun), img)
        if S.ice > 0:
            u = self.ice_below / np.maximum(self.ice_len * S.ice, 1e-3)
            ice = self.roof_ok & (self.ice_below > 0) & (u < 1) & (self.ice_frac < 0.08 + 0.2 * (1 - u))
            img = np.where(ice[..., None], mix(img, col(.86, .94, 1.0), 0.7) + (0.3 * tw * self.h1)[..., None], img)
        self._plants_draw(img, t, S, wd, light, 1)

        # the railing and the pots, then the plants, then the table and the tea
        img = self.back.draw(img, light, S.snow)
        self._plants_draw(img, t, S, wd, light, 0)
        self._flags(img, t, S, light)
        img = self.front.draw(img, light, S.snow)
        if S.litter > 0 and S.snow < 0.5:
            lv = S.litter * (1 - 2 * S.snow)
            m = (self.pile < lv * 0.8) & (self.h2 < 0.6)
            m |= self.front.on & (self.h2 < lv * 0.45 * self.front.snow)
            m |= self.back.on & ~self.front.on & (self.h2 < lv * 0.5 * self.back.snow)
            img[m] = self.LITTER[m] * light
        if S.snow > 0:
            m = self.pile < S.snow
            img[m] = self.pile_c[m] * (0.85 + 0.15 * sun)
        self._steam(img, t, S)

        lamp = (0.3 + 0.6 * grey + 0.25 * aut) * (0.93 + 0.07 * math.sin(t * 2.3) * math.sin(t * 1.7))
        img = img + col(1, .74, .38) * (self.lamp_glow * lamp)[..., None]
        warm = (0.12 + 0.45 * grey + 0.25 * aut) * (0.92 + 0.08 * math.sin(t * 3.1) * math.sin(t * 1.9))
        img = img + col(1, .78, .45) * (self.win_glow * warm)[..., None]
        self._chime(img, t, light)

        self._particles(img, t, S)
        self._butterflies(img, t, S)

        # the sun, and its light falling across the view
        lut = vnoise(self.N[5], np.arange(2048, dtype=f32) * 0.03 + t * 0.06, np.full(2048, t * 0.04, f32)) ** 2.2
        rays = lut[self.ray_idx] * self.cone
        img = img + col(1, .96, .80) * ((0.22 * rays + 0.03 * self.cone) * sun)[..., None]
        img = img + col(1, .97, .86) * (self.glow * sun * 0.9)[..., None]

        # each season's own light: warm summer, golden autumn, cold blue winter, fresh spring
        wint = S.grey
        summ = max(0.0, 1 - aut - wint - spr)
        tint = (col(1.03, 1.02, .99) * summ + col(1.08, .97, .84) * aut * (1 - wint)
                + col(.92, .97, 1.08) * wint + col(1.0, 1.03, 1.0) * spr)
        tint = tint / max(summ + aut * (1 - wint) + wint + spr, 1e-3)
        img = img * tint
        # the same soft mint grade as Lakeside
        lift = mix(col(.10, .18, .14), col(.10, .14, .16), grey)
        img = lift + img * (1.06 - lift)
        img = img * self.vign[..., None]
        return np.clip(img, 0, 1.5), S

    # ------------------------------------------------------------------ details
    def _plants_draw(self, img, t, S, wd, light, grp):
        P = self.P
        kind = P["kind"]
        sway = np.round((wd * 1.1 + 0.35 * np.sin(t * 1.6 + P["ph"])) * P["hf"] * P["sway"]).astype(np.int32)
        x = np.clip(self.P_x + sway, 0, W - 1)
        y = np.clip(self.P_y, 0, H - 1)
        c = P["c1"].copy()
        spr = self.spring(S.phase)
        show = P["grp"] == grp
        lf = kind == 2
        turn = np.clip((S.autumn * 1.5 - P["turn"]) * 2.5, 0, 1)[:, None]
        c[lf] = (P["c1"] + (P["c2"] - P["c1"]) * turn)[lf]
        c[lf] = c[lf] + (P["c3"][lf] - c[lf]) * spr
        show[lf] &= P["order"][lf] < S.leaf * 1.001
        gr = kind == 3
        c[gr] = (P["c1"] + (P["c2"] - P["c1"]) * max(S.dry, 0.0))[gr]
        fl = kind == 4
        show[fl] &= P["order"][fl] < S.bloom * 0.9 - S.snow
        c[fl] = (P["c1"] + (P["c3"] - P["c1"]) * spr)[fl]
        if S.snow > 0:
            c = np.where((P["snow"] < S.snow * 1.2)[:, None], col(.93, .95, 1.0), c)
        c = c * light
        for k in (0, 1, 3, 2, 4):
            m = show & (kind == k)
            img[y[m], x[m]] = c[m]

    def _steam(self, img, t, S):
        a0 = 0.16 + 0.22 * S.grey
        wd = wind(t)
        for sx, sy, ph in self.steam:
            for k in range(8):
                u = (t * 0.30 + k / 8 + ph) % 1.0
                y = sy - u * 12
                x = sx + math.sin(t * 1.3 + k * 1.7 + ph * 6) * u * 2.0 + wd * u * 2.5
                a = a0 * (1 - u) * smooth(u * 5)
                xi, yi = int(round(x)), int(round(y))
                if 0 <= xi < W and 0 <= yi < H:
                    img[yi, xi] = img[yi, xi] * (1 - a) + a
                if u > 0.35 and 0 <= xi + 1 < W and 0 <= yi < H:
                    img[yi, xi + 1] = img[yi, xi + 1] * (1 - a * 0.5) + a * 0.5

    # ------------------------------------------------------------------ an eagle over the valley
    def _eagle(self, img, t):
        a = t * 2 * math.pi / 46.0
        x = 90 + 60 * math.cos(a)
        y = 76 + 6 * math.sin(a) - 4 * math.sin(a * 0.5)
        vx = -math.sin(a)
        d = 1 if vx > 0 else -1
        bank = math.cos(a)                     # which wing dips as it turns
        flap = (t % 17.0) < 1.2
        up = int(round(math.sin(t * 9))) if flap else 0
        c, cl = col(.14, .10, .07), col(.30, .21, .13)
        px = [(0, 0, c), (d, 0, c), (2 * d, 0, col(.92, .90, .84)), (-d, 0, cl), (-2 * d, 1, cl)]
        for i in range(1, 7):
            for side, tilt in ((1, 0.22 - 0.18 * bank), (-1, 0.22 + 0.18 * bank)):
                dy = -int(round(tilt * i)) - (up if i > 2 else 0)
                px.append((side * i, dy, c if i < 5 else cl))
                if i == 2:
                    px.append((side * i, dy + 1, c))
        for dx, dy, cc in px:
            xi, yi = int(round(x)) + dx, int(round(y)) + dy
            if 0 <= xi < W and 0 <= yi < H:
                img[yi, xi] = cc

    # ------------------------------------------------------------------ prayer flags, from the eave to a pole
    FLAG_C = np.array([(.26, .46, .86), (.96, .96, .94), (.88, .26, .22), (.30, .66, .38), (.96, .80, .24)], f32)

    def _flags(self, img, t, S, light):
        wd = wind(t)
        A = np.array([EAVE_X, 2.95, 3.2])
        B = np.array([RAIL_X, 2.25, ZEND])
        # the pole at the far corner of the railing
        px, py0 = to_screen(RAIL_X, 0.0, ZEND)
        _, py1 = to_screen(RAIL_X, 2.3, ZEND)
        xi = int(round(float(px)))
        for y in range(int(py1), int(py0) + 1):
            if 0 <= y < H and 0 <= xi < W:
                img[y, xi] = col(.36, .28, .20) * light
        sway = 0.05 * math.sin(t * 0.9) + 0.03 * wd

        def at(s):
            P = A + (B - A) * s
            P[1] -= 0.55 * 4 * s * (1 - s) + sway * 4 * s * (1 - s)
            return P

        ss = np.linspace(0, 1, 400)
        for s in ss:
            P = at(s)
            x, y = to_screen(P[0], P[1], P[2])
            x, y = int(round(float(x))), int(round(float(y)))
            if 0 <= x < W and 0 <= y < H:
                img[y, x] = img[y, x] * 0.4 + col(.40, .36, .30) * 0.6
        n = 22
        fade = 0.85 if S.snow > 0.3 else 1.0
        for i in range(n):
            s0, s1 = (i + 0.15) / n, (i + 0.85) / n
            P0, P1 = at(s0), at(s1)
            x0, y0 = (float(v) for v in to_screen(P0[0], P0[1], P0[2]))
            x1, y1 = (float(v) for v in to_screen(P1[0], P1[1], P1[2]))
            zc = (P0[2] + P1[2]) / 2
            hgt = max(2, int(round(0.24 * F / zc)))
            c = mix(self.FLAG_C[i % 5], col(.92, .90, .84), 0.12) * light * fade
            w = max(2, int(round(abs(x1 - x0))))
            xa = min(x0, x1)
            for r in range(hgt):
                f = r / max(hgt - 1, 1)
                off = (math.sin(t * 4.2 + i * 0.9 + r * 0.7) * 0.6 + wd * 1.4 + 0.6) * f
                ytop = y0 + (y1 - y0) * 0.5
                yy = int(round(ytop + 1 + r))
                for q in range(w):
                    xx = int(round(xa + q + off))
                    if 0 <= xx < W and 0 <= yy < H:
                        img[yy, xx] = c * (0.9 + 0.1 * ((q + r) % 2))

    # ------------------------------------------------------------------ a wind chime under the eave
    def _chime(self, img, t, light):
        x, y = to_screen(EAVE_X + 0.06, 2.97, 3.9)
        x, y = int(round(float(x))), int(round(float(y)))
        ang = 0.18 * math.sin(t * 1.3) + 0.10 * math.sin(t * 2.9) + 0.25 * wind(t)
        metal = col(.78, .76, .66) * light
        dark = col(.30, .26, .20) * light

        def dot(xx, yy, c):
            if 0 <= xx < W and 0 <= yy < H:
                img[yy, xx] = c

        for j in range(3):
            dot(x + int(round(ang * j)), y + j, dark)
        cx = x + int(round(ang * 3))
        for dx in (-2, -1, 0, 1, 2):
            dot(cx + dx, y + 3, col(.48, .36, .24) * light)
        for k, (dx, ln) in enumerate(((-2, 6), (0, 8), (2, 5))):
            jig = 0.12 * math.sin(t * 3.7 + k * 2.1)
            glint = math.sin(t * 2.3 + k * 1.7) > 0.93
            for j in range(ln):
                xx = cx + dx + int(round((ang + jig) * j))
                dot(xx, y + 4 + j, metal * (1.25 if glint and j == 1 else 1.0 if dx <= 0 else 0.85))
        for j in range(4):
            dot(cx + int(round(ang * (j + 6))), y + 4 + j, dark)

    # ------------------------------------------------------------------ smoke from the chimney behind the roof
    def _smoke(self, img, t, S):
        a0 = 0.75 + 0.15 * S.grey
        wd = wind(t)
        sx, sy = 262.0, 16.0
        for k in range(16):
            u = (t * 0.09 + k / 16.0) % 1.0
            x = sx - u * 75 + wd * u * 6 + math.sin(t * 0.7 + k * 1.3) * u * 3
            y = sy - u * 13 - math.sin(u * 3) * 2
            r = 1.6 + u * 6.0
            a = a0 * (1 - u) ** 0.8 * smooth(u * 5)
            x0, x1 = max(int(x - r) - 1, 0), min(int(x + r) + 2, W)
            y0, y1 = max(int(y - r) - 1, 0), min(int(y + r) + 2, H)
            if x1 <= x0 or y1 <= y0:
                continue
            gx, gy = np.meshgrid(np.arange(x0, x1) + 0.5, np.arange(y0, y1) + 0.5)
            w = smooth((1 - np.hypot(gx - x, (gy - y) * 1.15) / r) * 2.5) * a
            c = mix(col(.93, .93, .92), col(.70, .72, .76), S.grey)
            img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1 - w[..., None]) + c * w[..., None]

    def _birds(self, img, t):
        c = col(.20, .22, .26)
        ph = (t % 34.0) / 18.0
        if ph < 1:
            bx = -20 + ph * (W * 0.7)
            by = 30 + 6 * math.sin(ph * 3)
            flap = int(t * 4) % 2
            for ox, oy in ((0, 0), (-6, -2), (-6, 3), (-12, -4), (-12, 5)):
                x, y = int(bx + ox), int(by + oy + math.sin(t * 0.9 + ox) * 0.6)
                for dx, dy in ((0, 0), (-1, -1 + flap), (1, -1 + flap)):
                    if 0 <= x + dx < W and 0 <= y + dy < H:
                        img[y + dy, x + dx] = img[y + dy, x + dx] * 0.3 + c * 0.7
        a = t * 0.22
        x, y = int(80 + 30 * math.cos(a)), int(44 + 7 * math.sin(a))
        wing = 1 if math.sin(t * 1.3) > 0.6 else 0
        for dx, dy in ((0, 0), (-1, -wing), (1, -wing), (-2, -wing), (2, -wing)):
            if 0 <= x + dx < W and 0 <= y + dy < H:
                img[y + dy, x + dx] = img[y + dy, x + dx] * 0.35 + c * 0.65

    def _particles(self, img, t, S):
        for p, alpha_k in ((self.leaves, S.leaf_fade), (self.petals, 1.0)):
            if len(p.y):
                px = np.round(p.x(t)).astype(np.int32)
                py = np.round(p.y).astype(np.int32)
                m = (px >= 0) & (px < W) & (py >= 0) & (py < H)
                turn = (0.75 + 0.25 * np.sin(p.age * 3 + p.ph))[:, None]
                c = np.stack([p.r, p.g, p.b], 1) * turn
                img[py[m], px[m]] = img[py[m], px[m]] * (1 - alpha_k) + c[m] * alpha_k
        p = self.flakes
        if len(p.y):
            px = np.round(p.x(t)).astype(np.int32)
            py = np.round(p.y).astype(np.int32)
            white = col(.96, .97, 1.0)
            for kind, alpha in ((0, 0.4), (1, 0.75), (2, 0.92)):
                sel = p.kind == kind
                alpha *= S.flake_fade
                offs = ((0, 0), (1, 0), (0, 1), (1, 1)) if kind == 2 else ((0, 0),)
                for dx, dy in offs:
                    xx, yy = px[sel] + dx, py[sel] + dy
                    m = (xx >= 0) & (xx < W) & (yy >= 0) & (yy < H)
                    img[yy[m], xx[m]] = img[yy[m], xx[m]] * (1 - alpha) + white * alpha

    def _butterflies(self, img, t, S):
        if S.bloom < 0.3 or S.snow > 0:
            return
        for k, (cx, cy, c) in enumerate(((96, 118, col(1, .95, .55)), (124, 104, col(1, 1, 1)))):
            x = cx + 14 * math.sin(t * 0.31 + k * 2) + 5 * math.sin(t * 0.9 + k)
            y = cy + 5 * math.sin(t * 0.45 + k * 3) + 1.5 * math.sin(t * 1.7)
            xi, yi = int(round(x)), int(round(y))
            open_ = math.sin(t * 13 + k) > 0
            for dx, dy in (((-1, 0), (1, 0), (0, 0)) if open_ else ((0, -1), (0, 0))):
                if 0 <= xi + dx < W and 0 <= yi + dy < H:
                    img[yi + dy, xi + dx] = c


SceneClass = Terrace          # what the screensaver looks for


# ----------------------------------------------------------------------------
# pictures, a preview video, or watching it live
# ----------------------------------------------------------------------------
def run_to(scene, t_end, fps):
    dt = 1.0 / fps
    t = 0.0
    while t < t_end:
        scene.step(t, dt)
        t += dt


def find_ffmpeg():
    p = shutil.which("ffmpeg")
    if p:
        return p
    root = os.path.expandvars(r"%LOCALAPPDATA%\Microsoft\WinGet\Packages")
    for dirpath, _, files in os.walk(root):
        if "ffmpeg.exe" in files:
            return os.path.join(dirpath, "ffmpeg.exe")
    sys.exit("ffmpeg not found")


def main():
    ap = argparse.ArgumentParser(description="The mountain terrace scene (preview).")
    ap.add_argument("--video", help="write a silent preview video (mp4)")
    ap.add_argument("--seconds", type=float, default=44.0)
    ap.add_argument("--shot", help="save one picture to this PNG")
    ap.add_argument("--sheet", help="save the four seasons in one picture")
    ap.add_argument("--at", type=float, default=5.0)
    ap.add_argument("--year", type=float, default=40.0)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--cell", type=int, default=0)
    args, rest = ap.parse_known_args()

    if not (args.video or args.shot or args.sheet):
        sys.argv = [sys.argv[0]] + rest + ["--scene", "terrace", "--year", str(args.year)]   # the Lakeside player
        L.main()
        return

    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    import pygame
    pygame.init()

    if args.shot or args.sheet:
        ren = L.Renderer(args.cell or 4)
        if args.shot:
            scene = Terrace(year=args.year)
            run_to(scene, args.at, args.fps)
            img, S = scene.frame(args.at)
            pygame.image.save(ren.picture(img), args.shot)
            print("saved", args.shot, "-", S.name)
        if args.sheet:
            q = args.year / 4
            out = pygame.Surface((ren.w * 2, ren.h * 2))
            for i, at in enumerate((q * 0.5, q * 1.45, q * 2.5, q * 3.5)):
                scene = Terrace(year=args.year)
                run_to(scene, at, args.fps)
                img, S = scene.frame(at)
                out.blit(ren.picture(img), ((i % 2) * ren.w, (i // 2) * ren.h))
                print(" ", S.name, f"t={at:.1f}")
            pygame.image.save(out, args.sheet)
            print("saved", args.sheet)
        return

    # a video the size of the screen: 1920 x 1080, boxes of 7 pixels, like fullscreen
    ren = L.Renderer(args.cell or 7)
    vw, vh = min(1920, ren.w), min(1080, ren.h)
    ox, oy = (ren.w - vw) // 2, (ren.h - vh) // 2
    cmd = [find_ffmpeg(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{vw}x{vh}", "-r", str(args.fps), "-i", "-", "-an", "-c:v", "libx264",
           "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", args.video]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    scene = Terrace(year=args.year)
    dt = 1.0 / args.fps
    for i in range(int(args.seconds * args.fps)):
        t = i * dt
        scene.step(t, dt)
        img, S = scene.frame(t)
        proc.stdin.write(pygame.image.tobytes(ren.picture(img).subsurface((ox, oy, vw, vh)), "RGB"))
        if i % (args.fps * 4) == 0:
            print(f"  {t:5.1f}s  {S.name}", flush=True)
    proc.stdin.close()
    proc.wait()
    print("saved", args.video)


if __name__ == "__main__":
    main()
