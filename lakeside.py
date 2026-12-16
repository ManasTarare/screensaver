#!/usr/bin/env python3
"""
Lakeside - an animated dot-matrix painting (landscape, fullscreen).

A willow stands on the right bank of a wide, shining lake. A rope swing hangs
from its limb, light pours down through a gap in the leaves, and on the left
bank a little white gazebo with a lantern looks out over the water. The
picture drifts through the year on a loop:

  summer  - thick sunlit crown, willow curtains, sun rays, butterflies, flowers
  autumn  - the crown turns orange and red and lets its leaves go, box by box
  winter  - bare limbs and twigs, snowy mountains, snowfall, ice, a warm lantern
  spring  - leaves and wild flowers come back

Everything is generated in code: value noise for texture, curves for the tree,
small particle systems for leaves, snow, ripples and birds. The picture is
drawn as a grid of little square boxes with a soft haze.

Run:        python lakeside.py            (fullscreen)
            python lakeside.py --window   (in a window)
Music:      put .mp3 / .ogg / .wav / .flac files in the "music" folder
Keys:       SPACE pause   LEFT/RIGHT season   M mute   +/- volume
            H info bar    S screenshot        ESC quit
Screensaver: build with build_screensaver.bat (runs with /s, /c, /p), install with
            install_screensaver.ps1. settings.ini: after it has run a while with nobody
            there, lock and turn the laptop off.
"""
import argparse
import configparser
import math
import os
import sys

import numpy as np

f32 = np.float32

# ----------------------------------------------------------------------------
# canvas (in boxes) and layout
# ----------------------------------------------------------------------------
W, H = 288, 162                 # 16:9, boxes across x boxes down
LAKE_TOP = 76                   # far edge of the water
SHORE = 133                     # near edge of the water (wobbles a little)
SEAT_Y = 129                    # swing seat
ROPES_X = (172.0, 206.0)        # where the ropes hang from
SUN = (189.0, 20.0)             # the bright gap in the leaves
GLITTER = (150.0, 100.0)        # centre of the sun's path on the water
TRUNK_X = 262.0
GZ_X, GZ_BASE = 52.0, 139       # the gazebo: centre and floor
SEASONS = ["summer", "autumn", "winter", "spring"]
AUDIO_EXT = (".mp3", ".ogg", ".wav", ".flac", ".opus")

YY, XX = np.mgrid[0:H, 0:W].astype(f32)
XI, YI = XX.astype(np.int32), YY.astype(np.int32)


def base_dir():
    if getattr(sys, "frozen", False):
        return os.path.dirname(os.path.abspath(sys.executable))
    return os.path.dirname(os.path.abspath(__file__))


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def col(r, g, b):
    return np.array((r, g, b), f32)


def mix(a, b, t):
    t = np.asarray(t, f32)
    if t.ndim:
        t = t[..., None]
    return a + (b - a) * t


def ramp(b, *stops):
    """Colour ramp through any number of evenly spaced stops; b in [0, 1]."""
    b = np.clip(np.asarray(b, f32), 0.0, 1.0)
    n = len(stops) - 1
    s = b * n
    i = np.minimum(s.astype(np.int32), n - 1)
    f = (s - i)[..., None]
    st = np.stack(stops).astype(f32)
    return st[i] + (st[i + 1] - st[i]) * f


def noise_table(n, rng):
    t = rng.random((n + 1, n + 1)).astype(f32)
    t[-1, :] = t[0, :]
    t[:, -1] = t[:, 0]
    return t


def vnoise(tab, x, y):
    """Smooth value noise, tileable with the table's period."""
    n = tab.shape[0] - 1
    x = np.mod(np.asarray(x, f32), n)
    y = np.mod(np.asarray(y, f32), n)
    xi = np.minimum(np.floor(x).astype(np.int32), n - 1)
    yi = np.minimum(np.floor(y).astype(np.int32), n - 1)
    fx = smooth(x - xi)
    fy = smooth(y - yi)
    a = tab[yi, xi]
    b = tab[yi, xi + 1]
    c = tab[yi + 1, xi]
    d = tab[yi + 1, xi + 1]
    return a + (b - a) * fx + (c - a) * fy + (a - b - c + d) * fx * fy


def fbm(tab, x, y, octaves=4):
    s, amp, tot = 0.0, 0.5, 0.0
    for i in range(octaves):
        k = 2.0 ** i
        s = s + amp * vnoise(tab, x * k + i * 17.0, y * k + i * 31.0)
        tot += amp
        amp *= 0.5
    return (s / tot).astype(f32)


def box_blur(a, r):
    for axis in (0, 1):
        n = a.shape[axis]
        pad = [(0, 0)] * a.ndim
        pad[axis] = (r + 1, r)
        c = np.cumsum(np.pad(a, pad, mode="edge"), axis=axis)
        hi = np.take(c, np.arange(2 * r + 1, 2 * r + 1 + n), axis=axis)
        lo = np.take(c, np.arange(0, n), axis=axis)
        a = (hi - lo) / (2 * r + 1)
    return a.astype(f32)


def roll_smooth(a, offset):
    """Scroll an array sideways by a fractional number of boxes."""
    i = int(math.floor(offset))
    f = offset - i
    return np.roll(a, i, 1) * (1 - f) + np.roll(a, i + 1, 1) * f


def bezier(p0, p1, p2, n):
    u = np.linspace(0, 1, n).astype(f32)[:, None]
    p0, p1, p2 = (np.array(p, f32) for p in (p0, p1, p2))
    return (1 - u) ** 2 * p0 + 2 * (1 - u) * u * p1 + u ** 2 * p2


def wind(t):
    """A gentle breeze."""
    return 0.55 * math.sin(t * 0.45) + 0.3 * math.sin(t * 1.05 + 1.0) + 0.1 * math.sin(t * 1.9)


# ----------------------------------------------------------------------------
# the year
# ----------------------------------------------------------------------------
class Season:
    def __init__(self, t, year):
        p = (t / (year / 4.0)) % 4.0
        self.phase = p
        self.name = SEASONS[int(p) % 4]
        self.leaf = float(np.clip(1 - smooth((p - 1.05) / 0.85) + smooth((p - 3.05) / 0.8), 0, 1))
        self.autumn = float(smooth((p - 0.5) / 0.6) * (1 - smooth((p - 2.5) / 0.1)))
        self.dry = float(smooth((p - 0.75) / 0.6) * (1 - smooth((p - 3.1) / 0.5)))
        self.litter = float(smooth((p - 1.0) / 0.5) * (1 - smooth((p - 2.0) / 0.3)))
        self.snow = float(smooth((p - 1.85) / 0.35) * (1 - smooth((p - 3.0) / 0.4)))
        self.snowfall = float(smooth((p - 1.75) / 0.2) * (1 - smooth((p - 2.5) / 0.25)))
        self.falling = float(smooth((p - 0.9) / 0.3) * (1 - smooth((p - 2.0) / 0.1)))
        self.grey = float(smooth((p - 1.6) / 0.4) * (1 - smooth((p - 3.2) / 0.5)))
        self.ice = float(smooth((p - 2.0) / 0.3) * (1 - smooth((p - 2.9) / 0.3)))
        self.bloom = float(np.clip(smooth((p - 3.2) / 0.4) + 1 - smooth((p - 0.7) / 0.4), 0, 1))
        self.leaf_fade = float(1 - smooth((p - 2.55) / 0.3))     # stray leaves gone by late winter
        self.flake_fade = float(1 - smooth((p - 2.85) / 0.3))    # stray flakes gone by spring
        self.sun = 1.0 - 0.8 * self.grey


# ----------------------------------------------------------------------------
# particles
# ----------------------------------------------------------------------------
class Particles:
    FIELDS = ("x0", "y", "vy", "amp", "freq", "ph", "age", "land", "kind", "r", "g", "b")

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
        return self.x0 + self.amp * np.sin(self.freq * self.age + self.ph) + wind(t) * self.age * 1.4


# ----------------------------------------------------------------------------
# the scene
# ----------------------------------------------------------------------------
class Scene:
    def __init__(self, seed=7, year=40.0):
        self.year = year
        rng = np.random.default_rng(seed)
        self.rng = rng
        N = [noise_table(128, rng) for _ in range(6)]
        self.N = N
        self.h1 = rng.random((H, W)).astype(f32)
        self.h2 = rng.random((H, W)).astype(f32)
        self.h3 = rng.random((H, W)).astype(f32)
        # each box twinkles at its own pace
        self.tw_speed = (0.9 + 1.8 * self.h3).astype(f32)
        self.tw_phase = (self.h1 * 6.2832).astype(f32)
        xs = np.arange(W, dtype=f32)

        self.shore = (SHORE + 1.0 * np.sin(xs / 13) + 1.6 * fbm(N[2], xs / 9, xs * 0 + 5, 2)).astype(f32)
        self.lake = (YY >= LAKE_TOP) & (YY < self.shore[None, :])
        self.meadow = YY >= self.shore[None, :]
        self.ly1 = int(self.shore.max()) + 1
        self.my0 = int(self.shore.min())

        self._background(N, xs)
        self._water(N)
        self._tree(N, rng)
        self._canopy(N)
        self._fronds(rng)
        self._meadow(N, rng)
        self._gazebo()
        self._light()

        self.vign = (1 - 0.15 * smooth(np.hypot((XX - W / 2) / W, (YY - H / 2) / H) * 1.7 - 0.25)).astype(f32)
        self.leaves = Particles()
        self.flakes = Particles()
        self.rings = []          # a fish rising: (x, y, t0)
        self.swing_deg = 0.0

    # ------------------------------------------------------------------ setup
    def _background(self, N, xs):
        # hazy sky, misty mountains far away, a dark line of trees on the far shore
        ridge = (40 + 14 * fbm(N[1], xs / 46 + 3, xs * 0 + 2.5, 4)
                 - 12 * np.exp(-((xs - 75) / 50) ** 2) - 4 * np.exp(-((xs - 200) / 35) ** 2))
        self.ridge = ridge.astype(f32)
        tl = 68 + 4.5 * fbm(N[2], xs / 14, xs * 0 + 1, 3) + 2.5 * vnoise(N[2], xs / 2.3, xs * 0 + 7) - 1.2
        self.treeline = tl.astype(f32)
        v = YY / LAKE_TOP
        cloud = smooth((fbm(N[0], XX / 45 + 7, YY / 7, 4) - 0.5) / 0.25) * (1 - smooth(v * 1.3))
        mtn_tex = fbm(N[3], XX / 9, YY / 4, 3)
        snowcap = smooth((self.ridge[None, :] + 7 - YY) / 4 * 0.6 + (mtn_tex - 0.5) * 2)
        tl_tex = fbm(N[4], XX / 2.5, YY / 2.0, 3)
        mist = smooth((YY - self.treeline[None, :] + 12) / 14)
        in_mtn = (YY >= self.ridge[None, :]) & (YY < self.treeline[None, :])
        in_tl = (YY >= self.treeline[None, :]) & (YY < LAKE_TOP)

        def build(sky_top, sky_bot, mtn, mtn_hi, tl_d, tl_m, tl_l, caps):
            sky = mix(sky_top, sky_bot, smooth(v * 1.1))
            sky = mix(sky, col(.97, .98, .96), cloud * 0.35)
            m = mix(mtn, mtn_hi, mtn_tex)
            m = mix(m, col(.93, .95, .98), snowcap * caps)
            m = mix(m, sky, 0.30 + 0.5 * mist)            # atmospheric haze
            t_ = ramp(tl_tex, tl_d, tl_m, tl_l)
            t_ = mix(t_, sky, 0.25 * smooth((self.treeline[None, :] + 3 - YY) / 3))
            out = np.where(in_mtn[..., None], m, sky)
            return np.where(in_tl[..., None], t_, out).astype(f32)

        self.BG_s = build(col(.68, .90, .84), col(.92, .98, .93), col(.58, .78, .72), col(.72, .88, .82),
                          col(.16, .38, .30), col(.26, .52, .40), col(.46, .68, .52), 0.15)
        self.BG_a = build(col(.72, .88, .82), col(.95, .96, .88), col(.62, .76, .72), col(.74, .86, .80),
                          col(.36, .28, .14), col(.60, .44, .20), col(.80, .64, .34), 0.3)
        self.BG_w = build(col(.78, .88, .92), col(.93, .96, .96), col(.54, .64, .72), col(.68, .76, .82),
                          col(.32, .38, .42), col(.44, .50, .54), col(.60, .66, .70), 1.0)

    def _water(self, N):
        d = np.clip((YY - LAKE_TOP) / (SHORE - LAKE_TOP), 0, 1)
        self.wd = d
        self.W_s = ramp(d, col(.24, .56, .52), col(.28, .70, .64), col(.36, .80, .71), col(.22, .63, .58))
        self.W_w = ramp(d, col(.32, .40, .46), col(.44, .54, .62), col(.50, .60, .68), col(.40, .50, .58))
        self.refl_y = np.clip(LAKE_TOP - 1 - (YY - LAKE_TOP) * 1.1, 0, LAKE_TOP - 1).astype(np.int32)
        self.refl_k = (0.80 * (1 - smooth(d * 1.7))).astype(f32)     # far water mirrors the sky
        # ripple textures that tile across the width, so they can drift forever
        k = 16.0 / W
        self.R1 = smooth((fbm(N[5], XX * k, YY * 0.55, 3) - 0.32) / 0.4)
        self.R2 = smooth((fbm(N[0], XX * k * 2 + 3, YY * 0.8 + 9, 2) - 0.3) / 0.45)
        gx, gy = GLITTER
        self.path = (np.exp(-((XX - gx) / (22 + 26 * d)) ** 2) * smooth((d - 0.04) * 3)
                     * (0.35 + 0.65 * np.exp(-((YY - gy) / 12) ** 2))).astype(f32)
        self.ice_order = ((self.shore[None, :] - YY) / 22 + 0.35 * fbm(N[1], XX / 8, YY / 3, 3)).astype(f32)

    def _stamp(self, cov, pts, radii):
        for (px, py), r in zip(pts, radii):
            x0, x1 = int(max(px - r - 2, 0)), int(min(px + r + 3, W))
            y0, y1 = int(max(py - r - 2, 0)), int(min(py + r + 3, H))
            if x0 >= x1 or y0 >= y1:
                continue
            dist = np.hypot(XX[y0:y1, x0:x1] - px, YY[y0:y1, x0:x1] - py)
            c = np.clip(r + 0.5 - dist, 0, 1)
            np.maximum(cov[y0:y1, x0:x1], c, out=cov[y0:y1, x0:x1])

    def _tree(self, N, rng):
        # trunk: a leaning column on the right bank, flaring into roots
        cx = TRUNK_X + 2.5 * np.sin(YY / 37 + 1) - 0.03 * (YY - 80)
        hw = 8.5 + 0.5 * np.sin(YY / 9) + 8 * smooth((YY - 125) / 30) ** 2
        bottom = 152 + 3 * fbm(N[3], XX / 4, 1.0, 2)
        trunk = np.clip(hw + 0.5 - np.abs(XX - cx), 0, 1) * (YY < bottom)
        self.trunk_u = ((XX - cx) / hw).astype(f32)

        # limbs, branches and twigs
        limbs = []

        def limb(p0, p1, p2, r0, r1):
            L = np.hypot(p2[0] - p0[0], p2[1] - p0[1]) + np.hypot(p1[0] - p0[0], p1[1] - p0[1])
            pts = bezier(p0, p1, p2, int(L * 1.5) + 4)
            radii = np.linspace(r0, r1, len(pts)).astype(f32)
            limbs.append((pts, radii))
            return pts, radii

        A = limb((256, 28), (195, -14), (112, 42), 4.2, 1.1)
        B = limb((254, 50), (210, 34), (140, 64), 3.2, 0.9)
        limb((262, 22), (272, 6), (284, -8), 4.0, 2.8)
        limb((252, 64), (230, 60), (206, 72), 1.8, 0.6)
        self.limb_a = A
        twigs = []
        for pts, radii in (A, B):
            for _ in range(13):
                i = int(rng.uniform(0.12, 0.97) * (len(pts) - 1))
                bx, by = pts[i]
                if bx > 246 or bx < 114:
                    continue
                r = float(radii[i]) * 0.55
                up = rng.random() < 0.55
                ang = (-math.pi / 2 + rng.uniform(-1.0, 0.6)) if up else (math.pi / 2 + rng.uniform(0.1, 0.9))
                L = rng.uniform(9, 28) if up else rng.uniform(7, 18)
                ex, ey = bx + L * math.cos(ang), by + L * math.sin(ang)
                mx = (bx + ex) / 2 + rng.uniform(-5, 5)
                my = (by + ey) / 2 + rng.uniform(-5, 2)
                sp, _ = limb((bx, by), (mx, my), (ex, ey), max(r, 0.7), 0.35)
                for _ in range(3):
                    j = int(rng.uniform(0.3, 1.0) * (len(sp) - 1))
                    tx, ty = sp[j]
                    a2 = ang + rng.uniform(-0.9, 0.9)
                    l2 = rng.uniform(4, 10)
                    twigs.append(((tx, ty), (tx + l2 * 0.5 * math.cos(a2), ty + l2 * 0.5 * math.sin(a2) + 1),
                                  (tx + l2 * math.cos(a2), ty + l2 * math.sin(a2) + 2)))
        for p0, p1, p2 in twigs:
            limb(p0, p1, p2, 0.45, 0.2)
        self.limb_list = limbs

        cov = np.zeros((H, W), f32)
        for pts, radii in limbs:
            self._stamp(cov, pts, radii)
        self.branch_cov = cov.copy()
        wood = np.maximum(cov, trunk).astype(f32)
        self.wood = wood
        solid = wood > 0.5
        above = np.roll(solid, 1, axis=0)
        above[0] = False
        self.wood_top = (solid & ~above).astype(f32)

        grain = fbm(N[4], XX / 1.4, YY / 11, 3)
        knots = fbm(N[5], XX / 5, YY / 5, 2)
        side = smooth(0.55 - self.trunk_u) * (trunk > 0)
        light = 0.25 + 0.5 * grain + 0.35 * side + 0.25 * self.wood_top - 0.25 * smooth((knots - 0.65) * 8)
        self.BARK = ramp(light, col(.16, .13, .10), col(.30, .23, .16), col(.48, .38, .28), col(.66, .56, .42))
        self.BARK_w = ramp(light, col(.12, .10, .10), col(.26, .20, .18), col(.40, .33, .30), col(.56, .50, .48))

    def _canopy(self, N):
        near = box_blur(self.branch_cov, 7)
        near = box_blur(near, 6)
        near = near / near.max()
        big = fbm(N[0], XX / 30, YY / 13, 4)
        small = fbm(N[1], XX / 7, YY / 5, 3)
        reach = smooth((XX - 104 - 18 * small) / 24)          # the crown ends in a ragged edge
        lumpy = fbm(N[5], XX / 6, YY / 4, 3)
        top = smooth((52 + 30 * (big - 0.5) + 26 * (lumpy - 0.5) - YY) / 30)
        hug = smooth(1 - np.abs(XX - TRUNK_X) / 34) * smooth((66 - YY) / 22)   # leaves around the trunk
        D = ((0.55 * big + 0.22 * small + 0.65 * near + 0.8 * top + 0.35 * hug) * reach
             - 0.35 * np.exp(-np.hypot(XX - SUN[0], (YY - SUN[1]) * 1.6) / 7))
        self.D = D.astype(f32)
        fol = (D > 0.62) & (YY < 80)
        self.foliage = fol
        self.fol_pts = np.argwhere(fol)
        Ds = box_blur(D, 2)
        lit = np.clip((Ds - np.roll(np.roll(Ds, 3, 0), 3, 1)) * 5 + 0.5, 0, 1)
        sunward = np.exp(-np.hypot(XX - SUN[0], YY - SUN[1]) / 40)
        depth = smooth((D - 0.62) / 0.4)
        clump = fbm(N[4], XX / 16, YY / 9, 3)            # sunlit clumps of leaves
        b = (0.10 + 0.50 * smooth((clump - 0.40) / 0.28) + 0.22 * lit + 0.28 * sunward
             + 0.25 * (small - 0.5) + 0.16 * (self.h2 - 0.5) - 0.14 * depth)
        self.leaf_b = np.clip(b, 0, 1).astype(f32)
        self.LEAF_g = ramp(self.leaf_b, col(.10, .26, .12), col(.20, .44, .18), col(.44, .68, .28),
                           col(.72, .90, .44), col(.90, .99, .68))
        self.LEAF_a = ramp(self.leaf_b, col(.32, .12, .06), col(.60, .22, .07), col(.90, .42, .12),
                           col(1.0, .64, .26), col(1.0, .87, .52))
        self.fall_order = (0.65 * self.h1 + 0.35 * fbm(N[2], XX / 10, YY / 10, 2)).astype(f32)
        self.turn_order = (0.5 * self.h3 + 0.5 * fbm(N[3], XX / 18, YY / 12, 2)).astype(f32)

    def _fronds(self, rng):
        # willow curtains hanging off the limbs and the underside of the crown
        origins = []
        for pts, radii in self.limb_list:
            for _ in range(max(1, len(pts) // 8)):
                px, py = pts[rng.integers(len(pts))]
                if 110 <= px < 248 and 4 < py < 74:
                    origins.append((px, py))
        below = np.roll(self.foliage, -1, axis=0)
        edge = np.argwhere(self.foliage & ~below & (XX < 248))
        for y, x in edge[rng.random(len(edge)) < 0.4]:
            origins.append((float(x), float(y)))
        rng.shuffle(origins)
        J, X0, Y0, L_, PH, HH, SID = [], [], [], [], [], [], []
        for px, py in origins:
            if rng.random() > 0.5 + 0.4 * (px < 170):        # a fuller curtain at the crown's edge
                continue
            end = rng.uniform(92, 128)
            L = int(min(rng.uniform(14, 60), end - py))
            if L < 5:
                continue
            J.append(np.arange(L, dtype=f32))
            X0.append(np.full(L, px, f32))
            Y0.append(np.full(L, py, f32))
            L_.append(np.full(L, L, f32))
            PH.append(np.full(L, rng.uniform(0, 6.28), f32))
            HH.append(rng.random(L).astype(f32))
            SID.append(np.full(L, rng.random(), f32))
        self.fr_j = np.concatenate(J)
        self.fr_x0 = np.concatenate(X0)
        self.fr_y0 = np.concatenate(Y0)
        self.fr_L = np.concatenate(L_)
        self.fr_ph = np.concatenate(PH)
        self.fr_h = np.concatenate(HH)
        sid = np.concatenate(SID)
        frac = self.fr_j / self.fr_L
        self.fr_frac = frac
        b = np.clip(0.30 + 0.35 * (1 - frac) + 0.35 * self.fr_h + 0.25 * sid - 0.15, 0, 1)
        self.fr_g = ramp(b, col(.30, .54, .20), col(.54, .78, .30), col(.80, .95, .50), col(.94, 1.0, .74))
        self.fr_a = ramp(b, col(.42, .10, .02), col(.85, .32, .04), col(1.0, .62, .14), col(1.0, .85, .40))
        self.fr_order = (0.6 * self.fr_h + 0.4 * sid).astype(f32)

    def _meadow(self, N, rng):
        blades = fbm(N[2], XX / 1.3, YY / 0.45, 3)
        broad = fbm(N[3], XX / 40, YY / 9, 3)
        g = np.clip(0.55 * blades + 0.45 * broad + 0.12 * (self.h1 - 0.5), 0, 1)
        self.G_s = ramp(g, col(.22, .46, .22), col(.38, .66, .30), col(.58, .83, .42), col(.82, .96, .62))
        self.G_a = ramp(g, col(.44, .38, .16), col(.72, .62, .28), col(.90, .80, .44), col(.99, .93, .64))
        sn = fbm(N[4], XX / 6, YY / 2, 3)
        self.G_w = ramp(sn, col(.66, .74, .88), col(.84, .89, .97), col(.97, .98, 1.0))
        self.snow_order = (0.55 * fbm(N[5], XX / 7, YY / 3, 3) + 0.3 * self.h1 + 0.1).astype(f32)
        # shade of the crown, the trunk and the gazebo on the grass
        blob = smooth((fbm(N[0], XX / 30, YY / 7, 3) - 0.36) * 4.5)
        region = smooth((XX - 100) / 22) * smooth((276 - XX) / 10) * smooth((YY - SHORE) / 4)
        self.SH_can = (blob * region).astype(f32)
        trunk_sh = smooth(1 - ((XX - 236) / 36) ** 2 - ((YY - 153) / 6) ** 2)
        gz_sh = smooth((1 - ((XX - GZ_X - 8) / 50) ** 2 - ((YY - GZ_BASE - 7) / 4) ** 2) * 2)
        self.SH_fixed = np.maximum(trunk_sh * 0.85, gz_sh * 0.7).astype(f32)
        self.DAP = smooth((fbm(N[1], XX * (8.0 / W), YY / 3, 3) - 0.35) / 0.3)
        # wild flowers, and fallen leaves
        fl = (self.h2 < 0.022) & (YY > SHORE + 3)
        self.fl_y, self.fl_x = np.nonzero(fl)
        palette = np.array([(1, 1, 1), (1, .9, .3), (1, .55, .75), (.75, .7, 1)], f32)
        self.fl_c = palette[rng.integers(0, 4, len(self.fl_y))]
        self.fl_order = rng.random(len(self.fl_y)).astype(f32)
        self.LITTER = ramp(self.h3, col(.50, .16, .04), col(.85, .35, .06), col(.98, .62, .16))

    def _gazebo(self):
        """A little white gazebo on the left bank, drawn box by box."""
        cx, base = GZ_X, GZ_BASE
        X, Y = XI, YI
        dx = XX - cx
        rgb = np.zeros((H, W, 3), f32)
        on = np.zeros((H, W), bool)
        snow = np.zeros((H, W), f32)
        trim = col(.93, .91, .86)
        trim_d = col(.62, .62, .60)
        wood = col(.56, .42, .30)
        wood_l = col(.76, .64, .48)
        roof_c = col(.42, .62, .58)

        def put(m, c, s=0.0):
            rgb[m] = c if np.ndim(c) == 1 else c[m]
            on[m] = True
            snow[m] = s if np.ndim(s) == 0 else s[m]

        # shade under the roof: the lake still shows through, just darker
        self.GZ_inside = ((np.abs(dx) <= 37) & (Y >= 101) & (Y < base)).astype(f32)
        # far side: back posts and back rail, seen through the open sides
        for px in (cx - 21, cx, cx + 21):
            put((np.abs(dx - (px - cx)) < 0.6) & (Y >= 103) & (Y < base), trim_d * 0.7)
        put((Y == 117) & (np.abs(dx) <= 34), trim_d * 0.65)
        put((Y == 127) & (np.abs(dx) <= 34), trim_d * 0.55)
        # the floor and the lattice skirt under it
        plank = np.where((((X // 6) + Y) % 2 == 0)[..., None], wood_l, wood)
        put((np.abs(dx) <= 40) & (Y == base), plank, 0.9)
        put((np.abs(dx) <= 40) & (Y == base + 1), plank * 0.8)
        skirt = (np.abs(dx) <= 40) & (Y >= base + 2) & (Y <= base + 4)
        lat = ((X + Y) % 3 == 0) | ((X - Y) % 3 == 0)
        put(skirt & lat, trim * 0.85)
        put(skirt & ~lat, col(.18, .16, .14))
        # front steps
        put((np.abs(dx) <= 9) & (Y == base + 2), wood_l, 0.9)
        put((np.abs(dx) <= 9) & (Y == base + 3), wood * 0.65)
        put((np.abs(dx) <= 11) & (Y == base + 4), wood_l, 0.9)
        put((np.abs(dx) <= 11) & (Y == base + 5), wood * 0.65)
        # railings, with an opening at the front
        for s0, s1 in ((-34, -19), (-15, -8), (8, 15), (19, 34)):
            span = (dx >= s0) & (dx <= s1)
            put(span & (Y == 120), trim, 1.0)
            put(span & (Y == 121), trim * 0.8)
            put(span & (Y == 135), trim * 0.85, 0.8)
            put(span & (Y > 121) & (Y < 135) & (X % 2 == 0), trim * 0.92)
        # posts, with a base block and a capital
        for off, w in ((-36, 2), (-17, 3), (17, 3), (36, 2)):
            x0 = int(cx + off - w // 2)
            m = (X >= x0) & (X < x0 + w) & (Y >= 103) & (Y < base)
            put(m, trim)
            put(m & (X == x0 + w - 1), trim * 0.72)
            put((X >= x0 - 1) & (X <= x0 + w) & (Y >= base - 2) & (Y < base), trim * 0.85, 0.7)
            put((X >= x0 - 1) & (X <= x0 + w) & (Y >= 103) & (Y < 105), trim)
        # beam and a scalloped valance between the posts
        put((np.abs(dx) <= 38) & (Y >= 101) & (Y <= 102), trim)
        for f0, f1 in ((-36, -17), (-17, 17), (17, 36)):
            mid, half = (f0 + f1) / 2, (f1 - f0) / 2
            span = (dx > f0 + 1) & (dx < f1 - 1)
            ay = np.round(104 + 4 * ((dx - mid) / half) ** 2)
            put(span & (YY == ay), trim * 0.95)
            put(span & (Y >= 103) & (YY < ay) & (X % 3 == 0), trim * 0.85)
        # the roof: concave octagonal cap with shingle courses
        s = np.clip((YY - 63) / 36, 0, 1)
        hw = 43 * s ** 1.35
        roof = (np.abs(dx) <= hw) & (Y >= 64) & (Y <= 98)
        rel = dx / np.maximum(hw, 1e-3)
        facet = np.where(rel < -0.45, 1.0, np.where(rel > 0.45, 0.62, 0.82))
        course = (Y - 64) % 3 == 2
        joint = ((X + ((Y - 64) // 3) * 2) % 5 == 0) & ~course
        shade = facet * np.where(course, 0.68, 1.0) * np.where(joint, 0.85, 1.0)
        ridge = np.abs(np.abs(dx) - 0.45 * hw) < 0.6
        shade = np.where(ridge, 1.2, shade) * (0.92 + 0.16 * self.h1)
        put(roof, roof_c * shade[..., None], np.where(course, 0.55, 0.95) * np.where(rel > 0.45, 0.8, 1.0))
        put((np.abs(dx) <= 44) & (Y == 99), roof_c * 0.6, 0.9)
        put((np.abs(dx) <= 44) & (Y == 100), trim)
        # a small cupola and finial on top
        put((np.abs(dx) <= 3) & (Y >= 57) & (Y <= 63), trim)
        put((np.abs(dx) <= 1) & (Y >= 59) & (Y <= 61), col(.20, .20, .22))
        put((np.abs(dx) <= (YY - 52)) & (Y >= 53) & (Y <= 56), roof_c, 0.9)
        put((X == int(cx)) & (Y >= 48) & (Y <= 52), trim_d)
        # a lantern hanging from the middle of the roof
        put((X == int(cx)) & (Y >= 103) & (Y <= 108), col(.18, .18, .18))
        put((np.abs(dx) <= 1) & (Y == 109), col(.20, .18, .16))
        put((np.abs(dx) <= 1) & (Y >= 110) & (Y <= 112), col(1.0, .84, .50))
        self.GZ, self.GZ_on, self.GZ_snow = rgb, on, snow
        dist = np.hypot(XX - cx, (YY - 111) * 1.2)
        self.GZ_glow = (np.exp(-dist / 2.2) * 0.7 + np.exp(-dist / 10) * 0.22).astype(f32)

    def _light(self):
        sx, sy = SUN
        ang = np.arctan2(XX - sx, YY - sy)
        self.ray_idx = np.clip((ang + math.pi / 2) / math.pi * 2047, 0, 2047).astype(np.int32)
        self.cone = (np.exp(-(ang / 0.55) ** 2) * smooth((YY - sy - 3) / 18)
                     * (1 - smooth((YY - 118) / 16))).astype(f32)
        dist = np.hypot(XX - sx, (YY - sy) * 1.3)
        self.glow = (np.exp(-dist / 3.0) * 0.75 + np.exp(-dist / 16) * 0.16).astype(f32)

    # ------------------------------------------------------------------ motion
    def step(self, t, dt):
        S = Season(t, self.year)
        rng = self.rng

        n = rng.poisson(50 * S.falling * dt)
        if n and len(self.fol_pts):
            pick = self.fol_pts[rng.integers(0, len(self.fol_pts), n)]
            hue = rng.random(n)
            self.leaves.add(
                x0=pick[:, 1] + rng.random(n), y=pick[:, 0].astype(f32),
                vy=rng.uniform(9, 15, n), amp=rng.uniform(1.5, 4.0, n),
                freq=rng.uniform(1.1, 2.3, n), ph=rng.uniform(0, 6.28, n),
                land=rng.uniform(LAKE_TOP + 2, H, n),
                r=0.80 + 0.2 * hue, g=0.22 + 0.45 * hue, b=0.04 + 0.12 * hue)

        n = rng.poisson(240 * S.snowfall * dt)
        if n:
            kind = rng.choice(3, n, p=[0.5, 0.38, 0.12])
            vy = np.choose(kind, [rng.uniform(7, 11, n), rng.uniform(12, 18, n), rng.uniform(24, 32, n)])
            land = np.choose(kind, [rng.uniform(LAKE_TOP, SHORE + 6, n),
                                    rng.uniform(LAKE_TOP + 10, H, n), np.full(n, H + 3.0)])
            self.flakes.add(
                x0=rng.uniform(-25, W + 5, n), y=np.full(n, -2.0), vy=vy,
                amp=rng.uniform(0.8, 3.0, n), freq=rng.uniform(0.6, 1.5, n),
                ph=rng.uniform(0, 6.28, n), land=land, kind=kind.astype(f32))

        for p in (self.leaves, self.flakes):
            p.age = p.age + dt
            p.y = p.y + p.vy * dt
            p.keep(p.y < p.land)
        if S.leaf_fade <= 0:
            self.leaves.keep(np.zeros(len(self.leaves.y), bool))
        if S.flake_fade <= 0:
            self.flakes.keep(np.zeros(len(self.flakes.y), bool))

        # now and then a fish rises
        if S.ice < 0.5 and rng.random() < 0.18 * dt:
            self.rings.append((rng.uniform(100, 250), rng.uniform(LAKE_TOP + 6, SHORE - 6), t))
        self.rings = [r for r in self.rings if 0 <= t - r[2] < 3.2]

    # ------------------------------------------------------------------ picture
    def frame(self, t):
        S = Season(t, self.year)
        N = self.N
        wd = wind(t)
        grey, sun, lf = S.grey, S.sun, S.leaf

        # sky, mountains, far trees
        img = self.BG_s * (1 - grey) + self.BG_w * grey
        img = img + (self.BG_a - self.BG_s) * (S.autumn * (1 - grey) * 0.8)
        self._birds(img, t)

        # the lake: mirrors the sky, ripples drift, the sun's path shines
        y0, y1 = LAKE_TOP, self.ly1
        XL, YL = XX[y0:y1], YY[y0:y1]
        base = self.W_s[y0:y1] * (1 - grey) + self.W_w[y0:y1] * grey
        wob = (1.4 * np.sin(YL * 0.85 + t * 1.6) + 0.7 * np.sin(YL * 0.31 - t * 0.8 + XL * 0.04)) * (0.5 + self.wd[y0:y1])
        sx = np.clip(np.round(XL + wob), 0, W - 1).astype(np.int32)
        refl = img[self.refl_y[y0:y1], sx] * 0.9
        k = self.refl_k[y0:y1, :, None]
        water = base * (1 - k) + refl * k
        rip = 0.6 * roll_smooth(self.R1[y0:y1], t * 2.0) + 0.4 * roll_smooth(self.R2[y0:y1], -t * 3.0)
        water = water * (0.80 + 0.40 * rip)[..., None]
        tw = smooth((np.sin(t * self.tw_speed[y0:y1] + self.tw_phase[y0:y1]) - 0.5) / 0.5)
        path = self.path[y0:y1] * sun
        crest = smooth((rip - 0.58) * 4)
        sparkle = (self.h2[y0:y1] < 0.55 * path * (0.4 + rip)) * tw            # the sun's glittering path
        shine = (self.h2[y0:y1] < 0.035 * (0.3 + crest)) * tw * (0.5 + 0.5 * sun) * (1 - S.ice)
        light = (0.10 * crest * (0.6 + 0.4 * sun)                             # light on every ripple
                 + 0.22 * path * crest + 0.10 * path)
        water = water + col(1, 1, .94) * (0.9 * sparkle + 0.65 * shine + light)[..., None]
        if S.ice > 0:
            ice = smooth((S.ice * 0.75 - self.ice_order[y0:y1]) * 3)
            water = mix(water, mix(col(.70, .78, .88), col(.90, .94, .98), self.h1[y0:y1]), ice * 0.9)
        edge = (np.abs(YL - self.shore[None, :] + 1) < 0.8) & (self.h2[y0:y1] < 0.6)
        water = np.where(edge[..., None], water * 0.7 + 0.3 * col(.85, .92, .85), water)
        img[y0:y1] = np.where(self.lake[y0:y1, :, None], water, img[y0:y1])
        self._rings(img, t)

        # the meadow
        m0 = self.my0
        g = self.G_s[m0:] * (1 - S.dry) + self.G_a[m0:] * S.dry
        dap = roll_smooth(self.DAP[m0:], wd * 3)
        shadow = self.SH_can[m0:] * (0.35 + 0.65 * dap) * (0.2 + 0.8 * lf)
        shadow = np.maximum(shadow, self.SH_fixed[m0:])
        shade = 1 - 0.48 * shadow * (0.35 + 0.65 * sun)
        g = g * shade[..., None]
        if S.litter > 0:
            lit = self.h2[m0:] < 0.35 * S.litter
            g = np.where(lit[..., None], self.LITTER[m0:] * shade[..., None], g)
        if S.snow > 0:
            cover = smooth((S.snow * 1.35 - self.snow_order[m0:]) * 4)
            snow = self.G_w[m0:] * (1 - 0.3 * shadow)[..., None]
            g = mix(g, snow, cover)
        img[m0:] = np.where(self.meadow[m0:, :, None], g, img[m0:])
        if S.bloom > 0:
            on = self.fl_order < S.bloom * 0.9 - S.snow
            fy, fx = self.fl_y[on], self.fl_x[on]
            img[fy, fx] = self.fl_c[on] * (0.75 + 0.25 * sun)

        # rays from the gap in the leaves
        lut = vnoise(N[5], np.arange(2048, dtype=f32) * 0.035 + t * 0.07, np.full(2048, t * 0.04, f32)) ** 2.2
        rays = lut[self.ray_idx] * self.cone
        amt = sun * (0.25 + 0.75 * max(lf, S.autumn * 0.6))
        img = img + col(1, .96, .78) * ((0.46 * rays + 0.10 * self.cone) * amt)[..., None]

        # the gazebo, its lantern glowing warmer in the cold months
        img = img * (1 - self.GZ_inside * 0.25 * (0.5 + 0.5 * sun))[..., None]
        gz = self.GZ * (0.62 + 0.38 * sun)
        if S.snow > 0:
            gz = mix(gz, col(.94, .96, 1.0), self.GZ_snow * S.snow * 0.92)
        img = np.where(self.GZ_on[..., None], gz, img)
        lamp = (0.3 + 0.6 * grey + 0.2 * S.autumn) * (0.93 + 0.07 * math.sin(t * 2.3) * math.sin(t * 1.7))
        img = img + col(1, .74, .38) * (self.GZ_glow * lamp)[..., None]

        # trunk, limbs, twigs
        bark = self.BARK * (1 - grey) + self.BARK_w * grey
        bark = bark * (0.65 + 0.35 * sun)
        if S.snow > 0:
            bark = mix(bark, col(.93, .95, 1.0), self.wood_top * S.snow * 0.9)
        img = mix(img, bark, self.wood)

        # the crown: each box turns, then lets go, in its own time
        on = self.foliage & (self.fall_order < lf * 1.001)
        aut = np.clip((S.autumn * 1.5 - self.turn_order) * 2.5, 0, 1)
        leaf = mix(self.LEAF_g, self.LEAF_a, aut)
        shimmer = 1 + 0.08 * np.sin(t * 1.2 + XX * 0.15 + YY * 0.1 + self.h2 * 6) + 0.05 * wd * (self.h1 - 0.5)
        leaf = leaf * (shimmer * (0.6 + 0.4 * sun))[..., None]
        img = np.where(on[..., None], leaf, img)

        # willow curtains swaying in the breeze
        frac = self.fr_frac
        fx = self.fr_x0 + frac ** 1.3 * (2.4 * wd + 0.8 * np.sin(t * 1.2 + self.fr_ph + self.fr_j * 0.12))
        fy = self.fr_y0 + self.fr_j
        ix = np.round(fx).astype(np.int32)
        iy = np.round(fy).astype(np.int32)
        ok = (ix >= 1) & (ix < W) & (iy >= 0) & (iy < H)
        leafy = self.fr_order < lf
        a = np.clip((S.autumn * 1.5 - self.fr_h * 0.6 - 0.2) * 2.5, 0, 1)[:, None]
        fcol = (self.fr_g + (self.fr_a - self.fr_g) * a) * (0.6 + 0.4 * sun)
        m = ok & leafy
        img[iy[m], ix[m]] = fcol[m]
        m2 = m & (self.fr_h < 0.35)
        img[iy[m2], ix[m2] - 1] = fcol[m2] * 0.75
        twig = ok & ~leafy & (self.fr_h < 0.7)
        tc = mix(col(.36, .27, .20), col(.55, .48, .44), grey) * (0.7 + 0.3 * sun)
        img[iy[twig], ix[twig]] = img[iy[twig], ix[twig]] * 0.35 + tc * 0.65

        self._swing(img, t, S, wd)

        # the light itself, glowing through the gap
        img = img + col(1, .97, .85) * (self.glow * sun * (0.45 + 0.55 * lf))[..., None]

        self._particles(img, t, S)
        self._butterflies(img, t, S)
        # a soft mint grade: lift the shadows towards mint and brighten a little
        lift = mix(col(.10, .18, .14), col(.10, .14, .16), grey)
        img = lift + img * (1.06 - lift)
        img = img * self.vign[..., None]
        return np.clip(img, 0, 1.5), S

    # ------------------------------------------------------------------ details
    def _swing(self, img, t, S, wd):
        th = 0.045 * math.sin(2 * math.pi * t / 4.6) + 0.008 * wd
        self.swing_deg = math.degrees(th)
        pts = self.limb_a[0]
        ends = []
        for rx in ROPES_X:
            i = int(np.argmin(np.abs(pts[:, 0] - rx)))
            ty = float(pts[i, 1]) + 2
            L = SEAT_Y - ty
            ys = np.arange(int(ty), int(ty + L * math.cos(th)) + 1)
            xs = np.round(rx + (ys - ty) * math.tan(th)).astype(np.int32)
            m = (xs >= 0) & (xs < W) & (ys >= 0) & (ys < H)
            ys, xs = ys[m], xs[m]
            twist = np.where(ys % 3 == 0, 0.75, 1.0)[:, None]
            rope = mix(col(.92, .80, .58), col(.82, .80, .76), S.grey) * (0.65 + 0.35 * S.sun) * twist
            img[ys, xs] = img[ys, xs] * 0.15 + rope * 0.85
            ends.append((rx + L * math.sin(th), ty + L * math.cos(th)))
        x0 = int(round(ends[0][0])) - 5
        x1 = int(round(ends[1][0])) + 6
        y = int(round((ends[0][1] + ends[1][1]) / 2))
        top = mix(col(.68, .50, .30), col(.94, .96, 1.0), S.snow * 0.9) * (0.7 + 0.3 * S.sun)
        img[y, x0:x1] = top
        img[y + 1, x0:x1] = col(.42, .28, .16) * (0.7 + 0.3 * S.sun)
        img[y + 2, x0 + 1:x1 - 1] = col(.25, .16, .09)
        img[y + 3, x0 + 2:x1 - 2] *= 0.6

    def _rings(self, img, t):
        for x, y, t0 in self.rings:
            age = t - t0
            if not 0 <= age < 3.2:
                continue
            r = 1.5 + age * 5.5
            fade = (1 - age / 3.2) ** 1.5
            n = int(16 + r * 4)
            a = np.linspace(0, 2 * np.pi, n, endpoint=False)
            xs = np.round(x + r * np.cos(a)).astype(np.int32)
            ys = np.round(y + r * 0.32 * np.sin(a)).astype(np.int32)
            m = (xs >= 0) & (xs < W) & (ys >= LAKE_TOP) & (ys < H)
            m &= self.lake[np.clip(ys, 0, H - 1), np.clip(xs, 0, W - 1)]
            img[ys[m], xs[m]] = img[ys[m], xs[m]] + 0.4 * fade

    def _birds(self, img, t):
        period = 30.0
        ph = (t % period) / 16.0
        if ph >= 1:
            return
        bx = -20 + ph * (W + 40)
        by = 34 + 5 * math.sin(ph * 4)
        flap = int(t * 4) % 2
        c = col(.20, .22, .26)
        for ox, oy in ((0, 0), (-6, -2), (-6, 3), (-12, -4), (-12, 5), (-18, 7)):
            x, y = int(bx + ox), int(by + oy + math.sin(t * 0.9 + ox) * 0.6)
            for dx, dy in ((0, 0), (-1, -1 + flap), (1, -1 + flap)):
                if 0 <= x + dx < W and 0 <= y + dy < H:
                    img[y + dy, x + dx] = img[y + dy, x + dx] * 0.3 + c * 0.7

    def _particles(self, img, t, S):
        p = self.leaves
        if len(p.y):
            px = np.round(p.x(t)).astype(np.int32)
            py = np.round(p.y).astype(np.int32)
            m = (px >= 0) & (px < W) & (py >= 0) & (py < H)
            turn = (0.75 + 0.25 * np.sin(p.age * 3 + p.ph))[:, None]
            a = S.leaf_fade
            c = np.stack([p.r, p.g, p.b], 1) * turn
            img[py[m], px[m]] = img[py[m], px[m]] * (1 - a) + c[m] * a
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
        for k, (cx, cy, c) in enumerate(((140, 146, col(1, .95, .55)), (200, 150, col(1, 1, 1)))):
            x = cx + 40 * math.sin(t * 0.27 + k * 2) + 12 * math.sin(t * 0.85 + k)
            y = cy + 7 * math.sin(t * 0.4 + k * 3) + 2.5 * math.sin(t * 1.7)
            xi, yi = int(round(x)), int(round(y))
            open_ = math.sin(t * 13 + k) > 0
            dots = ((-1, 0), (1, 0), (0, 0)) if open_ else ((0, -1), (0, 0))
            for dx, dy in dots:
                if 0 <= xi + dx < W and 0 <= yi + dy < H:
                    img[yi + dy, xi + dx] = c


# ----------------------------------------------------------------------------
# drawing the boxes
# ----------------------------------------------------------------------------
HUD_H = 30
HAZE = 0.44          # how much soft haze lies over the boxes


class Renderer:
    def __init__(self, cell):
        import pygame
        self.pg = pygame
        self.cell = cell
        self.w, self.h = W * cell, H * cell
        # one square box per cell, with a thin dark line between boxes
        m = np.full((cell, cell), 1.0 - HAZE, f32)
        if cell >= 3:
            m[-1, :] *= 0.40      # soft lines between the boxes
            m[:, -1] *= 0.40
        mask = (np.tile(m, (H, W)) * 255).astype(np.uint8)
        self.mask = pygame.surfarray.make_surface(np.repeat(mask.T[..., None], 3, 2))
        self.font = pygame.font.SysFont("consolas,menlo,dejavusansmono,monospace", 13)

    def _surf(self, a):
        return self.pg.surfarray.make_surface((np.clip(a, 0, 1) * 255).astype(np.uint8).swapaxes(0, 1))

    def picture(self, img):
        pg = self.pg
        c = np.clip(img, 0, 1)
        surf = pg.transform.scale(self._surf(c), (self.w, self.h))
        surf.blit(self.mask, (0, 0), special_flags=pg.BLEND_MULT)
        # soft haze + a little glow, smoothly scaled up over the boxes
        shine = np.clip((np.clip(img, 0, None) - 0.70) * 1.4, 0, 1)
        # a wide, gentle bloom: shrink the bright parts right down, then stretch them back
        small = pg.transform.smoothscale(self._surf(shine), (W // 6, H // 6))
        wide = pg.surfarray.array3d(pg.transform.smoothscale(small, (W, H))).swapaxes(0, 1) / 255.0
        over = c * HAZE + shine * 0.3 + wide * 0.6
        surf.blit(pg.transform.smoothscale(self._surf(over), (self.w, self.h)), (0, 0),
                  special_flags=pg.BLEND_ADD)
        return surf

    def hud(self, width, S, t, fps, paused, swing_deg, song, alpha=255):
        pg = self.pg
        surf = pg.Surface((width, HUD_H), pg.SRCALPHA)
        surf.fill((9, 20, 16, alpha))
        pg.draw.rect(surf, (30, 50, 42), (0, 0, width, 2))
        pg.draw.rect(surf, (120, 190, 140), (0, 0, int(width * S.phase / 4), 2))
        x = 10
        for name in SEASONS:
            on = name == S.name
            txt = self.font.render(name, True, (210, 235, 200) if on else (75, 105, 90))
            if on:
                pg.draw.rect(surf, (38, 78, 58), (x - 4, 7, txt.get_width() + 8, 17), border_radius=3)
            surf.blit(txt, (x, 8))
            x += txt.get_width() + 16
        info = f"leaves {S.leaf * 100:3.0f}%   snow {S.snow * 100:3.0f}%   swing {swing_deg:+.1f}\u00b0"
        if song:
            info += f"   \u266a {song}"
        surf.blit(self.font.render(info, True, (120, 160, 135)), (x + 18, 8))
        state = "paused" if paused else f"{fps:4.1f} fps"
        r = self.font.render(f"t {t:6.1f}s   {state}", True, (150, 185, 160))
        surf.blit(r, (width - r.get_width() - 10, 8))
        return surf


# ----------------------------------------------------------------------------
# music
# ----------------------------------------------------------------------------
def find_music(explicit=None, scene="lakeside"):
    """The songs for a scene: music/<scene>/ if that folder exists, otherwise the songs in music/."""
    if explicit:
        if os.path.isfile(explicit):
            return [explicit]
        dirs = [explicit]
    else:
        b = base_dir()
        dirs = [os.path.join(d, "music") for d in (b, os.path.dirname(b), os.path.dirname(os.path.dirname(b)))]

    def songs(d):
        return sorted(os.path.join(d, f) for f in os.listdir(d) if f.lower().endswith(AUDIO_EXT))

    for d in dirs:
        if os.path.isdir(d):
            own = os.path.join(d, scene)
            files = songs(own) if os.path.isdir(own) else songs(d)
            if files:
                return files
    return []


# ----------------------------------------------------------------------------
# the scenes, and taking turns between them
# ----------------------------------------------------------------------------
SCENE_NAMES = ("lakeside", "terrace", "vishnu")       # a new scene: a module <name>.py with SceneClass in it


def scene_class(name):
    if name == "lakeside":
        return Scene
    import importlib
    return importlib.import_module(name).SceneClass


def next_scene(order):
    """The screensaver shows the scenes in turn: each time it starts, the next one.
    The turn is kept in a small file next to settings.ini, so it carries on after a restart."""
    order = [n for n in order if n] or ["lakeside"]
    ini = find_file("settings.ini")
    state = os.path.join(os.path.dirname(ini) if ini else base_dir(), ".next_scene")
    try:
        with open(state, encoding="utf-8") as f:
            last = f.read().strip()
        i = (order.index(last) + 1) % len(order) if last in order else 0
    except (OSError, ValueError):
        i = 0
    try:
        with open(state, "w", encoding="utf-8") as f:
            f.write(order[i])
    except OSError as e:
        print("could not save the turn:", e)
    return order[i]


class Music:
    """Plays the songs it finds, one after another, looping forever.

    The picture keeps time with the song: the seasons go round a whole number
    of times during each song, and start again together with it."""

    def __init__(self, pygame, files, volume=0.6):
        self.pg = pygame
        self.files = files
        self.ok = False
        self.i = 0
        self.vol = volume
        self.muted = False
        self.length = 0.0
        self.lengths = {}
        self.started = False       # set each time a song starts; the main loop resets the seasons
        if not files:
            return
        try:
            pygame.mixer.init()
        except pygame.error as e:
            print("no audio:", e)
            return
        self.END = pygame.USEREVENT + 1
        pygame.mixer.music.set_endevent(self.END)
        pygame.mixer.music.set_volume(volume)
        self.ok = True
        self._play()

    def _song_length(self, path):
        if path not in self.lengths:
            try:
                self.lengths[path] = self.pg.mixer.Sound(path).get_length()
            except self.pg.error:
                self.lengths[path] = 0.0
        return self.lengths[path]

    def _play(self):
        path = self.files[self.i]
        try:
            self.length = self._song_length(path)
            self.pg.mixer.music.load(path)
            self.pg.mixer.music.play(0, fade_ms=2500)
            self.started = True
        except self.pg.error as e:
            print("could not play", path, "-", e)
            self.ok = False

    def position(self):
        """Seconds into the current song."""
        return max(self.pg.mixer.music.get_pos(), 0) / 1000.0

    def year_for(self, wanted):
        """A year close to `wanted` seconds that fits the song a whole number of times."""
        if not self.ok or self.length <= 0:
            return wanted
        return self.length / max(1, round(self.length / wanted))

    def fade_out(self, ms):
        if self.ok:
            self.pg.mixer.music.fadeout(ms)

    def pause(self, on):
        if self.ok:
            if on:
                self.pg.mixer.music.pause()
            else:
                self.pg.mixer.music.unpause()

    @property
    def name(self):
        if not self.ok:
            return ""
        return os.path.splitext(os.path.basename(self.files[self.i]))[0] + (" (muted)" if self.muted else "")

    def event(self, e):
        if self.ok and e.type == self.END:          # song over: next one (or the same again)
            self.i = (self.i + 1) % len(self.files)
            self._play()

    def toggle_mute(self):
        if self.ok:
            self.muted = not self.muted
            self.pg.mixer.music.set_volume(0 if self.muted else self.vol)

    def change(self, d):
        if self.ok:
            self.vol = float(np.clip(self.vol + d, 0, 1))
            self.muted = False
            self.pg.mixer.music.set_volume(self.vol)


# ----------------------------------------------------------------------------
# Windows screensaver support: /s show, /c settings, /p preview
# ----------------------------------------------------------------------------
def screensaver_mode():
    if len(sys.argv) > 1:
        a = sys.argv[1].lower()
        if a[:1] in "/-" and a[1:2] in ("s", "c", "p"):
            return a[1]
    if getattr(sys, "frozen", False) and sys.executable.lower().endswith(".scr"):
        return "c"
    return None


def dpi_aware():
    if sys.platform == "win32":
        import ctypes
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            try:
                ctypes.windll.user32.SetProcessDPIAware()
            except Exception:
                pass


def find_file(name):
    """Look for a file next to the program, or one or two folders up (for the screensaver)."""
    b = base_dir()
    for d in (b, os.path.dirname(b), os.path.dirname(os.path.dirname(b))):
        p = os.path.join(d, name)
        if os.path.exists(p):
            return p
    return None


def load_settings():
    s = {"lock_when_closed": False, "off_after_minutes": 60.0, "off_action": "hibernate",
         "scenes": list(SCENE_NAMES)}
    path = os.environ.get("LAKESIDE_SETTINGS") or find_file("settings.ini")
    if path and os.path.isfile(path):
        cp = configparser.ConfigParser(inline_comment_prefixes=(";", "#"))
        try:
            cp.read(path, encoding="utf-8")
            sec = cp["screensaver"]
            s["lock_when_closed"] = sec.getboolean("lock_when_closed", fallback=s["lock_when_closed"])
            s["off_after_minutes"] = sec.getfloat("off_after_minutes", fallback=s["off_after_minutes"])
            s["off_action"] = sec.get("off_action", fallback=s["off_action"]).strip().lower()
            names = [n.strip().lower() for n in sec.get("scenes", fallback="").split(",") if n.strip()]
            if names:
                s["scenes"] = names
        except (configparser.Error, ValueError, KeyError) as e:
            print("settings.ini:", e)
    return s


def lock_workstation():
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.user32.LockWorkStation()


def power_off(action):
    """Turn the laptop off: hibernate (default), sleep, or shutdown."""
    if sys.platform != "win32":
        return
    import ctypes
    import subprocess
    no_window = 0x08000000
    if action == "shutdown":
        subprocess.run(["shutdown", "/s", "/t", "0"], creationflags=no_window)
    elif action == "sleep":
        # on Modern Standby laptops, switching the screen off sends them to standby
        ctypes.windll.user32.PostMessageW(0xFFFF, 0x0112, 0xF170, 2)
    else:
        r = subprocess.run(["shutdown", "/h"], creationflags=no_window)
        if r.returncode != 0:                     # hibernate is switched off: fall back to sleep
            ctypes.windll.user32.PostMessageW(0xFFFF, 0x0112, 0xF170, 2)


def message(text):
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.user32.MessageBoxW(0, text, "Lakeside", 0x40)
    else:
        print(text)


# ----------------------------------------------------------------------------
def main():
    saver = screensaver_mode()
    if saver == "p":                 # the little preview in Screen Saver Settings
        return
    if saver == "c":
        message("Lakeside screensaver\n\nThe scenes take turns: each time the screensaver starts,\n"
                "it shows the next one. Settings are in settings.ini.\n"
                "Each scene's songs go in its own folder: music\\lakeside, music\\terrace, music\\vishnu.")
        return

    ap = argparse.ArgumentParser(description="Animated dot-matrix lakeside through the seasons.")
    ap.add_argument("--window", action="store_true", help="run in a window instead of fullscreen")
    ap.add_argument("--cell", type=int, default=0, help="pixels per box (default: fit the screen)")
    ap.add_argument("--year", type=float, default=40.0, help="seconds for a full year (default 40)")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--music", help="a song file or a folder of songs (default: the 'music' folder)")
    ap.add_argument("--volume", type=float, default=0.6)
    ap.add_argument("--mute", action="store_true", help="no music")
    ap.add_argument("--scene", choices=SCENE_NAMES, help="which scene (the screensaver takes turns)")
    ap.add_argument("--shot", help="save one picture to this PNG and exit (no window)")
    ap.add_argument("--at", type=float, default=0.0, help="time in seconds for --shot")
    args = ap.parse_args([] if saver else None)

    if args.shot:
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    else:
        dpi_aware()
    if saver == "s":
        os.environ["SDL_VIDEO_ALLOW_SCREENSAVER"] = "1"     # keep Windows' power timers working
    settings = load_settings()
    import pygame
    pygame.init()

    if args.shot:
        scene = Scene(seed=args.seed, year=args.year)
        ren = Renderer(args.cell or 4)
        dt = 1.0 / args.fps
        t = 0.0
        while t < args.at:
            scene.step(t, dt)
            t += dt
        img, S = scene.frame(args.at)
        out = pygame.Surface((ren.w, ren.h + HUD_H))
        out.blit(ren.picture(img), (0, 0))
        out.blit(ren.hud(ren.w, S, args.at, args.fps, False, scene.swing_deg, ""), (0, ren.h))
        pygame.image.save(out, args.shot)
        print("saved", args.shot, "-", S.name)
        return

    fullscreen = saver == "s" or not args.window
    info = pygame.display.Info()
    if fullscreen:
        screen = pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
        sw, sh = screen.get_size()
        cell = args.cell or max(2, math.ceil(max(sw / W, sh / H)))      # fill the screen
        pygame.mouse.set_visible(False)
    else:
        cell = args.cell or max(2, min(6, (info.current_h - 150) // H, (info.current_w - 40) // W))
        sw, sh = W * cell, H * cell + HUD_H
        screen = pygame.display.set_mode((sw, sh))
    pygame.display.set_caption("lakeside")
    screen.fill((0, 0, 0))
    pygame.display.flip()

    name = next_scene(settings["scenes"]) if saver == "s" else (args.scene or "lakeside")
    try:
        cls = scene_class(name)
    except (ImportError, AttributeError) as e:
        print("scene", name, "not found:", e)
        name, cls = "lakeside", Scene
    scene = cls(seed=args.seed, year=args.year) if cls is Scene else cls(year=args.year)
    pygame.display.set_caption(name)
    ren = Renderer(cell)
    ox, oy = (ren.w - sw) // 2, (ren.h - sh) // 2 if fullscreen else 0
    music = Music(pygame, [] if args.mute else find_music(args.music, name), args.volume)

    # the next picture is worked out on a second core while this one is drawn
    from concurrent.futures import ThreadPoolExecutor
    worker = ThreadPoolExecutor(1)

    def load_scene(name):
        try:
            cls = scene_class(name)
        except (ImportError, AttributeError) as e:
            print("scene", name, "not found:", e)
            name, cls = "lakeside", Scene
        return name, (cls(seed=args.seed, year=args.year) if cls is Scene else cls(year=args.year))

    def advance(t, step, year):
        scene.year = year
        if step > 0:
            scene.step(t, step)
        img, S = scene.frame(t)
        return img, S, scene.swing_deg

    def finish(lock=False):
        worker.shutdown(wait=True, cancel_futures=True)
        pygame.quit()
        if saver == "s" and lock:
            lock_workstation()

    year = music.year_for(args.year)
    pending = worker.submit(advance, 0.0, 0.0, year)
    clock = pygame.time.Clock()
    t, offset, paused, shots = 0.0, 0.0, False, 0
    show_hud = not fullscreen
    started = pygame.time.get_ticks()
    moved = 0
    while True:
        dt = clock.tick(args.fps) / 1000.0
        for e in pygame.event.get():
            music.event(e)
            if e.type == pygame.QUIT:
                finish(lock=settings["lock_when_closed"])
                return
            if saver == "s":
                # a screensaver closes on any key, click, or real mouse movement
                if pygame.time.get_ticks() - started < 1200:
                    continue
                if e.type == pygame.MOUSEMOTION:
                    moved += abs(e.rel[0]) + abs(e.rel[1])
                    if moved < 12:
                        continue
                if e.type in (pygame.MOUSEMOTION, pygame.KEYDOWN, pygame.MOUSEBUTTONDOWN, pygame.MOUSEWHEEL):
                    finish(lock=settings["lock_when_closed"])     # you're back: straight to your screen
                    return
                continue
            if e.type == pygame.KEYDOWN:
                if e.key == pygame.K_ESCAPE:
                    finish()
                    return
                quarter = year / 4
                if e.key == pygame.K_SPACE:
                    paused = not paused
                    music.pause(paused)
                elif e.key in (pygame.K_RIGHT, pygame.K_LEFT):
                    k = 1 if e.key == pygame.K_RIGHT else -1
                    target = max(0.0, (math.floor(t / quarter) + k) * quarter)
                    offset += target - t
                    t = target
                elif e.key == pygame.K_n:
                    # the next scene, with its own song, without closing
                    pending.result()
                    order = [n for n in settings["scenes"] if n in SCENE_NAMES] or list(SCENE_NAMES)
                    name = order[(order.index(name) + 1) % len(order)] if name in order else order[0]
                    name, scene = load_scene(name)
                    pygame.display.set_caption(name)
                    was_muted, vol = music.muted, music.vol
                    if music.ok:
                        pygame.mixer.music.set_endevent()
                        pygame.mixer.music.stop()
                    music = Music(pygame, [] if args.mute else find_music(args.music, name), vol)
                    if was_muted:
                        music.toggle_mute()
                    music.started = False
                    year = music.year_for(args.year)
                    t, offset, paused = 0.0, 0.0, False
                    pending = worker.submit(advance, 0.0, 0.0, year)
                elif e.key == pygame.K_h:
                    show_hud = not show_hud
                elif e.key == pygame.K_m:
                    music.toggle_mute()
                elif e.key in (pygame.K_EQUALS, pygame.K_PLUS, pygame.K_KP_PLUS):
                    music.change(0.1)
                elif e.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                    music.change(-0.1)
                elif e.key == pygame.K_s:
                    shots += 1
                    name = os.path.join(base_dir(), f"lakeside_{shots:03d}.png")
                    pygame.image.save(screen, name)
                    print("saved", name)
        off_after = settings["off_after_minutes"]
        if saver == "s" and off_after > 0 and pygame.time.get_ticks() - started >= off_after * 60000:
            # nobody has come back: fade the song out, lock, and turn the laptop off
            music.fade_out(2500)
            pygame.time.wait(2600)
            finish(lock=True)
            power_off(settings["off_action"])
            return
        if music.started:            # a song (re)started: the seasons begin again with it
            music.started = False
            year = music.year_for(args.year)
            t, offset = 0.0, 0.0
        img, S, swing = pending.result()
        shown_t = t
        step = 0.0
        if not paused:
            new_t = max(0.0, music.position() + offset) if music.ok else t + min(dt, 0.1)
            step = min(max(new_t - t, 0.0), 0.1)
            t = new_t
        pending = worker.submit(advance, t, step, year)
        pic = ren.picture(img)
        if fullscreen:
            screen.blit(pic, (-ox, -oy))
            if show_hud:
                screen.blit(ren.hud(sw, S, shown_t, clock.get_fps(), paused, swing, music.name, 190),
                            (0, sh - HUD_H))
        else:
            screen.blit(pic, (0, 0))
            screen.blit(ren.hud(sw, S, shown_t, clock.get_fps(), paused, swing, music.name), (0, ren.h))
        pygame.display.flip()


if __name__ == "__main__":
    main()
