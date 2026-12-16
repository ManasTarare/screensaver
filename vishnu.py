#!/usr/bin/env python3
"""
Vishnu - the third dot-matrix scene of the screensaver (it takes turns with the others).

Made from your own picture of Lord Vishnu in the cosmos (art/vishnu.webp): the picture
is turned into the same grid of small boxes as the other scenes and brought to life.
The view drifts slowly closer and back, the nebulae shimmer and drift, the stars
twinkle, the Sudarshana Chakra glows and flashes, light pulses from his chest, the
cloth flowing to the right ripples in the cosmic wind, and golden sparkles rise.

The picture is yours and stays on this laptop: art/ is not shared in the repository.

  python vishnu.py --sheet vishnu.png        four moments in one picture
  python vishnu.py --shot one.png --at 12    one picture
  python vishnu.py --video vishnu.mp4        a preview video, with its song
  python vishnu.py [--window]                watch it live, with its song from music/vishnu
"""
import argparse
import math
import os
import subprocess
import sys

import numpy as np

import lakeside as L
from lakeside import W, H, f32, XX, YY, smooth, col, mix, noise_table, vnoise, fbm, roll_smooth, Season

ART = os.path.join("art", "vishnu.webp")
# the picture itself (without the blurred bands at its sides), in the 1920 x 1080 screenshot
PIC_X0, PIC_X1 = 240, 1680
# places in the screenshot
CHAKRA = (745, 80, 105, 70)          # centre x, y and half width, half height of the disc
CHEST = (965, 495)
HEAD = (955, 300)
CLOTH = (1130, 1680, 430, 680)       # the flowing cloth on the right: x0, x1, y0, y1
FIG_X = 960                          # the figure's centre line


class Mood:
    """What the player's status line shows."""

    def __init__(self, t, year):
        S = Season(t, year)
        self.phase, self.name = S.phase, S.name
        self.leaf, self.snow = 0.0, 0.0


def load_picture():
    import pygame
    path = L.find_file(ART)
    if not path:
        raise FileNotFoundError("put the picture at " + os.path.join(L.base_dir(), ART))
    surf = pygame.image.load(path)
    a = pygame.surfarray.array3d(surf).swapaxes(0, 1).astype(f32) / 255.0
    return a


class Vishnu:
    def __init__(self, seed=5, year=40.0):
        import pygame
        self.year = year
        rng = np.random.default_rng(seed)
        self.rng = rng
        self.N = [noise_table(128, rng) for _ in range(3)]
        self.T = [noise_table(16, rng) for _ in range(3)]
        self.h1, self.h2, self.h3 = (rng.random((H, W)).astype(f32) for _ in range(3))
        self.swing_deg = 0.0

        full = load_picture()
        fh, fw = full.shape[:2]
        sx = fw / 1920.0
        pic = full[:, int(PIC_X0 * sx):int(PIC_X1 * sx)]
        # a smaller copy, about four samples to a box, softened a little
        ph, pw = 162 * 2, 216 * 2
        surf = pygame.surfarray.make_surface((np.clip(pic, 0, 1) * 255).astype(np.uint8).swapaxes(0, 1))
        small = pygame.transform.smoothscale(surf, (pw, ph))
        self.src = pygame.surfarray.array3d(small).swapaxes(0, 1).astype(f32) / 255.0
        self.ph, self.pw = ph, pw
        # where things are, in the small copy's pixels
        self.k = pw / ((PIC_X1 - PIC_X0) * sx) * sx            # screenshot pixels -> small copy pixels

        def at(x, y):
            return (x - PIC_X0) * self.k, y * self.k
        self.at = at

        # the picture fills the height of the screen; at its sides, its own colours blurred far out
        blur = pygame.transform.smoothscale(pygame.transform.smoothscale(small, (18, 9)), (W, H))
        side = pygame.surfarray.array3d(blur).swapaxes(0, 1).astype(f32) / 255.0
        soft = pygame.transform.smoothscale(pygame.transform.smoothscale(small, (pw // 10, ph // 10)), (pw, ph))
        self.blur = pygame.surfarray.array3d(soft).swapaxes(0, 1).astype(f32) / 255.0
        # a touch more contrast and colour, so the picture stays clear under the boxes' soft haze
        lum = self.src.mean(2, keepdims=True)
        self.src = np.clip(lum + (self.src - lum) * 1.2, 0, 1) ** 1.08 * 1.04
        k = 16.0 / W
        self.SIDE_N = fbm(self.T[0], XX * k * 2, YY / 12.0, 4).astype(f32)
        self.SIDE_STAR = (self.h1 < 0.010)
        self.NA = fbm(self.T[1], XX * k * 1.6, YY / 14.0, 4).astype(f32)
        self.NB = fbm(self.T[2], XX * k * 3.0, YY / 7.0, 3).astype(f32)

        # in the small copy: nebula (bright and coloured, away from the figure) and stars
        r, g, b = self.src[..., 0], self.src[..., 1], self.src[..., 2]
        mx, mn = self.src.max(2), self.src.min(2)
        sat = (mx - mn) / np.maximum(mx, 1e-3)
        yy, xx = np.mgrid[0:ph, 0:pw].astype(f32)
        fx, _ = at(FIG_X, 0)
        figure = np.exp(-(((xx - fx) / (pw * 0.14)) ** 2) - (((yy - ph * 0.55) / (ph * 0.55)) ** 2))
        self.neb = np.clip(sat * smooth((mx - 0.12) / 0.4) * (1 - 0.95 * figure), 0, 1).astype(f32)
        self.figw = figure.astype(f32)
        ccx, ccy = at(CHAKRA[0], CHAKRA[1])                  # the chakra itself stays steady
        disc = np.hypot((xx - ccx) / (CHAKRA[2] * self.k * 1.5), (yy - ccy) / (CHAKRA[3] * self.k * 1.6))
        self.neb = (self.neb * smooth(disc - 0.6)).astype(f32)
        lum = 0.3 * r + 0.55 * g + 0.15 * b
        p = pygame.surfarray.make_surface((np.clip(np.repeat(lum[..., None], 3, 2), 0, 1) * 255).astype(np.uint8).swapaxes(0, 1))
        local = pygame.surfarray.array3d(pygame.transform.smoothscale(pygame.transform.smoothscale(p, (pw // 8, ph // 8)), (pw, ph)))
        local = local.swapaxes(0, 1)[..., 0].astype(f32) / 255.0
        self.star = np.clip((lum - local - 0.12) / 0.25, 0, 1).astype(f32)
        self.star_ph = (np.random.default_rng(3).random((ph, pw)) * 6.283).astype(f32)
        self.star_sp = (0.8 + 2.0 * np.random.default_rng(4).random((ph, pw))).astype(f32)

        # the screen boxes, each sampled at 2 x 2 points
        self.BX = (XX + 0.5).astype(f32)
        self.BY = (YY + 0.5).astype(f32)
        self.scale = ph / H                                     # small-copy pixels per box at rest
        self.left = (W - pw / self.scale) / 2                   # where the picture starts, in boxes
        self.sp = np.zeros((0, 6), f32)
        self.pt = np.zeros((0, 7), f32)                         # lotus petals: x, y, vx, vy, age, life, spin
        self._music_envelope()
        self.vign = (1 - 0.22 * smooth(np.hypot((XX - W / 2) / W, (YY - H / 2) / H) * 1.8 - 0.3)).astype(f32)

    # ------------------------------------------------------------------ extras made once
    def _om(self):
        """The sacred syllable, drawn from a font that has it (Nirmala UI on Windows)."""
        self.OM = None
        try:
            import pygame
            if not pygame.font.get_init():
                pygame.font.init()
            path = pygame.font.match_font("nirmalaui") or pygame.font.match_font("mangal")
            if not path:
                return
            g = pygame.font.Font(path, 160).render("\u0950", True, (255, 255, 255), (0, 0, 0))
            g24 = pygame.Surface(g.get_size(), 0, 24)
            g24.blit(g, (0, 0))
            g = g24
            w, h = g.get_size()
            hh = 30
            g = pygame.transform.smoothscale(g, (max(1, int(w * hh / h)), hh))
            a = pygame.surfarray.array3d(g).swapaxes(0, 1).mean(2).astype(f32) / 255.0
            ys, xs = np.nonzero(a > 0.1)
            if len(xs) < 20:
                return
            self.OM = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        except Exception as e:                                   # no such font: no Om, nothing else changes
            print("om:", e)

    def _music_envelope(self):
        """How loud the song is, ten times a second, so the light can swell with it."""
        self.env = None
        try:
            import pygame
            songs = L.find_music(None, "vishnu")
            if not songs:
                return
            if not pygame.mixer.get_init():
                pygame.mixer.init()
            a = pygame.sndarray.array(pygame.mixer.Sound(songs[0])).astype(np.float32)
            if a.ndim == 2:
                a = a.mean(1)
            rate = pygame.mixer.get_init()[0]
            hop = rate // 10
            n = len(a) // hop
            e = np.sqrt((a[:n * hop].reshape(n, hop) ** 2).mean(1))
            k = np.ones(7, np.float32) / 7
            e = np.convolve(e, k, mode="same")
            lo, hi = np.percentile(e, 10), np.percentile(e, 97)
            self.env = np.clip((e - lo) / max(hi - lo, 1e-6), 0, 1).astype(f32)
        except Exception as e:
            print("music envelope:", e)

    def loudness(self, t):
        if self.env is None or not len(self.env):
            return 0.5
        i = int(t * 10) % len(self.env)
        return float(self.env[i])

    # ------------------------------------------------------------------ the extras, each frame
    def _extras(self, img, t, fig, neb, z):
        cx, cy = self.to_box(t, CHAKRA[0], CHAKRA[1])
        hx, hy = self.to_box(t, *HEAD)
        behind = (1 - 0.9 * fig)

        # beams of light sweeping slowly down from above
        beams = np.zeros((H, W), f32)
        for i in range(3):
            x0 = 50 + i * 90 + 28 * math.sin(t * 0.13 + i * 2.1)
            b = np.exp(-((XX - x0 - (YY - 0) * (0.30 + 0.08 * math.sin(t * 0.07 + i))) / (9 + 3 * i)) ** 2)
            beams += b * (0.5 + 0.5 * math.sin(t * 0.21 + i * 1.7))
        img += col(1.0, .90, .72) * (beams * 0.07 * smooth((150 - YY) / 110) * behind)[..., None]

        # a mandala of light turning slowly behind him
        d = np.hypot(XX - hx, (YY - hy) * 1.05)
        a = np.arctan2(YY - hy, XX - hx)
        m = ((0.5 + 0.5 * np.cos(12 * (a - t * 0.05))) ** 3 * np.exp(-((d - 27) / 2.2) ** 2)
             + (0.5 + 0.5 * np.cos(8 * (a + t * 0.04))) ** 2 * np.exp(-((d - 36) / 1.6) ** 2)
             + 0.6 * np.exp(-((d - 21) / 0.7) ** 2) + 0.5 * np.exp(-((d - 41) / 0.7) ** 2)
             + 0.5 * (0.5 + 0.5 * np.cos(24 * (a - t * 0.03))) ** 6 * np.exp(-((d - 31) / 1.2) ** 2))
        img += col(1.0, .82, .46) * (m * 0.16 * behind * (0.7 + 0.3 * math.sin(t * 0.4)))[..., None]

        # small spiral galaxies turning in the dark corners
        for gx, gy, R, tilt, sp in ((278, 100, 7.0, 0.45, 0.12), (18, 132, 7.0, 0.55, -0.10), (92, 150, 5.0, 0.4, 0.15)):
            x0, x1 = int(gx - R - 2), int(gx + R + 3)
            y0, y1 = int(gy - R - 2), int(gy + R + 3)
            sx, sy = XX[y0:y1, x0:x1] - gx, (YY[y0:y1, x0:x1] - gy) / tilt
            rr = np.hypot(sx, sy) / R
            th = np.arctan2(sy, sx)
            arms = (0.5 + 0.5 * np.cos(2 * (th - np.log(rr + 0.05) * 2.6 - t * sp))) ** 2
            lum = (np.exp(-rr * 6) * 1.2 + arms * np.exp(-rr * 2.6) * 0.55) * (rr < 1.2)
            img[y0:y1, x0:x1] += mix(col(.70, .78, 1.0), col(1.0, .90, .76), np.exp(-rr * 4))[...] * (lum * 0.8)[..., None]

        # shooting stars now and then
        P = 7.0
        k = int(t // P)
        rs = np.random.default_rng(1000 + k)
        start = rs.uniform(0, P - 1.2)
        age = t - k * P - start
        if 0 <= age < 0.9:
            x0, y0 = rs.uniform(150, 285), rs.uniform(3, 45)
            ang = rs.uniform(2.55, 2.85)
            vx, vy = math.cos(ang), math.sin(ang)
            hx_, hy_ = x0 + vx * age * 110, y0 + vy * age * 110
            fade = math.sin(math.pi * age / 0.9)
            for j in range(18):
                px_, py_ = int(round(hx_ - vx * j * 0.9)), int(round(hy_ - vy * j * 0.9))
                if 0 <= px_ < W and 0 <= py_ < H:
                    img[py_, px_] += col(1.0, .96, .88) * (fade * (1 - j / 18) ** 1.5 * 1.1)

        # lotus petals drifting down
        if len(self.pt):
            pt = self.pt
            life = pt[:, 4] / pt[:, 5]
            al = (smooth(pt[:, 4] / 1.2) * 0.9).astype(f32)              # bloom out of the light, fall to the bottom
            for i in range(len(pt)):
                x = int(round(pt[i, 0] + 4 * math.sin(pt[i, 4] * 0.9 + pt[i, 6])))
                y = int(round(pt[i, 1]))
                turn = math.sin(pt[i, 4] * 1.4 + pt[i, 6])
                cells = ((0, 0, 1.0), (1, 0, 0.8), (-1, 0, 0.6)) if turn > 0.3 else (((0, 0, 1.0), (0, 1, 0.8)) if turn < -0.3 else ((0, 0, 1.0),))
                for dx, dy, w in cells:
                    xx, yy = x + dx, y + dy
                    if 0 <= xx < W and 0 <= yy < H:
                        c = mix(col(1.0, .55, .74), col(1.0, .92, .96), 0.3 * w)
                        img[yy, xx] = img[yy, xx] * (1 - al[i] * w) + c * (al[i] * w * 1.1)

    # ------------------------------------------------------------------ sampling the picture
    def _sample(self, a, u, v):
        h, w = a.shape[:2]
        u = np.clip(u, 0, w - 1.001)
        v = np.clip(v, 0, h - 1.001)
        x0, y0 = u.astype(np.int32), v.astype(np.int32)
        fx, fy = (u - x0)[..., None], (v - y0)[..., None]
        if a.ndim == 2:
            a = a[..., None]
        c = (a[y0, x0] * (1 - fx) * (1 - fy) + a[y0, x0 + 1] * fx * (1 - fy)
             + a[y0 + 1, x0] * (1 - fx) * fy + a[y0 + 1, x0 + 1] * fx * fy)
        return c

    # ------------------------------------------------------------------ the view
    def view(self, t):
        """A slow drift closer and back again, centred on him."""
        z = 1.0 + 0.045 * (0.5 - 0.5 * math.cos(t * 2 * math.pi / 50.0))
        px, py = self.at(FIG_X, 430)
        drift = 1.2 * math.sin(t * 2 * math.pi / 70.0)
        return z, px, py, self.left + px / self.scale, py / self.scale, drift

    def to_box(self, t, x, y):
        z, _, _, cx_box, cy_box, drift = self.view(t)
        px_, py_ = self.at(x, y)
        return (self.left + px_ / self.scale - cx_box) * z + cx_box - drift * z, (py_ / self.scale - cy_box) * z + cy_box

    # ------------------------------------------------------------------ motion
    def step(self, t, dt):
        """Golden sparkles burst out from the spinning chakra and drift away into space."""
        rng = self.rng
        n = rng.poisson(45 * dt)
        if n:
            cx, cy = self.to_box(t, CHAKRA[0], CHAKRA[1])
            rx = CHAKRA[2] * self.k / self.scale
            ry = CHAKRA[3] * self.k / self.scale
            a = rng.uniform(0, 2 * np.pi, n)
            sp = rng.uniform(10, 34, n)
            spin = 8.0                                   # they leave the rim with the chakra's turn
            new = np.stack([cx + np.cos(a) * rx * 0.8, cy + np.sin(a) * ry * 0.8,
                            np.cos(a) * sp - np.sin(a) * spin, np.sin(a) * sp * 0.85 + np.cos(a) * spin,
                            np.zeros(n), rng.uniform(1.2, 3.2, n)], 1).astype(f32)
            self.sp = np.concatenate([self.sp, new])
        n = rng.poisson(3.0 * dt)                        # lotus petals flow out of his heart
        if n:
            hx, hy = self.to_box(t, *CHEST)
            new = np.stack([hx + rng.normal(0, 2, n), hy + rng.normal(0, 2, n), rng.normal(0, 7, n), rng.uniform(5, 10, n),
                            np.zeros(n), np.full(n, 60.0), rng.uniform(0, 6.28, n)], 1).astype(f32)
            self.pt = np.concatenate([self.pt, new])
        pt = self.pt
        pt[:, 4] += dt
        pt[:, 2] *= (1 - 0.25 * dt)                     # they spread out, then settle into a gentle fall
        pt[:, 0] += pt[:, 2] * dt
        pt[:, 1] += pt[:, 3] * dt
        self.pt = pt[(pt[:, 4] < pt[:, 5]) & (pt[:, 1] < H + 3)]
        sp = self.sp
        sp[:, 4] += dt
        sp[:, 2:4] *= (1 - 0.55 * dt)
        sp[:, 0] += sp[:, 2] * dt
        sp[:, 1] += sp[:, 3] * dt
        self.sp = sp[(sp[:, 4] < sp[:, 5]) & (sp[:, 0] > -3) & (sp[:, 0] < W + 3) & (sp[:, 1] > -3) & (sp[:, 1] < H + 3)]

    # ------------------------------------------------------------------ the picture
    def frame(self, t):
        S = Mood(t, self.year)
        breath = 0.5 + 0.5 * math.sin(t * 0.5)

        z, px, py, cx_box, cy_box, drift = self.view(t)
        u = px + ((self.BX - cx_box) / z + drift) * self.scale
        v = py + ((self.BY - cy_box) / z) * self.scale
        # a slow, uneven flicker in his glow
        flick = 0.5 + 0.5 * (0.5 * math.sin(t * 0.83) + 0.3 * math.sin(t * 1.71 + 1.0) + 0.2 * math.sin(t * 3.07 + 2.0))

        # the nebulae churn: their clouds are pushed about by a restless flow
        fa = roll_smooth(self.NA, -t * 2.6)
        fb = roll_smooth(self.NB, t * 3.6)
        nm = self._sample(self.neb, u, v)[..., 0]
        sw = np.sin(t * 1.0 + self.BY * 0.09) + 0.6 * np.sin(t * 1.7 - self.BX * 0.05) + 0.25 * np.sin(t * 2.6 + self.BX * 0.11 + self.BY * 0.06)
        u = u + nm * ((fa - 0.5) * 24 + sw * 4.2)
        v = v + nm * ((fb - 0.5) * 18 + np.cos(t * 1.3 + self.BX * 0.07) * 3.2)

        # the cloth on the right ripples in the wind
        x0, y0 = self.at(CLOTH[0], CLOTH[2])
        x1, y1 = self.at(CLOTH[1], CLOTH[3])
        w = (smooth((u - x0) / (0.15 * (x1 - x0))) * smooth((x1 - u) / 30) * smooth((v - y0) / 25) * smooth((y1 - v) / 25))
        reach = np.clip((u - x0) / (x1 - x0), 0, 1)
        v = v + w * reach * (7.0 * np.sin(u * 0.035 - t * 1.4) + 3.0 * np.sin(u * 0.08 - t * 2.3))
        u = u + w * reach * 3.0 * np.sin(v * 0.05 - t * 1.1)

        # beyond the picture's sides: the picture mirrored, softening further out
        out = np.maximum(-u, u - (self.pw - 1))
        mu = np.where(u < 0, -u, np.where(u > self.pw - 1, 2 * (self.pw - 1) - u, u))
        c = self._sample(self.src, mu, v)
        cb = self._sample(self.blur, mu, v)
        far = smooth((out + 12.0) / 40.0)[..., None]
        c = c * (1 - far) + cb * 0.75 * far
        neb = self._sample(self.neb, mu, v)[..., 0]
        star = self._sample(self.star, u, v)[..., 0] * (out <= 0)
        sph = self._sample(self.star_ph, u, v)[..., 0]
        ssp = self._sample(self.star_sp, u, v)[..., 0]

        # the nebulae flare and dim as they churn
        n = roll_smooth(self.NA, -t * 2.2)
        n2 = roll_smooth(self.NB, t * 3.4)
        flare = 0.5 + 0.5 * np.sin(t * 2.2 + self.BX * 0.04 - self.BY * 0.03)
        glow = 1 + neb * (0.85 * (n - 0.5) + 0.50 * (n2 - 0.5) + 0.24 * (flare - 0.5) + 0.10 * breath)
        c = c * glow[..., None]
        # his own glow flickers slowly
        loud = self.loudness(t)                              # the light swells with the music
        flick = flick * (0.55 + 0.75 * loud)
        fig = self._sample(self.figw, u, v)[..., 0]
        c = c * (1 + fig * 0.22 * (flick - 0.45))[..., None] + col(1.0, .86, .55) * (fig * 0.07 * flick)[..., None]
        # the stars twinkle
        tw = 0.5 + 0.5 * np.sin(t * ssp + sph)
        c = c * (1 + star * (tw - 0.45) * 0.9)[..., None]

        # the sides get stars of their own
        stw = 0.5 + 0.5 * np.sin(t * (1 + 2 * self.h3) + self.h2 * 6.28)
        sides = (self.SIDE_STAR & (out > 4))[..., None]
        img = np.where(sides, np.maximum(c, col(.85, .88, 1.0) * (0.3 + 0.6 * stw)[..., None]), c)

        def to_box(x, y):
            return self.to_box(t, x, y)

        # the chakra: a glow that breathes, a flash that sweeps round its rim, and sparks
        ccx, ccy = to_box(CHAKRA[0], CHAKRA[1])
        rx = CHAKRA[2] * self.k / self.scale * z
        ry = CHAKRA[3] * self.k / self.scale * z
        dx, dy = (XX - ccx) / rx, (YY - ccy) / ry
        rr = np.hypot(dx, dy)
        ang = np.arctan2(dy, dx)
        pulse = 0.5 + 0.5 * math.sin(t * 1.3)
        sweep = np.exp(-((np.angle(np.exp(1j * (ang - t * 2.4)))) / 0.5) ** 2) * np.exp(-((rr - 0.9) / 0.18) ** 2)
        spokes = (0.5 + 0.5 * np.cos(ang * 12 - t * 3.0)) * np.exp(-((rr - 0.5) / 0.3) ** 2) * (rr < 1)
        img = img + col(1.0, .82, .40) * (np.exp(-rr / 0.8) * (0.04 + 0.08 * pulse) + 0.35 * sweep + 0.06 * spokes)[..., None]
        # light from his chest, gently pulsing
        hx, hy = to_box(*CHEST)
        d = np.hypot(XX - hx, (YY - hy) * 1.1)
        img = img + col(.62, .86, 1.0) * (np.exp(-d / 8.0) * (0.02 + 0.20 * flick) + np.exp(-d / 22.0) * 0.06 * flick)[..., None]
        # slow rays of golden light turning behind his head
        gx, gy = to_box(*HEAD)
        d = np.hypot(XX - gx, YY - gy)
        ra = np.arctan2(YY - gy, XX - gx)
        rays = (0.5 + 0.5 * np.sin(ra * 11 + t * 0.15)) * (0.5 + 0.5 * np.sin(ra * 4 - t * 0.09))
        img = img + col(1.0, .84, .48) * (rays * np.exp(-d / 40.0) * smooth((d - 14) / 10) * 0.10)[..., None]

        self._extras(img, t, fig, neb, z)
        self._sparkles(img, t)
        img = img * self.vign[..., None]
        return np.clip(img, 0, 1.5), S

    def _sparkles(self, img, t):
        if not len(self.sp):
            return
        x = np.round(self.sp[:, 0]).astype(np.int32)
        y = np.round(self.sp[:, 1]).astype(np.int32)
        life = self.sp[:, 4] / self.sp[:, 5]
        a = ((1 - np.clip(life, 0, 1)) ** 1.3 * smooth(life * 12) * (0.7 + 0.3 * np.sin(t * 9 + self.sp[:, 0] * 3))).astype(f32)
        m = (x >= 0) & (x < W) & (y >= 0) & (y < H)
        c = col(1.0, .90, .62)
        # a short trail behind each one, then the bright spark itself
        tx = np.round(self.sp[:, 0] - self.sp[:, 2] * 0.06).astype(np.int32)
        ty = np.round(self.sp[:, 1] - self.sp[:, 3] * 0.06).astype(np.int32)
        mt = (tx >= 0) & (tx < W) & (ty >= 0) & (ty < H)
        img[ty[mt], tx[mt]] = img[ty[mt], tx[mt]] * (1 - 0.5 * a[mt, None]) + c * (0.5 * a[mt, None]) * 1.3
        img[y[m], x[m]] = img[y[m], x[m]] * (1 - a[m, None]) + c * a[m, None] * 1.7


SceneClass = Vishnu          # what the screensaver looks for


# ----------------------------------------------------------------------------
# pictures, a preview video, or watching it live
# ----------------------------------------------------------------------------
def run_to(scene, t_end, fps):
    dt = 1.0 / fps
    t = 0.0
    while t < t_end:
        scene.step(t, dt)
        t += dt


def main():
    ap = argparse.ArgumentParser(description="Lord Vishnu in the cosmos (preview).")
    ap.add_argument("--video", help="write a preview video (mp4), with the scene's song")
    ap.add_argument("--mute", action="store_true", help="no song in the video")
    ap.add_argument("--seconds", type=float, default=44.0)
    ap.add_argument("--shot", help="save one picture to this PNG")
    ap.add_argument("--sheet", help="save four moments in one picture")
    ap.add_argument("--at", type=float, default=5.0)
    ap.add_argument("--year", type=float, default=40.0)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--cell", type=int, default=0)
    args, rest = ap.parse_known_args()

    if not (args.video or args.shot or args.sheet):
        sys.argv = [sys.argv[0]] + rest + ["--scene", "vishnu", "--year", str(args.year)]   # the Lakeside player
        L.main()
        return

    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    import pygame
    pygame.init()

    if args.shot or args.sheet:
        ren = L.Renderer(args.cell or 4)
        if args.shot:
            scene = Vishnu(year=args.year)
            run_to(scene, args.at, args.fps)
            img, S = scene.frame(args.at)
            pygame.image.save(ren.picture(img), args.shot)
            print("saved", args.shot)
        if args.sheet:
            out = pygame.Surface((ren.w * 2, ren.h * 2))
            scene = Vishnu(year=args.year)
            for i, at in enumerate((3.0, 14.0, 26.0, 38.0)):
                run_to(scene, at, args.fps)
                img, S = scene.frame(at)
                out.blit(ren.picture(img), ((i % 2) * ren.w, (i // 2) * ren.h))
            pygame.image.save(out, args.sheet)
            print("saved", args.sheet)
        return

    from terrace import find_ffmpeg
    ren = L.Renderer(args.cell or 7)
    vw, vh = min(1920, ren.w), min(1080, ren.h)
    ox, oy = (ren.w - vw) // 2, (ren.h - vh) // 2
    cmd = [find_ffmpeg(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{vw}x{vh}", "-r", str(args.fps), "-i", "-"]
    songs = [] if args.mute else L.find_music(None, "vishnu")
    if songs:
        cmd += ["-i", songs[0], "-map", "0:v", "-map", "1:a", "-c:a", "aac", "-b:a", "192k", "-shortest"]
    else:
        cmd += ["-an"]
    cmd += ["-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", args.video]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    scene = Vishnu(year=args.year)
    dt = 1.0 / args.fps
    for i in range(int(args.seconds * args.fps)):
        t = i * dt
        scene.step(t, dt)
        img, S = scene.frame(t)
        proc.stdin.write(pygame.image.tobytes(ren.picture(img).subsurface((ox, oy, vw, vh)), "RGB"))
    proc.stdin.close()
    proc.wait()
    print("saved", args.video)


if __name__ == "__main__":
    main()
