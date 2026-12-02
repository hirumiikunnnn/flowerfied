#!/usr/bin/env python3
"""Liminal space field: a looping night meadow painted with tinted monospace glyphs.

The scene is drawn each frame into a small numpy colour buffer (one cell per glyph),
then every cell becomes a tiny letter picked by brightness and tinted by its colour.

Controls: Space = pause, S = save PNG screenshot, Esc = quit.
Needs: Python 3.11+, pygame-ce, numpy.
"""
import time
from pathlib import Path

import numpy as np
import pygame

WIN_W, WIN_H = 540, 960
CW, CH = 5, 8                       # glyph cell size in px
GW, GH = WIN_W // CW, WIN_H // CH   # colour buffer: 108 x 120 cells
FPS = 30
LOOP = 40.0                         # seconds; every motion is periodic in this
LOOP_FRAMES = int(LOOP * FPS)
SEED = 7
HZ = int(GH * 0.50)                 # horizon row
N_DAISIES = 1300
N_FIREFLIES = 24
RAMP = " .,-'`:;~^=+<>ivcxzosaenumwXAEKHMNW#@%&"
TAU = 2 * np.pi

rng = np.random.default_rng(SEED)
X, Y = np.meshgrid(np.arange(GW, dtype=np.float32), np.arange(GH, dtype=np.float32))
PX, PY = X * CW, Y * CH             # cell centres in px, so round shapes stay round


def lerp(a, b, t):
    return a + (b - a) * t


def fft_noise(h, w, beta):
    """Periodic 1/f^beta noise spectrum: shifting its phase scrolls it seamlessly."""
    ky = np.fft.fftfreq(h)[:, None]
    kx = np.fft.fftfreq(w)[None, :]
    k = np.hypot(kx, ky)
    k[0, 0] = 1.0
    spec = np.fft.fft2(rng.standard_normal((h, w))) / k ** beta
    spec[0, 0] = 0.0
    spec /= np.fft.ifft2(spec).real.std()
    return spec, kx


def scroll(spec_kx, tiles_per_loop, t):
    """Noise tile shifted by a whole number of tile widths per LOOP, so it loops."""
    spec, kx = spec_kx
    shift = spec.shape[1] * tiles_per_loop * t / LOOP
    return np.fft.ifft2(spec * np.exp(-2j * np.pi * kx * shift)).real.astype(np.float32)


# ---------- static scene data ----------
SKY_TOP = np.array([34, 62, 158], np.float32)      # cobalt
SKY_BOT = np.array([10, 18, 54], np.float32)       # navy
sky = lerp(SKY_TOP, SKY_BOT, (Y / HZ).clip(0, 1)[..., None] ** 0.8)

MOON_X, MOON_Y, MOON_R = GW * 0.68 * CW, GH * 0.15 * CH, 26.0    # px
moon_d = np.hypot(PX - MOON_X, PY - MOON_Y)
moon_disc = (moon_d < MOON_R).clip(0, 1).astype(np.float32)
moon_edge = ((MOON_R + 1.5 - moon_d) / 3).clip(0, 1)
moon_halo = np.exp(-(moon_d / 85.0) ** 2) * 0.55 + np.exp(-(moon_d / 220.0) ** 2) * 0.25
moon_cells = moon_d < MOON_R
moon_near = np.exp(-(moon_d / 170.0) ** 2)
toward_left = PX > MOON_X           # cells right of the moon sample their left neighbour

cloud_far = fft_noise(HZ, GW, 1.6)
cloud_near = fft_noise(HZ, GW, 1.35)
cloud_fade = ((HZ - Y[:HZ]) / (HZ * 0.35)).clip(0, 1)    # clouds thin out at the horizon
mist_noise = fft_noise(8, GW, 1.2)

# Jagged conifer treeline: max over tree cones, plus a ragged low undergrowth.
n_trees = 80
tc = rng.uniform(-4, GW + 4, n_trees)
th = rng.uniform(2.5, 13, n_trees) * rng.choice([0.6, 1.0], n_trees, p=[0.3, 0.7])
slope = CW / (CH * 0.24)            # cone half-width ~ 0.24 * height, in rows per column
cones = th[:, None] - np.abs(np.arange(GW)[None, :] - tc[:, None]) * slope
tree_h = np.maximum(cones.max(0), 1.5 + rng.random(GW) * 1.2)
trees = (Y >= HZ - tree_h[None, :]) & (Y < HZ + 1)

# Field: perspective depth per row.
FR = GH - HZ
field_r = (Y[HZ:] - HZ + 0.6)
field_z = FR / field_r                       # 1 at the bottom, ~100 at the horizon
near = (field_r / FR).clip(0, 1)
world_x = (X[HZ:] - GW / 2) / GW * field_z * 2
grass_tex = rng.random((FR, GW)).astype(np.float32)
grass_tex = 0.5 * grass_tex + 0.5 * np.roll(grass_tex, 1, 0)    # short vertical blades
grass_wobble = scroll(fft_noise(FR, GW, 1.4), 0, 0) * 0.9
GRASS_FAR = np.array([16, 36, 36], np.float32)
GRASS_NEAR = np.array([28, 86, 38], np.float32)
FOG = np.array([22, 32, 62], np.float32)


def gust(wx, z, wobble, t):
    """Travelling wind: sine of world x + depth + time + noise, with a slow envelope."""
    phase = 1.3 * wx + 0.22 * z + wobble - TAU * 6 * t / LOOP
    env = 0.65 + 0.35 * np.sin(TAU * 2 * t / LOOP + 0.04 * wx)
    return np.clip(np.sin(phase), 0, 1) ** 2 * env


# Daisies: screen x uniform, depth strongly biased far (sparse near the camera);
# sorted far -> near for painter's order. d_y is the ground row the stem grows from.
d_r = 0.4 + (FR + 0.5) * rng.random(N_DAISIES) ** 6.0
order = np.argsort(d_r)
d_r = d_r[order]
d_x = rng.uniform(0, GW, N_DAISIES)
d_y = HZ + d_r - 0.6
d_s = (d_r / FR).clip(0, 1)                          # 0 far .. 1 near
d_z = FR / d_r
d_wx = (d_x - GW / 2) / GW * d_z * 2
d_wob = grass_wobble[np.clip(d_y.astype(int) - HZ, 0, FR - 1), d_x.astype(int) % GW]
d_cls = np.digitize(d_s, [0.1, 0.28, 0.66])          # 0 dot, 1 star, 2 small head, 3 full head
d_len = np.select([d_cls == 3, d_cls == 2],
                  [np.minimum(np.rint(2 + 3.2 * d_s * rng.uniform(0.75, 1.1, N_DAISIES)), 5),
                   1 + (rng.random(N_DAISIES) < 0.6)], 0).astype(np.int32)    # stem rows
d_freq = rng.integers(9, 17, N_DAISIES)              # own sway rhythm, whole cycles per LOOP
d_phase = rng.uniform(0, TAU, N_DAISIES)
d_stiff = rng.uniform(0.7, 1.2, N_DAISIES)
d_leaf = rng.random((N_DAISIES, 2)) < 0.7
blue = rng.random(N_DAISIES) < 0.06
PETAL = np.where(blue[:, None], [[110, 150, 255]], [[240, 242, 248]]).astype(np.float32)
SHADE = np.array([0.72, 0.75, 0.86], np.float32)     # lower petals in moon shadow
CENTRE = np.array([250, 196, 40], np.float32)
STEM = np.array([72, 168, 62], np.float32)
LEAF = np.array([50, 136, 48], np.float32)
# Glyphs drawn on purpose (not picked by brightness): petals, centres, stems, leaves.
EXTRA = "|/\\-=@o*.'"
GI = {c: i for i, c in enumerate(EXTRA)}
# Head cells per class: (dy, dx, glyph, kind) with kind 0 petal, 1 shaded petal, 2 centre.
HEADS = [
    [(0, 0, ".", 0)],
    [(0, 0, "*", 0)],
    [(-1, 0, ".", 0), (0, -1, "-", 0), (0, 1, "-", 0), (0, 0, "o", 2)],
    [(-1, -1, "\\", 0), (-1, 0, "|", 0), (-1, 1, "/", 0), (0, -2, "-", 0), (0, -1, "=", 0),
     (0, 1, "=", 0), (0, 2, "-", 0), (1, -1, "/", 1), (1, 1, "\\", 1), (0, 0, "@", 2)],
]

# Fireflies: integer-frequency Lissajous paths and pulses, so they loop with the scene.
f_bx = rng.uniform(4, GW - 4, N_FIREFLIES) * CW
f_by = (HZ + rng.uniform(1, FR - 6, N_FIREFLIES)) * CH
f_ax, f_ay = rng.uniform(15, 45, N_FIREFLIES), rng.uniform(6, 22, N_FIREFLIES)
f_fx, f_fy = rng.integers(1, 4, N_FIREFLIES), rng.integers(1, 4, N_FIREFLIES)
f_px, f_py = rng.uniform(0, TAU, (2, N_FIREFLIES))
f_k = rng.integers(7, 16, N_FIREFLIES)
f_ph = rng.uniform(0, TAU, N_FIREFLIES)
FIREFLY = np.array([170, 255, 90], np.float32)


def render_scene(t):
    """Paint one frame. Returns (GH, GW, 3) colour buffer, forced-glyph map, moon visibility."""
    t %= LOOP
    buf = sky.copy()
    glyph = np.full((GH, GW), -1, np.int32)           # forced glyph per cell, -1 = by brightness

    # Clouds: two scrolling noise layers, rim-lit on the side facing the moon.
    a_far = ((scroll(cloud_far, 1, t) - 0.15) / 1.1).clip(0, 1) * cloud_fade * 0.85
    a_near = ((scroll(cloud_near, 2, t) - 0.45) / 0.9).clip(0, 1) * cloud_fade
    clear = (1 - a_far[moon_cells[:HZ]]) * (1 - a_near[moon_cells[:HZ]])
    vis = float(clear.mean())

    s = buf[:HZ]
    s += (np.array([255, 255, 255], np.float32) - s) * moon_edge[:HZ, :, None]
    s += np.array([150, 170, 230], np.float32) * (moon_halo[:HZ, :, None] * (0.35 + 0.65 * vis))
    glow = np.exp(-(moon_d[:HZ] / 160.0) ** 2)[..., None]
    for a, base, lit in ((a_far, (30, 40, 78), (120, 135, 185)), (a_near, (22, 30, 60), (190, 200, 235))):
        toward = np.where(toward_left[:HZ], np.roll(a, 2, 1), np.roll(a, -2, 1))
        toward = 0.5 * toward + 0.5 * np.roll(toward, 1, 0)       # moon is above: also sample up
        rim = (a - toward).clip(0, 1) * (0.15 + 0.85 * moon_near[:HZ])   # lit side fades away from the moon
        col = np.array(base, np.float32) + np.array(lit, np.float32) * (rim[..., None] * 1.1 + glow * a[..., None] * 0.6)
        s += (col - s) * a[..., None]

    # Field: perspective grass bent and brightened by travelling gusts.
    light = 0.6 + 0.4 * vis
    g = gust(world_x, field_z, grass_wobble, t)
    xs = (X[HZ:] - g * (0.4 + 2.4 * near)) % GW
    x0 = xs.astype(np.int32)
    fr = xs - x0
    x0 %= GW                        # float % can round up to exactly GW
    rows = np.arange(FR)[:, None]
    tex = grass_tex[rows, x0] * (1 - fr) + grass_tex[rows, (x0 + 1) % GW] * fr
    grass = lerp(GRASS_FAR, GRASS_NEAR, near[..., None]) * (0.5 + 0.75 * tex[..., None]) * light
    grass += np.array([40, 70, 46], np.float32) * (g * near)[..., None] * light
    buf[HZ:] = lerp(grass, FOG, ((1 - near) ** 4)[..., None])

    # Daisies: stems bend like springs. Lean follows the gust a moment late, recoils
    # after it passes, and each flower keeps a small sway of its own.
    ph = TAU * t / LOOP
    theta = d_stiff * (0.55 * gust(d_wx, d_z, d_wob, t - 0.25) - 0.2 * gust(d_wx, d_z, d_wob, t - 1.1)
                       + 0.1 * np.sin(d_freq * ph + d_phase))
    reach = np.maximum(d_len, 0.5) * CH / CW               # stem length in cell widths
    bend = reach * np.sin(theta)                           # head offset in cells (float)
    drop = np.rint(d_len * (1 - np.cos(theta))).astype(np.int32)
    fade = (0.45 + 0.55 * d_s)[:, None] * light
    for cls, head in enumerate(HEADS):
        sel = np.nonzero(d_cls == cls)[0]
        if not sel.size:
            continue
        n, L, b = sel.size, d_len[sel], bend[sel]
        bx, by = np.rint(d_x[sel]).astype(np.int32), np.rint(d_y[sel]).astype(np.int32)
        hx, hy = bx + np.rint(b).astype(np.int32), by - L + drop[sel]
        f = fade[sel]
        petal, cent = lerp(FOG, PETAL[sel], f), lerp(FOG, CENTRE, f)
        stem, leaf = lerp(FOG, STEM, f), lerp(FOG, LEAF, f)
        on = np.ones(n, bool)
        slots = []                                         # (ys, xs, glyph ids, colours, valid)
        if cls == 3:
            slots += [(by, bx - 1, np.full(n, GI["\\"]), leaf, d_leaf[sel, 0]),
                      (by, bx + 1, np.full(n, GI["/"]), leaf, d_leaf[sel, 1])]
        for j in range(1, int(L.max()) + 1):               # stem cells, head down to ground
            y = hy + j
            h = (by - y) / np.maximum(L, 1)                # 0 at ground, 1 at head
            x = bx + b * h * h                             # curved: bends most near the head
            lean = 2 * b * h / np.maximum(L, 1)            # sideways cells per row, going up
            gl = np.select([lean > 0.45, lean < -0.45], [GI["/"], GI["\\"]], GI["|"])
            slots.append((y, np.rint(x).astype(np.int32), gl, stem, y <= by))
        for dy, dx, ch, kind in head:
            col = cent if kind == 2 else petal * SHADE if kind == 1 else petal
            slots.append((hy + dy, hx + dx, np.full(n, GI[ch]), col, on))
        ys = np.stack([sl[0] for sl in slots], 1).ravel()  # flower-major: nearer flowers win
        xs_ = np.stack([sl[1] for sl in slots], 1).ravel()
        gls = np.stack([sl[2] for sl in slots], 1).ravel()
        cols = np.stack([np.broadcast_to(sl[3], (n, 3)) for sl in slots], 1).reshape(-1, 3)
        ok = np.stack([sl[4] for sl in slots], 1).ravel()
        ok &= (ys >= HZ) & (ys < GH) & (xs_ >= 0) & (xs_ < GW)
        buf[ys[ok], xs_[ok]] = cols[ok]
        glyph[ys[ok], xs_[ok]] = gls[ok]

    # Treeline, then a faint drifting mist band over its feet.
    buf[trees] = (2, 3, 8)
    glyph[trees] = -1                                   # trees hide daisy glyphs behind them
    mn = scroll(mist_noise, 1, t)[3]
    mist = np.exp(-((Y - HZ - 1.5) / 2.0) ** 2) * (0.6 + 0.25 * mn[None, :]).clip(0, 1) * 0.3 * (0.7 + 0.3 * vis)
    buf += (np.array([108, 124, 168], np.float32) - buf) * mist[..., None]

    # Fireflies: additive pulsing glows.
    ph = TAU * t / LOOP
    fx = f_bx + f_ax * np.sin(f_fx * ph + f_px)
    fy = f_by + f_ay * np.sin(f_fy * ph + f_py)
    pulse = np.clip(np.sin(f_k * ph + f_ph), 0, 1) ** 3
    y0, y1 = HZ - 4, GH
    d2 = (PX[y0:y1, :, None] - fx) ** 2 + (PY[y0:y1, :, None] - fy) ** 2
    glow = (np.exp(-d2 / 90.0) * pulse).sum(-1) + (np.exp(-d2 / 14.0) * pulse).sum(-1)
    buf[y0:y1] += FIREFLY * glow[..., None]

    return buf.clip(0, 255), glyph, vis


# ---------- glyph rendering ----------
def build_atlas():
    """Render RAMP (sorted dark to bright by ink coverage) then EXTRA into (n, CH, CW) weights."""
    font = pygame.font.SysFont("dejavusansmono,liberationmono,monospace", 10)
    w, h = font.size("M")
    masks = []
    for ch in RAMP + EXTRA:
        surf = pygame.Surface((w, h))
        surf.blit(font.render(ch, True, (255, 255, 255)), (0, 0))
        small = pygame.transform.smoothscale(surf, (CW, CH))
        m = pygame.surfarray.array3d(small)[..., 0].T.astype(np.float32) / 255
        masks.append(m / m.max() if m.max() > 0 else m)
    masks = np.array(masks)
    order = np.argsort(masks[:len(RAMP)].mean((1, 2)), kind="stable")
    order = np.concatenate([order, np.arange(len(RAMP), len(masks))])
    # uint16 weights 0..256 with a 10% background wash folded in, for integer tinting.
    weights = np.rint((0.1 + 0.9 * masks[order]) * 256).astype(np.uint16)
    return weights, "".join((RAMP + EXTRA)[i] for i in order)


def glyphs_to_pixels(buf, glyph, masks):
    """Pick a glyph per cell by brightness, tint it by the cell colour.
    Returns (row-major RGB bytes for the window, letter count)."""
    lum = (buf @ np.array([0.3, 0.59, 0.11], np.float32)) / 255
    nr = len(RAMP)
    idx = np.clip((lum ** 0.55 - 0.12) * nr * 1.3, 0, nr - 1).astype(np.int32)
    idx = np.where(glyph >= 0, nr + glyph, idx)
    tint = np.minimum(buf * 1.35, 255).astype(np.uint16)
    tiles = masks[idx].transpose(0, 2, 1, 3)                  # (GH, CH, GW, CW): window row order
    px = (tint[:, None, :, None, :] * tiles[..., None]) >> 8
    return px.astype(np.uint8).tobytes(), int((idx > 0).sum())


def main():
    pygame.init()
    screen = pygame.display.set_mode((WIN_W, WIN_H))
    pygame.display.set_caption("liminal space field")
    masks, ramp = build_atlas()
    assert ramp[0] == " " and ramp.endswith(EXTRA) and len(masks) == len(RAMP + EXTRA)
    hud_font = pygame.font.SysFont("dejavusansmono,liberationmono,monospace", 11)
    shots = Path(__file__).resolve().parent / "screenshots"
    clock = pygame.time.Clock()
    frame, paused, running = 0, False, True
    while running:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT or (ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE):
                running = False
            elif ev.type == pygame.KEYDOWN and ev.key == pygame.K_SPACE:
                paused = not paused
            elif ev.type == pygame.KEYDOWN and ev.key == pygame.K_s:
                path = shots / f"liminal_{time.strftime('%Y%m%d-%H%M%S')}-{frame:05d}.png"
                try:
                    shots.mkdir(exist_ok=True)
                    pygame.image.save(screen, str(path))
                    print(f"saved {path}")
                except (OSError, pygame.error) as err:     # keep running if the folder is read-only
                    print(f"screenshot failed: {err}")
        if not paused:
            buf, glyph, vis = render_scene((frame % LOOP_FRAMES) / FPS)
            pixels, letters = glyphs_to_pixels(buf, glyph, masks)
            screen.blit(pygame.image.frombuffer(pixels, (WIN_W, WIN_H), "RGB"), (0, 0))
            hud = f"daisies {N_DAISIES:,}  moon {round(vis * 100):d}%  fireflies {N_FIREFLIES}  letters {letters:,}"
            text = hud_font.render(hud, True, (110, 120, 142))
            screen.fill((4, 6, 12), text.get_rect(topleft=(8, WIN_H - 18)).inflate(8, 4))
            screen.blit(text, (8, WIN_H - 18))
            frame += 1
        pygame.display.flip()
        clock.tick(FPS)
    pygame.quit()


if __name__ == "__main__":
    main()
