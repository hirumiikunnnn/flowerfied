"""Headless self-check: python test_scene.py (exits non-zero on failure)."""
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
import numpy as np  # noqa: E402
import pygame  # noqa: E402

import liminal_space_field as L  # noqa: E402

pygame.init()
pygame.display.set_mode((1, 1))
masks, ramp = L.build_atlas()
assert ramp[0] == " " and ramp.endswith(L.EXTRA)

start = L.render_scene(0.0)
end = L.render_scene(L.LOOP)
px0, letters = L.glyphs_to_pixels(start[0], start[1], masks)
px1, _ = L.glyphs_to_pixels(end[0], end[1], masks)
assert px0 == px1, "loop seam: t=0 and t=LOOP differ"
assert len(px0) == L.WIN_W * L.WIN_H * 3
assert 0 < letters <= L.GW * L.GH
assert 0.0 <= start[2] <= 1.0, "moon visibility out of range"
for t in np.linspace(0, L.LOOP, 25):          # no crash anywhere in the loop
    buf, glyph, vis = L.render_scene(float(t))
    assert np.isfinite(buf).all() and buf.min() >= 0 and buf.max() <= 255
print("ok: loop seam, pixel size, letters", letters)
