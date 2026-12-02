# flowerfied

A looping night meadow drawn entirely in tiny monospace letters. From far it reads as a painting, up close as text.

**Live:** https://hirumiikunnnn.github.io/flowerfied/ — tap the grass and a rabbit, hedgehog, frog or fox peeks out.

![preview](preview.png)

Cobalt sky, drifting clouds lit by the moon, a black treeline in mist, and 1,300 daisies swaying in travelling wind gusts while 24 fireflies pulse over the grass. Each frame is painted into a small numpy colour buffer, then every cell becomes a glyph chosen by brightness and tinted by its colour. Same layout every run (seed 7), seamless 40-second loop, 540x960 at 30 fps.

## Run

Python 3.11+.

```
pip install -r requirements.txt
python liminal_space_field.py
```

Check: `python test_scene.py`

The web version is `index.html` (plain JavaScript canvas, no build): open it in a browser.

## Controls

| Key | Action |
| --- | --- |
| Space | pause / resume |
| S | save a PNG (`screenshots/` in Python, a download on the web) |
| Esc | quit (Python only) |
| Tap / click grass | an animal pops up (web only) |
