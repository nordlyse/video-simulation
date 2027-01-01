"""A sunny grove vector scene. The person stands on a meadow among trees.

The person frame stays on this machine. Leaves settle along the cutout's silhouette.
"""

from functools import lru_cache, partial

import cv2
import numpy as np

import place

WIDTH = place.WIDTH
HEIGHT = place.HEIGHT
HORIZON = 318.0
MEADOW = 392.0
SUN = (168.0, 86.0)
APPLE_SCALE = 0.72
CHERRY_SCALE = 0.85
RIVER_TOP = int(MEADOW) - 32
RIVER_LENGTH = HEIGHT - 1 - RIVER_TOP
RIVER_WAVENUMBER = 106.0
# Twelve ripple crests pass a fixed point in one clip.
RIVER_SPEED = 12 * 2 * np.pi / (RIVER_WAVENUMBER * place.CLIP_SECONDS)


def build_grove(grain):
    """Blue sky, green hills, a far wood, and the meadow the person stands on."""
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
    lift = np.clip(yy / HORIZON, 0, 1)
    top = np.array([198, 92, 28], np.float32)
    haze = np.array([232, 214, 168], np.float32)
    sky = top * (1 - lift[..., None]) + haze * lift[..., None]
    dx = xx - SUN[0]
    dy = yy - SUN[1]
    dist = np.sqrt(dx * dx + dy * dy)
    glow = np.clip(1.0 - dist / 240.0, 0, 1) ** 1.55
    warm = np.array([150, 210, 255], np.float32)
    sky = sky * (1.0 - glow[..., None] * 0.42) + warm * (glow[..., None] * 0.42)
    sky *= (0.97 + 0.04 * grain)[..., None]
    frame = sky.copy()

    def lay_hill(base, amp, color, cover, soften, phase):
        span = np.arange(WIDTH, dtype=np.float32)
        ridge = (
            base
            + amp * np.sin(span * 0.011 + phase)
            + amp * 0.45 * np.sin(span * 0.027 + phase * 1.7)
            + amp * 0.18 * np.sin(span * 0.061 + 0.8)
        )
        depth = yy - ridge[None, :]
        mask = np.clip(depth / soften, 0, 1)
        mask = cv2.GaussianBlur(mask, (0, 0), 1.1)
        crest = np.exp(-np.clip(depth, 0, None) / (soften * 0.7)) * mask
        lit = np.minimum(color + np.array([28, 42, 22], np.float32), 210)
        tone = color * (0.92 + 0.12 * grain)[..., None]
        tone = tone * (1 - crest[..., None] * 0.55) + lit * (crest[..., None] * 0.55)
        alpha = (mask * cover)[..., None]
        frame[:] = frame * (1 - alpha) + tone * alpha

    lay_hill(268, 34, np.array([78, 118, 62], np.float32), 0.96, 10, 0.4)
    lay_hill(304, 26, np.array([52, 96, 44], np.float32), 0.98, 8, 1.6)
    add_meadow(frame, grain)
    return np.clip(frame, 0, 255).astype(np.uint8)


def wind_gust(index):
    """The same gust that carries the clouds, trees, leaves, and grass."""
    return 0.65 + 0.35 * np.sin(index * 0.22)


def _box(cx, cy, rx, ry, pad=12):
    x0 = int(max(0, np.floor(cx - rx - pad)))
    y0 = int(max(0, np.floor(cy - ry - pad)))
    x1 = int(min(WIDTH, np.ceil(cx + rx + pad)))
    y1 = int(min(HEIGHT, np.ceil(cy + ry + pad)))
    return x0, y0, x1, y1


def _over(frame, x0, y0, x1, y1, mask, tone):
    if x0 >= x1 or y0 >= y1:
        return
    alpha = np.clip(mask, 0, 1)[..., None]
    roi = frame[y0:y1, x0:x1].astype(np.float32)
    frame[y0:y1, x0:x1] = np.clip(roi * (1.0 - alpha) + tone * alpha, 0, 255).astype(np.uint8)


def add_far_wood(frame, grain, index):
    """Small distant crowns along the hills. They lean left with the clouds."""
    rng = np.random.default_rng(21)
    haze = np.array([62, 108, 70], np.float32)
    leaf = np.array([36, 86, 38], np.float32)
    lean = -3.0 - 6.0 * (0.5 + 0.5 * np.sin(index * 0.22))
    for _ in range(28):
        cx = float(rng.integers(-10, WIDTH + 10)) + lean
        base = 318.0 + float(rng.integers(-6, 8))
        height = float(rng.integers(22, 42))
        spread = float(rng.integers(14, 28))
        cy = base - height * 0.55
        x0, y0, x1, y1 = _box(cx, cy, spread, height * 0.55, 8)
        if x0 >= x1 or y0 >= y1:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        nx = (xx - cx) / spread
        ny = (yy - cy) / (height * 0.5)
        wobble = 0.18 * (grain[y0:y1, x0:x1] - 0.5)
        dist = np.sqrt(nx * nx + ny * ny) + wobble
        mask = np.clip((1.05 - dist) / 0.28, 0, 1) * 0.82
        mask *= np.clip((MEADOW + 6 - yy) / 12.0, 0, 1)
        mask = cv2.GaussianBlur(mask, (0, 0), 0.7)
        light = np.clip(0.4 - 0.3 * nx, 0, 1)
        tone = haze * (1 - light[..., None]) + leaf * light[..., None]
        _over(frame, x0, y0, x1, y1, mask, tone)


def add_meadow(frame, grain):
    """Grass ground in front of the wood."""
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
    span = np.arange(WIDTH, dtype=np.float32)
    edge = MEADOW + 8 * np.sin(span * 0.016 + 0.5) + 4 * np.sin(span * 0.041)
    cover = np.clip((yy - edge[None, :]) / 16.0, 0, 1)
    cover = cv2.GaussianBlur(cover, (0, 0), 1.8)
    coarse = cv2.resize(grain, (WIDTH // 26, HEIGHT // 26), interpolation=cv2.INTER_AREA)
    coarse = cv2.resize(coarse, (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR)
    soil = np.array([28, 78, 36], np.float32)
    leaf = np.array([42, 128, 52], np.float32)
    light = np.array([58, 156, 70], np.float32)
    patch = np.clip(coarse, 0, 1)
    tone = soil * (1 - patch[..., None]) + leaf * patch[..., None]
    sunlit = np.clip(0.55 + 0.45 * (1.0 - xx / (WIDTH - 1)), 0, 1)
    tone = tone * (1 - sunlit[..., None] * 0.18) + light * (sunlit[..., None] * 0.18)
    shade = 1.0 - 0.16 * np.clip((yy - MEADOW) / 140.0, 0, 1)
    tone *= (0.86 + 0.2 * grain)[..., None] * shade[..., None]
    alpha = np.clip(cover, 0, 1)[..., None]
    base = frame.astype(np.float32)
    frame[:] = np.clip(base * (1 - alpha) + tone * alpha, 0, 255).astype(np.uint8)


def _river_path(depth):
    """Water and floating leaves share the same perspective and bends."""
    along = np.log1p(1.8 * depth)
    center = 463 - 165 * depth + (23 + 60 * depth) * np.cos(12 * along)
    return along, center


def add_river(frame, grain, index):
    """Paint a winding stream from the distant trees to the foreground."""
    y0 = RIVER_TOP
    depth = np.linspace(0, 1, HEIGHT - y0, dtype=np.float32)[:, None]
    along, center = _river_path(depth)
    # Widen the horizontal span where the current runs across the frame.
    half = (5 + 46 * depth ** 1.4) * np.hypot(1, 0.24 * np.gradient(center, axis=0))
    x0 = int(np.min(center - half)) - 12
    x1 = int(np.max(center + half)) + 12
    xx = np.arange(x0, x1, dtype=np.float32)
    noise = grain[y0:, x0:x1] - 0.5
    inset = half - np.abs(xx - center) + (4 + 12 * depth) * noise

    # A narrow earthen bank shades the water along both edges.
    fade = np.clip(depth * 12, 0, 1)
    bank = np.clip((inset + 3 + 5 * depth) / 3, 0, 1)
    earth = np.array([29, 65, 59], np.float32) * (1 + 0.5 * noise[..., None])
    _over(frame, x0, y0, x1, HEIGHT, bank * fade, earth)

    # Broken sky reflections travel downstream, farther per frame up close.
    phase = 2 * np.pi * index / place.FRAMES
    current = along - RIVER_SPEED * index / place.FPS
    wave = np.sin(RIVER_WAVENUMBER * current + 0.5 * np.sin(0.12 * xx + 22 * along) + noise)
    flecks = np.cos(0.18 * (xx - center) + 61 * along - 7 * phase + 3 * noise)
    glint = np.clip(5 * (wave - 0.8), 0, 1) * np.clip(0.3 + flecks, 0, 1)
    light = np.clip(inset / (half * 0.65), 0, 1) * (0.38 + 0.5 * depth)
    shade = np.array([73, 89, 38], np.float32)
    sky = np.array([212, 168, 72], np.float32)
    water = shade + (sky - shade) * light[..., None]
    water += (9 * wave + 18 * noise)[..., None]
    water += np.array([66, 94, 130], np.float32) * (glint * light)[..., None]
    _over(frame, x0, y0, x1, HEIGHT, np.clip(inset / 2, 0, 1) * fade, water)

    wet = np.zeros((HEIGHT, WIDTH), bool)
    wet[y0:, x0:x1] = inset > 0
    return wet


def add_sun(frame):
    """A bright sun in the upper left, with a soft halo."""
    cx, cy, radius = int(SUN[0]), int(SUN[1]), 28
    glow = np.zeros(frame.shape[:2], np.float32)
    cv2.circle(glow, (cx, cy), 78, 1.0, -1)
    glow = cv2.GaussianBlur(glow, (0, 0), 22)
    disc = np.zeros(frame.shape[:2], np.float32)
    cv2.circle(disc, (cx, cy), radius, 1.0, -1)
    disc = cv2.GaussianBlur(disc, (0, 0), 1.4)
    core = np.zeros(frame.shape[:2], np.float32)
    cv2.circle(core, (cx, cy), radius - 8, 1.0, -1)
    core = cv2.GaussianBlur(core, (0, 0), 2.2)
    halo = np.array([90, 190, 255], np.float32)
    gold = np.array([70, 210, 255], np.float32)
    pale = np.array([170, 236, 255], np.float32)
    base = frame.astype(np.float32)
    base = base + halo * glow[..., None] * 0.55
    base = base * (1.0 - disc[..., None] * 0.92) + gold * (disc[..., None] * 0.92)
    base = base * (1.0 - core[..., None] * 0.55) + pale * (core[..., None] * 0.55)
    frame[:] = np.clip(base, 0, 255).astype(np.uint8)


def _sky_mask(frame):
    """Keep drifting clouds on the open sky, behind the nearer trees."""
    sky = np.clip((frame[:, :, 0].astype(np.float32) - 70) / 90.0, 0, 1)
    high = np.clip((HORIZON - 18 - np.arange(HEIGHT, dtype=np.float32)) / 36.0, 0, 1)
    return cv2.GaussianBlur(sky * high[:, None], (5, 5), 1.2)


def add_grove_clouds(frame, index):
    """White banks drift from right to left and repeat."""
    color = np.zeros_like(frame, np.float32)
    cover = np.zeros((HEIGHT, WIDTH), np.float32)
    banks = ((140, 62, 0.3), (470, 48, 1.2), (790, 74, 2.0), (300, 118, 0.8))
    span = WIDTH + 300
    # Drift from right to left, slower than a full pass across the clip.
    speed = span / ((place.FPS * 6) * 4)
    for cx, cy, phase in banks:
        ox = (cx + 130 - index * speed) % span - 130
        for puff in range(6):
            px = int(ox + (puff - 2.5) * 50 + np.sin(phase + puff) * 5)
            py = int(cy + np.sin(phase + puff * 0.7) * 5)
            radius = 34 + (puff % 3) * 9
            cv2.circle(color, (px, py), radius, (248, 248, 250), -1)
            cv2.circle(cover, (px, py), radius, 0.62, -1)
        for puff in range(4):
            px = int(ox + (puff - 1.5) * 38)
            py = int(cy - 22)
            radius = 24 + puff * 4
            cv2.circle(color, (px, py), radius, (255, 255, 255), -1)
            cv2.circle(cover, (px, py), radius, 0.55, -1)
    color = cv2.GaussianBlur(color, (41, 41), 13)
    cover = cv2.GaussianBlur(cover, (41, 41), 13)
    alpha = np.clip(cover, 0, 0.7) * _sky_mask(frame)
    alpha = alpha[..., None]
    base = frame.astype(np.float32)
    frame[:] = np.clip(base * (1 - alpha) + color * alpha, 0, 255).astype(np.uint8)


def _paint_trunk(frame, x, base, height, width):
    """A tapered trunk. Bark stays darker on the shaded side."""
    top = base - height
    x0, y0, x1, y1 = _box(x, (top + base) * 0.5, width * 1.4, height * 0.55, 6)
    if x0 >= x1 or y0 >= y1:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    along = np.clip((yy - top) / max(height, 1.0), 0, 1)
    half = width * (0.42 + 0.7 * along)
    dist = np.abs(xx - x) / np.maximum(half, 1.0)
    mask = ((yy >= top) & (yy <= base) & (dist <= 1.0)).astype(np.float32)
    mask *= np.clip((1.0 - dist) / 0.18, 0, 1)
    mask = cv2.GaussianBlur(mask, (0, 0), 0.6)
    bark = np.array([32, 58, 78], np.float32)
    lit = np.array([48, 82, 108], np.float32)
    side = np.clip(0.5 - (xx - x) / np.maximum(half * 2.2, 1.0), 0, 1)
    tone = bark * (1 - side[..., None]) + lit * side[..., None]
    _over(frame, x0, y0, x1, y1, mask, tone)


def _paint_lobe(frame, grain, cx, cy, rx, ry, strength):
    """One leafy mass, lit from the sun on the left."""
    x0, y0, x1, y1 = _box(cx, cy, rx, ry, 10)
    if x0 >= x1 or y0 >= y1:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    nx = (xx - cx) / max(rx, 1.0)
    ny = (yy - cy) / max(ry, 1.0)
    local = cv2.GaussianBlur(grain[y0:y1, x0:x1], (0, 0), 2.4)
    wobble = 0.16 * (local - 0.5)
    dist = np.sqrt(nx * nx + ny * ny) + wobble
    mask = np.clip((1.08 - dist) / 0.22, 0, 1) * strength
    mask = cv2.GaussianBlur(mask, (0, 0), 0.8)
    light = np.clip(0.42 - 0.38 * nx - 0.28 * ny, 0, 1)
    dark = np.array([20, 58, 24], np.float32)
    mid = np.array([32, 98, 38], np.float32)
    sun = np.array([52, 142, 58], np.float32)
    tone = dark * (1 - light[..., None]) + mid * light[..., None]
    shine = np.clip(light - 0.55, 0, 1)[..., None] * 1.4
    tone = tone * (1 - shine) + sun * shine
    tone *= (0.9 + 0.16 * grain[y0:y1, x0:x1])[..., None]
    _over(frame, x0, y0, x1, y1, mask, tone)


def _paint_pine(frame, grain, x, base, height, spread, lean):
    """A tapered crown. The tip stays narrow and the lower boughs widen."""
    _paint_trunk(frame, x, base, height * 0.34, max(4.0, spread * 0.08))
    x = x + lean
    top = base - height
    foot = base - height * 0.28
    x0, y0, x1, y1 = _box(x, (top + foot) * 0.5, spread, height * 0.4, 10)
    if x0 >= x1 or y0 >= y1:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    along = np.clip((yy - top) / max(foot - top, 1.0), 0, 1)
    half = spread * (0.08 + 0.92 * along ** 0.92)
    jag = 1.0 + 0.1 * np.sin(yy * 0.21 + x * 0.03) + 0.08 * (grain[y0:y1, x0:x1] - 0.5)
    dist = np.abs(xx - x) / np.maximum(half * jag, 1.0)
    mask = ((yy >= top) & (yy <= foot) & (dist <= 1.0)).astype(np.float32)
    mask *= np.clip((1.0 - dist) / 0.16, 0, 1)
    mask *= np.clip((foot - yy) / 8.0, 0, 1)
    mask = cv2.GaussianBlur(mask, (0, 0), 0.7)
    nx = (xx - x) / max(spread, 1.0)
    light = np.clip(0.4 - 0.42 * nx - 0.12 * along, 0, 1)
    dark = np.array([18, 54, 24], np.float32)
    mid = np.array([30, 92, 36], np.float32)
    sun = np.array([46, 128, 52], np.float32)
    tone = dark * (1 - light[..., None]) + mid * light[..., None]
    shine = np.clip(light - 0.58, 0, 1)[..., None]
    tone = tone * (1 - shine) + sun * shine
    tone *= (0.9 + 0.14 * grain[y0:y1, x0:x1])[..., None]
    _over(frame, x0, y0, x1, y1, mask, tone)
    for oy, scale in ((0.22, 0.42), (0.4, 0.62), (0.56, 0.78)):
        _paint_lobe(frame, grain, x - spread * 0.06, top + height * oy, spread * scale, height * 0.09, 0.72)


def _tree_lean(x, height, index):
    """Crowns stay bent left, and the bend breathes with the cloud wind."""
    sway = 0.5 + 0.5 * np.sin(index * 0.22 + x * 0.01)
    return -(10.0 + 18.0 * sway) * (height / 220.0)


def _paint_leaf(frame, x, y, size, tilt, fold, color, opacity):
    """A pointed blade with a sunlit half and a narrow central vein."""
    x0, y0, x1, y1 = _box(x, y, size, size, 2)
    if x0 >= x1 or y0 >= y1:
        return
    dy, dx = np.ogrid[y0:y1, x0:x1]
    dx, dy = dx - x, dy - y
    c, s = np.cos(tilt), np.sin(tilt)
    along = (dx * c + dy * s) / size
    across = dy * c - dx * s
    half = size * fold * (1.0 - along ** 2)
    mask = np.clip(half - np.abs(across) + 0.5, 0, 1)
    vein = np.maximum(0, 1.0 - np.abs(across))
    light = 0.78 + 0.22 * (across < 0) + 0.24 * vein
    _over(frame, x0, y0, x1, y1, mask * opacity, color * light[..., None])


def _wind_push(start, flight):
    """Accumulate wind pressure since release, even across the clip boundary."""
    frames = flight * place.FPS
    steps = np.arange(frames)
    gusts = wind_gust((start + steps) % place.FRAMES)
    return np.sum(gusts ** 2 * np.minimum(1.0, frames - steps)) / place.FPS


def _float_leaf(frame, wet, x, y, seconds, size, fold, color, phase):
    """Leave a ripple at touchdown and follow the current from that exact spot."""
    if seconds < 0.75:
        t = seconds / 0.75
        radius = size * (0.6 + 2.2 * t)
        x0, y0, x1, y1 = _box(x, y, radius, radius * 0.4, 2)
        yy, xx = np.ogrid[y0:y1, x0:x1]
        ring = np.clip(1.6 - np.abs(np.hypot(xx - x, 2.5 * (yy - y)) - radius), 0, 1)
        ring *= wet[y0:y1, x0:x1] * (1 - t) * 0.7
        _over(frame, x0, y0, x1, y1, ring, np.array([255, 242, 189], np.float32))

    # Advance in the same space as the ripples, not in screen pixels.
    along, entry = _river_path((y - RIVER_TOP) / RIVER_LENGTH)
    travel = seconds * RIVER_SPEED * (1.12 + 0.04 * np.cos(phase))
    depth = np.expm1(along + travel) / 1.8
    py = RIVER_TOP + depth * RIVER_LENGTH
    size *= np.exp(travel)
    if py - size >= HEIGHT:
        return

    _, center = _river_path(depth)
    settle = 1 - np.exp(-1.5 * seconds)
    drift = (3 + 6 * depth) * np.sin(phase + 0.9 * seconds)
    px = center + (x - entry) * (1 - 0.35 * settle) + drift * settle
    tilt = 0.55 * np.sin(phase + 1.4 * seconds) * settle
    fold += (0.36 - fold) * settle
    _paint_leaf(frame, px, py + 1.3, size, tilt, fold, (49, 58, 18), 0.55)
    _paint_leaf(frame, px, py, size, tilt, fold, color, 1.0)


def _leaf_flutter(flutter, gust, progress):
    """Curl and turn in a gust, then flatten just before landing."""
    tilt = (1.1 * np.cos(flutter) - 0.4 * gust) * min(1.0, (1.0 - progress) * 6)
    fold = 0.33 + 0.13 * np.sin(1.5 * flutter)
    return tilt, fold


def _leaf_positions(index, x, base, height, spread, center):
    """Stagger releases and carry some leaves from the upwind tree into the foreground."""
    rng = np.random.default_rng(x)
    gust = wind_gust(index % place.FRAMES)
    colors = ((34, 166, 108), (28, 148, 68), (30, 182, 198), (38, 174, 136))
    count = round(spread * place.CLIP_SECONDS / 64)
    for i, (delay, side, level, hang, phase, scale) in enumerate(rng.random((count, 6))):
        start = (i + delay) * place.FRAMES / count
        age = (index - start) % place.FRAMES / place.FPS
        foreground = center is not None and x > center and level > 0.2
        duration = 2.8 + 1.5 * hang + (0.9 if foreground else 0)
        since_landing = age - duration

        # Higher branches are narrower and lean farther at the moment of release.
        origin = x + (side - 0.5) * (1.36 - 0.44 * level) * spread
        origin += (0.35 + 0.44 * level) * _tree_lean(x, height, start)
        drop = height * (0.48 + 0.50 * level)
        # Stop accumulating drift on landing. A lull slows the leaf without pulling it back.
        flight = min(age, duration)
        progress = flight / duration
        push = _wind_push(start, flight)
        phase *= 2 * np.pi
        flutter = phase + flight * (2.4 + 1.2 * scale) + 2.1 * push
        drift = (0.52 + 0.18 * hang) * push
        sway = 0.085 * (np.sin(flutter) - np.sin(phase))
        size = (3.0 + height * 0.02) * (0.8 + 0.35 * scale)
        ground_offset = HEIGHT - 20 - base if foreground else height * 0.04
        px = origin + spread * (sway - drift)
        py = base - drop + (drop + ground_offset) * progress
        py += height * (0.018 * np.sin(2 * flutter) - 0.09 * gust ** 2) * np.sin(np.pi * progress)
        if foreground:
            # High leaves ride a longer arc and look larger as they approach.
            reach = max(0, x - center - spread * (1 + 0.5 * np.sin(phase)))
            px -= reach * progress * (2 - progress)
            py -= 0.8 * height * np.sin(np.pi * progress)
            size *= 1 + 0.45 * progress
        tilt, fold = _leaf_flutter(flutter, gust, progress)
        color = colors[i % len(colors)]
        # A leaf already aloft at frame zero is distinct from the next release.
        key = (x, i, index < start)
        yield key, (px, py, size, tilt, fold, color), age, since_landing, phase


def _person_edge(sprite):
    """Top solid pixel in each column, in the same coordinates as paste_person."""
    if sprite is None:
        return ()
    x, y, width, _ = place.sprite_box(WIDTH, HEIGHT, sprite)
    solid = sprite[:, :, 3] >= 128
    if not solid.any():
        return ()
    edge = np.full(WIDTH, HEIGHT, np.float32)
    edge[x:x + width] = np.where(solid.any(axis=0), y + solid.argmax(axis=0), HEIGHT)
    return tuple(edge)


def _leaf_span(x, size):
    radius = max(1, round(size * 0.7))
    return max(0, x - radius), min(WIDTH - 1, x + radius)


def _raise_surface(surface, x, y, size, angle):
    """Only leaves still resting on the person can support the next arrival."""
    left, right = _leaf_span(x, size)
    dx = np.arange(left, right + 1) - x
    top = y + dx * np.tan(angle) - size * 0.36 * (1 - (dx / size) ** 2)
    patch = surface[left:right + 1]
    np.minimum(patch, top, out=patch)


def _catch_leaf(surface, previous, x, y, size, tilt):
    """Sweep the falling blade across the surface, then raise just its footprint."""
    old_x, old_y = previous
    if y <= old_y:
        return None
    steps = int(np.ceil(max(abs(x - old_x), y - old_y)))
    for step in range(1, steps + 1):
        col = round(old_x + (x - old_x) * step / steps)
        if not 0 <= col < WIDTH or surface[col] >= HEIGHT:
            continue
        bottom = old_y + (y - old_y) * step / steps + size * 0.25
        if not 0 <= bottom - surface[col] <= size * 0.5:
            continue
        left, right = _leaf_span(col, size)
        slope = np.clip((surface[right] - surface[left]) / (right - left), -0.55, 0.55)
        angle = np.arctan(slope) + 0.12 * tilt
        cy = surface[col] - size * 0.1
        _raise_surface(surface, col, cy, size, angle)
        return col, cy, size, angle
    return None


def _loose_leaf(settled, index):
    """Peel off the downwind edge without pulling out a supporting leaf."""
    candidates = []
    for i, (pose, landed, _, _) in enumerate(settled):
        x, _, size, _, _ = pose
        if index - landed < 0.75 * place.FPS:
            continue
        left, right = _leaf_span(x, size)
        if any(left <= other[0] <= right for other, *_ in settled[i + 1:]):
            continue
        candidates.append((x, i))
    return min(candidates)[1] if candidates else None


def _blown_leaf(pose, start, phase, index):
    """Lift from the exact resting pose, flutter left and settle in the foreground."""
    x, y, size, angle, color = pose
    age = (index - start) / place.FPS
    duration = 2.5 + 0.3 * np.cos(phase)
    flight = min(age, duration)
    progress = flight / duration
    push = _wind_push(start, flight)
    gust = wind_gust(index)
    flutter = phase + 3.2 * flight + 2.1 * push
    drift = 32 * flight + 100 * push + 6 * (np.sin(flutter) - np.sin(phase))
    x -= drift * (1 - np.exp(-3 * flight))
    lift = 7 * size + 18 * gust ** 2 + 5 * np.sin(2 * flutter)
    y += (HEIGHT - 20 - y) * progress ** 2 - lift * np.sin(np.pi * progress)
    tilt, fold = _leaf_flutter(flutter, gust, progress)
    opening = min(1.0, 4 * flight)
    tilt = angle * (1 - opening) + tilt * opening
    fold = 0.42 * (1 - opening) + fold * opening
    return (x, y, size, tilt, fold, color), age, age - duration


@lru_cache(maxsize=1)
def _leaf_frames(edge):
    """Simulate once per silhouette so previews and out-of-order frames agree."""
    surface = np.array(edge)
    columns = np.flatnonzero(surface < HEIGHT)
    center = (columns[0] + columns[-1]) / 2 if len(columns) else None
    previous = {}
    caught = set()
    settled = []
    released = []
    frames = []
    broadleaf = [(x, base, height, spread) for x, base, height, spread, kind, _ in _trees() if kind != "pine"]
    for index in range(place.FRAMES):
        free = {}
        for x, base, height, spread in broadleaf:
            free[x] = []
            positions = _leaf_positions(index, x, base, height, spread, center)
            for key, pose, age, since_landing, phase in positions:
                if key in caught:
                    continue
                if edge and since_landing < 1 / place.FPS:
                    px, py, size, tilt, _, color = pose
                    contact = _catch_leaf(surface, previous.get(key, (px, py)), px, py, size, tilt)
                    if contact is not None:
                        caught.add(key)
                        settled.append(((*contact, color), index, phase, x))
                        continue
                    previous[key] = px, py
                free[x].append((pose, age, since_landing, phase))
        # At most one departure per strong gust and per four arrivals.
        if len(caught) >= 4 * (len(released) + 1) and wind_gust(index - 1) < 0.92 <= wind_gust(index):
            loose = _loose_leaf(settled, index)
            if loose is not None:
                pose, _, phase, tree = settled.pop(loose)
                released.append((pose, index, phase, tree))
                surface[:] = edge
                for resting, *_ in settled:
                    _raise_surface(surface, *resting[:4])

        airborne = []
        for pose, start, phase, tree in released:
            flying, age, since_landing = _blown_leaf(pose, start, phase, index)
            if since_landing < 0:
                airborne.append(flying)
            else:
                free[tree].append((flying, age, since_landing, phase))
        frames.append((free, tuple(pose for pose, *_ in settled), airborne))
    return frames


def _falling_leaves(frame, wet, leaves):
    """Uncaught leaves settle on land or drift downstream."""
    for pose, age, since_landing, phase in leaves:
        px, py, size, tilt, fold, color = pose
        if since_landing >= 0 and 0 <= round(px) < WIDTH and wet[round(py), round(px)]:
            _float_leaf(frame, wet, px, py, since_landing, size, fold, color, phase)
        elif since_landing < 1.0:
            opacity = min(1.0, age * 4, 1.0 - since_landing)
            _paint_leaf(frame, *pose, opacity)


def _drop_fruit(x, y, ground, height, velocity, age):
    """Carry the branch velocity into a fall and one small, damped bounce."""
    distance = ground - y
    flight = np.sqrt(distance / height)
    fall = min(1.0, age / flight)
    bounce = np.clip((age - flight) / (0.45 * flight), 0, 1)
    # Both progress values stop at one, so the resting pose stays fixed.
    x += velocity * flight * (fall + 0.3 * bounce * (2 - bounce))
    y += distance * (fall ** 2 - 0.2 * bounce * (1 - bounce))
    tilt = np.clip(velocity * 0.04, -0.55, 0.55) * (fall + bounce)
    return x, y, tilt


def _fruit_sprig(frame, x, y, size, side, rng):
    """A short twig fades into the crown and stays behind when the fruit drops."""
    length = size * rng.uniform(1.7, 3.6)
    rise = size * rng.uniform(-0.65, 1.65)
    bow = size * rng.uniform(0.08, 0.62)
    x0, y0, x1, y1 = _box(x, y, length, abs(rise) + bow, 2)
    yy, xx = np.ogrid[y0:y1, x0:x1]
    t = -side * (xx - x) / length
    curve = y - rise * t - 4 * bow * t * (1 - t)
    bark = np.clip(1.15 + 0.5 * t - np.abs(yy - curve), 0, 1)
    bark *= np.clip(0.5 + t * length, 0, 1) * np.clip(1 - t, 0, 1)
    _over(frame, x0, y0, x1, y1, bark * 0.85, (25, 62, 75))

    tip = None
    for at in (0, 0.38, 0.76):
        if rng.random() < 0.22:
            continue
        tilt = rng.uniform(-1.1, 0.9)
        span = size * rng.uniform(0.59, 1.12)
        direction = rng.choice((-1, 1))
        px = x - side * at * length + direction * span * np.cos(tilt)
        py = y - rise * at - 4 * bow * at * (1 - at) + direction * span * np.sin(tilt)
        tone = np.array([31, 117, 58]) * rng.uniform(0.62, 1.14)
        leaf = (px, py, span, tilt, rng.uniform(0.29, 0.45), tone, 0.86)
        if at == 0 and py > y + 0.4 * span:
            tip = leaf
        else:
            _paint_leaf(frame, *leaf)
    return tip


def _fruit_light(u, v, dist, shade, sun, exposure):
    """Soft sunlight, with a little reflected green under the fruit."""
    normal = np.sqrt(np.clip(1 - dist ** 2, 0, 1))
    diffuse = np.clip(0.18 + 0.60 * normal - 0.43 * u - 0.52 * v, 0, 1)
    bounce = np.clip(v + 0.15, 0, 1) * (1 - normal)
    tone = shade + diffuse[..., None] * (np.array(sun) - shade)
    return tone * exposure + bounce[..., None] * (12, 22, 9)


def _paint_apple(
    frame, x, y, radius, side, tilt=0.0, ground=None, *, green=False,
    form=0.0, blush=0.0, exposure=1.0, stem_length=1.45,
):
    """A slightly uneven apple with a hollow around the stem and mottled skin."""
    # Scale the drawing without moving the landing point or changing the bounce.
    radius *= APPLE_SCALE
    x0, y0, x1, y1 = _box(x, y, radius * 1.6, radius * 1.6, 2)
    yy, xx = np.ogrid[y0:y1, x0:x1]
    dx, dy = (xx - x) / radius, (yy - y) / radius
    if ground is None:
        shadow = np.clip(1.4 - np.hypot(dx - 0.22, dy - 0.28), 0, 1)
    else:
        contact = (yy - ground) / radius - 0.9
        shadow = np.clip(1.3 - np.hypot(dx - 0.1, 3 * contact), 0, 1)
    _over(frame, x0, y0, x1, y1, shadow * 0.45, (8, 24, 12))
    c, s = np.cos(tilt), np.sin(tilt)
    nx, ny = dx * c + dy * s, dy * c - dx * s
    stem_x = (ny + stem_length) * (0.28 * form + 0.32 * side * (ny + 0.64))
    stem = np.clip(1.18 - np.abs(nx - stem_x) * radius, 0, 1)
    stem *= np.clip((ny + stem_length) * radius + 0.7, 0, 1) * (ny < -0.48)
    _over(frame, x0, y0, x1, y1, stem, (26, 59, 85))

    # The two shoulders rise to different heights. The base is narrower and flatter.
    u = nx + 0.15 * form * ny
    v = ny * (1.05 + 0.08 * blush) - 0.12 * form * u
    hollow = np.exp(-12 * u ** 2)
    dist = np.hypot(u * (1 + (0.14 + 0.06 * form) * v), v * (1 + (0.17 - 0.11 * v) * hollow))
    dist += 0.03 * np.sin(5 * u + form) * v
    mask = np.clip((1 - dist) * radius + 0.5, 0, 1)
    if green:
        shade, sun = (21, 84, 48), (54, 201, 140 + 37 * blush)
    else:
        shade, sun = (23, 24, 104), (40, 64 + 23 * blush, 226 + 14 * form)
    tone = _fruit_light(dx, dy, dist, shade, sun, exposure)
    # Skin markings turn with the fruit, but the soft reflection stays sunward.
    flecks = np.sin(13 * u + 3 * np.sin(5 * v + form)) * np.sin(10 * v + 8 * u + blush)
    tone += flecks[..., None] * (2, 6, 7)
    tone *= (1 - 0.38 * hollow * np.exp(-12 * (v + 0.76) ** 2))[..., None]
    shine = np.exp(-10 * (dx + 0.47) ** 2 - 14 * (dy + 0.37 + 0.12 * form) ** 2)
    tone += (shine * exposure)[..., None] * (50, 43, 21)
    _over(frame, x0, y0, x1, y1, mask, tone)


def _paint_cherries(
    frame, x, y, radius, side, tilt=0.0, ground=None, *,
    form=0.0, blush=0.0, exposure=1.0, stem_length=2.8,
):
    """A pair of uneven, heart-shaped cherries on two curved stems."""
    radius *= CHERRY_SCALE
    x0, y0, x1, y1 = _box(x, y, 3 * radius, 3.6 * radius, 2)
    yy, xx = np.ogrid[y0:y1, x0:x1]
    dx, dy = (xx - x) / radius, (yy - y) / radius
    angle = 0.35 * tilt
    c, s = np.cos(angle), np.sin(angle)
    nx, ny = dx * c + dy * s, dy * c - dx * s

    for berry in (-1, 1):
        offset = berry * (1.02 + 0.19 * blush) + 0.52 * form
        level = berry * (0.46 * form + 0.18 * side)
        scale = 1 + 0.10 * berry * blush
        t = np.clip((ny + stem_length) / (stem_length + level), 0, 1)
        bow = (0.48 * berry + 0.75 * form) * t * (1 - t)
        stem = np.clip(1.0 - np.abs(nx - offset * t - bow) * radius, 0, 1)
        stem *= np.clip((ny + stem_length) * radius + 0.7, 0, 1) * (ny < level)
        _over(frame, x0, y0, x1, y1, stem, (33, 115, 104))

        u = (dx - offset * c + level * s) / scale
        v = (dy - offset * s - level * c) / scale
        if ground is None:
            shadow = np.clip(1.4 - np.hypot(u - 0.23, v - 0.3), 0, 1)
        else:
            contact = (yy - ground) / radius - 0.9 - offset * s - level * c
            shadow = np.clip(1.3 - np.hypot(u - 0.1, 3 * contact), 0, 1)
        _over(frame, x0, y0, x1, y1, shadow * 0.5, (8, 24, 12))
        bx, by = (nx - offset) / scale, (ny - level) / scale
        notch = 0.19 * np.exp(-12 * bx ** 2) * np.maximum(0, -by)
        dist = np.hypot(bx * (1 + 0.14 * by), by * (0.98 + notch))
        mask = np.clip((1 - dist) * radius * scale + 0.5, 0, 1)
        sun = (41 - 13 * blush, 35 + 13 * blush, 204 + 23 * blush + 12 * berry)
        tone = _fruit_light(u, v, dist, (23, 10, 66), sun, exposure)
        shine = np.exp(-24 * (u + 0.46) ** 2 - 12 * (v + 0.35 + 0.14 * berry) ** 2)
        tone += (shine * exposure)[..., None] * (89, 87, 53)
        _over(frame, x0, y0, x1, y1, mask, tone)


def _tree(frame, grain, x, base, height, spread, kind, index, fruit):
    """One tree. Broadleaf for the grove, a narrower crown farther back."""
    lean = _tree_lean(x, height, index)
    shade = np.zeros(frame.shape[:2], np.float32)
    cv2.ellipse(
        shade,
        (int(x + 10 + lean * 0.4), int(base + 4)),
        (max(10, int(spread * 0.55)), max(4, int(spread * 0.12))),
        0,
        0,
        360,
        1.0,
        -1,
    )
    shade = cv2.GaussianBlur(shade, (0, 0), 5)
    frame[:] = np.clip(frame.astype(np.float32) * (1.0 - shade[..., None] * 0.28), 0, 255).astype(np.uint8)
    if kind == "pine":
        _paint_pine(frame, grain, x, base, height, spread, lean)
        return
    _paint_trunk(frame, x, base, height * 0.42, max(5.0, spread * 0.09))
    crown_y = base - height * 0.62
    lobes = (
        (0.0, 0.12, 0.58, 0.28, 0.95),
        (-0.36, 0.04, 0.42, 0.26, 0.94),
        (0.34, 0.02, 0.44, 0.26, 0.94),
        (-0.18, -0.2, 0.4, 0.26, 0.92),
        (0.2, -0.18, 0.4, 0.25, 0.9),
        (0.0, -0.32, 0.36, 0.24, 0.9),
        (-0.46, -0.1, 0.28, 0.2, 0.84),
        (0.44, -0.08, 0.3, 0.2, 0.84),
        (0.02, 0.02, 0.34, 0.22, 0.88),
    )

    def branch(ox, oy, bend=lean):
        # Higher lobes travel farther, so the crown leans with the wind.
        reach = np.clip(0.45 - oy, 0.35, 1.0)
        return x + ox * spread + bend * reach, crown_y + oy * height

    for ox, oy, rx, ry, amount in lobes:
        px, py = branch(ox, oy)
        _paint_lobe(frame, grain, px, py, rx * spread, ry * height, amount)
    # Seed by tree, not by frame or screen position, so the skin follows each fruit.
    rng = np.random.default_rng(x + 1)
    traits = rng.uniform(-1, 1, (len(fruit), 3))
    if kind == "apple":
        fruit_scale, lengths = APPLE_SCALE, rng.uniform(1.2, 1.65, len(fruit))
    else:
        fruit_scale, lengths = CHERRY_SCALE, rng.uniform(2.25, 3.4, len(fruit))

    # Keep the twigs on the tree after a fall. Only drooping tips overlap the fruit.
    tips = []
    for (_, ox, oy, scale, _), length in zip(fruit, lengths):
        px, py = branch(ox, oy)
        radius = spread * scale
        tip = _fruit_sprig(frame, px, py - radius * fruit_scale * length, radius, 1 if ox > 0 else -1, rng)
        if tip is not None:
            tips.append(tip)

    for (paint_fruit, ox, oy, scale, drop), (form, blush, light), length in zip(fruit, traits, lengths):
        radius = spread * scale
        side = 1 if ox > 0 else -1
        exposure = np.clip(0.91 - 0.16 * (ox + oy) + 0.14 * light, 0.7, 1.05)
        px, py = branch(ox, oy)
        tilt, ground = 0.0, None
        # Use the full clip clock, not the repeating leaf or camera cycle.
        if drop is not None and index >= drop[0] * place.FPS:
            seconds, offset = drop
            release = seconds * place.FPS
            px, py = branch(ox, oy, _tree_lean(x, height, release))
            previous, _ = branch(ox, oy, _tree_lean(x, height, release - 1))
            velocity = (px - previous) * place.FPS
            ground = base + offset * radius
            px, py, tilt = _drop_fruit(px, py, ground, height, velocity, index / place.FPS - seconds)
        paint_fruit(
            frame, px, py, radius, side, tilt, ground,
            form=form, blush=blush, exposure=exposure, stem_length=length,
        )
    for leaf in tips:
        _paint_leaf(frame, *leaf)


def _trees():
    """Near trees on the left and a few crowns behind the meadow."""
    red = _paint_apple
    green = partial(_paint_apple, green=True)
    pair = _paint_cherries
    # Painter, crown coordinates, radius scale and optional (release second, ground offset in radii).
    near_apples = (
        (red, -0.04, -0.38, 0.051, None), (red, 0.22, -0.26, 0.056, None),
        (red, -0.22, -0.17, 0.06, None), (red, 0.01, -0.08, 0.052, (12.5, 2.0)),
        (red, 0.21, 0.035, 0.063, (8.25, 0.4)), (red, -0.16, 0.13, 0.058, (2.25, 1.1)),
        (red, 0.12, 0.21, 0.061, None), (red, -0.18, -0.32, 0.052, None),
        (red, 0.09, -0.18, 0.055, None), (red, -0.27, 0.21, 0.057, None),
        (green, -0.06, -0.25, 0.053, None), (green, 0.22, -0.13, 0.055, None),
        (green, -0.25, 0.0, 0.058, None), (green, -0.045, 0.20, 0.056, (11.5, 2.8)),
        (green, 0.10, -0.33, 0.051, None), (green, -0.13, -0.09, 0.054, None),
        (green, 0.05, 0.09, 0.059, None),
    )
    river_apples = (
        (red, -0.12, -0.27, 0.062, None), (red, 0.31, -0.11, 0.069, (6.25, 1.0)),
        (red, -0.37, 0.01, 0.071, None), (red, 0.02, 0.16, 0.066, None),
        (red, -0.24, -0.13, 0.064, None), (red, 0.17, 0.05, 0.068, None),
        (green, 0.03, -0.08, 0.066, None), (green, -0.17, 0.19, 0.068, (3.5, 1.2)),
        (green, 0.15, -0.31, 0.063, None),
    )
    near_cherries = (
        (pair, -0.045, -0.31, 0.045, None), (pair, 0.28, -0.15, 0.047, None),
        (pair, -0.37, -0.105, 0.047, (4.25, 1.6)), (pair, -0.09, 0.065, 0.046, None),
        (pair, 0.18, 0.2, 0.05, (10.5, 0.2)), (pair, 0.16, -0.36, 0.044, None),
        (pair, -0.015, -0.10, 0.048, None), (pair, 0.36, 0.04, 0.046, None),
    )
    far_cherries = (
        (pair, -0.06, -0.27, 0.05, None), (pair, 0.31, -0.055, 0.053, (14.0, 1.6)),
        (pair, -0.38, -0.025, 0.052, (1.0, 1.0)), (pair, 0.04, 0.18, 0.055, None),
        (pair, 0.19, -0.24, 0.049, None), (pair, -0.11, -0.01, 0.051, None),
    )
    return (
        (78, 492, 292, 176, "apple", near_apples),
        (228, 458, 214, 132, "cherry", near_cherries),
        (372, 430, 168, 92, "pine", ()),
        (508, 418, 142, 86, "apple", river_apples),
        (628, 410, 118, 68, "pine", ()),
        (910, 424, 156, 96, "cherry", far_cherries),
    )


def add_trees(frame, grain, index, wet, leaves):
    for x, base, height, spread, kind, fruit in _trees():
        _tree(frame, grain, x, base, height, spread, kind, index, fruit)
        if kind != "pine":
            _falling_leaves(frame, wet, leaves[x])


def sway_meadow(frame, index, wet):
    """Blades rooted on land can lean over the river in the wind."""
    gust = wind_gust(index)
    grass = np.random.default_rng(13)
    count = 1600
    xs = grass.integers(0, WIDTH, size=count)
    ys = grass.integers(int(MEADOW) + 18, HEIGHT - 1, size=count)
    heights = grass.integers(6, 26, size=count)
    leans = grass.integers(-4, 5, size=count)
    picks = grass.integers(0, 5, size=count)
    blades = (
        np.array([28, 86, 36], np.float32),
        np.array([36, 118, 46], np.float32),
        np.array([22, 70, 30], np.float32),
        np.array([48, 142, 58], np.float32),
        np.array([32, 102, 40], np.float32),
    )
    for blade in np.flatnonzero(~wet[ys, xs]):
        x = int(xs[blade])
        y = int(ys[blade])
        top = max(int(MEADOW) + 4, y - int(heights[blade]))
        reach = (y - top) / 26.0
        wave = np.sin(index * 0.22 + x * 0.02)
        shift = (-13.0 * gust + wave * 5.0) * reach + int(leans[blade]) * 0.35
        mid_y = (y + top) // 2
        mid_x = int(np.clip(x + shift * 0.35, 0, WIDTH - 1))
        tip_x = int(np.clip(x + shift, 0, WIDTH - 1))
        tone = blades[int(picks[blade])]
        color = tuple(int(channel) for channel in tone)
        cv2.line(frame, (x, y), (mid_x, mid_y), color, 1, cv2.LINE_AA)
        if top < mid_y:
            cv2.line(frame, (mid_x, mid_y), (tip_x, top), color, 1, cv2.LINE_AA)


def sun_sprite(sprite):
    """Daylight on the person. The left side stays a little warmer."""
    rgb = sprite[:, :, :3].astype(np.float32)
    height, width = rgb.shape[:2]
    across = np.linspace(1.08, 0.92, width, dtype=np.float32)
    down = np.linspace(1.04, 0.96, height, dtype=np.float32)
    light = across[None, :] * down[:, None]
    gain = np.array([0.96, 1.02, 1.06], np.float32)
    out = sprite.copy()
    out[:, :, :3] = np.clip(rgb * light[..., None] * gain, 0, 255).astype(np.uint8)
    return out


def compose_grove(index, sprite, grain, backdrop):
    frame = backdrop.copy()
    add_sun(frame)
    add_grove_clouds(frame, index)
    add_far_wood(frame, grain, index)
    wet = add_river(frame, grain, index)
    leaves, settled, airborne = _leaf_frames(_person_edge(sprite))[index]
    add_trees(frame, grain, index, wet, leaves)
    sway_meadow(frame, index, wet)
    placed = False
    if sprite is not None:
        sx, sy, sw, sh = place.sprite_box(WIDTH, HEIGHT, sprite)
        place.add_contact_shadow(frame, sx, sy, sw, sh)
        placed = place.paste_person(frame, sun_sprite(sprite))
        for x, y, size, tilt, color in settled:
            _paint_leaf(frame, x + 0.6, y + 1.5, size, tilt, 0.42, (12, 30, 14), 0.5)
            _paint_leaf(frame, x, y, size, tilt, 0.42, color, 1.0)
        for pose in airborne:
            _paint_leaf(frame, *pose, 1.0)
    return frame, placed


def run_grove():
    """Paint the sunny grove clip from the local person frame."""
    place.ready.mkdir(parents=True, exist_ok=True)
    place.video_path = place.ready / "grove.mp4"
    place.preview_path = place.ready / "grove.png"
    sprite = place.person_sprite(WIDTH, HEIGHT)
    rng = np.random.default_rng(7)
    grain = place.build_fbm(HEIGHT, WIDTH, rng, 4)
    backdrop = build_grove(grain)
    writer, path = place.open_writer(WIDTH, HEIGHT, place.FPS)
    preview = None
    placed = False
    try:
        for index in range(place.FRAMES):
            if index % place.CYCLE_FRAMES == 0:
                fresh = place.person_sprite(WIDTH, HEIGHT)
                if fresh is not None:
                    sprite = fresh
            frame, placed = compose_grove(index, sprite, grain, backdrop)
            writer.write(frame)
            if index == place.FRAMES // 2:
                preview = frame
    finally:
        writer.release()
    if preview is None:
        raise SystemExit("The grove scene produced no frames.")
    cv2.imwrite(str(place.preview_path), preview)
    print("scene grove")
    print("person present" if placed else "person absent")
    print(f"vector {WIDTH}x{HEIGHT} frames {place.FRAMES} fps {place.FPS}")
    print(f"ready {path}")
    print(f"ready {place.preview_path}")
    return 0
