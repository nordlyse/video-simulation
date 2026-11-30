"""A north-pole vector scene. The person stands on ice in the ocean.

The person frame stays on this machine. This module only paints the background.
"""

import cv2
import numpy as np

import place

WIDTH = place.WIDTH
HEIGHT = place.HEIGHT
HORIZON = 292.0
FLOE = 430.0


def build_arctic(grain):
    """Cold sky, a dark ocean, and the ice the person stands on."""
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
    lift = np.clip(yy / HORIZON, 0, 1)
    top = np.array([96, 58, 36], np.float32)
    haze = np.array([214, 206, 196], np.float32)
    sky = top * (1 - lift[..., None]) + haze * lift[..., None]
    frame = sky.copy()

    water = (yy >= HORIZON - 8) & (yy < FLOE + 28)
    deep = np.array([72, 42, 24], np.float32)
    shallow = np.array([128, 86, 52], np.float32)
    mix = np.clip((yy - HORIZON) / 120.0, 0, 1)
    sea = deep * (1 - mix[..., None]) + shallow * mix[..., None]
    sea *= (0.9 + 0.14 * grain)[..., None]
    frame[water] = np.clip(sea, 0, 255)[water]
    painted = np.clip(frame, 0, 255).astype(np.uint8)
    add_glaciers(painted, grain)
    return painted


def _skyline(x0, x1, base, bumps):
    line = np.full(WIDTH, float(HEIGHT + 20), np.float32)
    xs = np.arange(x0, x1, dtype=np.float32)
    local = (xs - x0) / max(x1 - x0, 1.0)
    height = np.full(xs.shape, base, np.float32)
    for center, lift, width in bumps:
        height -= lift * np.exp(-((local - center) ** 2) / (2 * width ** 2))
    line[x0:x1] = height
    return line


def add_glaciers(frame, grain):
    """Two broad ice cliffs across the far water, sloping down into an open channel."""
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
    span = np.arange(WIDTH, dtype=np.float32)
    left = _skyline(0, 520, 236, ((0.2, 150, 0.14), (0.5, 108, 0.13), (0.78, 40, 0.08)))
    right = _skyline(440, WIDTH, 232, ((0.22, 64, 0.1), (0.5, 142, 0.15), (0.82, 100, 0.12)))
    left_fade = np.clip((span - 330) / 160.0, 0, 1)
    right_fade = np.clip((630 - span) / 160.0, 0, 1)
    shore = 400.0
    left = left * (1 - left_fade) + shore * left_fade
    right = right * (1 - right_fade) + shore * right_fade
    line = np.minimum(left, right)
    foot = 372.0 + 7.0 * np.sin(span * 0.017)
    mask = ((yy >= line) & (yy <= foot)).astype(np.float32)
    mask *= np.clip((foot - yy) / 34.0, 0, 1)
    mask = cv2.GaussianBlur(mask, (0, 0), 1.5)
    depth = np.clip((yy - line) / 140.0, 0, 1)
    light = np.clip(1.05 - depth * 0.72, 0, 1)
    lit = np.array([246, 248, 252], np.float32)
    blue = np.array([150, 112, 90], np.float32)
    tone = blue * (1 - light[..., None]) + lit * light[..., None]
    tone *= (0.96 + 0.05 * grain)[..., None]
    alpha = np.clip(mask, 0, 1)[..., None]
    base = frame.astype(np.float32)
    frame[:] = np.clip(base * (1 - alpha) + tone * alpha, 0, 255).astype(np.uint8)


def add_arctic_clouds(frame, index):
    """Pale banks drift from right to left and repeat."""
    color = np.zeros_like(frame, np.float32)
    cover = np.zeros((HEIGHT, WIDTH), np.float32)
    banks = ((160, 54, 0.3), (520, 42, 1.1), (820, 70, 2.0))
    span = WIDTH + 280
    speed = span / ((place.FPS * 6) * 8)
    for cx, cy, phase in banks:
        ox = (cx + 120 - index * speed) % span - 120
        for puff in range(6):
            px = int(ox + (puff - 2.5) * 52)
            py = int(cy + np.sin(phase + puff) * 6)
            radius = 36 + (puff % 3) * 8
            cv2.circle(color, (px, py), radius, (232, 228, 224), -1)
            cv2.circle(cover, (px, py), radius, 0.55, -1)
    color = cv2.GaussianBlur(color, (41, 41), 12)
    cover = cv2.GaussianBlur(cover, (41, 41), 12)
    sky = np.clip((HORIZON - 20 - np.arange(HEIGHT, dtype=np.float32)) / 40.0, 0, 1)
    alpha = np.clip(cover, 0, 0.62) * sky[:, None]
    alpha = alpha[..., None]
    base = frame.astype(np.float32)
    frame[:] = np.clip(base * (1 - alpha) + color * alpha, 0, 255).astype(np.uint8)


def add_water(frame, index):
    """A slow shimmer on the open water between the glaciers and the floe."""
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
    band = (yy > HORIZON + 6) & (yy < FLOE + 6)
    wave = np.sin(xx * 0.018 + index * 0.12)
    glint = np.clip(wave, 0, 1) ** 2
    glint = cv2.GaussianBlur(glint.astype(np.float32), (0, 0), 6)
    shine = np.array([210, 196, 170], np.float32)
    alpha = (glint * 0.16 * band)[..., None]
    base = frame.astype(np.float32)
    frame[:] = np.clip(base * (1 - alpha) + shine * alpha, 0, 255).astype(np.uint8)


def add_floe(frame, grain, index):
    """The sheet of ice in the ocean. The person stands on this."""
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
    sway = 2.0 * np.sin(index * 0.04)
    edge = FLOE + sway + 4 * np.sin(xx * 0.02 + 0.4)
    edge = edge + np.clip(220.0 - xx, 0, 220) * 0.42
    ice = yy >= edge
    soft = cv2.GaussianBlur(ice.astype(np.float32), (0, 0), 1.1)
    lit = np.array([242, 244, 248], np.float32)
    blue = np.array([188, 164, 146], np.float32)
    crack = np.clip(np.sin(xx * 0.035 + 0.7) * np.sin(yy * 0.02), 0, 1)
    crack = cv2.GaussianBlur(crack, (0, 0), 1.2)
    tone = lit * (0.96 + 0.05 * grain)[..., None]
    tone = tone * (1 - crack[..., None] * 0.22) + blue * (crack[..., None] * 0.22)
    rim = np.clip((yy - edge) / 10.0, 0, 1)
    tone = blue * (1 - rim[..., None]) + tone * rim[..., None]
    alpha = np.clip(soft, 0, 1)[..., None]
    base = frame.astype(np.float32)
    frame[:] = np.clip(base * (1 - alpha) + tone * alpha, 0, 255).astype(np.uint8)


def add_snow(frame, index):
    """Flakes drift down across the cold air."""
    snow = np.random.default_rng(9)
    count = 120
    xs = snow.integers(0, WIDTH, size=count)
    ys = snow.integers(0, HEIGHT - 20, size=count)
    sizes = snow.integers(3, 6, size=count)
    layer = np.zeros(frame.shape[:2], np.float32)
    for flake in range(count):
        x = int((int(xs[flake]) - index * 0.35) % WIDTH)
        y = int((int(ys[flake]) + index * 1.4) % (HEIGHT - 16))
        cv2.circle(layer, (x, y), int(sizes[flake]), 1.0, -1)
    layer = cv2.GaussianBlur(layer, (0, 0), 1.0)
    alpha = np.clip(layer, 0, 1)[..., None]
    white = np.array([248, 250, 252], np.float32)
    base = frame.astype(np.float32)
    frame[:] = np.clip(base * (1 - alpha) + white * alpha, 0, 255).astype(np.uint8)


def cool_sprite(sprite):
    """A cold tint. The person is not melted."""
    rgb = sprite[:, :, :3].astype(np.float32)
    gain = np.array([1.06, 1.0, 0.92], np.float32)
    out = sprite.copy()
    out[:, :, :3] = np.clip(rgb * gain, 0, 255).astype(np.uint8)
    return out


def compose_arctic(index, sprite, grain, backdrop):
    frame = backdrop.copy()
    add_arctic_clouds(frame, index)
    add_water(frame, index)
    add_floe(frame, grain, index)
    add_snow(frame, index)
    placed = False
    if sprite is not None:
        sx, sy, sw, sh = place.sprite_box(WIDTH, HEIGHT, sprite)
        place.add_contact_shadow(frame, sx, sy, sw, sh)
        placed = place.paste_person(frame, cool_sprite(sprite))
    return frame, placed


def run_arctic():
    """Paint the north-pole clip from the local person frame."""
    place.ready.mkdir(parents=True, exist_ok=True)
    place.video_path = place.ready / "arctic.mp4"
    place.preview_path = place.ready / "arctic.png"
    sprite = place.person_sprite(WIDTH, HEIGHT)
    rng = np.random.default_rng(5)
    grain = place.build_fbm(HEIGHT, WIDTH, rng, 4)
    backdrop = build_arctic(grain)
    writer, path = place.open_writer(WIDTH, HEIGHT, place.FPS)
    preview = None
    placed = False
    try:
        for index in range(place.FRAMES):
            if index % place.CYCLE_FRAMES == 0:
                fresh = place.person_sprite(WIDTH, HEIGHT)
                if fresh is not None:
                    sprite = fresh
            frame, placed = compose_arctic(index, sprite, grain, backdrop)
            writer.write(frame)
            if index == place.FRAMES // 2:
                preview = frame
    finally:
        writer.release()
    if preview is None:
        raise SystemExit("The arctic scene produced no frames.")
    cv2.imwrite(str(place.preview_path), preview)
    print("scene arctic")
    print("person present" if placed else "person absent")
    print(f"vector {WIDTH}x{HEIGHT} frames {place.FRAMES} fps {place.FPS}")
    print(f"ready {path}")
    print(f"ready {place.preview_path}")
    return 0
