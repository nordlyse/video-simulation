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


def _profile(grain_row, x0, x1, base, lift, blur, shoulders):
    """A crest that stays low, then steepens to a point."""
    line = np.full(WIDTH, float(HEIGHT + 40), np.float32)
    row = np.asarray(grain_row[x0:x1], np.float32).reshape(1, -1)
    row = cv2.GaussianBlur(row, (0, 0), max(blur * 0.45, 1.0)).ravel()
    row = (row - row.min()) / (row.max() - row.min() + 1e-3)
    xs = np.linspace(0, 1, x1 - x0, dtype=np.float32)
    shape = np.zeros(x1 - x0, np.float32)
    for center, amount, width in shoulders:
        reach = max(float(width) * 1.4, 1e-3)
        span = np.clip(1.0 - np.abs(xs - center) / reach, 0, 1)
        shape = np.maximum(shape, amount * span ** 3.4)
    shape /= shape.max() + 1e-3
    # Unevenness stays on the lower slopes. The crest itself stays a point.
    rough = 0.16 * (1.0 - shape ** 1.5)
    line[x0:x1] = base - lift * (shape * (1.0 - rough + rough * row))
    return line


def _drop(line, start, end, shore):
    """Hold the cliff, then let the face fall into the sea."""
    span = np.arange(WIDTH, dtype=np.float32)
    if end > start:
        fade = np.clip((span - start) / (end - start), 0, 1)
        fade = np.where(span < start, 0.0, fade)
    else:
        fade = np.clip((start - span) / (start - end), 0, 1)
        fade = np.where(span > start, 0.0, fade)
    fade = fade ** 1.65
    dropped = line * (1.0 - fade) + shore * fade
    return np.where(line < HEIGHT, dropped, line)


def _paint_ice(frame, grain, line, foot, strength):
    """Snow along the crest and blue ice down the face."""
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
    mask = ((yy >= line) & (yy <= foot)).astype(np.float32)
    mask *= np.clip((foot - yy) / 22.0, 0, 1)
    mask = cv2.GaussianBlur(mask, (0, 0), 0.55)
    depth = np.clip((yy - line) / 150.0, 0, 1)
    wall = np.clip((depth - 0.02) / 0.34, 0, 1) ** 0.85
    lower = np.clip((depth - 0.32) / 0.5, 0, 1)
    broad = cv2.GaussianBlur(grain, (0, 0), 14)
    mottle = cv2.GaussianBlur(grain, (0, 0), 4.5)
    sun = 0.8 + 0.2 * (1.0 - xx / (WIDTH - 1))
    snow = np.array([250, 252, 255], np.float32)
    ice = np.array([186, 148, 126], np.float32)
    deep = np.array([118, 74, 58], np.float32)
    tone = snow * (1.0 - wall[..., None]) + ice * wall[..., None]
    tone = tone * (1.0 - lower[..., None] * 0.5) + deep * (lower[..., None] * 0.5)
    tone *= (0.72 + 0.38 * mottle)[..., None] * (0.9 + 0.16 * broad)[..., None] * sun[..., None]
    alpha = np.clip(mask * strength, 0, 1)[..., None]
    base = frame.astype(np.float32)
    frame[:] = np.clip(base * (1.0 - alpha) + tone * alpha, 0, 255).astype(np.uint8)


def _near_crests(grain):
    """One large berg in front, and smaller ice farther back."""
    big = _drop(
        _profile(
            grain[48],
            0,
            560,
            214,
            96,
            18,
            ((0.2, 1.0, 0.24), (0.52, 0.92, 0.22), (0.8, 0.5, 0.14)),
        ),
        460,
        555,
        370.0,
    )
    right = _drop(
        _profile(
            grain[70],
            600,
            WIDTH,
            268,
            32,
            18,
            ((0.28, 0.75, 0.18), (0.68, 1.0, 0.16)),
        ),
        780,
        660,
        340.0,
    )
    middle = _profile(
        grain[90],
        430,
        640,
        286,
        18,
        14,
        ((0.4, 0.8, 0.2), (0.75, 1.0, 0.16)),
    )
    foot = np.zeros(WIDTH, np.float32)
    foot = np.where(big < HEIGHT, 348.0, foot)
    foot = np.where(right < HEIGHT, np.maximum(foot, 330.0), foot)
    foot = np.where(middle < HEIGHT, np.maximum(foot, 312.0), foot)
    return big, right, middle, foot


def add_glaciers(frame, grain):
    """Distant ice, one large berg, and smaller cliffs farther back."""
    far = _profile(
        grain[24],
        0,
        WIDTH,
        274,
        22,
        22,
        ((0.2, 0.7, 0.16), (0.5, 1.0, 0.2), (0.78, 0.6, 0.14)),
    )
    _paint_ice(frame, grain, far, HORIZON - 16, 0.28)
    big, right, middle, foot = _near_crests(grain)
    _paint_ice(frame, grain, middle, 312.0, 0.4)
    _paint_ice(frame, grain, right, 330.0, 0.5)
    _paint_ice(frame, grain, big, 348.0, 1.0)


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


def _sea_wave(xx, yy, index, level_base, scale, shift):
    """A pointed crest traveling left. A larger scale sits closer."""
    phase = (xx + index * 3.6 + shift) * (2.0 * np.pi / 220.0)
    wave = np.sin(phase) + 0.32 * np.sin(phase * 2.0 + 0.7)
    wave = wave / 1.32
    peak = np.clip(wave, 0, 1) ** 4.2
    trough = np.clip(-wave, 0, 1) ** 0.7
    shape = peak * 1.85 - trough * 0.4
    level = level_base - shape * scale
    drop = (yy - level) / max(scale * 0.8, 12.0)
    ribbon = np.clip(1.0 - np.abs(drop - 0.3) / 0.55, 0, 1)
    return ribbon, peak, drop


def add_water(frame, index, grain):
    """Two rolling waves. The farther one sits behind the nearer crest."""
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
    big, right, middle, foot = _near_crests(grain)
    line = np.minimum(np.minimum(big, right), middle)
    on_ice = (yy >= line) & (yy <= foot)
    open_sea = (yy > HORIZON + 2) & (yy < FLOE + 4) & ~on_ice
    face = np.array([132, 96, 64], np.float32)
    trough_tone = np.array([58, 32, 18], np.float32)
    pale = np.array([226, 216, 204], np.float32)
    base = frame.astype(np.float32)
    for level_base, scale, shift, gain in (
        (332.0, 16.0, 110.0, 0.7),
        (400.0, 34.0, 0.0, 1.0),
    ):
        ribbon, peak, drop = _sea_wave(xx, yy, index, level_base, scale, shift)
        ribbon = cv2.GaussianBlur(ribbon.astype(np.float32), (0, 0), 0.2) * open_sea
        tone = trough_tone * np.clip(drop, 0, 1)[..., None] + face * (1.0 - np.clip(drop, 0, 1))[..., None]
        lip = np.clip((peak ** 1.8) * np.clip(1.8 - drop, 0, 1), 0, 1)
        tone = tone * (1.0 - lip[..., None]) + pale * lip[..., None]
        alpha = np.clip(ribbon, 0, 1)[..., None] * gain
        base = base * (1.0 - alpha) + tone * alpha
    frame[:] = np.clip(base, 0, 255).astype(np.uint8)


def _floe_edge(index):
    xx = np.arange(WIDTH, dtype=np.float32)
    sway = 2.0 * np.sin(index * 0.04)
    edge = FLOE + sway + 4 * np.sin(xx * 0.02 + 0.4)
    return edge + np.clip(220.0 - xx, 0, 220) * 0.42


def add_floe(frame, grain, index):
    """The sheet of ice in the ocean. The person stands on this."""
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
    edge = _floe_edge(index)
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


def _flakes():
    """The same flakes every frame, so the piles stay under the falling snow."""
    snow = np.random.default_rng(9)
    count = 120
    xs = snow.integers(0, WIDTH, size=count)
    ys = snow.integers(0, HEIGHT - 20, size=count)
    sizes = snow.integers(3, 6, size=count)
    return xs, ys, sizes


def _settle(x, phase, edge, left, right, middle, foot):
    """A resting spot on ice. Open water gets none."""
    tops = []
    for line, limit in ((left, foot[x]), (right, foot[x]), (middle, 352.0)):
        top = float(line[x])
        if top < float(limit) - 12 and top < float(edge[x]) - 24:
            tops.append(top)
    if tops and phase % 3 == 0:
        y = int(tops[phase % len(tops)] + 4 + phase % 22)
        limit = float(foot[x])
        if y < limit - 6 and y < float(edge[x]) - 16:
            return y
    if float(edge[x]) < HEIGHT - 30:
        return int(min(HEIGHT - 6, edge[x] + 8 + phase % 26))
    return None


def add_drifts(frame, index, grain):
    """Small piles grow where the flakes have been landing."""
    xs, ys, sizes = _flakes()
    edge = _floe_edge(index)
    left, right, middle, foot = _near_crests(grain)
    cover = np.zeros(frame.shape[:2], np.float32)
    shade = np.zeros(frame.shape[:2], np.float32)
    age = index / max(place.FRAMES - 1, 1)
    for flake in range(0, len(xs), 2):
        phase = int(ys[flake])
        grown = np.clip((age - (phase % 100) / 100.0 * 0.4) / 0.72, 0, 1)
        if grown <= 0.04:
            continue
        x = int(xs[flake])
        y = _settle(x, phase, edge, left, right, middle, foot)
        if y is None:
            continue
        radius = int(3 + grown * (5 + int(sizes[flake]) * 0.45))
        axes = (max(4, radius), max(2, int(radius * 0.32)))
        cv2.ellipse(shade, (x + 2, y + 2), axes, 0, 0, 360, float(grown) * 0.5, -1)
        cv2.ellipse(cover, (x, y), axes, 0, 0, 360, float(grown) * 0.62, -1)
    shade = cv2.GaussianBlur(shade, (0, 0), 3.2)
    cover = cv2.GaussianBlur(cover, (0, 0), 2.6)
    white = np.array([250, 252, 255], np.float32)
    base = frame.astype(np.float32)
    base *= 1.0 - np.clip(shade, 0, 1)[..., None] * 0.42
    alpha = np.clip(cover, 0, 1)[..., None]
    frame[:] = np.clip(base * (1.0 - alpha) + white * alpha, 0, 255).astype(np.uint8)


def add_snow(frame, index):
    """Flakes drift down across the cold air."""
    xs, ys, sizes = _flakes()
    count = len(xs)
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
    add_water(frame, index, grain)
    add_floe(frame, grain, index)
    add_drifts(frame, index, grain)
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
