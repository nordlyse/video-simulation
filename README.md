# Video Simulation

Video Simulation places a person from a local camera frame into an animated scene. The macOS camera app captures a PNG. Inside Docker, MediaPipe segments the person, Kornia and PyTorch prepare the cutout, and NumPy and OpenCV render the video. The renderer saves files locally rather than streaming to a virtual camera.

## Render a scene

Run these commands from the repository root with Python 3.14 on macOS and Docker Compose installed. The camera app saves the first frame automatically. Allow camera access, then close the window once it shows the saved path.

```sh
python3 -m venv camera-app/.venv
camera-app/.venv/bin/python -m pip install -r camera-app/requirements.txt
camera-app/.venv/bin/python camera-app/camera_app.py frames/inbox/live.png
docker compose build kornia
docker compose run --rm kornia
docker compose run --rm kornia python /app/place.py grove
```

The default Compose command reads `frames/inbox/live.png` and writes `frames/ready/live.png` and `frames/ready/live.pt`. If no person is detected, the cutout is transparent. To change the background, run only the last command with a different scene name.

Each scene runs for 16 seconds at 960 × 540 and 12 fps. The renderer writes a video and a matching PNG preview to `frames/ready/`. If the MP4 writer is unavailable, it falls back to MJPEG in an AVI file.

| Scene | What happens | Video |
| --- | --- | --- |
| `volcano` (default) | Lava descends from the summit, spreads through the grass and melts the person from the side nearest the flow. The scene resets after eight seconds. | `volcano.mp4` |
| `arctic` | Two waves roll past the glaciers. Snow drifts across the sky and piles up on the ice beneath the person. | `arctic.mp4` |
| `grove` | A small river winds through a sunny meadow. Gusts carry leaves onto the person, into the grass or down the river. | `grove.mp4` |

<details>
<summary>Scene details</summary>

**Volcano.** A broad, ridged cone stands in front of distant hills. Grey clouds drift left across the moon, and short grass bends in the same direction. A hot jet rises from the vent and opens into a widening cloud. Darker bursts occasionally shoot through it. Clots of lava fall onto the cone and leave cooling trails that fade as they slide downhill.

A slow sheet of lava spreads from the summit. Its dark crust breaks around a molten core, and the lower channels open as it descends. At the foot of the cone, the streams meet in a widening pool. The grass melts where the lava touches it. The side of the person facing the flow looks warmer, then the face and body melt as the lava reaches them. At the start of the second cycle the renderer checks for a fresh cutout, so a new pose can appear before the next eruption.

**Arctic.** The person stands on an ice floe in front of one large glacier and smaller, more distant icebergs. Pale clouds and two successive waves travel from right to left. Small snowdrifts grow where flakes land on the ice.

**Grove.** The sun sits in the upper left above a green meadow and a distant wood. Red and green apples sway on the large tree on the left and a smaller tree by the river. The other two broadleaf trees bear pairs of cherries joined at the stems. Four red apples, two green apples and four cherry pairs fall at different times, bounce once and stay in the grass. The cherries stay together, and no new fruit grows during the clip.

Ripples carry glints of light downstream as grass leans over the banks. Leaves break away from the broadleaf trees, not the pines. Gusts lift them and sweep them left. Leaves that land on the person's head or shoulders stay there, and later leaves can pile up on top of them. Others settle in the grass or send out a small ripple as they hit the water and float downstream.

</details>

## Licences

The tables below cover the Python packages installed in the [Compose image](kornia/Dockerfile) and the [macOS camera environment](camera-app/requirements.txt) on 29 December 2026. Versions describe the builds checked, not a lockfile. The licences apply to the named third-party components, not to this repository as a whole.

### Image processing and rendering

| Component | Version | Licence |
| --- | --- | --- |
| [Python](https://docs.python.org/3/license.html) | 3.12.16 | PSF-2.0 |
| [kornia](https://github.com/kornia/kornia/blob/v0.9.0/LICENSE) | 0.9.0 | Apache-2.0 |
| [kornia_rs](https://github.com/kornia/kornia-rs/blob/v0.2.1/LICENSE) | 0.2.1 | Apache-2.0 |
| [mediapipe](https://github.com/google-ai-edge/mediapipe/blob/master/LICENSE) | 1.2.2 | Apache-2.0 |
| [numpy](https://github.com/numpy/numpy/blob/main/LICENSE.txt) | 2.6.0 | BSD-3-Clause |
| [opencv-python-headless](https://github.com/opencv/opencv-python/blob/5.x/README.md#licensing) | 5.1.0.95 | MIT (Python packaging), Apache-2.0 (OpenCV) |
| [torch](https://github.com/pytorch/pytorch/blob/main/LICENSE) | 2.16.0+cpu | BSD-3-Clause (PyTorch) |

**Segmentation model:** Google releases the [MediaPipe Selfie Segmenter](https://storage.googleapis.com/mediapipe-assets/Model%20Card%20MediaPipe%20Selfie%20Segmentation.pdf) under Apache-2.0. The Dockerfile downloads the 256 × 256 float16 model separately as `selfie_segmenter.tflite`. Its `latest` URL can change independently of the MediaPipe package.

### Other Python packages in the Compose image

| Package | Version | Licence |
| --- | --- | --- |
| absl-py | 2.5.1 | Apache-2.0 |
| certifi | 2026.11.20 | MPL-2.0 |
| cffi | 2.1.1 | MIT-0 |
| contourpy | 1.4.0 | BSD-3-Clause |
| cycler | 0.12.1 | BSD-3-Clause |
| filelock | 4.6.1 | MIT |
| flatbuffers | 26.12.11 | Apache-2.0 |
| fonttools | 4.69.1 | MIT |
| fsspec | 2026.9.0 | BSD-3-Clause |
| Jinja2 | 3.1.6 | BSD-3-Clause |
| kiwisolver | 1.5.1 | BSD-3-Clause |
| MarkupSafe | 3.0.3 | BSD-3-Clause |
| [matplotlib](https://matplotlib.org/stable/project/license.html) | 3.11.2 | Matplotlib licence (based on the PSF licence) |
| mpmath | 1.3.0 | BSD-3-Clause |
| networkx | 3.7 | BSD-3-Clause |
| packaging | 26.4 | Apache-2.0 OR BSD-2-Clause |
| pillow | 13.0.0 | MIT-CMU |
| pip | 25.0.1 | MIT |
| pycparser | 3.12 | BSD-3-Clause |
| pyparsing | 3.3.4 | MIT |
| python-dateutil | 4.0.0 | BSD-3-Clause |
| setuptools | 78.1.0 | MIT |
| sounddevice | 0.5.6 | MIT |
| sympy | 1.14.0 | BSD-3-Clause |
| typing_extensions | 4.16.0 | PSF-2.0 |
| tzdata | 2026.6 | Apache-2.0 |

### Bundled libraries and notices

Some wheels include code, fonts or data with licences beyond the main project's licence. The following are notable examples from the Linux image:

- **OpenCV:** The headless wheel includes FFmpeg under LGPL-2.1. See the wheel's [third-party notices](https://github.com/opencv/opencv-python/blob/5.x/LICENSE-3RD-PARTY.txt) for codec and library terms.
- **PyTorch:** The CPU wheel declares `Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSD-2-Clause AND BSD-3-Clause AND BSL-1.0 AND ISC AND MIT AND Zlib`.
- **NumPy:** The wheel declares `BSD-3-Clause AND 0BSD AND MIT AND CC0-1.0`. Its `LICENSE.txt` also lists OpenBLAS (BSD-3-Clause), LAPACK (BSD-3-Clause-Open-MPI) and the GCC runtime (`GPL-3.0-or-later WITH GCC-exception-3.1`).
- **MediaPipe, Matplotlib, Pillow and FontTools:** See MediaPipe's `NOTICE`, the Matplotlib and Pillow `LICENSE` files, and FontTools' `LICENSE.external` for bundled components and fonts.
- **Build and maths packages:** setuptools includes autocommand 2.2.2 (LGPL-3.0). SymPy includes parser code from latex2sympy (MIT).

### macOS camera app

The MIT licence covers the [PyObjC](https://github.com/ronaldoussoren/pyobjc) bindings. Apple's native AVFoundation, Cocoa, Core Audio, Core Media and Quartz frameworks are supplied separately under the applicable [macOS software licence](https://www.apple.com/legal/sla/).

| Component | Version | Licence |
| --- | --- | --- |
| Python | 3.14.7 | PSF-2.0 |
| pip | 26.2.1 | MIT |
| pyobjc-core | 13.0 | MIT |
| pyobjc-framework-AVFoundation | 13.0 | MIT |
| pyobjc-framework-Cocoa | 13.0 | MIT |
| pyobjc-framework-CoreAudio | 13.0 | MIT |
| pyobjc-framework-CoreMedia | 13.0 | MIT |
| pyobjc-framework-Quartz | 13.0 | MIT |

### Container and host tools

- [Docker Compose](https://github.com/docker/compose/blob/v2.30.3/LICENSE), the [Docker CLI](https://github.com/docker/cli/blob/v27.3.1/LICENSE) and the [Moby engine](https://github.com/moby/moby/blob/v27.3.1/LICENSE) use Apache-2.0. Docker Desktop is covered separately by the [Docker Subscription Service Agreement](https://docs.docker.com/subscription/desktop-license/).
- The `python:3.12-slim` image checked here uses Debian 13 (trixie). Debian packages have individual licences. The Dockerfile installs `libegl1` and `libgles2` from [libglvnd](https://gitlab.freedesktop.org/glvnd/libglvnd) (primarily MIT). The [Mesa](https://docs.mesa3d.org/license.html) implementation also includes code under other licences. See `/usr/share/doc/<package>/copyright` inside the image for the per-file terms.

### Check the installed versions and notices

After a rebuild, compare these lists with the tables above. For the actual licence texts, inspect `LICENSE*`, `COPYING*` and `NOTICE*` under the relevant `*.dist-info/` directory, including its `licenses/` subdirectory.

```sh
docker compose run --rm kornia python -m pip list
camera-app/.venv/bin/python -m pip list
docker compose run --rm kornia python -m pip show -f opencv-python-headless
```
