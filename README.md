# Crab Nebula (M1): 1951–2024 Astrometric Time-Lapse Pipeline

A scientifically rigorous, pure-Python + OpenCV + FFmpeg pipeline that downloads official archival observations of the **Crab Nebula (M1 / NGC 1952)** across **73 years (1951–2024)**, registers every plate to **< 1.0 px RMS (`< 0.13"`)** against the **ESA Gaia DR3** astrometric catalog in **ICRS J2000**, and renders a jitter-free **1080p 60fps** motion picture—engineered to run cleanly inside **Termux on Android ARM64 (`3.5 GiB` RAM)** as well as desktop Linux/macOS.

![12-Frame Chronological Render Verification](docs/preview_12frames.jpg)

---

## Why M1 (Crab Nebula)?
Unlike 17th-century hand-drawn nebula sketches (which carry arcminute-scale sketching distortion and cannot satisfy sub-pixel projective alignment), the Crab Nebula is an actively expanding supernova remnant (`~1,500 km/s`) surrounded by dense, crisp Gaia DR3 field stars. Locking every epoch onto a common **ICRS J2000 North-Up tangent plane centered on the Crab Pulsar (`PSR B0531+21`, RA `05h 34m 31.94s`, Dec `+22° 00' 52.2"`)** freezes background stars to sub-arcsecond accuracy while revealing **73 years of physical shell expansion** alongside the transition from **optical photographic plates → Hubble visible light → JWST infrared synchrotron & dust emission**.

---

## Verified Gaia DR3 Alignment Accuracy

Every plate is aligned onto a `3600 × 2400 px` North-Up (`0.0°` PA) gnomonic (`TAN`) canvas at **`0.135"/px`** (`8.10' × 5.40'` FOV) and audited visually via `M1_Alignment_Audit.png`:

| Era / Plate | Observatory & Survey / ID | Obs. Date | Matched Gaia Stars | RMS Residual (px) | RMS Residual (arcsec) |
|---|---|---|---:|---:|---:|
| `1951` | Palomar 48" Schmidt (`POSS1 Red`, `103aE`) | `1951-11-07` | `159` | `0.928 px` | `0.125"` |
| `1992` | Palomar 48" Schmidt (`POSS2 Blue`) | `1992-12-16` | `368` | `0.791 px` | `0.107"` |
| `1998` | Palomar 48" Schmidt (`POSS2 Near-IR`) | `1998-01-27` | `368` | `0.762 px` | `0.103"` |
| `2005` | Hubble Space Telescope (`WFPC2`, `heic0515a`) | `2005-12-01` | `8` | `0.326 px` | `0.044"` |
| `2023` | James Webb Space Telescope (`NIRCam+MIRI`, `weic2326a`) | `2023-09-27` | `16` | `0.269 px` | `0.036"` |
| `2024` | James Webb Space Telescope (`MIRI+NIRCam`, `weic2417a`) | `2024` | `29` | `0.565 px` | `0.076"` |

![Gaia DR3 Sub-Pixel Alignment Audit Grid](docs/M1_Alignment_Audit.jpg)

---

## Pipeline Architecture

### Stage 1 — Verified Archival Retrieval (`01_fetch_assets.py`)
- Queries official endpoints dynamically (no hardcoded/guessed asset URLs):
  - **ESA Gaia DR3 TAP (`gea.esac.esa.int`):** Fetches `ICRS` J2000 reference stars (`G < 17.0`, `12'` radius around M1) to `assets_raw/gaia_m1.csv`.
  - **STScI Digitized Sky Survey (`archive.stsci.edu`):** Downloads raw 16-bit FITS (`20' × 20'`) with embedded `TAN` WCS headers for `poss1_red`, `poss1_blue`, `poss2ukstu_blue`, and `poss2ukstu_ir`.
  - **ESA/Hubble & ESA/Webb Release Pages:** Parses highest-resolution JPEG assets (`heic0515a`, `weic2326a` at `10509×9151`, `weic2417a`) along with embedded `AVM`/`XMP` spatial metadata.
- Outputs a full resolution/bit-depth/WCS manifest (`assets_raw/manifest.json`).

### Stage 2 — Two-Pass Gaia DR3 Astrometric Registration (`02_align_plates.py`)
- **Pure-Python FITS Reader & `asinh` Stretch:** Decodes 16-bit big-endian FITS data directly in NumPy (avoiding `astropy` source-build dependencies on ARM64) and applies an `asinh` dynamic-range stretch (`30th–99.985th` percentile) to preserve faint filaments without saturating bright stars.
- **Nebular Continuum Subtraction (DoG):** Subtracts a Gaussian-smoothed continuum (`σ = 4.5 px`) before centroiding so bright nebular filaments never pull star centroids off-center.
- **Two-Pass Sub-Pixel Registration:**
  1. Projects Gaia DR3 coordinates via FITS `CD` matrix or AVM `ReferenceValue`/`Scale`/`Rotation` (testing both rotation signs to prevent AVM sign ambiguity), finds intensity-weighted `7×7` sub-pixel centroids, and computes a Pass-1 RANSAC homography (`4.0 px` threshold).
  2. Projects Gaia coordinates back into a tight `±6 px` window, re-centroids, runs Pass-2 RANSAC (`1.5 px` threshold), and performs a least-squares homography refinement (`cv2.findHomography(..., method=0)`).
- **Lanczos-4 Reprojection & Memory Safety:** Warps one plate at a time with `cv2.INTER_LANCZOS4` (`weic2326a` decoded via `IMREAD_REDUCED_COLOR_2` to keep peak RAM well under Android's `3.5 GiB` limit), followed by explicit `gc.collect()`.
- **Visual Proof:** Saves a `3×3` diagnostic grid (`M1_Alignment_Audit.png`) with Gaia DR3 reticles and cross-era checkerboard overlays (`1951 vs 1998`, `2005 vs 2023`, `2023 vs 2024`).

### Stage 3 — Jitter-Free 1080p60 Cinema Render (`03_render_motion.py`)
- **Anti-Jitter Floating-Point Camera Engine:** Avoids FFmpeg `zoompan` integer-pixel snapping. Computes exact 64-bit floating-point affine transforms (`cv2.warpAffine`) centered on `(CX, CY)` per frame after applying a gentle `0.45 px` anti-shimmer Gaussian pre-filter.
- **Logarithmic FOV & Cosine Cross-Dissolves:**
  - Opens wide at `7.60' × 4.28'` on the `1951` Palomar field, pushes smoothly through `1992` & `1998` POSS2, enters `2005` Hubble inside `4.15'`, dives into `2023` JWST synchrotron wisps (`2.55'`), holds at `2.15'` on the `2024` JWST MIRI pulsar torus, and executes a logarithmic pull-back finale to `4.25' × 2.39'` (kept strictly inside the Hubble/JWST footprints so zero black border wedges ever appear).
  - Transitions use cosine interpolation `0.5 * (1 - cos(πt))`.
- **Sliding 2-Plate RAM Cache:** Holds at most 2 aligned plates (`~52 MB`) in RAM and pipes raw `bgr24` frames directly to `ffmpeg` (`libx264 -threads 4 -preset superfast -crf 17 -pix_fmt yuv420p -movflags +faststart`).
- **Cinema Telemetry HUD:** Cached Pillow monospace overlay rendering `YEAR | TELESCOPE | APERTURE | WAVELENGTH | FOV | ICRS J2000`.

### Stage 3B — Nolan / Panavision 2.39:1 Cinema Cut (`03_render_nolan_cut.py`)
Optional cinematic edit reusing the exact same Gaia-aligned plates (`28s @ 1080p60`):
- **2.39:1 Panavision Scope Letterbox:** `1920 × 804` active cinema frame inside `1920 × 1080` with subtle 70mm optical radial vignette.
- **Kinetic Speed-Ramping & Ignition Bloom:** Accelerates inward through `1951–1998` Palomar plates, leaps via a brief highlight bloom into `2005` Hubble, abruptly decelerates into weightless cosmic drift, and fades the HUD completely off for the final `2024` JWST MIRI pulsar-torus hold & logarithmic pull-back.

---

## Setup & Usage

### 1. Termux (Android ARM64)
Use Termux's prebuilt `aarch64` binaries so nothing compiles from source:

```bash
pkg update && pkg install -y python ffmpeg python-numpy python-opencv python-pillow requests
termux-setup-storage
```

### 2. Desktop Linux / macOS
```bash
# Ensure ffmpeg is installed on PATH, then:
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Run the 3-Stage Pipeline
```bash
python3 01_fetch_assets.py       # Downloads archival plates + Gaia DR3 catalog (~38 MB)
python3 02_align_plates.py       # Solves homographies (<1 px RMS) & writes M1_Alignment_Audit.png
python3 03_render_motion.py      # Renders 1920x1080 @ 60.00 fps scientific master (~4 min)
python3 03_render_nolan_cut.py   # Optional: renders 2.39:1 Panavision speed-ramped cinema cut (~3.5 min)
```

Outputs are written to `/sdcard/Download` / `/storage/emulated/0/Download` when running in Termux, or `./output/` on desktop systems.

---

## Data & Observatory Credits
- **Palomar Sky Survey (POSS1 / POSS2):** Space Telescope Science Institute (STScI) / Caltech Digitized Sky Survey
- **Hubble Space Telescope (`heic0515a`):** NASA, ESA, Allison Loll & Jeff Hester (Arizona State University), Davide De Martin (ESA/Hubble)
- **James Webb Space Telescope (`weic2326a`, `weic2417a`):** NASA, ESA, CSA, STScI, Tea Temim (Princeton University)
- **Astrometric Reference:** European Space Agency (ESA) *Gaia* DR3 Archive

## License
MIT — see [LICENSE](LICENSE).
