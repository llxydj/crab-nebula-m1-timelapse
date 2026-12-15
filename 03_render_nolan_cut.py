#!/usr/bin/env python3
"""
Stage 3B: Nolan / Panavision 2.39:1 Cinema Cut (1920x1080 @ 60fps)
Features:
  - True 2.39:1 anamorphic letterbox framing + subtle 70mm IMAX optical vignette
  - Kinetic speed-ramping: accelerating push through 1951-1998 plates -> ignition bloom
    cut into 2005 Hubble -> breathless weightless drift -> JWST pulsar core hold & pull-back
  - Floating-point affine sub-pixel trajectories + HUD fade-out for pure cosmic finale
"""

import gc
import math
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

cv2.setNumThreads(4)

BASE_DIR = Path(__file__).resolve().parent
ALIGN_DIR = BASE_DIR / "aligned"
_SDCARD_DL = Path("/storage/emulated/0/Download")
OUT_MP4 = (_SDCARD_DL if _SDCARD_DL.exists() else BASE_DIR / "output") / "CrabNebula_M1_Nolan_Cut_60fps.mp4"

FONT_CANDIDATES = [
    "/data/data/com.termux/files/usr/share/fonts/TTF/DejaVuSansMono.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/TTF/DejaVuSansMono.ttf",
]

CANVAS_W = 3600
CANVAS_H = 2400
ARCSEC_PER_PX = 0.135
CX = CANVAS_W / 2.0
CY = CANVAS_H / 2.0

OUT_W = 1920
OUT_H = 1080
BAR_H = 138  # 1080 - 2*138 = 804 -> exact 2.39:1 Panavision scope
FPS = 60
TOTAL_SECONDS = 28.0
TOTAL_FRAMES = int(FPS * TOTAL_SECONDS)

# (key, t_enter, t_fade_end, year, telescope, aperture, wavelength)
ERAS = [
    ("01_1951_poss1_red",   0.0,  0.0,  "1951", "PALOMAR 48\" SCHMIDT (POSS1)", "1.2M", "650NM RED"),
    ("02_1992_poss2_blue",  2.6,  3.4,  "1992", "PALOMAR 48\" SCHMIDT (POSS2)", "1.2M", "468NM BLUE"),
    ("03_1998_poss2_ir",    5.2,  6.0,  "1998", "PALOMAR 48\" SCHMIDT (POSS2)", "1.2M", "850NM NEAR-IR"),
    ("04_2005_hubble",      7.6,  8.2,  "2005", "HUBBLE SPACE TELESCOPE",      "2.4M", "502-673NM VISIBLE"),
    ("05_2023_jwst_nircam", 13.5, 16.0, "2023", "JAMES WEBB SPACE TELESCOPE",  "6.5M", "1.4-21UM NIRCAM+MIRI"),
    ("06_2024_jwst_miri",   18.5, 20.8, "2024", "JAMES WEBB SPACE TELESCOPE",  "6.5M", "4.8-21UM MIRI TORUS"),
]

# Kinetic speed-ramp keyframes: accelerate through historical plates -> breathless slow drift on Hubble/JWST
FOV_KEYFRAMES = [
    (0.0,  7.60, "ease_in"),     # Slow eerie opening
    (5.2,  5.60, "ease_in"),     # Accelerating inward
    (8.0,  4.20, "ease_out"),    # Hard kinetic push hits Hubble and abruptly brakes
    (13.5, 3.72, "linear"),      # Weightless breathless Hubble drift
    (18.5, 2.45, "ease_in_out"), # Smooth glide into JWST 2023 synchrotron wisps
    (20.8, 2.04, "ease_out"),    # Settle dead-on onto MIRI pulsar torus
    (23.0, 2.00, "linear"),      # Silent pure-cosmos hold (HUD off)
    (28.0, 4.15, "ease_in_out"), # Sweeping logarithmic pull-back finale
]


def load_fonts() -> tuple:
    for fp in FONT_CANDIDATES:
        if Path(fp).exists():
            return ImageFont.truetype(fp, 21), ImageFont.truetype(fp, 15)
    return ImageFont.load_default(size=21), ImageFont.load_default(size=15)


def shape_curve(t: float, mode: str) -> float:
    t = max(0.0, min(1.0, t))
    if mode == "ease_in":
        return t * t
    if mode == "ease_out":
        return 1.0 - (1.0 - t) ** 2.4
    if mode == "ease_in_out":
        return 4.0 * t * t * t if t < 0.5 else 1.0 - ((-2.0 * t + 2.0) ** 3) / 2.0
    return t


def cosine_blend(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 0.5 * (1.0 - math.cos(math.pi * t))


def fov_at_time(t_sec: float) -> float:
    for i in range(len(FOV_KEYFRAMES) - 1):
        t0, f0, _ = FOV_KEYFRAMES[i]
        t1, f1, mode = FOV_KEYFRAMES[i + 1]
        if t0 <= t_sec <= t1:
            u = shape_curve((t_sec - t0) / max(t1 - t0, 1e-6), mode)
            return f0 * ((f1 / f0) ** u)
    return FOV_KEYFRAMES[-1][1]


def build_vignette_lut() -> np.ndarray:
    """Precompute subtle 70mm IMAX optical vignette mask (1.0 center -> 0.78 edges)."""
    yy, xx = np.mgrid[0:OUT_H, 0:OUT_W].astype(np.float32)
    nx = (xx - OUT_W / 2.0) / (OUT_W / 2.0)
    ny = (yy - OUT_H / 2.0) / ((OUT_H - 2 * BAR_H) / 2.0)
    r2 = np.clip((nx * nx * 0.75 + ny * ny * 0.55), 0.0, 1.5)
    vig = np.clip(1.0 - 0.20 * r2, 0.76, 1.0)
    return vig[:, :, None]


def load_and_normalize_plate(key: str) -> np.ndarray:
    path = ALIGN_DIR / f"{key}.png"
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    sky_floor = float(np.percentile(gray, 12.0))
    if sky_floor > 6.0:
        img = np.clip(img.astype(np.float32) - (sky_floor - 4.0), 0.0, 255.0).astype(np.uint8)
    # Subtle contrast pop for cinema look
    img = cv2.convertScaleAbs(img, alpha=1.05, beta=-2)
    return cv2.GaussianBlur(img, (0, 0), 0.45)


def warp_camera(plate: np.ndarray, fov_arcmin: float) -> np.ndarray:
    view_w_master_px = (fov_arcmin * 60.0) / ARCSEC_PER_PX
    scale = OUT_W / view_w_master_px
    tx = (OUT_W / 2.0) - scale * CX
    ty = (OUT_H / 2.0) - scale * CY
    M = np.array([[scale, 0.0, tx], [0.0, scale, ty]], dtype=np.float64)
    return cv2.warpAffine(plate, M, (OUT_W, OUT_H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))


def build_hud_rgba(era_idx: int, alpha_hud: float, fov_w: float, fonts: tuple) -> tuple[np.ndarray, np.ndarray]:
    _, _, _, year, tel, ap, wave = ERAS[era_idx]
    fov_h = fov_w * ((OUT_H - 2 * BAR_H) / OUT_W)
    line1 = f"{year}  //  {tel}  ({ap})"
    line2 = f"{wave}  |  FOV {fov_w:.2f}' x {fov_h:.2f}'  |  ICRS J2000"

    font_big, font_sm = fonts
    roi_w, roi_h = 840, 74
    overlay = Image.new("RGBA", (roi_w, roi_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    draw.rectangle([(0, 10), (3, roi_h - 10)], fill=(255, 195, 95, int(round(235 * alpha_hud))))
    draw.text((18, 10), line1, font=font_big, fill=(245, 245, 245, int(round(240 * alpha_hud))))
    draw.text((18, 42), line2, font=font_sm, fill=(185, 205, 225, int(round(190 * alpha_hud))))

    ov_np = np.array(overlay)
    a = ov_np[:, :, 3:4].astype(np.float32) / 255.0
    ov_bgr = ov_np[:, :, [2, 1, 0]].astype(np.float32) * a
    return ov_bgr, (1.0 - a)


def main():
    OUT_MP4.parent.mkdir(parents=True, exist_ok=True)
    fonts = load_fonts()
    vig = build_vignette_lut()

    ffmpeg_cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "bgr24",
        "-s", f"{OUT_W}x{OUT_H}",
        "-r", str(FPS),
        "-i", "-",
        "-c:v", "libx264",
        "-threads", "4",
        "-preset", "superfast",
        "-crf", "17",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(OUT_MP4),
    ]
    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    cache: dict[str, np.ndarray] = {}
    def get_plate(key: str) -> np.ndarray:
        if key not in cache:
            if len(cache) >= 2:
                old_k = next(iter(cache))
                del cache[old_k]
                gc.collect()
            cache[key] = load_and_normalize_plate(key)
        return cache[key]

    hud_cache = {}
    roi_w, roi_h = 840, 74
    x0, y0 = 42, OUT_H - BAR_H - roi_h - 18

    t_start = time.time()
    try:
        for frame_idx in range(TOTAL_FRAMES):
            t_sec = frame_idx / float(FPS)
            fov = fov_at_time(t_sec)

            active_idx = 0
            blend_next = 0.0
            for i in range(1, len(ERAS)):
                _, t_enter, t_end, *_ = ERAS[i]
                if t_sec >= t_end:
                    active_idx = i
                    blend_next = 0.0
                elif t_sec >= t_enter:
                    active_idx = i - 1
                    blend_next = cosine_blend((t_sec - t_enter) / (t_end - t_enter))
                    break

            frame = warp_camera(get_plate(ERAS[active_idx][0]), fov)
            if blend_next > 0.002 and active_idx + 1 < len(ERAS):
                frame_b = warp_camera(get_plate(ERAS[active_idx + 1][0]), fov)
                frame = cv2.addWeighted(frame, 1.0 - blend_next, frame_b, blend_next, 0.0)

            # Subtle "ignition bloom" peak around t=7.9s when leaping from 1998 ground plate to 2005 Hubble
            bloom = 0.0
            if 7.4 <= t_sec <= 8.4:
                bloom = math.exp(-((t_sec - 7.9) / 0.24) ** 2) * 0.22

            # Apply 70mm vignette + bloom in one float pass on active 804px strip
            active_slice = frame[BAR_H:OUT_H - BAR_H].astype(np.float32) * vig[BAR_H:OUT_H - BAR_H]
            if bloom > 0.0:
                active_slice = active_slice * (1.0 + bloom) + (bloom * 30.0)
            frame[BAR_H:OUT_H - BAR_H] = np.clip(active_slice, 0, 255).astype(np.uint8)

            # True 2.39:1 Panavision letterbox bars
            frame[:BAR_H, :] = 0
            frame[OUT_H - BAR_H:, :] = 0

            # Opening & closing fades
            if t_sec < 0.7:
                frame = cv2.convertScaleAbs(frame, alpha=t_sec / 0.7)
            elif t_sec > TOTAL_SECONDS - 1.1:
                frame = cv2.convertScaleAbs(frame, alpha=max(0.0, (TOTAL_SECONDS - t_sec) / 1.1))

            # HUD fades completely out at t=21.8s so the final 6.2s pulsar hold & pull-back are pure cosmos
            hud_idx = active_idx + 1 if blend_next > 0.5 else active_idx
            hud_alpha = 1.0
            if t_sec < 0.6:
                hud_alpha = t_sec / 0.6
            elif t_sec > 21.8:
                hud_alpha = 0.0
            elif t_sec > 20.8:
                hud_alpha = max(0.0, (21.8 - t_sec) / 1.0)
            elif 0.002 < blend_next < 0.998:
                hud_alpha = abs(blend_next - 0.5) * 2.0

            if hud_alpha > 0.02:
                ckey = (hud_idx, round(hud_alpha, 2), round(fov, 2))
                if ckey not in hud_cache:
                    if len(hud_cache) > 16:
                        hud_cache.clear()
                    hud_cache[ckey] = build_hud_rgba(hud_idx, hud_alpha, fov, fonts)
                ov_bgr, inv_a = hud_cache[ckey]
                roi = frame[y0:y0 + roi_h, x0:x0 + roi_w]
                frame[y0:y0 + roi_h, x0:x0 + roi_w] = np.clip(roi * inv_a + ov_bgr, 0, 255).astype(np.uint8)

            proc.stdin.write(frame.tobytes())

            if (frame_idx + 1) % 280 == 0:
                elapsed = time.time() - t_start
                pct = 100.0 * (frame_idx + 1) / TOTAL_FRAMES
                fps_eff = (frame_idx + 1) / max(elapsed, 1e-6)
                eta = (TOTAL_FRAMES - (frame_idx + 1)) / max(fps_eff, 1e-6)
                print(f"[{pct:5.1f}%] frame {frame_idx + 1}/{TOTAL_FRAMES} | {fps_eff:.1f} fps | ETA {eta:.0f}s", flush=True)

        proc.stdin.close()
        ret = proc.wait()
        stderr_out = proc.stderr.read().decode("utf-8", errors="ignore")
        if ret != 0:
            raise RuntimeError(f"FFmpeg failed ({ret}):\n{stderr_out}")
    finally:
        if proc.poll() is None:
            proc.kill()

    total_time = time.time() - t_start
    print(f"\n[DONE] Rendered {OUT_MP4} in {total_time:.1f}s ({OUT_MP4.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
