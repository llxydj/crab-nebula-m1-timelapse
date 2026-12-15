#!/usr/bin/env python3
"""
Stage 3: Photometric Calibration & 60fps Sub-Pixel Cinema Motion Render (Optimized for CPH2773)
Target: Crab Nebula (M1) — 1951 Palomar Schmidt to 2024 JWST MIRI
Engine: 8-thread OpenCV floating-point affine trajectories (INTER_CUBIC, zero zoompan jitter)
        piped directly as bgr24 into FFmpeg libx264 (1920x1080 @ 60.00 fps, -preset superfast -crf 17).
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
OUT_MP4 = (_SDCARD_DL if _SDCARD_DL.exists() else BASE_DIR / "output") / "CrabNebula_M1_1951_to_JWST_2024_60fps.mp4"

FONT_CANDIDATES = [
    "/data/data/com.termux/files/usr/share/fonts/TTF/DejaVuSansMono.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/TTF/DejaVuSansMono.ttf",
    "/System/Library/Fonts/Menlo.ttc",
]


def load_fonts() -> tuple:
    for fp in FONT_CANDIDATES:
        if Path(fp).exists():
            return ImageFont.truetype(fp, 24), ImageFont.truetype(fp, 18)
    return ImageFont.load_default(size=24), ImageFont.load_default(size=18)

# Master aligned canvas constants (must match 02_align_plates.py)
CANVAS_W = 3600
CANVAS_H = 2400
ARCSEC_PER_PX = 0.135
CX = CANVAS_W / 2.0
CY = CANVAS_H / 2.0

# 1080p60 cinema output, 30s punchy pacing (~4-6 min render on CPH2773)
OUT_W = 1920
OUT_H = 1080
FPS = 60
TOTAL_SECONDS = 30.0
TOTAL_FRAMES = int(FPS * TOTAL_SECONDS)

# Era timeline: (key, t_enter, t_fade_end, year, telescope, aperture, wavelength)
ERAS = [
    ("01_1951_poss1_red",   0.0,  0.0,  "1951", "Palomar 48\" Schmidt (POSS1)", "1.2 m",  "650 nm Optical (Red)"),
    ("02_1992_poss2_blue",  2.8,  5.0,  "1992", "Palomar 48\" Schmidt (POSS2)", "1.2 m",  "468 nm Optical (Blue)"),
    ("03_1998_poss2_ir",    7.0,  9.5,  "1998", "Palomar 48\" Schmidt (POSS2)", "1.2 m",  "850 nm Near-IR"),
    ("04_2005_hubble",      11.2, 13.8, "2005", "Hubble Space Telescope (WFPC2)", "2.4 m", "502-673 nm Visible"),
    ("05_2023_jwst_nircam", 17.2, 20.0, "2023", "James Webb Space Telescope",    "6.5 m", "1.4-21 um NIRCam+MIRI"),
    ("06_2024_jwst_miri",   23.8, 26.2, "2024", "James Webb Space Telescope",    "6.5 m", "4.8-21 um MIRI+NIRCam"),
]

# Logarithmic angular FOV trajectory (arcmin horizontal width, 16:9 height = fov * 9/16)
FOV_KEYFRAMES = [
    (0.0,  7.60),   # Wide 1951 Palomar star field
    (5.0,  6.35),   # Push inward during 1951 -> 1992 expansion
    (9.5,  5.05),   # 1992 -> 1998 expansion
    (13.8, 4.15),   # Enter Hubble 2005 cleanly inside mosaic footprint
    (17.2, 3.60),   # Soak in Hubble detail
    (21.5, 2.55),   # Push deep into JWST 2023 synchrotron wisps
    (26.5, 2.15),   # Tight pulsar-wind torus close-up in 2024 MIRI
    (30.0, 4.25),   # Dramatic logarithmic pull-back finale across full MIRI nebula
]


def ease_in_out_cubic(t: float) -> float:
    t = max(0.0, min(1.0, t))
    if t < 0.5:
        return 4.0 * t * t * t
    return 1.0 - ((-2.0 * t + 2.0) ** 3) / 2.0


def cosine_blend(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 0.5 * (1.0 - math.cos(math.pi * t))


def fov_at_time(t_sec: float) -> float:
    for i in range(len(FOV_KEYFRAMES) - 1):
        t0, f0 = FOV_KEYFRAMES[i]
        t1, f1 = FOV_KEYFRAMES[i + 1]
        if t0 <= t_sec <= t1:
            u = ease_in_out_cubic((t_sec - t0) / max(t1 - t0, 1e-6))
            return f0 * ((f1 / f0) ** u)
    return FOV_KEYFRAMES[-1][1]


def load_and_normalize_plate(key: str) -> np.ndarray:
    path = ALIGN_DIR / f"{key}.png"
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    sky_floor = float(np.percentile(gray, 12.0))
    if sky_floor > 6.0:
        img = np.clip(img.astype(np.float32) - (sky_floor - 5.0), 0.0, 255.0).astype(np.uint8)

    # Gentle anti-shimmer pre-filter for continuous sub-pixel zoom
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
    fov_h = fov_w * (OUT_H / OUT_W)
    line1 = f"{year}  |  {tel}  |  {ap}"
    line2 = f"{wave}  |  FOV {fov_w:.2f}' x {fov_h:.2f}'  |  ICRS J2000"

    font_big, font_sm = fonts
    roi_w, roi_h = 980, 92
    overlay = Image.new("RGBA", (roi_w, roi_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    draw.rounded_rectangle([(0, 0), (roi_w - 1, roi_h - 1)], radius=10, fill=(8, 12, 20, int(round(165 * alpha_hud))))
    draw.rectangle([(14, 16), (18, roi_h - 16)], fill=(70, 210, 255, int(round(230 * alpha_hud))))
    draw.text((32, 14), line1, font=font_big, fill=(255, 255, 255, int(round(245 * alpha_hud))))
    draw.text((32, 50), line2, font=font_sm, fill=(165, 225, 255, int(round(200 * alpha_hud))))

    ov_np = np.array(overlay)
    a = ov_np[:, :, 3:4].astype(np.float32) / 255.0
    ov_bgr = ov_np[:, :, [2, 1, 0]].astype(np.float32) * a
    return ov_bgr, (1.0 - a)


def main():
    OUT_MP4.parent.mkdir(parents=True, exist_ok=True)
    fonts = load_fonts()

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
    roi_w, roi_h = 980, 92
    x0, y0 = 36, OUT_H - roi_h - 32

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

            if t_sec < 0.6:
                frame = cv2.convertScaleAbs(frame, alpha=t_sec / 0.6)
            elif t_sec > TOTAL_SECONDS - 0.7:
                frame = cv2.convertScaleAbs(frame, alpha=max(0.0, (TOTAL_SECONDS - t_sec) / 0.7))

            hud_idx = active_idx + 1 if blend_next > 0.5 else active_idx
            hud_alpha = 1.0
            if t_sec < 0.5:
                hud_alpha = t_sec / 0.5
            elif t_sec > TOTAL_SECONDS - 0.7:
                hud_alpha = max(0.0, (TOTAL_SECONDS - t_sec) / 0.7)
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

            if (frame_idx + 1) % 300 == 0:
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
