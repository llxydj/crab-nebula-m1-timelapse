#!/usr/bin/env python3
"""
Stage 2: Astrometric Sub-Pixel Registration against Gaia DR3 (ICRS J2000)
Target: Crab Nebula (M1), locked onto Crab Pulsar (RA 83.6330833, Dec +22.0145000)
Output canvas: 3600 x 2400 px, North UP (0.0 deg PA), 0.135 arcsec/px (8.10' x 5.40')
Memory-safe for CPH2773 (3.5 GiB RAM): processes one plate at a time + gc.collect().
"""

import csv
import gc
import json
import math
import re
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "assets_raw"
ALIGN_DIR = BASE_DIR / "aligned"
_SDCARD_DL = Path("/sdcard/Download")
AUDIT_PATH = (_SDCARD_DL if _SDCARD_DL.exists() else BASE_DIR / "output") / "M1_Alignment_Audit.png"

# Target ICRS J2000 center: Crab Pulsar PSR B0531+21
RA0_DEG = 83.6330833
DEC0_DEG = 22.0145000

# Master canvas geometry (North strictly UP, East strictly LEFT)
CANVAS_W = 3600
CANVAS_H = 2400
ARCSEC_PER_PX = 0.135
DEG_PER_PX = ARCSEC_PER_PX / 3600.0
CX = CANVAS_W / 2.0
CY = CANVAS_H / 2.0


def load_gaia_catalog(csv_path: Path) -> list[tuple[float, float, float]]:
    stars = []
    with open(csv_path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            stars.append((float(row["ra"]), float(row["dec"]), float(row["phot_g_mean_mag"])))
    return stars


def radec_to_tan(ra: float, dec: float, ra0: float, dec0: float) -> tuple[float, float]:
    """Gnomonic (TAN) projection -> (xi, eta) in degrees."""
    r, d = math.radians(ra), math.radians(dec)
    r0, d0 = math.radians(ra0), math.radians(dec0)
    cosd, sind = math.cos(d), math.sin(d)
    cosd0, sind0 = math.cos(d0), math.sin(d0)
    dr = r - r0
    denom = sind * sind0 + cosd * cosd0 * math.cos(dr)
    xi = (cosd * math.sin(dr)) / denom
    eta = (sind * cosd0 - cosd * sind0 * math.cos(dr)) / denom
    return math.degrees(xi), math.degrees(eta)


def sky_to_master_px(ra: float, dec: float) -> tuple[float, float]:
    """Map ICRS (RA, Dec) to North-UP, East-LEFT master canvas (x, y)."""
    xi, eta = radec_to_tan(ra, dec, RA0_DEG, DEC0_DEG)
    x = CX - xi / DEG_PER_PX   # East (+xi) goes LEFT (-x)
    y = CY - eta / DEG_PER_PX  # North (+eta) goes UP (-y)
    return x, y


def parse_fits_image(path: Path) -> tuple[dict, np.ndarray]:
    hdr = {}
    with open(path, "rb") as f:
        while True:
            blk = f.read(2880)
            if not blk:
                break
            done = False
            for i in range(0, 2880, 80):
                rec = blk[i:i + 80].decode("ascii", errors="ignore")
                k = rec[:8].strip()
                if k == "END":
                    done = True
                    break
                if "=" in rec[8:10]:
                    v = rec[10:].split("/")[0].strip().strip("'").strip()
                    hdr[k] = v
            if done:
                break
        raw = np.frombuffer(f.read(), dtype=">i2")
    n1, n2 = int(hdr["NAXIS1"]), int(hdr["NAXIS2"])
    arr = raw[:n1 * n2].reshape((n2, n1)).astype(np.float32)
    return hdr, arr


def stretch_fits_to_bgr(arr: np.ndarray, tint: tuple[float, float, float]) -> np.ndarray:
    """Asinh stretch preserving faint filaments without saturating the nebula core."""
    bg = float(np.percentile(arr, 30.0))
    hi = float(np.percentile(arr, 99.985))
    scale = max(hi - bg, 200.0)
    norm = np.clip((arr - bg) / scale, 0.0, 1.5)
    stretched = np.arcsinh(norm * 10.0) / np.arcsinh(10.0)
    stretched = np.power(np.clip(stretched, 0.0, 1.0), 0.92)
    gray = np.clip(stretched * 255.0, 0, 255).astype(np.uint8)
    bgr = np.stack([
        np.clip(gray * tint[0], 0, 255).astype(np.uint8),
        np.clip(gray * tint[1], 0, 255).astype(np.uint8),
        np.clip(gray * tint[2], 0, 255).astype(np.uint8),
    ], axis=-1)
    return bgr


def parse_avm_wcs(path: Path, scale_factor: float = 1.0) -> dict:
    with Image.open(path) as im:
        xmp = im.info.get("xmp", b"")
    if isinstance(xmp, bytes):
        xmp = xmp.decode("utf-8", errors="ignore")

    def grab_seq(tag: str) -> list[float]:
        m = re.search(rf"avm:Spatial\.{tag}[^>]*>(.*?)</avm:Spatial\.{tag}>", xmp, re.S)
        if not m:
            return []
        return [float(x) for x in re.findall(r"<rdf:li>([^<]+)</rdf:li>", m.group(1))]

    ref_val = grab_seq("ReferenceValue")
    ref_pix = grab_seq("ReferencePixel")
    scale = grab_seq("Scale")
    rot_m = re.search(r'avm:Spatial\.Rotation="([^"]+)"', xmp)
    rot = float(rot_m.group(1)) if rot_m else 0.0
    return {
        "ra0": ref_val[0],
        "dec0": ref_val[1],
        "rx": ref_pix[0] / scale_factor,
        "ry": ref_pix[1] / scale_factor,
        "sx": abs(scale[0]) * scale_factor,
        "sy": abs(scale[1]) * scale_factor,
        "rot": rot,
    }


def subpixel_centroid(det_plane: np.ndarray, px: float, py: float, search_r: int, min_snr: float = 4.5) -> tuple[float, float] | None:
    """Locate star peak within search_r and compute intensity-weighted sub-pixel centroid."""
    h, w = det_plane.shape
    ix, iy = int(round(px)), int(round(py))
    margin = search_r + 5
    if not (margin <= ix < w - margin and margin <= iy < h - margin):
        return None

    patch = det_plane[iy - search_r:iy + search_r + 1, ix - search_r:ix + search_r + 1]
    med = float(np.median(patch))
    mad = float(np.median(np.abs(patch - med))) * 1.4826
    mad = max(mad, 2.0)

    peak_idx = np.argmax(patch)
    my, mx = np.unravel_index(peak_idx, patch.shape)
    peak_val = float(patch[my, mx])
    if (peak_val - med) < min_snr * mad:
        return None

    # Local 5x5 moment centroid around peak
    cx0 = ix - search_r + mx
    cy0 = iy - search_r + my
    r_box = 3
    sub = det_plane[cy0 - r_box:cy0 + r_box + 1, cx0 - r_box:cx0 + r_box + 1]
    bg = float(np.percentile(sub, 15.0))
    weights = np.clip(sub - bg, 0.0, None)
    wsum = float(weights.sum())
    if wsum <= 1e-6:
        return None
    yy, xx = np.mgrid[cy0 - r_box:cy0 + r_box + 1, cx0 - r_box:cx0 + r_box + 1]
    sx = float((weights * xx).sum() / wsum)
    sy = float((weights * yy).sum() / wsum)
    return sx, sy


def solve_homography_two_pass(
    det_plane: np.ndarray,
    gaia: list[tuple[float, float, float]],
    predict_fn,
    search_r_pass1: int = 20,
    min_snr: float = 3.2,
) -> tuple[np.ndarray, float, int]:
    """Two-pass Gaia DR3 centroiding + RANSAC homography + sub-pixel least-squares refinement."""
    # Subtract local nebular continuum via Gaussian background estimate so stars stand out cleanly
    bg_smooth = cv2.GaussianBlur(det_plane, (0, 0), 4.5)
    star_plane = np.clip(det_plane - bg_smooth, 0.0, None)

    src_pts, dst_pts = [], []
    for ra, dec, mag in gaia:
        px, py = predict_fn(ra, dec)
        c = subpixel_centroid(star_plane, px, py, search_r=search_r_pass1, min_snr=min_snr)
        if c is not None:
            mx, my = sky_to_master_px(ra, dec)
            src_pts.append(c)
            dst_pts.append((mx, my))

    if len(src_pts) < 8:
        raise RuntimeError(f"Insufficient Pass-1 Gaia matches: {len(src_pts)}")

    src_arr = np.array(src_pts, dtype=np.float32)
    dst_arr = np.array(dst_pts, dtype=np.float32)
    H1, mask1 = cv2.findHomography(src_arr, dst_arr, cv2.RANSAC, 4.0)
    if H1 is None or mask1.sum() < 6:
        raise RuntimeError("Pass-1 RANSAC failed")

    # Invert H1 to project master Gaia coordinates back into tight +-6 px window
    H1_inv = np.linalg.inv(H1)
    src2, dst2 = [], []
    for ra, dec, mag in gaia:
        mx, my = sky_to_master_px(ra, dec)
        pt = H1_inv @ np.array([mx, my, 1.0])
        px, py = pt[0] / pt[2], pt[1] / pt[2]
        c = subpixel_centroid(star_plane, px, py, search_r=6, min_snr=2.4)
        if c is not None:
            src2.append(c)
            dst2.append((mx, my))

    src2_arr = np.array(src2, dtype=np.float32)
    dst2_arr = np.array(dst2, dtype=np.float32)
    H2, mask2 = cv2.findHomography(src2_arr, dst2_arr, cv2.RANSAC, 1.5)
    inliers = mask2.ravel().astype(bool)
    in_src = src2_arr[inliers]
    in_dst = dst2_arr[inliers]

    # Least-squares refinement on clean inliers
    H_final, _ = cv2.findHomography(in_src, in_dst, method=0)

    # Measure true RMS residual in master canvas pixels
    ones = np.ones((len(in_src), 1), dtype=np.float64)
    proj = (H_final @ np.hstack([in_src, ones]).T).T
    proj_xy = proj[:, :2] / proj[:, 2:3]
    errs = np.linalg.norm(proj_xy - in_dst, axis=1)
    rms_px = float(np.sqrt(np.mean(errs ** 2)))
    return H_final, rms_px, int(len(in_src))


def align_fits_plate(fname: str, tint: tuple[float, float, float], gaia: list) -> tuple[np.ndarray, dict]:
    hdr, raw = parse_fits_image(RAW_DIR / fname)
    ra0, dec0 = float(hdr["CRVAL1"]), float(hdr["CRVAL2"])
    crpx, crpy = float(hdr["CRPIX1"]), float(hdr["CRPIX2"])
    cd = np.array([[float(hdr["CD1_1"]), float(hdr["CD1_2"])],
                   [float(hdr["CD2_1"]), float(hdr["CD2_2"])]])
    cd_inv = np.linalg.inv(cd)

    def predict(ra, dec):
        xi, eta = radec_to_tan(ra, dec, ra0, dec0)
        dx, dy = cd_inv @ np.array([xi, eta])
        return (crpx - 1.0) + dx, (crpy - 1.0) + dy

    H, rms_px, n_stars = solve_homography_two_pass(raw, gaia, predict, search_r_pass1=12, min_snr=4.0)
    bgr = stretch_fits_to_bgr(raw, tint)
    aligned = cv2.warpPerspective(bgr, H, (CANVAS_W, CANVAS_H), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    info = {"date": hdr.get("DATE-OBS", "?"), "rms_px": rms_px, "rms_arcsec": rms_px * ARCSEC_PER_PX, "stars": n_stars}
    del raw, bgr
    gc.collect()
    return aligned, info


def align_avm_plate(fname: str, gaia: list, reduce_2x: bool = False, det_channel: int | None = None) -> tuple[np.ndarray, dict]:
    path = RAW_DIR / fname
    scale_factor = 2.0 if reduce_2x else 1.0
    avm = parse_avm_wcs(path, scale_factor=scale_factor)

    flag = cv2.IMREAD_REDUCED_COLOR_2 if reduce_2x else cv2.IMREAD_COLOR
    bgr = cv2.imread(str(path), flag)
    det_plane = (bgr[:, :, det_channel] if det_channel is not None else cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)).astype(np.float32)

    best = None
    # Try both signs of AVM rotation (since STScI/ESA products vary between East-of-North signs)
    for rot_sign in ([+1.0, -1.0] if abs(avm["rot"]) > 0.1 else [1.0]):
        th = math.radians(rot_sign * avm["rot"])
        c, s = math.cos(th), math.sin(th)

        def predict(ra, dec, c=c, s=s):
            xi, eta = radec_to_tan(ra, dec, avm["ra0"], avm["dec0"])
            u = c * xi - s * eta
            v = s * xi + c * eta
            return avm["rx"] - u / avm["sx"], avm["ry"] - v / avm["sy"]

        try:
            H, rms_px, n_stars = solve_homography_two_pass(det_plane, gaia, predict, search_r_pass1=28, min_snr=3.2)
            if best is None or n_stars > best[2] or (n_stars == best[2] and rms_px < best[1]):
                best = (H, rms_px, n_stars)
        except Exception:
            continue

    if best is None:
        raise RuntimeError(f"Failed Gaia plate solve for {fname}")

    H, rms_px, n_stars = best
    aligned = cv2.warpPerspective(bgr, H, (CANVAS_W, CANVAS_H), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    info = {"date": fname[:7], "rms_px": rms_px, "rms_arcsec": rms_px * ARCSEC_PER_PX, "stars": n_stars}
    del bgr, det_plane
    gc.collect()
    return aligned, info


def build_audit_sheet(plates: list[tuple[str, np.ndarray, dict]], gaia: list):
    """Build visual proof grid + checkerboard overlays in /sdcard/Download/M1_Alignment_Audit.png."""
    # Crop 5.0' x 5.0' core around Crab Pulsar
    crop_half = int(round((2.5 * 60.0) / ARCSEC_PER_PX))  # ~1111 px half-width
    x0, x1 = int(CX) - crop_half, int(CX) + crop_half
    y0, y1 = int(CY) - crop_half, int(CY) + crop_half
    thumb_sz = 560

    # Pick top 8 bright Gaia stars inside the 5' x 5' core for reticle markers
    reticles = []
    for ra, dec, mag in gaia:
        mx, my = sky_to_master_px(ra, dec)
        if x0 + 40 < mx < x1 - 40 and y0 + 40 < my < y1 - 40:
            rx = int(round((mx - x0) * thumb_sz / (x1 - x0)))
            ry = int(round((my - y0) * thumb_sz / (y1 - y0)))
            reticles.append((rx, ry))
        if len(reticles) >= 10:
            break

    panels = []
    crops_for_diff = []
    for label, img, info in plates:
        crop = img[y0:y1, x0:x1]
        crops_for_diff.append((label, crop))
        tile = cv2.resize(crop, (thumb_sz, thumb_sz), interpolation=cv2.INTER_AREA)
        # Draw pulsar center crosshair (cyan) and Gaia reference reticles (green)
        pc = thumb_sz // 2
        cv2.drawMarker(tile, (pc, pc), (255, 255, 0), cv2.MARKER_CROSS, 22, 1)
        for rx, ry in reticles:
            cv2.circle(tile, (rx, ry), 9, (0, 255, 80), 1, cv2.LINE_AA)
        cv2.rectangle(tile, (0, 0), (thumb_sz, 54), (10, 12, 18), -1)
        cv2.putText(tile, label, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(tile, f"RMS: {info['rms_px']:.2f}px ({info['rms_arcsec']:.3f}\") | N={info['stars']}", (10, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (100, 255, 160), 1, cv2.LINE_AA)
        panels.append(tile)

    # Add 3 checkerboard comparison tiles (1951 vs 1998, 2005 Hubble vs 2023 JWST, 2023 JWST vs 2024 JWST)
    def make_checker(name_a_idx: int, name_b_idx: int, title: str) -> np.ndarray:
        a = cv2.resize(crops_for_diff[name_a_idx][1], (thumb_sz, thumb_sz), interpolation=cv2.INTER_AREA)
        b = cv2.resize(crops_for_diff[name_b_idx][1], (thumb_sz, thumb_sz), interpolation=cv2.INTER_AREA)
        yy, xx = np.mgrid[0:thumb_sz, 0:thumb_sz]
        mask = (((xx // 70) + (yy // 70)) % 2) == 0
        out = np.where(mask[:, :, None], a, b)
        cv2.rectangle(out, (0, 0), (thumb_sz, 40), (10, 12, 18), -1)
        cv2.putText(out, f"CHECKER: {title}", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (80, 220, 255), 1, cv2.LINE_AA)
        return out

    panels.append(make_checker(0, 2, "1951 POSS1 vs 1998 POSS2"))
    panels.append(make_checker(3, 4, "2005 Hubble vs 2023 JWST"))
    panels.append(make_checker(4, 5, "2023 JWST vs 2024 MIRI"))

    # Pad to 3x3 grid
    while len(panels) < 9:
        panels.append(np.zeros((thumb_sz, thumb_sz, 3), dtype=np.uint8))

    rows = [np.hstack(panels[r * 3:(r + 1) * 3]) for r in range(3)]
    grid = np.vstack(rows)
    AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(AUDIT_PATH), grid)
    print(f"\n[SAVED AUDIT] {AUDIT_PATH} ({grid.shape[1]}x{grid.shape[0]})")


def main():
    ALIGN_DIR.mkdir(parents=True, exist_ok=True)
    gaia = load_gaia_catalog(RAW_DIR / "gaia_m1.csv")

    jobs = [
        ("01_1951_poss1_red", "1951 POSS1 Red (Palomar 48\")", lambda: align_fits_plate("01_1955_poss1_red.fits", (0.82, 0.90, 1.00), gaia)),
        ("02_1992_poss2_blue", "1992 POSS2 Blue (Palomar 48\")", lambda: align_fits_plate("03_1990s_poss2_blue.fits", (1.00, 0.92, 0.84), gaia)),
        ("03_1998_poss2_ir", "1998 POSS2 IR (Palomar 48\")", lambda: align_fits_plate("04_1990s_poss2_ir.fits", (0.76, 0.88, 1.00), gaia)),
        ("04_2005_hubble", "2005 Hubble WFPC2 (heic0515a)", lambda: align_avm_plate("05_2005_hubble_heic0515a.jpg", gaia, reduce_2x=False)),
        ("05_2023_jwst_nircam", "2023 JWST NIRCam+MIRI (weic2326a)", lambda: align_avm_plate("07_2023_jwst_weic2326a.jpg", gaia, reduce_2x=True)),
        ("06_2024_jwst_miri", "2024 JWST MIRI+NIRCam (weic2417a)", lambda: align_avm_plate("08_2024_jwst_weic2417a.jpg", gaia, reduce_2x=False, det_channel=0)),
    ]

    summary = {}
    audit_plates = []
    print("\n" + "=" * 82)
    print(f"{'PLATE':22s} | {'STARS':6s} | {'RMS (px)':9s} | {'RMS (\")':8s} | STATUS")
    print("-" * 82)

    for key, label, runner in jobs:
        aligned, info = runner()
        out_path = ALIGN_DIR / f"{key}.png"
        cv2.imwrite(str(out_path), aligned, [cv2.IMWRITE_PNG_COMPRESSION, 3])
        status = "PASS (<1.0 px)" if info["rms_px"] < 1.0 else "FAIL (>=1.0 px)"
        print(f"{key:22s} | {info['stars']:6d} | {info['rms_px']:9.3f} | {info['rms_arcsec']:8.3f} | {status}")
        summary[key] = {"label": label, "file": out_path.name, **info}
        audit_plates.append((label, aligned, info))

    print("=" * 82)
    (ALIGN_DIR / "alignment_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    build_audit_sheet(audit_plates, gaia)


if __name__ == "__main__":
    main()
