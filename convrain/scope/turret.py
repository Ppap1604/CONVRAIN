"""
ยอดเมฆที่พุ่ง (turret) และความสูงจากเงาที่ตกบนเมฆ ในภาพแสงช่อง B03 (0.64 µm, 0.5 km) ตอนกลางวัน

ภาพ = ค่าสะท้อนหาร cos θ0 บนกริดละติจูด / ลองจิจูดสม่ำเสมอ 0.005° (แถว = เหนือขึ้น, คอลัมน์ = ตะวันออก), พิกเซล = P["pix_km"]
หลักการ: บนแผ่นเมฆหนา (deck) ยอดที่พุ่งขึ้นมีด้านรับแสงสว่างและด้านเงามืดเรียงตามทิศดวงอาทิตย์; ความยาวของเงาที่ตกบนแผ่นเมฆ
  เทียบกับเวกเตอร์เรขาคณิต g (มุมเซนิธ / อะซิมุทของดวงอาทิตย์และดาวเทียม) ให้ความสูงของยอดเหนือแผ่นเมฆ (km)
ธงยอดสูง: มียอดสูง ≥ 1 km เหนือแผ่นเมฆภายใน 2 km → บ่งชี้แกนฝนแรง
ผลตรวจกับเรดาร์ตาคลี 33 วัน (ก.ย.–ต.ค. 2026): ความแม่นของธงต่อฝน ≥ 30 dBZ 0.549 เทียบ texture ของภาพ 0.508 และ B13 เย็น 0.461
  ที่พื้นที่เตือนเท่ากัน; เพิ่ม CSI ของแผนที่ฝนที่ ≥ 30 dBZ จาก 0.026 เป็น 0.065; ไม่ใช่สัญญาณล่วงหน้า; ใช้ได้เฉพาะกลางวัน
ค่าคงที่ทั้งหมดอยู่ใน constants/turret_params.json (กำหนดจากเรขาคณิตและภาพสังเคราะห์ ไม่ได้ปรับเทียบกับข้อมูลฝน)
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from .b03geom import g_vector, geometry, hvec, sun_pos

CONSTANTS = Path(__file__).resolve().parent / "constants"


def load_params(path=None):
    p = Path(path) if path else CONSTANTS / "turret_params.json"
    return json.loads(p.read_text(encoding="utf-8"))


# ----------------------------------------------------------------------------- masks
def masks(img, ref, P):
    """bright = sunlit cloud; cloud = anything clearly brighter than the sunlit clear-sky reference `ref`
    (includes shaded cloud sides); shadow = clearly darker than `ref` and not cloud."""
    bright = img >= P["cloud_thr"]
    cloud = bright | (np.isfinite(ref) & (img >= P["cloud_ref_a"] * ref + P["cloud_ref_b"]))
    shadow = (~cloud) & np.isfinite(ref) & (img < P["shadow_ratio"] * ref)
    return bright, cloud, shadow


def objects(bright, cloud, P):
    """Label connected cloud regions that contain at least A_min_px bright pixels."""
    lab, n = ndi.label(cloud, structure=np.ones((3, 3)))
    if n == 0:
        return lab
    nb = ndi.sum(bright, lab, index=np.arange(1, n + 1))
    keep = np.zeros(n + 1, bool)
    keep[1:] = nb >= P["A_min_px"]
    lab2, _ = ndi.label(keep[lab], structure=np.ones((3, 3)))
    return lab2


def _coords(mask, pix):
    iy, ix = np.nonzero(mask)
    return np.stack([ix * pix, iy * pix], axis=1)           # (east, north) km


def _extreme_point(xy, direction, pix, band_px=0.75):
    """Mean position of the pixels within band_px of the maximum projection on `direction`, moved half a pixel out."""
    pr = xy @ direction
    sel = pr >= pr.max() - band_px * pix
    return xy[sel].mean(axis=0) + 0.5 * pix * direction, pr.max() + 0.5 * pix


# ----------------------------------------------------------------------------- A: shadow height
def shadow_height(img, cloud, shadow, geo, P, labels=None):
    """Top height (km) of every isolated cloud object from its cast shadow -- "epipolar" geometry.

    Every point of the cloud body at height z is imaged at p_c and shadowed at p_s = p_c + z g,
        g = tan(view) h_sat - tan(sun) h_sun            (no assumption on the cloud shape).
    The outer edge of the shadow is cast by the TERMINATOR of the cloud (the line between its sunlit and
    its self-shaded surface). Where the satellite sees the shaded side, the terminator is visible in the
    image as the bright / dim boundary of the cloud. On every line parallel to g (t along g):
        a1, a2 = far / near end of the cloud image, b2 = near end of its SUNLIT part, s2 = far end of the shadow
        (s2 - a2) / |g|  <=  highest point on the line  <=  (s2 - a1) / |g|        (bracket, always valid)
        (s2 - b2) / |g|   =  height of the terminator point on the line             (the estimate)
    H = mean of the two largest line values (the highest terminator points, just below the summit);
    H_lo / H_hi = the bracket. Abstains (H = NaN, reason given) when the geometry cannot be read.
    """
    pix = P["pix_km"]
    hs = hvec(geo["sun_azi"])
    g = g_vector(geo["sun_zen"], geo["sun_azi"], geo["view_zen"], geo["view_azi"])
    gn = float(np.hypot(*g))
    gh = g / gn
    gp = np.array([-gh[1], gh[0]])
    s = -hs
    if labels is None:
        labels, _ = ndi.label(cloud, structure=np.ones((3, 3)))
    slab, _ = ndi.label(shadow, structure=np.ones((3, 3)))
    ny, nx = cloud.shape
    near_px = int(round(P["A_near_km"] / pix))
    tol = P["A_width_tol_px"] * pix
    out = []
    for k, sl in enumerate(ndi.find_objects(labels), start=1):
        if sl is None:
            continue
        obj = labels == k
        area = int(obj.sum())
        cy, cx = ndi.center_of_mass(obj)
        rec = dict(label=k, area_km2=area * pix * pix, cx=cx * pix, cy=cy * pix,
                   H=np.nan, H_lo=np.nan, H_hi=np.nan, gnorm=gn, reason="")
        out.append(rec)
        if geo["sun_zen"] < P["A_min_sun_zen"]:
            rec["reason"] = "high_sun"
            continue
        if gn < P["A_min_g"]:
            rec["reason"] = "low_sensitivity"
            continue
        if sl[0].start == 0 or sl[1].start == 0 or sl[0].stop == ny or sl[1].stop == nx:
            rec["reason"] = "border"
            continue
        cor = ndi.binary_dilation(obj, iterations=2)
        for t in range(1, near_px + 1):
            cor |= ndi.shift(obj.astype(np.uint8), (int(round(t * gh[1])), int(round(t * gh[0]))), order=0, cval=0).astype(bool)
        ids = np.unique(slab[cor & shadow])
        ids = ids[ids > 0]
        if ids.size == 0:
            rec["reason"] = "no_shadow"
            continue
        sh = np.isin(slab, ids)
        xy_c, xy_s = _coords(obj, pix), _coords(sh, pix)
        tc, cc = xy_c @ gh, xy_c @ gp
        ts_, cs = xy_s @ gh, xy_s @ gp
        # keep the shadow that lies ahead of the cloud image along g
        ahead = ts_ > tc.min()
        ts_, cs, xy_s = ts_[ahead], cs[ahead], xy_s[ahead]
        if ts_.size < P["A_min_shadow_px"]:
            rec["reason"] = "no_shadow"
            continue
        iy, ix = np.rint(xy_s[:, 1] / pix).astype(int), np.rint(xy_s[:, 0] / pix).astype(int)
        if iy.min() == 0 or ix.min() == 0 or iy.max() == ny - 1 or ix.max() == nx - 1:
            rec["reason"] = "shadow_border"
            continue
        # common-tangent test: same extent across g on both sides
        c_lo_c, c_hi_c = cc.min(), cc.max()
        c_lo_s, c_hi_s = cs.min(), cs.max()
        side_ok = [abs(c_lo_s - c_lo_c) <= tol, abs(c_hi_s - c_hi_c) <= tol]
        rec["width_cloud"], rec["width_shadow"] = float(c_hi_c - c_lo_c + pix), float(c_hi_s - c_lo_s + pix)
        if sum(side_ok) < P["A_min_sides"]:
            rec["reason"] = "width_mismatch"
            continue
        # other cloud inside the band between the cloud image and its shadow tip -> shadow geometry unreadable
        ally, allx = np.nonzero(cloud & ~obj)
        if ally.size:
            xo = np.stack([allx * pix, ally * pix], axis=1)
            to, co = xo @ gh, xo @ gp
            gd = P["A_guard_px"] * pix
            intr = (co >= c_lo_c - 2 * pix) & (co <= c_hi_c + 2 * pix) & (to >= tc.min()) & (to <= ts_.max() + gd)
            rec["intruders"] = int(intr.sum())
            if intr.sum() > P["A_max_intruder_px"]:
                rec["reason"] = "cloud_in_corridor"
                continue
        # per line (bins of one pixel across g): a1 / a2 = far / near end of the cloud image, s2 = far end of the shadow
        #   (s2 - a2) / |g| <= highest point on the line <= (s2 - a1) / |g|
        b0 = min(c_lo_c, c_lo_s)
        jc, js = np.floor((cc - b0) / pix).astype(int), np.floor((cs - b0) / pix).astype(int)
        nb = max(jc.max(), js.max()) + 1
        a1 = np.full(nb, np.inf)
        a2 = np.full(nb, -np.inf)
        s2 = np.full(nb, -np.inf)
        np.minimum.at(a1, jc, tc)
        np.maximum.at(a2, jc, tc)
        np.maximum.at(s2, js, ts_)
        # sunlit part of the object: brighter than the midpoint between its bright and dim levels
        vals = img[obj]
        thr = 0.5 * (np.quantile(vals, 0.90) + np.quantile(vals, 0.15))
        lit = vals >= max(thr, P["cloud_thr"] * P["A_lit_floor"])
        b2 = np.full(nb, -np.inf)
        np.maximum.at(b2, jc[lit], tc[lit])
        both = np.isfinite(a1) & np.isfinite(s2)
        if not both.any():
            rec["reason"] = "no_shadow"
            continue
        H_hi = float(((s2[both] - a1[both]) + pix).max() / gn)
        H_lo = float((s2[both] - a2[both]).max() / gn)
        tb = np.isfinite(b2) & np.isfinite(s2)
        hterm = np.sort((s2[tb] - b2[tb]) / gn)[::-1] if tb.any() else np.array([])
        rec["lit_share"] = float(lit.mean())
        # shadow tip hidden under / next to another cloud?
        tipsel = ts_ >= ts_.max() - 1.5 * pix
        hidden = False
        for d in (1.0, 2.0):
            q = np.rint((xy_s[tipsel] + d * pix * gh) / pix).astype(int)
            okq = (q[:, 0] >= 0) & (q[:, 0] < nx) & (q[:, 1] >= 0) & (q[:, 1] < ny)
            hidden |= bool((cloud[q[okq, 1], q[okq, 0]] & ~obj[q[okq, 1], q[okq, 0]]).any())
        rec.update(H_lo=H_lo, H_hi=H_hi, n_sides=int(sum(side_ok)), shadow_px=int(ts_.size),
                   sep_km=float((hterm[:2].mean() if hterm.size else np.nan) * gn))
        if hidden:
            rec["reason"] = "tip_on_cloud"
            continue
        if not np.isfinite(rec["sep_km"]) or rec["sep_km"] < P["A_min_sep_px"] * pix:
            rec["reason"] = "short_separation"
            continue
        if H_hi < H_lo - 0.3:
            rec["reason"] = "inconsistent"
            continue
        if hterm.size == 0:
            rec["reason"] = "no_lit_part"
            continue
        rec["H"] = float(np.clip(hterm[:2].mean(), H_lo, H_hi))
    return out


# ----------------------------------------------------------------------------- C: side-view lean
def lean(obj, geo, P, rot_deg=0.0):
    """Extents of an object along / across the satellite axis and the snapshot depth (km).

    rot_deg rotates the axis pair (45 = control: growth along the satellite axis projects equally on both
    rotated axes, so the difference is expected to be 0).
    """
    pix = P["pix_km"]
    hv = hvec(geo["view_azi"] + rot_deg)
    perp = np.array([-hv[1], hv[0]])
    xy = _coords(obj, pix)
    a, c = xy @ hv, xy @ perp
    q = P["C_q"]
    Lpar = np.quantile(a, 1 - q) - np.quantile(a, q) + pix
    Lperp = np.quantile(c, 1 - q) - np.quantile(c, q) + pix
    tv = np.tan(np.radians(geo["view_zen"]))
    return dict(Lpar=float(Lpar), Lperp=float(Lperp), depth=float((Lpar - Lperp) / tv), area_km2=float(obj.sum() * pix * pix))


def lean_rate(obj0, obj1, geo0, geo1, dt_s, P, rot_deg=0.0):
    """Ascent rate (m/s) from the anisotropic growth of the object between two frames.

    rot_deg=45 is the negative control (expected 0). Swapping the two axes is NOT a control (sign flip only).
    """
    a, b = lean(obj0, geo0, P, rot_deg), lean(obj1, geo1, P, rot_deg)
    dpar, dperp = b["Lpar"] - a["Lpar"], b["Lperp"] - a["Lperp"]
    tv = np.tan(np.radians(0.5 * (geo0["view_zen"] + geo1["view_zen"])))
    return 1000.0 * (dpar - dperp) / tv / dt_s


# ----------------------------------------------------------------------------- B: relief
def relief(img, deck, geo, P, axis="sun"):
    """Relief map (km) on a cloud deck from shading along the sun axis (axis='sun') or across it ('perp').

    r = R / Rbar - 1 = -tan(sun_zen) dz/dxi  (xi = horizontal axis toward the sun; Lambert, small slopes).
    Solved in Fourier space: z^(k) = -r^(k) / (i tan(sun_zen) k.h), keeping wavelengths along the axis
    between 2 pixels and B_highpass_km (band-limited photoclinometry). Returns (z, r).
    """
    pix = P["pix_km"]
    R = np.where(deck, img, np.nan).astype(np.float64)
    w = np.isfinite(R).astype(np.float64)
    sig = P["B_bg_km"] / pix
    num = ndi.gaussian_filter(np.nan_to_num(R), sig)
    den = ndi.gaussian_filter(w, sig)
    Rbar = np.where(den > 0.2, num / np.maximum(den, 1e-6), np.nan)
    r = R / Rbar - 1.0
    r0 = np.nan_to_num(r)
    h = hvec(geo["sun_azi"])
    if axis == "perp":
        h = np.array([-h[1], h[0]])
    ny, nx = img.shape
    kx = 2 * np.pi * np.fft.fftfreq(nx, pix)[None, :]
    ky = 2 * np.pi * np.fft.fftfreq(ny, pix)[:, None]
    kpar = kx * h[0] + ky * h[1]
    kperp = -kx * h[1] + ky * h[0]
    kmin = 2 * np.pi / P["B_highpass_km"]
    keep = np.abs(kpar) >= kmin
    filt = np.zeros(kpar.shape, dtype=complex)
    filt[keep] = -1.0 / (1j * np.tan(np.radians(geo["sun_zen"])) * kpar[keep])
    filt *= np.exp(-0.5 * (kperp * P["B_cross_sigma_px"] * pix) ** 2)
    z = np.real(np.fft.ifft2(np.fft.fft2(r0) * filt))
    return np.where(deck & np.isfinite(r), z, np.nan), r


def turrets(img, deck, geo, P):
    """Relief turrets: local maxima of the sun-axis relief >= B_hmin with a bright (sun side) / dark dipole."""
    pix = P["pix_km"]
    z, r = relief(img, deck, geo, P, "sun")
    zf = ndi.gaussian_filter(np.nan_to_num(z, nan=-9.0), P["B_peak_sigma_px"])
    fp = int(round(P["B_peak_sep_km"] / pix)) | 1
    peak = (zf == ndi.maximum_filter(zf, size=fp)) & (zf >= P["B_hmin_km"]) & np.isfinite(z)
    hs = hvec(geo["sun_azi"])
    d = int(round(P["B_dipole_km"] / pix))
    rs = ndi.gaussian_filter(np.nan_to_num(r), 1.0)
    out = []
    ny, nx = img.shape
    for iy, ix in zip(*np.nonzero(peak)):
        a = (int(round(iy + d * hs[1])), int(round(ix + d * hs[0])))     # toward the sun
        b = (int(round(iy - d * hs[1])), int(round(ix - d * hs[0])))     # away from the sun
        if not (0 <= a[0] < ny and 0 <= a[1] < nx and 0 <= b[0] < ny and 0 <= b[1] < nx):
            continue
        dip = rs[a] - rs[b]
        if dip >= P["B_dipole_min"]:
            out.append(dict(iy=int(iy), ix=int(ix), h=float(zf[iy, ix]), dipole=float(dip)))
    return out, z


def anisotropy(img, deck, geo, P):
    """Variance ratio of the relief integrated along the sun axis vs across it (shading control)."""
    zp, _ = relief(img, deck, geo, P, "sun")
    zq, _ = relief(img, deck, geo, P, "perp")
    return float(np.nanvar(zp) / max(np.nanvar(zq), 1e-12)), zp, zq


# ----------------------------------------------------------------------------- B (primary): turret shadows on a deck
def deck_turrets(img, geo, P, warm_hole=None, rot_deg=0.0):
    """Turrets standing on a bright cloud deck, from the dark spot each one makes (self-shaded side + cast shadow).

    Same epipolar relation as shadow_height, with the deck as the screen: a turret point at height h above the
    deck is imaged at p_c and shadows the deck at p_c + h g. Where the satellite sees the shaded side, the dark
    spot starts at the terminator and ends at the terminator's shadow, so on each line parallel to g
        h = (far end of the dark spot - near end) / |g|.
    h of a spot = mean of its two largest line values. `warm_hole` (bool image) vetoes gaps in the deck.
    Returns (list of dicts, deck background, dark mask).
    rot_deg (ใช้ตรวจสอบเท่านั้น) turns the measuring direction by that angle, |g| kept; 0 = the frozen detector.
    """
    pix = P["pix_km"]
    g = g_vector(geo["sun_zen"], geo["sun_azi"], geo["view_zen"], geo["view_azi"])
    gn = float(np.hypot(*g))
    gh = g / gn
    if rot_deg:
        a = np.radians(rot_deg)
        gh = np.array([gh[0] * np.cos(a) - gh[1] * np.sin(a), gh[0] * np.sin(a) + gh[1] * np.cos(a)])
    gp = np.array([-gh[1], gh[0]])
    size = max(3, int(round(P["B_bg_km"] * 2 / pix)) | 1)
    bg = ndi.percentile_filter(img, P["B_bg_pct"], size=size)
    deck = bg >= P["B_deck_thr"]
    dark = deck & (img < P["B_dark_ratio"] * bg)
    lab, n = ndi.label(dark, structure=np.ones((3, 3)))
    out = []
    ny, nx = img.shape
    hs = hvec(geo["sun_azi"])
    for k, sl in enumerate(ndi.find_objects(lab), start=1):
        m = lab[sl] == k                                  # work inside the bounding box (same result, faster)
        npx = int(m.sum())
        if npx < P["B_min_px"] or npx > P["B_max_px"]:
            continue
        if sl[0].start == 0 or sl[1].start == 0 or sl[0].stop == ny or sl[1].stop == nx:
            continue
        if warm_hole is not None and warm_hole[sl][m].mean() > 0.3:
            continue
        ly, lx = np.nonzero(m)
        gy, gx = ly + sl[0].start, lx + sl[1].start
        xy = np.stack([gx * pix, gy * pix], axis=1)
        t, c = xy @ gh, xy @ gp
        j = np.floor((c - c.min()) / pix).astype(int)
        d1 = np.full(j.max() + 1, np.inf)
        d2 = np.full(j.max() + 1, -np.inf)
        np.minimum.at(d1, j, t)
        np.maximum.at(d2, j, t)
        hl = np.sort((d2 - d1 + pix) / gn)[::-1]
        h = float(hl[:2].mean())
        near = xy[t <= t.min() + pix]
        q = np.rint((near - 2 * pix * gh) / pix).astype(int)
        ok = (q[:, 0] >= 0) & (q[:, 0] < nx) & (q[:, 1] >= 0) & (q[:, 1] < ny)
        cres = float((img[q[ok, 1], q[ok, 0]] / bg[q[ok, 1], q[ok, 0]]).max()) if ok.any() else np.nan
        out.append(dict(x=float(gx.mean() * pix), y=float(gy.mean() * pix), h=h, n_px=npx, length=float(t.max() - t.min() + pix),
                        width=float(c.max() - c.min() + pix), crescent=cres,
                        depth=float(1 - img[gy, gx].min() / bg[gy, gx].mean())))
    return out, bg, dark


# ----------------------------------------------------------------------------- ตอนรันจริง
class TurretFinder:
    """ใช้ภาพ B03 ความละเอียดเต็ม (scan.refl_hr) ทุกภาพกลางวัน → ตารางยอดเมฆ (ตำแหน่งบนพื้น, ความสูง) และธงที่จุด"""

    def __init__(self, P: dict | None = None):
        self.P = P or load_params()
        self.pix = float(self.P["pix_km"])
        self._key = None

    def _grids(self, scan, hr):
        key = (hr["B03"].shape, float(hr["lat"].flat[0]), float(hr["lon"].flat[0]), scan.lat.shape)
        if key == self._key:
            return
        d = float(self.P["grid_deg"])
        la0, la1 = float(np.nanmin(scan.lat)), float(np.nanmax(scan.lat))
        lo0, lo1 = float(np.nanmin(scan.lon)), float(np.nanmax(scan.lon))
        # จุดศูนย์กลางพิกเซลย่อย 0.5 km ภายในพิกเซล IR 2 km อยู่ที่ ±0.25 และ ±0.75 ของระยะกริดละเอียด → เริ่มที่ขอบล่างของพิกเซล IR
        self.lat = np.arange(la0 - 1.5 * d, la1 + 2.0 * d, d)
        self.lon = np.arange(lo0 - 1.5 * d, lo1 + 2.0 * d, d)
        self.clat, self.clon = float(self.lat.mean()), float(self.lon.mean())
        kx = 111.32 * np.cos(np.radians(self.clat))
        LO, LA = np.meshgrid(self.lon, self.lat)
        q = np.c_[LO.ravel() * kx, LA.ravel() * 110.57]

        def nearest(lat, lon, max_km):
            ok = np.isfinite(lat) & np.isfinite(lon)
            idx = np.flatnonzero(ok)
            dist, k = cKDTree(np.c_[np.asarray(lon)[ok] * kx, np.asarray(lat)[ok] * 110.57]).query(q)
            return np.where(dist <= max_km, idx[k], -1).reshape(LA.shape)
        self.i_hr = nearest(hr["lat"], hr["lon"], 0.6)
        self.i_ir = nearest(scan.lat, scan.lon, 2.5)
        self.kx, self.ky = kx, 110.57
        self._key = key

    @staticmethod
    def _take(a, idx):
        v = np.asarray(a, float).ravel()[np.maximum(idx, 0)]
        return np.where(idx >= 0, v, np.nan)

    def update(self, scan) -> pd.DataFrame | None:
        hr = getattr(scan, "refl_hr", None) or {}
        if "B03" not in hr or "lat" not in hr:
            return None
        P = self.P
        t = pd.Timestamp(scan.time).tz_convert("UTC").tz_localize(None).to_datetime64() + np.timedelta64(int(P["scan_offset_s"]), "s")
        self._grids(scan, hr)
        geo = geometry(t, self.clat, self.clon)
        if geo["sun_zen"] > P["max_sun_zen"]:
            return None
        LO, LA = np.meshgrid(self.lon, self.lat)
        mu = np.cos(np.radians(sun_pos(t, LA, LO)[0]))
        R = self._take(hr["B03"], self.i_hr)
        img = np.where(mu > 0.2, R / np.maximum(mu, 0.2), np.nan)
        if np.isnan(img).mean() > 0.5:
            return None
        b13f = self._take(scan.bt["B13"], self.i_ir)
        b13c = b13f[::4, ::4]
        p25 = ndi.percentile_filter(np.nan_to_num(b13c, nan=300.0), 25, size=11)
        p25 = np.repeat(np.repeat(p25, 4, 0), 4, 1)[:img.shape[0], :img.shape[1]]
        warm = b13f >= p25 + P["warm_hole_k"]
        found, _, _ = deck_turrets(np.nan_to_num(img, nan=0.0), geo, P, warm_hole=warm)
        shift = -np.tan(np.radians(geo["view_zen"])) * hvec(geo["view_azi"])
        rows = []
        for tt in found:
            fy = min(int(round(tt["y"] / self.pix)), img.shape[0] - 1)
            fx = min(int(round(tt["x"] / self.pix)), img.shape[1] - 1)
            tb = float(b13f[fy, fx])
            if not tb < P["b13_max_k"]:
                continue
            zt = max(0.0, (300.0 - tb) / 6.7)
            rows.append({"scan_time": scan.time, "lat": float(self.lat[fy] - zt * shift[1] / self.ky),
                         "lon": float(self.lon[fx] - zt * shift[0] / self.kx), "h_km": float(tt["h"]), "b13": tb,
                         "n_px": int(tt["n_px"]), "tall": bool(tt["h"] >= P["h_flag_km"])})
        return pd.DataFrame(rows) if rows else None

    def point_flags(self, T: pd.DataFrame | None, keys, pt_lat, pt_lon) -> pd.DataFrame:
        """ยอดสูงสุดภายในรัศมี radius_km รอบจุด (บนพื้น) และธง (≥ h_flag_km)"""
        pt_lat, pt_lon = np.asarray(pt_lat, float), np.asarray(pt_lon, float)
        h = np.zeros(len(pt_lat))
        if T is not None and len(T):
            kx = 111.32 * np.cos(np.radians(float(np.mean(pt_lat))))
            tree = cKDTree(np.c_[T.lon.to_numpy() * kx, T.lat.to_numpy() * 110.57])
            hv = T.h_km.to_numpy()
            for i, hits in enumerate(tree.query_ball_point(np.c_[pt_lon * kx, pt_lat * 110.57], r=self.P["radius_km"])):
                if hits:
                    h[i] = float(hv[hits].max())
        return pd.DataFrame({"point": np.asarray(keys), "turret_h_km": h, "turret_flag": h >= self.P["h_flag_km"]})
