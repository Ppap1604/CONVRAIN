"""
อุณหภูมิยอดเมฆที่แก้ผลของพิกเซลย่อย (เมฆเล็กกว่าพิกเซล IR 2 km) ด้วยภาพแสง B03 0.5 km ตอนกลางวัน

พิกเซล IR หนึ่งพิกเซล = พิกเซลย่อย B03 4 × 4; ถ้าเมฆคลุมบางส่วน ค่ารังสี IR ที่วัดได้เป็นผลรวมของเมฆกับพื้นที่ใสรอบ ๆ
  L_obs = F · B(T_cld) + (1 − F) · B(T_clr)   →   T_cld = B⁻¹((L_obs − (1 − F) B(T_clr)) / F)
  F      = ความทึบต่อ IR ที่มีผลจริง = Σ a_j H_j  (H_j = ค่าเฉลี่ยของ 16 พิกเซลย่อยของฟังก์ชันลาดชันที่ j
           ของค่าสะท้อนส่วนเกิน ρ − ρ_clr; a_j ≥ 0 จึงเป็นเส้นโค้งไม่ลดลงของความหนาเชิงแสง)
  ρ_clr  = มัธยฐานของพิกเซลย่อยที่ใส (ρ < 0.12) ในรัศมี 25 km
  T_clr  = มัธยฐาน B13 ของพิกเซล IR ที่ใสในรัศมี 3 พิกเซล (ไม่มี → 5 พิกเซล → เปอร์เซ็นไทล์ 90 ในรัศมี 25 km) + δ
  B      = ฟังก์ชันพลังค์ที่ 10.405 µm (B13)
ใช้กับพิกเซลที่สัดส่วนพิกเซลย่อยสว่าง (ρ ≥ 0.35) อยู่ระหว่าง 0.25 ถึง < 1 และมีพิกเซลใส ≥ 20 พิกเซลในรัศมี 25 km; นอกนั้น = B13 เดิม
ปรับเทียบ a_j และ δ กับอุณหภูมิยอดเมฆจากดาวเทียมวงโคจรต่ำ (Landsat TIRS 100 m) ที่จับคู่กับภาพ Himawari จริง 40 ฉาก
ผลตรวจกับ VIIRS ที่ไม่เคยใช้ปรับเทียบ: MAE ไทย 3.40 → 2.31 K, ญี่ปุ่น 4.31 → 2.90 K (เทียบ B13 เดิม)
เป็นผลิตภัณฑ์เสริมสำหรับอธิบายสถานะยอดเมฆ ไม่ได้ป้อนเข้าโมเดลอื่น
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.ndimage import convolve

from .rainmap import cos_zenith, grid_spacing_km

CONSTANTS = Path(__file__).resolve().parent / "constants"
C1, C2 = 1.191042e8, 1.4387752e4


def planck(T, lam):
    return C1 / lam ** 5 / (np.exp(C2 / (lam * T)) - 1.0)


def planck_inv(L, lam):
    with np.errstate(invalid="ignore", divide="ignore"):
        return C2 / (lam * np.log(1.0 + C1 / (lam ** 5 * L)))


class SubpixelCloudTop:
    def __init__(self, P: dict):
        self.P = P
        self.a = np.asarray(P["a"], float)
        self.kn = np.asarray(P["knots"], float)

    @classmethod
    def load(cls, name_or_path="subpixel") -> "SubpixelCloudTop":
        p = Path(name_or_path)
        if not p.suffix:
            p = CONSTANTS / f"{name_or_path}.json"
        return cls(json.loads(p.read_text(encoding="utf-8")))

    def update(self, scan) -> dict | None:
        hr = getattr(scan, "refl_hr", None) or {}
        if "B03" not in hr or "lat" not in hr:
            return None
        P, lam = self.P, float(self.P["lam_um"])
        ny, nx = scan.shape
        if hr["B03"].shape[0] < 4 * ny or hr["B03"].shape[1] < 4 * nx:
            return None
        mu = cos_zenith(scan.time, hr["lat"][:4 * ny, :4 * nx], hr["lon"][:4 * ny, :4 * nx])
        if not (mu > 0.2).any():
            return None
        rsub = np.where(mu > 0.2, hr["B03"][:4 * ny, :4 * nx] / np.maximum(mu, 0.2), np.nan).astype(float)
        tb = scan.bt["B13"].astype(float)
        blk = rsub.reshape(ny, 4, nx, 4)
        with np.errstate(invalid="ignore"):
            fest = (blk >= P["bright_rho"]).mean(axis=(1, 3))
            rbox = np.nanmean(blk, axis=(1, 3))
        vbox = np.isfinite(tb) & np.all(np.isfinite(blk), axis=(1, 3))
        clear = vbox & (fest == 0) & (rbox < P["clear_rho"])
        dy, dx = grid_spacing_km(scan.lat, scan.lon)
        rd = P["clear_radius_km"] / np.sqrt(dy * dx)
        m = int(np.ceil(rd))
        T = tb.copy()
        Fmap = np.full(tb.shape, np.nan)
        ok = vbox & (fest >= P["f_min"]) & (fest < 1)
        ok[:m], ok[-m:], ok[:, :m], ok[:, -m:] = False, False, False, False
        yy, xx = np.mgrid[-m:m + 1, -m:m + 1]
        disc = np.hypot(yy, xx) <= rd
        n_clear = convolve(clear.astype(float), disc.astype(float), mode="constant")
        ok &= n_clear >= P["min_clear"] - 0.5
        ci, cj = np.nonzero(ok)
        if not len(ci):
            return {"time": scan.time, "T_cloud": T.astype(np.float32), "F": Fmap.astype(np.float32)}
        # อุณหภูมิพื้นที่ใส: มัธยฐานในรัศมีเล็กก่อน ไม่มี → รัศมีถัดไป → เปอร์เซ็นไทล์ 90 ในรัศมี 25 km
        tcl = np.where(clear, tb, np.nan)
        pad = np.pad(tcl, m, constant_values=np.nan)
        win = sliding_window_view(pad, (2 * m + 1, 2 * m + 1))[ci, cj]
        dd = np.hypot(yy, xx)
        tc = np.full(len(ci), np.nan)
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            for Rr in P["tclr_radii_px"]:
                sel = (dd <= Rr + 1e-9).ravel()
                v = np.nanmedian(win.reshape(len(ci), -1)[:, sel], axis=1)
                tc = np.where(np.isnan(tc), v, tc)
            miss = np.isnan(tc)
            if miss.any():
                tc[miss] = np.nanpercentile(win.reshape(len(ci), -1)[miss][:, disc.ravel()], 90, axis=1)
        tc = tc + P["delta_k"]
        # ค่าสะท้อนพื้นที่ใสของพิกเซลย่อย: มัธยฐานของพิกเซลย่อยที่ ρ < clear_rho ในรัศมี 25 km
        ms = 4 * m
        rcl = np.where(rsub < P["clear_rho"], rsub, np.nan)
        rpad = np.pad(rcl, ms + 1, constant_values=np.nan)
        sy, sx = np.mgrid[0:2 * ms + 2, 0:2 * ms + 2]
        sdisc = (np.hypot(sy - (ms + 0.5), sx - (ms + 0.5)) <= rd * 4).ravel()
        rho_clr = np.full(len(ci), np.nan)
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            for s in range(0, len(ci), 400):
                a, b = ci[s:s + 400], cj[s:s + 400]
                W = np.stack([rpad[4 * i + 2:4 * i + 2 + 2 * ms + 2, 4 * j + 2:4 * j + 2 + 2 * ms + 2] for i, j in zip(a, b)])
                rho_clr[s:s + 400] = np.nanmedian(W.reshape(len(a), -1)[:, sdisc], axis=1)
        x = blk[ci, :, cj, :].reshape(len(ci), 16) - rho_clr[:, None]
        H = np.stack([np.nanmean(np.clip((x - self.kn[k - 1]) / (self.kn[k] - self.kn[k - 1]), 0, 1), axis=1)
                      for k in range(1, len(self.kn))], axis=1)
        F = H @ self.a
        Fmap[ci, cj] = F
        use = np.isfinite(F) & (F >= P["f_apply"]) & np.isfinite(tc)
        Fu = np.where(use, F, 1.0)
        num = (planck(tb[ci, cj], lam) - (1 - Fu) * planck(np.where(use, tc, 250.0), lam)) / Fu
        Tv = np.where(num > 0, planck_inv(np.where(num > 0, num, 1.0), lam), np.nan)
        good = use & np.isfinite(Tv) & (Tv > 150) & (Tv < 330)
        T[ci[good], cj[good]] = Tv[good]
        return {"time": scan.time, "T_cloud": T.astype(np.float32), "F": Fmap.astype(np.float32)}
