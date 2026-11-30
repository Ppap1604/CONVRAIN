"""
ผลิตภัณฑ์รายจุดเพิ่มเติม (ใช้ตัวแปรรายจุดชุดเดียวกับ outlook.py แล้วเติมตัวแปรใหม่)

1. ปริมาณฝนรวม 60 นาทีข้างหน้าที่จุด แบ่งขั้น ≥ 1 / ≥ 5 / ≥ 10 mm  (RainAmount)
   - logistic หนึ่งชุดต่อขั้น: ตัวแปรของคำเตือนระดับ 60 นาที + จุดนี้มีฝนอยู่หรือไม่ + อัตราการเปลี่ยนของตัวแปรหลัก
     (ผลต่างเทียบ 10 / 30 นาทีก่อน ของฝนรอบจุด, B13 ต่ำสุด ~10 km, B16 − B13, ความหนาเมฆ, สัดส่วนเมฆเย็น ~25 km, B13 เหนือจุด
     และความเร่งของการเย็นลงของยอดเมฆรอบจุด)
   - เกณฑ์ตัดของแต่ละขั้นเลือกให้ CSI สูงสุดบนชุดปรับเทียบ
   - ปรับเทียบด้วยเรดาร์ภาคพื้นของไทย (Marshall–Palmer, ≥ 10.4 dBZ) 35 วัน ก.ย.–ต.ค. 2026; ตอนรันจริงใช้ภาพดาวเทียมอย่างเดียว
   - ผลตรวจบนวันที่ไม่เคยใช้ปรับเทียบ (ต.ค.–พ.ย. 2026): ≥ 1 mm CSI 0.098 เทียบตัวประมาณแบบ Auto-Estimator 0.074 และ GPI 0.039;
     ≥ 5 mm 0.026 เทียบ 0.008; ขั้น ≥ 10 mm มีตัวอย่างน้อยเกินกว่าจะสรุป
2. ตัวแปรเพิ่มของข้อความ "ฝนจะหยุด" (StopExtra) — ใช้กับค่าคงที่ outlook_<ภูมิภาค>_v2.json
   - n9_*         ตัวแปรช่องเพิ่ม 9 ตัวของแผนที่ฝน (rainmap.n9_fields) ที่พิกเซลเหนือจุด
   - b03_*        ค่าสะท้อน 0.64 µm ความละเอียด 0.5 km ต่อพิกเซล 2 km (เฉลี่ย / ส่วนเบี่ยงเบน / ค่าสูงสุดในกรอบ ~10 km หลังหาร cos θ0)
                  และการเปลี่ยนของค่าเฉลี่ยใน 30 นาที — กลางคืนให้ค่า 0 (กติกาเดียวกับตอนปรับเทียบ)
   - thin10/25    การเปลี่ยนใน 20 นาทีของ B13 − B15 เฉลี่ยในกรอบ ~10 / 25 km (เมฆบางลง = ค่าบวก)
   ผลบนวันพัฒนา (ตรวจแยกกลุ่มวัน): IBS ของฝนหยุดลดลง 1.5% (ไทย) และ 0.5% (ญี่ปุ่น), ข้อความความมั่นใจ ≥ 70% ถูก 80% (ไทย)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import maximum_filter, uniform_filter

from .outlook import LR, add_hinges
from .rainmap import COS_MIN, cos_zenith, n9_fields

CONSTANTS = Path(__file__).resolve().parent / "constants"
RATE_BASE = ("rain_near", "rain_near25", "coldest_10", "b16max5", "thickest_10", "cold_frac_25", "st_b13")
N9F = ("n9_B01-B06", "n9_B03/B06", "n9_B01-B03", "n9_B01-B02", "n9_B02-B06", "n9_B13/B16", "n9_B11/B16", "n9_B15/B16",
       "n9_B07/B12")
B03F = ("b03_mean5", "b03_std5", "b03_bmax5", "b03_dmean30")


def _lag(hist: dict, t, minutes):
    for tp, v in hist.items():
        if abs((t - tp).total_seconds() / 60 - minutes) <= 1:
            return v
    return None


def _prune(hist: dict, t, keep_min: float = 40.0) -> dict:
    return {k: v for k, v in hist.items() if (t - k).total_seconds() / 60 <= keep_min}


class RainAmount:
    """ความน่าจะเป็นที่ฝนรวม 60 นาทีข้างหน้าที่จุดถึงแต่ละขั้น — เรียก predict(D, raining, t) ทุกภาพตามลำดับเวลา"""

    def __init__(self, P: dict):
        self.tiers = {float(k): (LR(v["model"]), float(v["thr"])) for k, v in P["tiers"].items()}
        self.hist: dict = {}

    @classmethod
    def load(cls, name_or_path) -> "RainAmount":
        p = Path(name_or_path)
        if not p.suffix:
            p = CONSTANTS / f"rainamount_{name_or_path}.json"
        return cls(json.loads(p.read_text(encoding="utf-8")))

    def reset(self) -> None:
        self.hist = {}

    def predict(self, D: pd.DataFrame, raining, t) -> pd.DataFrame:
        D = D.copy()
        if "rain_near_h0.1" not in D:
            add_hinges(D)
        D["raining"] = np.asarray(raining, float)
        now = {v: D[v].to_numpy(float) for v in RATE_BASE if v in D}
        lag = {L: _lag(self.hist, t, L) for L in (10, 20, 30)}
        nan = np.full(len(D), np.nan)
        for v in RATE_BASE:
            for L in (10, 30):
                D[f"{v}_d{L}"] = now[v] - lag[L][v] if (lag[L] is not None and v in now) else nan
        c, l10, l20 = now.get("coldest_10", nan), lag[10], lag[20]
        D["coldest_10_acc"] = c - 2 * l10["coldest_10"] + l20["coldest_10"] if (l10 is not None and l20 is not None) else nan
        self.hist[t] = now
        self.hist = _prune(self.hist, t)
        out = {}
        for k, (m, thr) in self.tiers.items():
            p = m.prob(D)
            out[f"p_ge{k:g}mm_60"] = p
            out[f"ge{k:g}mm_60"] = p >= thr
        return pd.DataFrame(out, index=D.index)


def _nmean(a, size=5):
    v = np.isfinite(a)
    s = uniform_filter(np.where(v, a, 0.0), size)
    n = uniform_filter(v.astype(float), size)
    return np.where(n >= 0.5, s / np.maximum(n, 1e-9), np.nan)


def _nmax(a, size=5):
    m = maximum_filter(np.where(np.isfinite(a), a, -np.inf), size)
    return np.where(np.isfinite(m), m, np.nan)


def _boxmean(a, size):
    with np.errstate(all="ignore"):
        fin = np.isfinite(a)
        w = uniform_filter(fin.astype(float), size)
        m = uniform_filter(np.where(fin, a, 0.0), size) / np.maximum(w, 1e-6)
        return np.where(w > 0.3, m, np.nan)


def b03_blocks(scan):
    """ค่าเฉลี่ยและส่วนเบี่ยงเบนของ B03 0.5 km ในแต่ละพิกเซล 2 km (บล็อก 4 × 4) — ไม่มีภาพละเอียด = None"""
    hr = (getattr(scan, "refl_hr", None) or {}).get("B03")
    if hr is None:
        return None
    ny, nx = scan.shape
    if hr.shape[0] < 4 * ny or hr.shape[1] < 4 * nx:
        return None
    b = hr[:4 * ny, :4 * nx].astype(float).reshape(ny, 4, nx, 4)
    with np.errstate(all="ignore"):
        return np.nanmean(b, axis=(1, 3)), np.nanstd(b, axis=(1, 3))


class StopExtra:
    """ตัวแปรเพิ่มของฝนหยุดที่พิกเซลเหนือจุด (r, c ของ PointFeatures)"""

    def __init__(self):
        self.box: dict = {}
        self.b03: dict = {}

    def reset(self) -> None:
        self.box, self.b03 = {}, {}

    def features(self, scan, r, c, daylit) -> pd.DataFrame:
        t = scan.time
        n = len(r)
        refl = getattr(scan, "refl", {}) or {}
        cz = cos_zenith(t, scan.lat, scan.lon)
        F9 = n9_fields(scan.bt, refl, cz)
        out = {f: np.asarray(F9[f][r, c], float) for f in N9F}
        btd = scan.bt["B13"].astype(float) - scan.bt["B15"].astype(float) if "B15" in scan.bt else np.full(scan.shape, np.nan)
        now = (_boxmean(btd, 11)[r, c], _boxmean(btd, 25)[r, c])
        old = _lag(self.box, t, 20)
        out["thin10"] = now[0] - old[0] if old is not None else np.full(n, np.nan)
        out["thin25"] = now[1] - old[1] if old is not None else np.full(n, np.nan)
        self.box[t] = now
        self.box = _prune(self.box, t)
        blk = b03_blocks(scan)
        if blk is not None:
            ok = cz >= COS_MIN
            czc = np.maximum(cz, 0.05)
            m = _nmean(np.where(ok, blk[0] / czc, np.nan))
            s = _nmean(np.where(ok, blk[1] / czc, np.nan))
            b = _nmax(np.where(ok, blk[0] / czc, np.nan))
            okc = ok[r, c]
            mv = np.where(okc, m[r, c], np.nan)
            out["b03_mean5"], out["b03_std5"], out["b03_bmax5"] = mv, np.where(okc, s[r, c], np.nan), np.where(okc, b[r, c], np.nan)
            o30 = _lag(self.b03, t, 30)
            out["b03_dmean30"] = mv - o30 if o30 is not None else np.full(n, np.nan)
            self.b03[t] = mv
            self.b03 = _prune(self.b03, t)
        else:
            for f in B03F:
                out[f] = np.full(n, np.nan)
        night = np.asarray(daylit, float) < 0.5
        for f in B03F:
            out[f] = np.where(night, 0.0, out[f])
        return pd.DataFrame(out)
