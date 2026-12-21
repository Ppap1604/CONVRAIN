"""
อนาคตของเมฆพาความร้อนที่ติดตาม (ใช้ภาพ Himawari อย่างเดียว ทั้งตอนปรับเทียบและตอนรันจริง)

  remaining_life_min   เมฆก้อนนี้จะอยู่อีกกี่นาทีก่อนสลาย
  growth_factor        พื้นที่รอยเมฆสูงสุดในอนาคต / พื้นที่ตอนนี้
  cooling_to_come_k    T_p5 ของรอยเมฆจะเย็นลงอีกกี่ K (ยอดเมฆจะสูงขึ้นอีกเท่าใด)

ตัวแปรสถานะ (ภาพเดียว): อายุนับจาก t0, ln พื้นที่รอย, T_p5 / T_min / T_p50 ของรอย, B13 − B15 ของแกน, ln(1 + พื้นที่แกน),
  สัดส่วนแกนต่อรอย, เวลาท้องถิ่นตามดวงอาทิตย์
ตัวแปรอัตรา (หลายภาพ): ผลต่างของตัวแปรสถานะเทียบ 10 / 20 / 30 นาทีก่อน และความเร่ง, ความเร็วการเคลื่อนที่,
  อัตราส่วนทางฟิสิกส์ (การเย็นลงต่อการขยายตัว e เท่า, การโตของแกนเทียบรอย, เวลาที่ยอดเมฆจะถึงระดับยอดพุ่ง,
  เวลาขยายตัว e เท่า) และอัตราเย็นลงของแกนจาก Kalman filter ของตัวติดตาม
แต่ละเป้าหมายเป็นโมเดลบวกแบบตัวแปรเดียว: ค่าทาย = baseline + Σ ตาราง 1 มิติของแต่ละตัวแปร (อ่านเส้นโค้งได้ทุกตัว)
เป้าหมายมาจากอนาคตของเมฆก้อนเดียวกันในภาพดาวเทียม จึงไม่ใช้ข้อมูลภาคพื้นในการปรับเทียบ

การแตกตัว: track ลูกรับประวัติของพ่อแม่เมื่อรับนาฬิกา t0 มาด้วย (กติกาเดียวกับ lineage.py)
หน่วยอุณหภูมิ: ค่าคงที่ของไทยปรับเทียบในหน่วยที่เลื่อน +10 K (temperature_offset_k ในไฟล์ค่าคงที่)

ผลตรวจบนข้อมูลที่ไม่เคยใช้ปรับเทียบ (skill เทียบค่าเฉลี่ย; ตัวแปรสถานะอย่างเดียว → สถานะ + อัตรา):
  ไทย ต.ค.–พ.ย. 2026: ชีวิตที่เหลือ 0.321 → 0.347, การขยายตัว 0.099 → 0.130, การเย็นลง 0.059 → 0.083
  ญี่ปุ่น สามชุดอิสระ (2020–22, พ.ค.–มิ.ย. และ ต.ค., 2026): ดีขึ้นทุกเป้าหมายทุกชุด
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .geometry import parallax_correct
from .rainmap import AdditiveModel, grid_spacing_km

CONSTANTS = Path(__file__).resolve().parent / "constants"
Q = ("lnA", "T_p5", "T_min", "T_p50", "btd_core", "lncore", "core_frac")
LAGS = (10, 20, 30)


def load_constants(name_or_path: str | Path) -> dict:
    p = Path(name_or_path)
    if not p.suffix:
        p = CONSTANTS / f"cloudlife_{name_or_path}.json"
    return json.loads(p.read_text(encoding="utf-8"))


def _km(lat1, lon1, lat0, lon0):
    dy = (lat1 - lat0) * 111.2
    dx = (lon1 - lon0) * 111.2 * np.cos(np.radians(lat1))
    return float(np.hypot(dx, dy))


def rate_features(now: dict, hist: list, ot_k: float) -> dict:
    """ตัวแปรอัตราของภาพนี้จากประวัติ [(เวลา, สถิติ), ...] — ภาพที่หายไปให้ค่า NaN"""
    def at(L):
        for tp, s in hist:
            if abs((now["t"] - tp).total_seconds() / 60 - L) <= 1:
                return s
        return None
    lag = {L: at(L) for L in LAGS}
    g = lambda L, q: lag[L][q] if lag[L] is not None else np.nan  # noqa: E731
    R = {}
    for q in Q:
        for L in LAGS:
            R[f"d{L}_{q}"] = now[q] - g(L, q)
        R[f"acc_{q}"] = R[f"d10_{q}"] - (g(10, q) - g(20, q))
    for L in (10, 30):
        R[f"speed{L}_kmmin"] = _km(now["lat_s"], now["lon_s"], lag[L]["lat_s"], lag[L]["lon_s"]) / L \
            if lag[L] is not None else np.nan
    dl = R["d10_lnA"]
    with np.errstate(all="ignore"):
        R["rt_ratio_K_per_efold"] = float(np.clip(R["d10_T_p5"] / (0.02 * np.sign(dl + 1e-12) if abs(dl) < 0.02 else dl), -50, 50)) \
            if np.isfinite(dl) else np.nan
        R["rt_ratio_core_vs_fp"] = R["d10_lncore"] - dl
        R["rt_ratio_tau_OT_min"] = float(np.clip((now["T_min"] - ot_k) / max(-R["d10_T_min"] / 10, 0.05), -600, 600)) \
            if np.isfinite(R["d10_T_min"]) else np.nan
        R["rt_ratio_efold_min"] = float(np.clip(10 / (0.01 * np.sign(dl + 1e-12) if abs(dl) < 0.01 else dl), -600, 600)) \
            if np.isfinite(dl) else np.nan
    R["rt_cooling_rate_kf"] = now["cooling_rate_kf"]
    return R


class CloudLife:
    """เรียก update(tracks, scan, lineage_book) ทุก scan หลัง LineageBook.update → ตาราง 1 แถวต่อ track"""

    def __init__(self, params: dict, tc: dict):
        self.tc = tc
        self.offset = float(params.get("temperature_offset_k", 0.0))
        self.ot_k = float(params.get("ot_k", 215.0))
        self.cols = list(params["S"]) + list(params["R"])
        self.models = {k: AdditiveModel(v) for k, v in params["targets"].items()}
        self.book: dict[str, list] = {}

    @classmethod
    def from_constants(cls, name_or_path, tc: dict) -> "CloudLife":
        return cls(load_constants(name_or_path), tc)

    def reset(self) -> None:
        self.book = {}

    def _stats(self, tr, scan, area_px):
        tc = self.tc
        b13 = scan.bt["B13"]
        r, c = tr.obj.rows, tr.obj.cols
        tb = b13[r, c].astype(float)
        foot = tb < tc["footprint_k"]
        if not foot.any():
            return None
        r, c, tb = r[foot], c[foot], tb[foot]
        core = tb < tc["core_k"]
        lat_px, lon_px = scan.lat[r, c].astype(float), scan.lon[r, c].astype(float)
        T_p5 = float(np.percentile(tb, 5))
        saz = float(scan.sat_zenith[int(round(r.mean())), int(round(c.mean()))]) if scan.sat_zenith is not None else 0.0
        lat_s, lon_s, _ = parallax_correct(float(lat_px.mean()), float(lon_px.mean()), T_p5, saz)
        area = float(np.sum(area_px[r, c]))
        core_area = area * core.sum() / len(tb) if core.any() else np.nan
        b15 = scan.bt.get("B15")
        btd = tb - b15[r, c].astype(float) if b15 is not None else np.full(len(tb), np.nan)
        with np.errstate(all="ignore"):
            btd_core = float(np.nanmean(btd[core] if core.any() else btd))
        ca = 0.0 if not np.isfinite(core_area) else core_area
        return {"t": scan.time, "lnA": float(np.log(max(area, 1.0))), "T_p5": T_p5 + self.offset,
                "T_min": float(tb.min()) + self.offset, "T_p50": float(np.percentile(tb, 50)) + self.offset,
                "btd_core": btd_core, "lncore": float(np.log1p(ca)), "core_frac": ca / max(area, 1.0),
                "area_km2": area, "lat_s": float(lat_s), "lon_s": float(lon_s), "lon_c": float(lon_px.mean()),
                "cooling_rate_kf": float(tr.kf_bt.rate)}

    def update(self, tracks, scan, lineage_book: dict) -> pd.DataFrame | None:
        area_px = scan.pixel_area_km2
        if area_px is None:
            dy, dx = grid_spacing_km(scan.lat, scan.lon)
            area_px = np.full(scan.lat.shape, dy * dx)
        rows, X = [], []
        for tr in sorted(tracks, key=lambda x: x.track_id not in self.book):
            lb = lineage_book.get(tr.track_id)
            hist = self.book.get(tr.track_id)
            if hist is None:
                hist = []
                # ลูกที่แตกตัวและรับ t0 จากพ่อแม่ → รับประวัติของพ่อแม่ด้วย
                if lb is not None and tr.parent_id in self.book and lb.t0 is not None and lb.t0 < lb.first_time:
                    hist = list(self.book[tr.parent_id])
                self.book[tr.track_id] = hist
            s = self._stats(tr, scan, area_px)
            if s is None:
                continue
            t = scan.time
            age = (t - lb.t0).total_seconds() / 60.0 if lb is not None and lb.t0 is not None else np.nan
            hour = (t.hour + t.minute / 60 + s["lon_c"] / 15) % 24
            S = {"age": age, "local_hour": hour, **{q: s[q] for q in Q}}
            F = {**S, **rate_features(s, hist, self.ot_k)}
            hist.append((t, s))
            del hist[:-4]
            X.append([F[c] for c in self.cols])
            rows.append({"object_id": tr.track_id, "lat": s["lat_s"], "lon": s["lon_s"], "area_km2": s["area_km2"],
                         "T_p5": s["T_p5"] - self.offset, "age_min": age})
        seen = {tr.track_id for tr in tracks}
        self.book = {k: v for k, v in self.book.items()
                     if k in seen or (v and (scan.time - v[-1][0]).total_seconds() <= 7200)}
        if not rows:
            return None
        X = np.asarray(X, np.float32).astype(float)
        P = {k: m.raw(X) for k, m in self.models.items()}
        out = pd.DataFrame(rows)
        out.insert(0, "scan_time", scan.time)
        out["remaining_life_min"] = np.maximum(np.exp(P["remaining_life"]) - 10.0, 0.0)
        out["growth_factor"] = np.exp(P["growth"])
        out["area_max_km2"] = out.area_km2 * out.growth_factor
        out["cooling_to_come_k"] = P["deepening"]
        return out
