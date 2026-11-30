"""
ระดับความแรงฝนเทียบเท่าเรดาร์ 24 / 33 / 41 dBZ จากภาพอินฟราเรด Himawari และการเตือนตามระดับล่วงหน้า 10–120 นาที

ตัวแปร 5 ตัวต่อพิกเซล (ภาพนี้และภาพก่อนหน้า 10 นาที):
  b13    อุณหภูมิสว่าง 10.4 µm (ยอดเมฆสูง = เย็น)
  btd    B13 − B15 (split window: เมฆหนาทึบมีค่าใกล้ 0, เมฆบางหรือขอบเมฆมีค่าบวก)
  wv     B08 − B13 (ยอดเมฆที่ขึ้นถึงระดับไอน้ำชั้นบนมีค่าใกล้ 0 หรือบวก)
  min3   ค่าต่ำสุดของ B13 ในกรอบ 3 × 3 พิกเซล (แกนเย็นที่อยู่ติดกัน)
  d10    B13 − B13 ของภาพก่อน 10 นาที (ค่าลบ = ยอดเมฆกำลังเย็นลง)
แต่ละระดับเป็น logistic regression หนึ่งชุด เกณฑ์ตัดตั้งให้สัดส่วนพิกเซลที่ทาย = สัดส่วนฝนจริงในชุดปรับเทียบ (bias = 1)
ระดับซ้อนกัน: พิกเซลที่เป็นระดับสูงต้องผ่านระดับที่ต่ำกว่าด้วย

ปรับเทียบด้วยเรดาร์บนดาวเทียม GPM DPR อย่างเดียว (อัตราฝนใกล้ผิว): แปลงระดับ dBZ เป็นอัตราฝนด้วย Z = 200 R^1.6
  24 / 33 / 41 dBZ = 1.15 / 4.21 / 13.3 mm/h; ตอนรันจริงใช้ภาพ Himawari อย่างเดียว
ตำแหน่งบนพื้น: แก้ parallax รายพิกเซล โดยใช้ B13 ของพิกเซลนั้นเป็นอุณหภูมิยอดเมฆ (geometry.parallax_correct)
การเตือนล่วงหน้า: เลื่อนแผนที่ระดับบนพื้นไปตามการเคลื่อนที่ของยอดเมฆ (DIS optical flow ของ B13 ระหว่างภาพ 10 นาที,
  ปรับเรียบ Gaussian σ = 5 พิกเซล) ทีละ 10 นาที; จุดถือว่าถึงระดับเมื่อมีพิกเซลระดับนั้นภายในรัศมี 5 km

ผลตรวจกับเรดาร์ตาคลี (ก.ย.–ต.ค. 2026; ค่าคงที่ปรับเทียบแยกตามกลุ่มวัน วันที่ตรวจไม่อยู่ในชุดปรับเทียบ):
  ฝนตอนนี้ CSI (ระยะคลาด 5 km) 0.31 / 0.20 / 0.12 — สูงกว่า B13 อย่างเดียว, IMERG Early และ PDIR-Now ทุกระดับ
  ล่วงหน้า 60 นาที CSI 0.15 / 0.10 / 0.07 — สูงกว่า IMERG Early ที่เลื่อนด้วยการเคลื่อนที่เดียวกันทุกระดับ;
  การเลื่อน echo ของเรดาร์ภาคพื้นยังดีกว่าราว 2 เท่า จึงเหมาะกับพื้นที่ที่ไม่มีเรดาร์
  ข้อจำกัด: พื้นที่ที่ทายมากกว่าพื้นที่ฝนจริง 1.5–2.2 เท่า; ระดับ 41 dBZ ยังอ่อน
ค่าคงที่ในไฟล์ constants/levels_<ภูมิภาค>.json ฟิตจากรอยวัด DPR ทั้งหมดของช่วงปรับเทียบ (ดูหัวข้อ calibration ในไฟล์)
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import binary_closing, binary_dilation, gaussian_filter, label, map_coordinates, minimum_filter
from scipy.special import expit

from .geometry import GroundIndex, parallax_correct
from .rainmap import grid_spacing_km

CONSTANTS = Path(__file__).resolve().parent / "constants"


def load_constants(name_or_path: str | Path) -> dict:
    p = Path(name_or_path)
    if not p.suffix:
        p = CONSTANTS / f"levels_{name_or_path}.json"
    return json.loads(p.read_text(encoding="utf-8"))


def level_fields(b13, b15, b08, b13_prev) -> dict:
    """ตัวแปร 5 ตัวของแต่ละพิกเซล (อุณหภูมิจริง K)"""
    with np.errstate(invalid="ignore"):
        return {"b13": b13, "btd": b13 - b15, "wv": b08 - b13,
                "min3": minimum_filter(np.where(np.isfinite(b13), b13, 400.0), 3), "d10": b13 - b13_prev}


def b13_flow(prev, now, sigma_px: float):
    """การเคลื่อนที่ของยอดเมฆจากภาพก่อน 10 นาทีถึงภาพนี้ (พิกเซลต่อ 10 นาที) — DIS optical flow ของ B13"""
    import cv2
    s = lambda b: (np.clip((300.0 - np.nan_to_num(b, nan=300.0)) / 100.0, 0, 1) * 255).astype(np.uint8)  # noqa: E731
    f = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(s(prev), s(now), None)
    return gaussian_filter(f[..., 0].astype(float), sigma_px), gaussian_filter(f[..., 1].astype(float), sigma_px)


class ReflectivityLevels:
    """ส่งภาพตามลำดับเวลาเข้า update() แล้วอ่านแผนที่ระดับบนพื้น (product) หรือการเตือนที่จุด (point_warnings)"""

    def __init__(self, params: dict):
        self.levels = [int(v) for v in params["levels_dbz"]]
        self.feats = list(params["features"])
        self.mu, self.sd = np.asarray(params["mu"], float), np.asarray(params["sd"], float)
        self.models = {lv: params["models"][str(lv)] for lv in self.levels}
        self.sigma = float(params.get("flow_sigma_px", 5.0))
        self.tol_km = float(params.get("tolerance_km", 5.0))
        self.leads = [int(v) for v in params.get("leads_min", range(10, 121, 10))]
        self.past: dict[datetime, np.ndarray] = {}
        self.last: dict | None = None
        self._index = self._key = None

    @classmethod
    def from_constants(cls, name_or_path) -> "ReflectivityLevels":
        return cls(load_constants(name_or_path))

    def reset(self) -> None:
        self.past, self.last = {}, None

    def _lag(self, t, minutes):
        for tp, v in self.past.items():
            if abs((t - tp).total_seconds() / 60 - minutes) <= 1:
                return v
        return None

    def _prob(self, F, lv):
        M = self.models[lv]
        Z = np.stack([(F[k] - self.mu[i]) / self.sd[i] for i, k in enumerate(self.feats)], axis=-1)
        with np.errstate(over="ignore", invalid="ignore"):
            return expit(Z @ np.asarray(M["coef"], float) + float(M["intercept"]))

    def _ground(self, mask, b13, lat, lon, saz):
        """มาสก์บนตำแหน่งที่ดาวเทียมเห็น → มาสก์บนพื้น (แก้ parallax รายพิกเซล แล้วปิดรูขนาด 1 พิกเซล)"""
        G = np.zeros(mask.shape, bool)
        if not mask.any():
            return G
        la, lo, _ = parallax_correct(lat[mask], lon[mask], b13[mask], saz[mask])
        _, k = self._index.tree.query(self._index.xy(la, lo))
        G.flat[self._index.idx[k]] = True
        return binary_closing(G, np.ones((3, 3), bool)) | G

    def update(self, scan) -> dict | None:
        """คำนวณแผนที่ระดับของภาพนี้ (ต้องมีภาพก่อน 10 นาที มิฉะนั้นคืน None)"""
        t = scan.time
        b13 = scan.bt["B13"].astype(float)
        prev = self._lag(t, 10)
        self.past[t] = b13
        self.past = {k: v for k, v in self.past.items() if t - k <= timedelta(minutes=30)}
        nan = np.full(b13.shape, np.nan)
        if prev is None or "B15" not in scan.bt or "B08" not in scan.bt or scan.sat_zenith is None:
            self.last = None
            return None
        key = (scan.lat.shape, float(scan.lat.flat[0]), float(scan.lon.flat[0]))
        if key != self._key:
            self._index, self._key = GroundIndex(scan.lat, scan.lon), key
            dy, dx = grid_spacing_km(scan.lat, scan.lon)
            ry, rx = int(np.ceil(self.tol_km / dy)), int(np.ceil(self.tol_km / dx))
            yy, xx = np.mgrid[-ry:ry + 1, -rx:rx + 1]
            self._disc = (yy * dy) ** 2 + (xx * dx) ** 2 <= self.tol_km ** 2
        F = level_fields(b13, scan.bt.get("B15", nan).astype(float), scan.bt.get("B08", nan).astype(float), prev)
        code, keep = np.zeros(b13.shape, np.uint8), None
        ground = {}
        for j, lv in enumerate(self.levels, 1):
            m = np.nan_to_num(self._prob(F, lv)) >= float(self.models[lv]["pstar"])
            keep = m if keep is None else keep & m
            ground[lv] = self._ground(keep, b13, scan.lat, scan.lon, scan.sat_zenith)
            code[ground[lv]] = j
        u, v = b13_flow(prev, b13, self.sigma)
        self.last = {"time": t, "code": code, "ground": ground, "U": u, "V": v, "lat": scan.lat, "lon": scan.lon}
        return self.last

    def areas(self, min_px: int = 2) -> list[dict]:
        """บริเวณของแต่ละระดับบนพื้น → GeoJSON Feature"""
        from ..output import footprint_polygon
        M = self.last
        if M is None:
            return []
        t = pd.Timestamp(M["time"])
        t = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
        feats = []
        for lv in self.levels:
            lab, n = label(M["ground"][lv], np.ones((3, 3)))
            for k in range(1, n + 1):
                rows, cols = np.nonzero(lab == k)
                if len(rows) < min_px:
                    continue
                ring = footprint_polygon(rows, cols, M["lat"], M["lon"])
                if ring:
                    feats.append({"type": "Feature", "id": f"dbz{lv}_{t:%Y%m%dT%H%MZ}_{len(feats) + 1:03d}",
                                  "geometry": {"type": "Polygon", "coordinates": [ring]},
                                  "properties": {"scan_time": t.strftime("%Y-%m-%dT%H:%M:%SZ"), "level_dbz": lv,
                                                 "n_pixels": int(len(rows))}})
        return feats

    def product(self) -> dict | None:
        M = self.last
        if M is None:
            return None
        return {"time": M["time"], "code": M["code"], "levels_dbz": self.levels, "lat": M["lat"], "lon": M["lon"],
                "areas": self.areas()}

    def point_warnings(self, keys, pt_lat, pt_lon) -> pd.DataFrame | None:
        """ระดับตอนนี้ และเวลาแรก (นาที) ที่แต่ละระดับจะถึงจุด ภายใน 10–120 นาที (NaN = ไม่ถึง)"""
        M = self.last
        if M is None:
            return None
        pt_lat, pt_lon = np.asarray(pt_lat, float), np.asarray(pt_lon, float)
        _, k = self._index.tree.query(self._index.xy(pt_lat, pt_lon))
        r0, c0 = np.unravel_index(self._index.idx[k], M["code"].shape)
        dy, dx = np.nonzero(self._disc)
        dy, dx = dy - self._disc.shape[0] // 2, dx - self._disc.shape[1] // 2
        ny, nx = M["code"].shape
        rr = np.clip(r0[:, None] + dy[None], 0, ny - 1)
        cc = np.clip(c0[:, None] + dx[None], 0, nx - 1)
        u, v = M["U"][rr, cc], M["V"][rr, cc]
        out = {"point": np.asarray(keys), "lat": pt_lat, "lon": pt_lon}
        now = np.zeros(len(pt_lat), int)
        for lv in self.levels:
            G = M["ground"][lv]
            hit_now = G[rr, cc].any(1)
            now = np.where(hit_now, lv, now)
            first = np.full(len(pt_lat), np.nan)
            src = G.astype(np.float32)
            for L in self.leads:
                n = L / 10.0
                val = map_coordinates(src, [(rr - n * v).ravel(), (cc - n * u).ravel()], order=1, mode="constant", cval=0.0)
                hit = (val.reshape(rr.shape) >= 0.5).any(1)
                first = np.where(np.isnan(first) & hit, float(L), first)
            out[f"first_{lv}dbz_min"] = first
            out[f"warn_{lv}dbz_60"] = hit_now | (first <= 60)
        out["level_now_dbz"] = now
        return pd.DataFrame(out)
