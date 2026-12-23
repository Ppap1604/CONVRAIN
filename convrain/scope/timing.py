"""
ขั้น 5 ของ pipeline: ฝนตอนนี้ + คำเตือน + เวลาฝนเริ่ม / หนักสุด / หยุด (ใช้ภาพ Himawari อย่างเดียว)

ทุก scan:
  1. แผนที่ฝนตอนนี้ (โหมดกลางวัน / กลางคืน)                          (rainmap.py)
  2. สายตระกูลเมฆ + นาฬิกา t0 จาก track ของขั้น 3                 (lineage.py)
  3. ค่าคอลัมน์อากาศเหนือจุด                                        (columns.py)
  4. นาฬิกา Weibull ของแต่ละเหตุการณ์ → ควอนไทล์เวลา q10 … q90 + P(ฝนเริ่มภายใน 30 / 60 นาที)   (clock.py)
  5. ผลิตภัณฑ์รายจุด: คำเตือน 3 ระดับ + "ฝนจะเริ่ม / หยุดราว HH:MM ความมั่นใจ Y%"     (outlook.py)
ผล 4 ส่วน:
  rainmap   แผนที่ฝนตอนนี้ (กริดทั้งภาพ + บริเวณฝนบนพื้น) — ไม่ต้องมีจุดหรือเมฆที่ติดตาม
  objects   รายวัตถุ ประเมินที่ศูนย์กลางแกน (d² = 0) → ช่อง onset / peak_eta / stop_eta ของ JSON ต่อ scan
  points    เวลาฝนของเมฆที่ติดตาม ที่จุดใน timing.points_file (จุดใต้แกนเมฆ d² < d2_max)
  outlook   คำเตือน + เวลาพร้อมความมั่นใจ ของ "ทุก" จุดใน timing.points_file
ไม่มีค่าใดมาจากอนาคต: ใช้เฉพาะ scan นี้และ scan ก่อนหน้า (ต้องส่ง scan ตามลำดับเวลา)
"""
from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import params
from .clock import QCOLS, from_dict
from .columns import FEATURES, ColumnSampler
from .geometry import ellipse_d2, local_xy
from .lineage import LineageBook
from .outlook import Outlook, PointFeatures
from .rainmap import RainMap
from .cloudlife import CloudLife
from .levels import ReflectivityLevels
from .objectrain import ObjectRain
from .pointplus import RainAmount, StopExtra
from .subpixel import SubpixelCloudTop
from .turret import TurretFinder

EVENTS = ("onset", "peak", "stop")
EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
RAIN_COLS = ["rain_now", "rain_near", "rain_arrival", "rain_departure", "arrival_min", "departure_min", "daylit"]


def to_min(t: datetime) -> float:
    t = t if t.tzinfo else t.replace(tzinfo=timezone.utc)
    return (t - EPOCH).total_seconds() / 60.0


def from_min(m) -> pd.DatetimeIndex:
    """นาทีนับจาก 1970-01-01 UTC → เวลา (ปัดเป็นวินาที)"""
    return pd.to_datetime(np.round(np.asarray(m, dtype=float) * 60.0), unit="s", utc=True)


def load_event_models(params_file: str | Path | None = None, region: str = params.DEFAULT_REGION) -> dict:
    P = params.load("timing", region) if params_file is None else \
        json.loads(Path(params_file).read_text(encoding="utf-8"))
    return {ev: from_dict(P[ev]) for ev in EVENTS}


def load_points(points_file: str | Path | None) -> pd.DataFrame | None:
    if not points_file:
        return None
    P = pd.read_csv(points_file)
    missing = {"key", "lat", "lon"} - set(P.columns)
    if missing:
        raise ValueError(f"{points_file}: ต้องมีคอลัมน์ key, lat, lon (ขาด {sorted(missing)})")
    return P[["key", "lat", "lon"]].reset_index(drop=True)


@dataclass
class TimingResult:
    objects: dict                       # track_id → {"onset": {...}, "peak": {...}, "stop": {...}, "t0", "age_min"}
    points: pd.DataFrame | None = None  # 1 แถวต่อจุดที่อยู่ใต้เมฆที่ติดตาม
    outlook: pd.DataFrame | None = None  # 1 แถวต่อจุดทุกจุด: คำเตือน + เวลาพร้อมความมั่นใจ
    rainmap: dict | None = None         # แผนที่ฝนตอนนี้ของภาพนี้: กริด p / raining / daylit + บริเวณฝนบนพื้น (GeoJSON)
    products: dict | None = None        # ผลิตภัณฑ์เพิ่ม: rainmap_satellite, levels, level_warnings, cloudlife (ถ้ามีค่าคงที่)


class ScopeTiming:
    def __init__(self, cfg: dict, models: dict | None = None, collect_rows: bool = False):
        self.tc = cfg["timing"]
        self.region = self.tc.get("constants", params.DEFAULT_REGION)
        self.models = models or load_event_models(self.tc.get("params_file"), self.region)
        self.points = load_points(self.tc.get("points_file"))
        self.lineages = LineageBook(self.tc)
        self.columns = ColumnSampler(self.tc)
        self.rainmap = RainMap.from_constants(self.tc.get("rainmap_file") or self.region, self.tc["parallax_top_k"])
        self.outlook = None
        self.point_features = None
        if self.points is not None and self.tc.get("outlook", True):
            try:
                self.outlook = Outlook.load(self.tc.get("outlook_file") or self.region)
            except FileNotFoundError as e:
                warnings.warn(f"ไม่มีค่าคงที่ของคำเตือน / เวลาพร้อมความมั่นใจ ({e}) — ปิดส่วนนี้")
            if self.outlook is not None:
                self.point_features = PointFeatures(self.points.lat, self.points.lon, self.tc["parallax_top_k"],
                                                    self.rainmap.offset)
        # ข้อความฝนหยุดแบบเพิ่มตัวแปร (N9 + B03 + การบางลงของเมฆ): ใช้ outlook_<ภูมิภาค>_v2.json ถ้ามีและไม่ได้ระบุ outlook_file เอง
        self.stop_extra = self.rain_amount = None
        if self.outlook is not None and not self.tc.get("outlook_file"):
            v2 = self._optional("stop_v2", lambda: Outlook.load(f"{self.region}_v2"))
            if v2 is not None:
                self.outlook, self.stop_extra = v2, StopExtra()
        if self.outlook is not None:
            self.rain_amount = self._optional("rain_amount", lambda: RainAmount.load(self.region))
        self._step_products: dict = {}
        # ผลิตภัณฑ์เพิ่ม: เปิดเมื่อมีไฟล์ค่าคงที่ของภูมิภาค (แผนที่ครู GPM DPR และระดับ dBZ มีเฉพาะ thailand)
        self.object_rain = self._optional("heavy_rain", lambda: ObjectRain.load(self.region, self.tc))
        self.turrets = self._optional("turret", lambda: TurretFinder()) if self.region == "thailand" else None
        self.cloudtop = self._optional("subpixel_cloudtop", lambda: SubpixelCloudTop.load())
        self.rainmap_sat = self._optional("rainmap_satellite", lambda: RainMap.from_constants(
            self.tc.get("rainmap_satellite_file") or f"{self.region}_dpr", self.tc["parallax_top_k"]))
        self.levels = self._optional("levels", lambda: ReflectivityLevels.from_constants(self.tc.get("levels_file") or self.region))
        self.cloudlife = self._optional("cloudlife", lambda: CloudLife.from_constants(
            self.tc.get("cloudlife_file") or self.region, self.tc))
        self.collect_rows = collect_rows
        self.rows_log: list[pd.DataFrame] = []           # แถวรายจุด (ตัวแปรครบ) สำหรับ research/calibrate_timing.py

    def _optional(self, flag: str, make):
        if not self.tc.get(flag, True):
            return None
        try:
            return make()
        except FileNotFoundError:
            return None

    def products_state(self) -> dict:
        return {"rainmap_sat": self.rainmap_sat.past if self.rainmap_sat else None,
                "levels": self.levels.past if self.levels else None,
                "cloudlife": self.cloudlife.book if self.cloudlife else None,
                "rain_amount": self.rain_amount.hist if self.rain_amount else None,
                "stop_extra": (self.stop_extra.box, self.stop_extra.b03) if self.stop_extra else None,
                "object_rain": self.object_rain.map.past if self.object_rain else None}

    def load_products_state(self, state: dict | None) -> None:
        if state and self.stop_extra is not None and state.get("stop_extra") is not None:
            self.stop_extra.box, self.stop_extra.b03 = state["stop_extra"]
        if state and self.object_rain is not None and state.get("object_rain") is not None:
            self.object_rain.map.past = state["object_rain"]
        for name, attr in (("rainmap_sat", "past"), ("levels", "past"), ("cloudlife", "book"), ("rain_amount", "hist")):
            obj = getattr(self, name)
            if obj is not None and state and state.get(name) is not None:
                setattr(obj, attr, state[name])

    @property
    def version(self) -> str:
        return f"scope-{self.region}" + ("-custom" if self.tc.get("params_file") else "")

    def reset(self) -> None:
        """ข้อมูลขาดนานเกินไป: ล้างสายตระกูล / ภาพเก่า (tracker ของขั้น 3 ก็เริ่มใหม่เช่นกัน)"""
        self.lineages.reset()
        self.columns.scans = []
        self.rainmap.reset()
        for obj in (self.rainmap_sat, self.levels, self.cloudlife, self.object_rain, self.rain_amount, self.stop_extra):
            if obj is not None:
                obj.reset()
        if self.point_features is not None:
            self.point_features.reset()

    # ------------------------------------------------------------------ ทำนาย
    def _predict(self, rows: pd.DataFrame) -> dict:
        out = {}
        for ev in EVENTS:
            m = self.models[ev]
            out[ev] = m.quantiles(rows)
            if ev == "onset":
                out["p30"], out["p60"] = m.prob_within(rows, 30.0), m.prob_within(rows, 60.0)
        # สามเหตุการณ์ทายแยกกัน → จัดลำดับให้ไม่ขัดกันเองในผลที่ส่งออก: เริ่ม ≤ หนักสุด ≤ หยุด (ทุกควอนไทล์)
        out["peak"] = np.maximum(out["peak"], out["onset"])
        out["stop"] = np.maximum(out["stop"], out["peak"])
        return out

    def step(self, scan, tracks) -> TimingResult:
        self.columns.push(scan)
        self.rainmap.update(scan)
        rmap = self.rainmap.product(getattr(scan, "pixel_area_km2", None)) if self.tc.get("rainmap_product", True) else None
        rain_pts = None
        outlook = None
        if self.points is not None:
            rain_pts = self.rainmap.point_features(self.points.lat.to_numpy(float), self.points.lon.to_numpy(float))
            if self.outlook is not None:
                outlook = self._outlook(scan, rain_pts)
        states = self.lineages.update(tracks, scan)
        products = self._products(scan, tracks)
        live = [s for s in states.values() if s.t0 is not None and s.has_core]
        if not live:
            return TimingResult(objects={}, outlook=outlook, rainmap=rmap, products=products)
        t = to_min(scan.time)

        # ---------- รายวัตถุ: ศูนย์กลางแกน
        clat, clon = [s.core_lat_s for s in live], [s.core_lon_s for s in live]
        col = pd.concat([self.columns.sample(clat, clon), self.rainmap.point_features(clat, clon)], axis=1)
        rows = col.assign(cell_id=[s.track_id for s in live], station="core", t=t,
                          b=[to_min(s.t0) for s in live], d2=0.0, btd=col.st_btd)
        P = self._predict(rows)
        objects = {}
        for i, s in enumerate(live):
            rec = {"t0": s.t0, "t0_censored": s.t0_censored, "age_min": t - rows.b.iat[i]}
            for ev in EVENTS:
                rec[ev] = {c: from_min([P[ev][c].iat[i]])[0].to_pydatetime() for c in QCOLS}
            rec["onset"]["p30"], rec["onset"]["p60"] = float(P["p30"][i]), float(P["p60"][i])
            objects[s.track_id] = rec

        # ---------- รายจุด (เมฆที่ติดตาม)
        pts = None
        if self.points is not None:
            pts = self._points(live, scan, t, rain_pts)
        return TimingResult(objects=objects, points=pts, outlook=outlook, rainmap=rmap, products=products)

    def _products(self, scan, tracks) -> dict:
        """แผนที่ฝนครูดาวเทียม, ระดับ dBZ + การเตือนตามระดับที่จุด, อนาคตของเมฆที่ติดตาม"""
        out = {}
        if self.rainmap_sat is not None:
            self.rainmap_sat.update(scan)
            out["rainmap_satellite"] = self.rainmap_sat.product(getattr(scan, "pixel_area_km2", None))
        if self.levels is not None and self.levels.update(scan) is not None:
            out["levels"] = self.levels.product()
            if self.points is not None:
                W = self.levels.point_warnings(self.points.key, self.points.lat, self.points.lon)
                out["level_warnings"] = W.assign(scan_time=scan.time)[["scan_time"] + list(W.columns)]
        if self.cloudlife is not None:
            out["cloudlife"] = self.cloudlife.update(tracks, scan, self.lineages.book)
        if self.object_rain is not None:
            out["heavy_rain"] = self.object_rain.update(scan, tracks)
        if self.turrets is not None:
            T = self.turrets.update(scan)
            out["turrets"] = T
            if self.points is not None:
                out["turret_points"] = self.turrets.point_flags(T, self.points.key, self.points.lat, self.points.lon) \
                    .assign(scan_time=scan.time)
        if self.cloudtop is not None:
            out["cloudtop_subpixel"] = self.cloudtop.update(scan)
        out.update(self._step_products)
        self._step_products = {}
        return out

    def _outlook(self, scan, rain_pts: pd.DataFrame) -> pd.DataFrame:
        M = self.rainmap.last
        D = self.point_features.update(scan, rain_pts, M["p"], M["raining"], (M["U"], M["V"]))
        raining = self.rainmap.last["raining"][self.point_features.r, self.point_features.c]
        if self.stop_extra is not None:
            daylit = D["daylit"].to_numpy() if "daylit" in D else rain_pts.daylit.to_numpy()
            X = self.stop_extra.features(scan, self.point_features.r, self.point_features.c, daylit)
            D = D.assign(**{k: X[k].to_numpy() for k in X.columns})
        if self.rain_amount is not None:
            A = self.rain_amount.predict(D, raining, scan.time)
            self._step_products["rain_amount"] = pd.concat(
                [pd.DataFrame({"scan_time": scan.time, "point": self.points.key.to_numpy()}), A.reset_index(drop=True)], axis=1)
        O = self.outlook.predict(D, raining, pd.Timestamp(scan.time))
        P = self.points
        head = pd.DataFrame({"scan_time": scan.time, "point": P.key, "lat": P.lat, "lon": P.lon,
                             "mode": np.where(rain_pts.daylit.to_numpy(bool), "day", "night"),
                             "rain_now": rain_pts.rain_now.to_numpy(), "raining_now": raining})
        return pd.concat([head, O.reset_index(drop=True)], axis=1)

    def _points(self, live, scan, t, rain_pts: pd.DataFrame) -> pd.DataFrame | None:
        P = self.points
        D = np.column_stack([ellipse_d2(*local_xy(P.lat, P.lon, s.core_lat_s, s.core_lon_s), s.core_sxx, s.core_syy,
                                        s.core_sxy, self.tc["d2_max"]) for s in live])
        j = D.argmin(1)
        d2 = D[np.arange(len(P)), j]
        idx = np.nonzero(d2 < self.tc["d2_max"])[0]
        if not len(idx):
            return None
        L = [live[k] for k in j[idx]]
        col = self.columns.sample(P.lat.to_numpy()[idx], P.lon.to_numpy()[idx])
        col = pd.concat([col, rain_pts.iloc[idx].reset_index(drop=True)], axis=1)
        rows = col.assign(cell_id=[s.track_id for s in L], station=P.key.to_numpy()[idx], t=t,
                          b=[to_min(s.t0) for s in L], d2=d2[idx], btd=col.st_btd)
        if self.collect_rows:
            self.rows_log.append(rows.assign(t0_censored=[s.t0_censored for s in L]))
        pred = self._predict(rows)
        out = pd.DataFrame({"scan_time": scan.time, "point": rows.station, "lat": P.lat.to_numpy()[idx],
                            "lon": P.lon.to_numpy()[idx], "object_id": rows.cell_id, "d2": rows.d2,
                            "age_min": rows.t - rows.b, "t0": from_min(rows.b)})
        for ev in EVENTS:
            for c in QCOLS:
                out[f"{ev}_{c}"] = from_min(pred[ev][c].to_numpy())
        out["onset_p30"], out["onset_p60"] = pred["p30"], pred["p60"]
        for f in list(FEATURES) + ["rain_now", "rain_near", "arrival_min"]:
            out[f] = rows[f].to_numpy()
        return out.reset_index(drop=True)
