"""
ธง "เมฆก้อนนี้มีฝนแรงตอนนี้" ระดับวัตถุ (เมฆที่ติดตาม)

  p_obj = ค่าความน่าจะเป็นสูงสุดของแผนที่ฝน (logistic โหมดกลางคืนแบบ 24 ชม., ช่อง IR เลื่อน +10 K สำหรับไทย) ภายในวงรีรอยเมฆ
          บนพื้น (ศูนย์กลางรอยหลังแก้ parallax ด้วย T_p5, โมเมนต์ที่สองของรอย, d² ≤ 4)
  heavy_rain_now = p_obj ≥ θ (θ เลือกให้จำนวนก้อนที่ทาย = จำนวนก้อนที่มีฝนจริงบนชุดปรับเทียบ, bias ≈ 1)
ผลตรวจกับเรดาร์ตาคลี (ต.ค.–พ.ย. 2026, วันที่ไม่เคยใช้ปรับเทียบ): ที่ ≥ 30 dBZ CSI 0.558 เทียบกฎ "ก้อนมีแกนเย็น" 0.457;
ที่ฝนทั่วไป (≥ 10 dBZ) กฎ "มีแกนเย็น" ดีเท่ากันหรือดีกว่า จึงใช้ธงนี้บอกฝนแรงเท่านั้น
ปรับเทียบด้วยเรดาร์ภาคพื้นของไทย (เฉพาะการเลือก θ); ตอนรันจริงใช้ภาพดาวเทียมอย่างเดียว
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .geometry import ellipse_d2, local_xy, moments, parallax_correct
from .rainmap import RainMap

CONSTANTS = Path(__file__).resolve().parent / "constants"


class ObjectRain:
    def __init__(self, P: dict, tc: dict):
        self.tc = tc
        self.theta = float(P["theta"])
        self.map = RainMap(P["map"], tc["parallax_top_k"])

    @classmethod
    def load(cls, name_or_path, tc: dict) -> "ObjectRain":
        p = Path(name_or_path)
        if not p.suffix:
            p = CONSTANTS / f"objectrain_{name_or_path}.json"
        return cls(json.loads(p.read_text(encoding="utf-8")), tc)

    def reset(self) -> None:
        self.map.reset()

    def update(self, scan, tracks) -> pd.DataFrame | None:
        self.map.update(scan)
        M = self.map.last
        gla, glo = self.map.ground_grid()
        b13 = scan.bt["B13"]
        rows = []
        for tr in tracks:
            r, c = tr.obj.rows, tr.obj.cols
            tb = b13[r, c].astype(float)
            foot = tb < self.tc["footprint_k"]
            if foot.sum() < 2:
                continue
            r, c, tb = r[foot], c[foot], tb[foot]
            la, lo = scan.lat[r, c].astype(float), scan.lon[r, c].astype(float)
            lat_c, lon_c = float(la.mean()), float(lo.mean())
            sxx, syy, sxy = moments(la, lo, lat_c, lon_c)
            T_p5 = float(np.percentile(tb, 5))
            saz = float(scan.sat_zenith[int(round(r.mean())), int(round(c.mean()))]) if scan.sat_zenith is not None else 0.0
            lat_s, lon_s, _ = parallax_correct(lat_c, lon_c, T_p5, saz)
            R = 2.0 * np.sqrt(max(sxx, syy)) / 111.0 + 0.02
            box = (np.abs(gla - lat_s) <= R) & (np.abs(glo - lon_s) <= R / max(np.cos(np.radians(float(lat_s))), 0.2))
            if not box.any():
                continue
            x, y = local_xy(gla[box], glo[box], float(lat_s), float(lon_s))
            inside = ellipse_d2(x, y, sxx, syy, sxy) <= 4
            if not inside.any():
                continue
            p = float(np.nanmax(M["p"][box][inside]))
            rows.append({"object_id": tr.track_id, "lat": float(lat_s), "lon": float(lon_s), "p_obj": p,
                         "heavy_rain_now": bool(p >= self.theta)})
        if not rows:
            return None
        out = pd.DataFrame(rows)
        out.insert(0, "scan_time", scan.time)
        return out
