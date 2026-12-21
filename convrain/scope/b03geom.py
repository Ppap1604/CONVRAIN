"""
เรขาคณิตของดวงอาทิตย์และดาวเทียมค้างฟ้าสำหรับการวัดจากเงาเมฆในภาพ 0.5 km (turret.py)

ทิศ = องศาตามเข็มนาฬิกาจากทิศเหนือ; เวกเตอร์แนวนอนของทิศ a = (sin a, cos a) ในพิกัด (ตะวันออก, เหนือ); มุมเซนิธเป็นองศา
"""
import numpy as np

RE = 6378.137          # km, equatorial radius
HSAT = 42164.0         # km, geostationary orbit radius
SUBLON = 140.7         # Himawari-8 / -9 sub-satellite longitude (deg E)


def sat_view(lat, lon, sublon=SUBLON):
    """View zenith and azimuth (deg) of the geostationary satellite seen from (lat, lon)."""
    la, dl = np.radians(lat), np.radians(np.asarray(lon) - sublon)
    # ECEF-like frame with x toward the sub-satellite point
    px, py, pz = RE * np.cos(la) * np.cos(dl), RE * np.cos(la) * np.sin(dl), RE * np.sin(la)
    dx, dy, dz = HSAT - px, -py, -pz
    d = np.sqrt(dx * dx + dy * dy + dz * dz)
    # local unit vectors at the point
    ux, uy, uz = np.cos(la) * np.cos(dl), np.cos(la) * np.sin(dl), np.sin(la)        # up
    ex, ey, ez = -np.sin(dl), np.cos(dl), 0.0 * la                                    # east
    nx, ny, nz = -np.sin(la) * np.cos(dl), -np.sin(la) * np.sin(dl), np.cos(la)      # north
    cu = (dx * ux + dy * uy + dz * uz) / d
    ce = (dx * ex + dy * ey + dz * ez) / d
    cn = (dx * nx + dy * ny + dz * nz) / d
    zen = np.degrees(np.arccos(np.clip(cu, -1, 1)))
    azi = np.degrees(np.arctan2(ce, cn)) % 360.0
    return zen, azi


def sun_pos(when, lat, lon):
    """Solar zenith and azimuth (deg). NOAA general solar position algorithm.

    when : numpy datetime64 (UTC) or array; lat, lon in degrees.
    """
    t = np.asarray(when, dtype="datetime64[s]")
    doy = (t.astype("datetime64[D]") - t.astype("datetime64[Y]")).astype(int) + 1
    hour = (t - t.astype("datetime64[D]")).astype(float) / 3600.0
    g = 2 * np.pi / 365.0 * (doy - 1 + (hour - 12) / 24.0)
    eqt = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g)
                    - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
    dec = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g)
           + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    tst = hour * 60.0 + eqt + 4.0 * np.asarray(lon)          # true solar time, minutes
    ha = np.radians(tst / 4.0 - 180.0)
    la = np.radians(lat)
    cz = np.sin(la) * np.sin(dec) + np.cos(la) * np.cos(dec) * np.cos(ha)
    zen = np.arccos(np.clip(cz, -1, 1))
    az = np.arctan2(np.sin(ha), np.cos(ha) * np.sin(la) - np.tan(dec) * np.cos(la))
    azi = (np.degrees(az) + 180.0) % 360.0
    return np.degrees(zen), azi


def hvec(azi_deg):
    """Horizontal unit vector (east, north) pointing toward azimuth azi_deg."""
    a = np.radians(azi_deg)
    return np.array([np.sin(a), np.cos(a)])


def g_vector(sun_zen, sun_azi, view_zen, view_azi):
    """g (km per km of height): apparent-top -> ground-shadow displacement = H * g.

    g = tan(view_zen) * h_sat - tan(sun_zen) * h_sun, h = horizontal unit vector toward sat / sun.
    """
    return np.tan(np.radians(view_zen)) * hvec(view_azi) - np.tan(np.radians(sun_zen)) * hvec(sun_azi)


def geometry(when, lat, lon):
    sz, sa = sun_pos(when, lat, lon)
    vz, va = sat_view(lat, lon)
    return dict(sun_zen=float(sz), sun_azi=float(sa), view_zen=float(vz), view_azi=float(va))
