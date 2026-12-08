"""Satellitenmessungen für Rías Spotfinder zuschneiden (läuft in der GitHub Action satellit.yml, nicht im Browser).

Alle Quellen ohne Konto: Microsoft Planetary Computer (STAC, anonyme SAS-Signatur), Open-Meteo (Modellwind,
Wasserstand, Regen), INTECMAR (REST-API Estado Zonas). Ausschnitt 41,85 bis 42,65 N, 9,35 bis 8,55 W.

Produkte (Zweig `satellit`, je Ordner eine meta.json, Raster als Int16 little-endian gzip, Reihenfolge [lat][lon],
lat aufsteigend, Mittelpunkt = lat0 + i·dlat, lon0 + j·dlon, Wert = Größe × faktor, fehlend = -32768):
  kelp/     Wassermaske, Makroalgen an der Oberfläche (Sentinel-2, Sommer, Niedrigwasser, ruhige See) und Bateafelder;
            einmal je Jahr (Jahr steht im Namen)
  sar/      Sentinel-1 RTC: Wind aus CMOD5.N (Richtung aus dem Modell), dunkle Streifen (Slicks, Konvergenzlinien) als Linien
  sst/      Landsat 8/9 Oberflächentemperatur 100 m mit Fronten (Canny), Sentinel-3 SLSTR 1 km als Lückenfüller
  fahne/    Sentinel-2 Trübung (Nechad 2009, 665 nm) und Flussfahnen, dazu der Regen der 3 Tage davor
  bluete/   Sentinel-3 OLCI: MCI und Chlorophyll (NN), Stufe des Blütenhinweises
  intecmar/ Tageslage der Muschelzonen (Biotoxine)
und index.json mit Stand je Produkt. Bereits verarbeitete Aufnahmen werden nicht noch einmal gerechnet.

Aufruf:  python scripts/satellit.py <ordner>          (Ordner = Inhalt des Zweigs satellit, wird ergänzt)
         python scripts/satellit.py --selbsttest       (ohne Netz)
"""
import datetime as dt
import gzip
import json
import math
import os
import sys
import time
import traceback
import urllib.parse
import urllib.request

import numpy as np

BOX = dict(lon_min=-9.35, lon_max=-8.55, lat_min=41.85, lat_max=42.65)
FEHLT = -32768
STAC = 'https://planetarycomputer.microsoft.com/api/stac/v1'
UA = {'User-Agent': 'rias-satellit/1.0 (GitHub Actions)'}
BEHALTEN = 4  # so viele Aufnahmen je Produkt bleiben liegen
JETZT = dt.datetime.now(dt.timezone.utc)
# Stand der Auswertung je Produkt; ändert sich die Methode, werden vorhandene Aufnahmen neu gerechnet
VERSION = {'kelp': 2, 'sar': 1, 'sst': 2, 'fahne': 1, 'bluete': 1}


def melde(text):
    print(text, flush=True)
    s = os.environ.get('GITHUB_STEP_SUMMARY')
    if s:
        with open(s, 'a', encoding='utf-8') as f:
            f.write(text + '\n')


def iso(t):
    return t.astimezone(dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def parse_t(s):
    return dt.datetime.fromisoformat(s.replace('Z', '+00:00'))


def hole_json(url, data=None, timeout=60, versuche=3):
    for i in range(versuche):
        try:
            req = urllib.request.Request(url, data=data, headers=dict(UA, **({'Content-Type': 'application/json'} if data else {})))
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode('utf-8-sig'))
        except Exception:
            if i == versuche - 1:
                raise
            time.sleep(3 * (i + 1))


# ---------------------------------------------------------------- Raster-Gitter
class Gitter:
    """Regelmäßiges lat/lon-Gitter über BOX, Zellmittelpunkte. dlat, dlon in Grad."""

    def __init__(self, dlat, dlon):
        self.dlat, self.dlon = dlat, dlon
        self.nlat = int(round((BOX['lat_max'] - BOX['lat_min']) / dlat))
        self.nlon = int(round((BOX['lon_max'] - BOX['lon_min']) / dlon))
        self.lat0 = BOX['lat_min'] + dlat / 2
        self.lon0 = BOX['lon_min'] + dlon / 2

    def lats(self):
        return self.lat0 + self.dlat * np.arange(self.nlat)

    def lons(self):
        return self.lon0 + self.dlon * np.arange(self.nlon)

    def transform_nordoben(self):
        from rasterio.transform import from_origin
        return from_origin(BOX['lon_min'], BOX['lat_max'], self.dlon, self.dlat)

    def meta(self, faktor):
        return dict(lat0=round(self.lat0, 7), dlat=self.dlat, nlat=self.nlat, lon0=round(self.lon0, 7), dlon=self.dlon,
                    nlon=self.nlon, faktor=faktor, fehlt=FEHLT, reihenfolge=['lat', 'lon'])

    def px_km(self):
        return self.dlat * 111.2, self.dlon * 111.2 * math.cos(math.radians(42.25))


def schreibe_raster(pfad, a, faktor):
    """a: [lat aufsteigend][lon] float mit NaN = fehlend."""
    x = np.asarray(a, dtype='float64') * faktor
    q = np.where(np.isfinite(x), np.clip(np.round(x), -32767, 32767), FEHLT).astype('<i2')
    with open(pfad, 'wb') as f:
        f.write(gzip.compress(q.tobytes(), compresslevel=9, mtime=0))
    return os.path.basename(pfad)


def lies_raster(pfad, ny, nx, faktor):
    q = np.frombuffer(gzip.decompress(open(pfad, 'rb').read()), '<i2').reshape(ny, nx).astype('float32')
    q[q == FEHLT] = np.nan
    return q / faktor


def schreibe_json(pfad, obj):
    with open(pfad, 'w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, separators=(',', ':'))


def lies_json(pfad, ersatz=None):
    try:
        with open(pfad, encoding='utf-8') as f:
            return json.load(f)
    except Exception:
        return ersatz


def resample_auf(a, g_von, g_nach, modus='nächster'):
    """Raster a (Gitter g_von) auf g_nach bringen: Mittel aller Quellzellen je Zielzelle (gröber) oder nächster Nachbar."""
    if modus == 'nächster' or g_nach.dlat <= g_von.dlat:
        la, lo = g_nach.lats(), g_nach.lons()
        iy = np.clip(np.round((la - g_von.lat0) / g_von.dlat).astype(int), 0, g_von.nlat - 1)
        ix = np.clip(np.round((lo - g_von.lon0) / g_von.dlon).astype(int), 0, g_von.nlon - 1)
        return a[np.ix_(iy, ix)]
    ty = np.floor((g_von.lats() - (g_nach.lat0 - g_nach.dlat / 2)) / g_nach.dlat).astype(int)
    tx = np.floor((g_von.lons() - (g_nach.lon0 - g_nach.dlon / 2)) / g_nach.dlon).astype(int)
    oky, okx = (ty >= 0) & (ty < g_nach.nlat), (tx >= 0) & (tx < g_nach.nlon)
    sub = np.asarray(a, 'float64')[np.ix_(oky, okx)]
    k = (ty[oky][:, None] * g_nach.nlon + tx[okx][None, :]).ravel()
    v = sub.ravel()
    f = np.isfinite(v)
    n = g_nach.nlat * g_nach.nlon
    s = np.bincount(k[f], weights=v[f], minlength=n)
    c = np.bincount(k[f], minlength=n)
    with np.errstate(invalid='ignore', divide='ignore'):
        return (s / c).reshape(g_nach.nlat, g_nach.nlon)


# ---------------------------------------------------------------- Lesen aus Planetary Computer
def stac_suche(coll, tage=None, von=None, bis=None, extra=None, limit=200):
    import planetary_computer as pc
    import pystac_client
    cat = pystac_client.Client.open(STAC, modifier=pc.sign_inplace)
    if von is None:
        von = JETZT - dt.timedelta(days=tage)
    if bis is None:
        bis = JETZT
    q = dict(collections=[coll], bbox=[BOX['lon_min'], BOX['lat_min'], BOX['lon_max'], BOX['lat_max']],
             datetime=f'{iso(von)}/{iso(bis)}', limit=100, max_items=limit)
    if extra:
        q['query'] = extra
    return list(cat.search(**q).items())


def gdal_env():
    import rasterio
    return rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR', GDAL_HTTP_MAX_RETRY='5', GDAL_HTTP_RETRY_DELAY='3',
                        CPL_VSIL_CURL_ALLOWED_EXTENSIONS='.tif,.tiff,.TIF', VSI_CACHE='TRUE', GDAL_HTTP_MULTIRANGE='YES',
                        GDAL_HTTP_MERGE_CONSECUTIVE_RANGES='YES')


def lies_auf_gitter(href, g, res_m, resampling='average', ziel=None, skala=1.0, offset=0.0, nodata_werte=(0,)):
    """COG-Ausschnitt der BOX in Quellauflösung res_m (Übersicht) lesen und auf Gitter g bringen.
    ziel: vorhandenes Array (NaN-Stellen werden gefüllt, Mosaik)."""
    import rasterio
    from rasterio.warp import reproject, Resampling, transform_bounds
    from rasterio.windows import from_bounds
    out = np.full((g.nlat, g.nlon), np.nan, dtype='float32') if ziel is None else ziel
    with gdal_env(), rasterio.open(href) as src:
        b = transform_bounds('EPSG:4326', src.crs, BOX['lon_min'] - 0.01, BOX['lat_min'] - 0.01, BOX['lon_max'] + 0.01,
                             BOX['lat_max'] + 0.01, densify_pts=21)
        w = from_bounds(*b, transform=src.transform).round_offsets().round_lengths()
        w = w.intersection(rasterio.windows.Window(0, 0, src.width, src.height))
        f = max(1.0, res_m / abs(src.transform.a))
        shp = (max(1, int(w.height / f)), max(1, int(w.width / f)))
        rs = Resampling.average if resampling == 'average' else Resampling.nearest
        a = src.read(1, window=w, out_shape=shp, resampling=rs).astype('float32')
        nd = list(nodata_werte) + ([src.nodata] if src.nodata is not None else [])
        bad = np.zeros(a.shape, bool)
        for v in nd:
            bad |= a == v
        a = a * skala + offset
        a[bad] = np.nan
        wt = rasterio.windows.transform(w, src.transform) * rasterio.Affine.scale(w.width / shp[1], w.height / shp[0])
        dst = np.full((g.nlat, g.nlon), np.nan, dtype='float32')
        reproject(a, dst, src_transform=wt, src_crs=src.crs, src_nodata=np.nan, dst_transform=g.transform_nordoben(),
                  dst_crs='EPSG:4326', dst_nodata=np.nan, resampling=rs)
    dst = dst[::-1]  # Süden zuerst
    m = np.isnan(out) & np.isfinite(dst)
    out[m] = dst[m]
    return out


def h5_url(href):
    import fsspec
    import h5py
    return h5py.File(fsspec.open(href, block_size=4 * 2 ** 20).open(), 'r')


def h5_wert(ds, sl):
    a = ds[sl].astype('float64')
    at = ds.attrs
    fv = at.get('_FillValue')
    if fv is not None:
        a[ds[sl] == np.asarray(fv).ravel()[0]] = np.nan
    a = a * float(np.asarray(at.get('scale_factor', [1.0])).ravel()[0]) + float(np.asarray(at.get('add_offset', [0.0])).ravel()[0])
    return a


def binne(lat, lon, val, g):
    """Schwad-Pixel (lat, lon, Wert) auf Gitter mitteln."""
    ok = np.isfinite(val) & np.isfinite(lat) & np.isfinite(lon)
    iy = np.floor((lat[ok] - (g.lat0 - g.dlat / 2)) / g.dlat).astype(int)
    ix = np.floor((lon[ok] - (g.lon0 - g.dlon / 2)) / g.dlon).astype(int)
    v = val[ok]
    k = (iy >= 0) & (iy < g.nlat) & (ix >= 0) & (ix < g.nlon)
    s = np.zeros(g.nlat * g.nlon)
    n = np.zeros(g.nlat * g.nlon)
    np.add.at(s, iy[k] * g.nlon + ix[k], v[k])
    np.add.at(n, iy[k] * g.nlon + ix[k], 1)
    with np.errstate(invalid='ignore', divide='ignore'):
        return (s / n).reshape(g.nlat, g.nlon)


# ---------------------------------------------------------------- Geometrie: Linien aus Pixelmasken
NACHBARN = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def linien_aus_skelett(sk, min_px=6):
    """Dünne (1 px) Linienmaske in Pixelketten zerlegen: Liste von [(iy, ix), ...]."""
    pts = set(zip(*np.nonzero(sk)))
    nb = {p: [(p[0] + a, p[1] + b) for a, b in NACHBARN if (p[0] + a, p[1] + b) in pts] for p in pts}
    besucht, ketten = set(), []
    # erst an Enden anfangen, dann Reste (Ringe)
    starts = sorted(pts, key=lambda p: len(nb[p]) != 1)
    for s in starts:
        if s in besucht:
            continue
        kette, p = [s], s
        besucht.add(s)
        while True:
            nx = [q for q in nb[p] if q not in besucht]
            if not nx:
                break
            # geradeaus bevorzugen
            if len(kette) > 1:
                d = (p[0] - kette[-2][0], p[1] - kette[-2][1])
                nx.sort(key=lambda q: -((q[0] - p[0]) * d[0] + (q[1] - p[1]) * d[1]))
            p = nx[0]
            besucht.add(p)
            kette.append(p)
        if len(kette) >= min_px:
            ketten.append(kette)
    return ketten


def px_zu_lonlat(g, iy, ix):
    return g.lon0 + g.dlon * np.asarray(ix, float), g.lat0 + g.dlat * np.asarray(iy, float)


def kette_zu_linie(g, kette, toleranz_px=1.0):
    from shapely.geometry import LineString
    iy, ix = np.array(kette).T
    lo, la = px_zu_lonlat(g, iy, ix)
    ls = LineString(np.c_[lo, la]).simplify(toleranz_px * g.dlat, preserve_topology=False)
    return [[round(x, 5), round(y, 5)] for x, y in ls.coords]


def laenge_km(coords):
    s = 0.0
    for (x1, y1), (x2, y2) in zip(coords[:-1], coords[1:]):
        s += math.hypot((y2 - y1) * 111.2, (x2 - x1) * 111.2 * math.cos(math.radians(y1)))
    return s


def maske_zu_polygonen(m, g, toleranz_grad=None, min_flaeche_px=4):
    """Bool-Maske (lat aufsteigend) als Liste von GeoJSON-Polygonen (lon/lat)."""
    from rasterio import features
    from shapely.geometry import shape, mapping
    tf = g.transform_nordoben()
    out = []
    for geom, v in features.shapes(m[::-1].astype('uint8'), mask=m[::-1], transform=tf, connectivity=8):
        sh = shape(geom)
        if sh.area < min_flaeche_px * g.dlat * g.dlon:
            continue
        if toleranz_grad:
            sh = sh.simplify(toleranz_grad, preserve_topology=True)
        if sh.is_empty:
            continue
        gj = mapping(sh)
        gj = json.loads(json.dumps(gj), parse_float=lambda s: round(float(s), 5))
        out.append((gj, sh))
    return out


def fc(features):
    return {'type': 'FeatureCollection', 'features': features}


# ---------------------------------------------------------------- Open-Meteo
def om_punkte(n=5):
    la = np.linspace(BOX['lat_min'] + 0.08, BOX['lat_max'] - 0.08, n)
    lo = np.linspace(BOX['lon_min'] + 0.08, BOX['lon_max'] - 0.08, n)
    return [(float(a), float(b)) for a in la for b in lo]


def om_wind(t, punkte):
    """Modellwind 10 m (Open-Meteo, best match) zur vollen Stunde t an den Punkten: [(spd m/s, dir von °)]."""
    tag = t.strftime('%Y-%m-%d')
    alter = (JETZT.date() - t.date()).days
    base = 'https://api.open-meteo.com/v1/forecast' if alter < 80 else 'https://archive-api.open-meteo.com/v1/archive'
    q = dict(latitude=','.join(f'{a:.3f}' for a, _ in punkte), longitude=','.join(f'{b:.3f}' for _, b in punkte),
             hourly='wind_speed_10m,wind_direction_10m', wind_speed_unit='ms', timezone='GMT', start_date=tag, end_date=tag)
    d = hole_json(base + '?' + urllib.parse.urlencode(q))
    d = d if isinstance(d, list) else [d]
    h = t.hour + (1 if t.minute >= 30 else 0)
    out = []
    for e in d:
        hh = min(h, len(e['hourly']['time']) - 1)
        out.append((e['hourly']['wind_speed_10m'][hh], e['hourly']['wind_direction_10m'][hh]))
    return out


def om_marine(t0, t1, lat=42.235, lon=-8.80):
    """Wasserstand (m über MSL) und Wellenhöhe stündlich; {iso-stunde: (pegel, hs)}."""
    q = dict(latitude=lat, longitude=lon, hourly='sea_level_height_msl,wave_height', timezone='GMT',
             start_date=t0.strftime('%Y-%m-%d'), end_date=t1.strftime('%Y-%m-%d'))
    d = hole_json('https://marine-api.open-meteo.com/v1/marine?' + urllib.parse.urlencode(q))
    h = d['hourly']
    return {z: (p, w) for z, p, w in zip(h['time'], h['sea_level_height_msl'], h['wave_height'])}


def marine_bei(tab, t):
    a = t.replace(minute=0, second=0, microsecond=0, tzinfo=None)
    b = a + dt.timedelta(hours=1)
    pa, pb = tab.get(a.strftime('%Y-%m-%dT%H:%M')), tab.get(b.strftime('%Y-%m-%dT%H:%M'))
    if not pa or not pb or pa[0] is None or pb[0] is None:
        return None, None
    f = t.minute / 60
    hs = None if pa[1] is None or pb[1] is None else pa[1] + (pb[1] - pa[1]) * f
    return pa[0] + (pb[0] - pa[0]) * f, hs


def om_regen(t, tage=3):
    """Regensumme (mm) der tage Tage vor t an Lérez, Verdugo/Oitavén, Miño, Umia."""
    orte = {'Lérez': (42.45, -8.62), 'Verdugo/Oitavén': (42.33, -8.55), 'Miño': (42.10, -8.40), 'Umia': (42.53, -8.70)}
    von = (t - dt.timedelta(days=tage)).strftime('%Y-%m-%d')
    q = dict(latitude=','.join(str(a) for a, _ in orte.values()), longitude=','.join(str(b) for _, b in orte.values()),
             daily='precipitation_sum', timezone='GMT', start_date=von, end_date=(t - dt.timedelta(days=1)).strftime('%Y-%m-%d'))
    alter = (JETZT.date() - t.date()).days
    base = 'https://api.open-meteo.com/v1/forecast' if alter < 80 else 'https://archive-api.open-meteo.com/v1/archive'
    d = hole_json(base + '?' + urllib.parse.urlencode(q))
    d = d if isinstance(d, list) else [d]
    return {k: round(sum(x or 0 for x in e['daily']['precipitation_sum']), 1) for k, e in zip(orte, d)}


# ---------------------------------------------------------------- CMOD5.N (Hersbach 2007, Verhoef et al. 2008)
C5N = [0, -0.6878, -0.7957, 0.3380, -0.1728, 0.0000, 0.0040, 0.1103, 0.0159, 6.7329, 2.7713, -2.2885, 0.4971, -0.7250,
       0.0450, 0.0066, 0.3222, 0.0120, 22.7000, 2.0813, 3.0000, 8.3659, -3.3428, 1.3236, 6.2437, 2.3893, 0.3249, 4.1590,
       1.6930]


def cmod5n(v, phi, theta):
    """sigma0 VV (linear) für Wind v (m/s, 10 m neutral), phi (° Wind relativ zur Blickrichtung, 0 = gegen das Radar
    wehend), theta (° Einfallswinkel). Arrays werden gebroadcastet."""
    c = C5N
    y0, pn = c[19], c[20]
    a = y0 - (y0 - 1) / pn
    b = 1. / (pn * (y0 - 1.) ** (pn - 1))
    fi = np.radians(phi)
    csfi = np.cos(fi)
    cs2fi = 2.0 * csfi * csfi - 1.0
    x = (np.asarray(theta, float) - 40.0) / 25.0
    xx = x * x
    a0 = c[1] + c[2] * x + c[3] * xx + c[4] * x * xx
    a1 = c[5] + c[6] * x
    a2 = c[7] + c[8] * x
    gam = c[9] + c[10] * x + c[11] * xx
    s0 = c[12] + c[13] * x
    v = np.asarray(v, float)
    s = a2 * v
    s0b = np.broadcast_to(s0, s.shape)
    sv = np.where(s < s0b, s0b, s)
    a3 = 1. / (1. + np.exp(-sv))
    a3 = np.where(s < s0b, a3 * (np.maximum(s, 1e-9) / s0b) ** (s0b * (1. - a3)), a3)
    b0 = (a3 ** gam) * 10. ** (a0 + a1 * v)
    b1 = c[15] * v * (0.5 + x - np.tanh(4. * (x + c[16] + c[17] * v)))
    b1 = c[14] * (1. + x) - b1
    b1 = b1 / (np.exp(0.34 * (v - c[18])) + 1.)
    v0 = c[21] + c[22] * x + c[23] * xx
    d1 = c[24] + c[25] * x + c[26] * xx
    d2 = c[27] + c[28] * x
    v2 = v / v0 + 1.
    v2 = np.where(v2 < y0, a + b * np.maximum(v2 - 1., 0) ** pn, v2)
    b2 = (-d1 + d2 * v2) * np.exp(-v2)
    return b0 * (1.0 + b1 * csfi + b2 * cs2fi) ** 1.6


def cmod5n_invers(s0, phi, theta):
    """Wind (m/s) aus sigma0 (linear): Suche über 0,2 bis 35 m/s, kleinster Abstand in dB."""
    vs = np.arange(0.2, 35.01, 0.1)
    s0 = np.asarray(s0, float)
    phi = np.broadcast_to(np.asarray(phi, float), s0.shape).ravel()
    th = np.broadcast_to(np.asarray(theta, float), s0.shape).ravel()
    s0 = s0.ravel()
    out = np.full(s0.shape, np.nan)
    ok = np.isfinite(s0) & (s0 > 0) & np.isfinite(phi) & np.isfinite(th)
    if ok.any():
        m = cmod5n(vs[:, None], phi[ok][None, :], th[ok][None, :])
        d = np.abs(10 * np.log10(m) - 10 * np.log10(s0[ok])[None, :])
        out[ok] = vs[np.argmin(d, axis=0)]
    return out


# ---------------------------------------------------------------- Wassermaske, Bateas, Kelp (Sentinel-2, jährlich)
G20 = Gitter(0.0002, 0.00025)   # ~22 m x 21 m
G60 = Gitter(0.0006, 0.00075)   # ~67 m x 62 m


def s2_termine(items):
    by = {}
    for it in items:
        by.setdefault(it.properties['datetime'][:16], []).append(it)
    return by


def s2_szene(its, g, baender=('B04', 'B08', 'B11', 'SCL')):
    out = {}
    for b in baender:
        a = None
        for it in its:
            if b not in it.assets:
                continue
            try:
                if b == 'SCL':
                    a = lies_auf_gitter(it.assets[b].href, g, 20, 'nearest', ziel=a, nodata_werte=(0,))
                else:
                    off = -0.1 if float(it.properties.get('s2:processing_baseline', '0') or 0) >= 4 else 0.0
                    a = lies_auf_gitter(it.assets[b].href, g, 20 if g.dlat < 0.0004 else 60, ziel=a, skala=1e-4,
                                        offset=off, nodata_werte=(0,))
            except Exception as e:
                melde(f'  S2 {it.id} {b}: nicht lesbar ({type(e).__name__})')
        out[b] = a if a is not None else np.full((g.nlat, g.nlon), np.nan, 'float32')
    return out


def fai(r, n, s):
    # Floating Algae Index (Hu 2009) mit S2-Wellenlängen 665, 842, 1610 nm
    return n - (r + (s - r) * (842 - 665) / (1610 - 665))


def kelp_jahr(ziel):
    """Jahreskarte: Wassermaske, Bateafelder, Makroalgen. Nur wenn für das Jahr noch keine da ist."""
    from scipy import ndimage as ndi
    jahr = JETZT.year if JETZT.month >= 11 else JETZT.year - 1
    os.makedirs(os.path.join(ziel, 'kelp'), exist_ok=True)
    alt = lies_json(os.path.join(ziel, 'kelp', 'meta.json'), {})
    if alt.get('jahr') == jahr and alt.get('version') == VERSION['kelp'] and os.environ.get('SAT_KELP_NEU') != '1':
        melde(f'kelp: Karte {jahr} liegt schon vor')
        return alt
    von = dt.datetime(jahr, 6, 1, tzinfo=dt.timezone.utc)
    bis = dt.datetime(jahr, 10, 15, tzinfo=dt.timezone.utc)
    items = stac_suche('sentinel-2-l2a', von=von, bis=bis, extra={'eo:cloud_cover': {'lt': 25}}, limit=400)
    termine = s2_termine(items)
    tab = om_marine(von, bis)
    niedrig, hoch = [], []
    for k, its in sorted(termine.items()):
        t = parse_t(its[0].properties['datetime'])
        pegel, hs = marine_bei(tab, t)
        if pegel is None or (hs is not None and hs > 1.8):
            continue
        cc = np.mean([i.properties.get('eo:cloud_cover', 100) for i in its])
        if pegel <= -0.8:
            niedrig.append((cc, k, pegel, hs))
        elif pegel >= 0.6:
            hoch.append((cc, k, pegel, hs))
    niedrig = sorted(niedrig)[:int(os.environ.get('SAT_KELP_N', 8))]
    hoch = sorted(hoch)[:int(os.environ.get('SAT_KELP_H', 4))]
    melde(f'kelp {jahr}: {len(termine)} Termine, {len(niedrig)} bei Niedrigwasser, {len(hoch)} bei Hochwasser genutzt')
    if len(niedrig) < 2 or len(hoch) < 1:
        raise RuntimeError('zu wenige klare Aufnahmen bei passendem Wasserstand')
    shp = (G20.nlat, G20.nlon)
    n_wasser_h = np.zeros(shp, 'int16'); n_gueltig_h = np.zeros(shp, 'int16')
    n_hell = np.zeros(shp, 'int16'); n_alle = np.zeros(shp, 'int16')
    n_veg = np.zeros(shp, 'int16'); n_niedrig = np.zeros(shp, 'int16')
    n_wasser = np.zeros(shp, 'int16'); n_batea = np.zeros(shp, 'int16')
    genutzt = []
    for art, liste in (('hoch', hoch), ('niedrig', niedrig)):
        for cc, k, pegel, hs in liste:
            sz = s2_szene(termine[k], G20)
            scl = sz['SCL']
            klar = np.isin(scl, [2, 4, 5, 6, 7, 11]) | (scl == 1)  # ohne Wolken (3, 8, 9, 10) und ohne Daten
            klar &= np.isfinite(sz['B04']) & np.isfinite(sz['B08']) & np.isfinite(sz['B11'])
            f = fai(sz['B04'], sz['B08'], sz['B11'])
            with np.errstate(invalid='ignore', divide='ignore'):
                ndvi = (sz['B08'] - sz['B04']) / (sz['B08'] + sz['B04'])
            hell = klar & (f > 0.03)
            n_alle += klar; n_hell += hell
            n_wasser += klar & (scl == 6)
            # Floß einer Batea: 20 x 27 m, auf 20 m gemittelt nur schwach über dem Wasser (FAI 0,005 bis 0,03)
            n_batea += klar & (f > 0.005) & (f < 0.06)
            if art == 'hoch':
                n_gueltig_h += klar; n_wasser_h += klar & (scl == 6)
            else:
                n_niedrig += klar; n_veg += klar & (f > 0.02) & (ndvi > 0.15)
            genutzt.append({'zeit': iso(parse_t(termine[k][0].properties['datetime'])), 'art': art,
                            'pegel_m': round(pegel, 2), 'wellen_m': None if hs is None else round(hs, 2),
                            'wolken_pct': round(cc, 1), 'kacheln': [i.properties.get('s2:mgrs_tile') for i in termine[k]]})
            melde(f'  {art} {k} Pegel {pegel:+.2f} m, Wolken {cc:.0f} %')
    with np.errstate(invalid='ignore', divide='ignore'):
        anteil_w = np.where(n_gueltig_h > 0, n_wasser_h / np.maximum(n_gueltig_h, 1), n_wasser / np.maximum(n_alle, 1))
    wasser = anteil_w >= 0.5
    # ohne jede klare Aufnahme (Bildrand, Wolken): Wert der nächsten beobachteten Zelle
    leer = n_alle == 0
    if leer.any():
        idx = ndi.distance_transform_edt(leer, return_distances=False, return_indices=True)
        wasser = wasser[idx[0], idx[1]]
    # kleine Löcher (Bateas, Algenflecken) zu Wasser, Inseln und Felsen über 0,05 km² bleiben Land
    loch = ndi.binary_fill_holes(wasser) & ~wasser
    lab, n = ndi.label(loch)
    if n:
        gr = ndi.sum(np.ones(shp), lab, index=np.arange(1, n + 1))
        klein = np.r_[False, gr * 0.022 * 0.021 < 0.05]
        wasser |= klein[lab]
    land = ~wasser
    dist_land = ndi.distance_transform_edt(~land) * 21.0  # m
    with np.errstate(invalid='ignore', divide='ignore'):
        f_hell = n_hell / np.maximum(n_alle, 1)
        f_veg = n_veg / np.maximum(n_niedrig, 1)
    with np.errstate(invalid='ignore', divide='ignore'):
        f_batea = n_batea / np.maximum(n_alle, 1)
    batea_px = wasser & (dist_land > 200) & (f_batea >= 0.6) & (n_alle >= 4)
    # Felder: Flöße stehen etwa 100 m auseinander; zusammenfassen und nur Gruppen ab 12 Flößen behalten
    felder = ndi.binary_closing(ndi.binary_dilation(batea_px, iterations=3), iterations=3)
    lab, n = ndi.label(felder)
    bateas = []
    from shapely.geometry import MultiPoint, mapping
    if n:
        gr = ndi.sum(batea_px, lab, index=np.arange(1, n + 1))
        for i in range(n):
            ruf = ndi.label(batea_px & (lab == i + 1))[1] if gr[i] >= 12 else 0
            if ruf < 12:
                felder[lab == i + 1] = False
                continue
            iy, ix = np.nonzero((lab == i + 1) & batea_px)
            lo, la = px_zu_lonlat(G20, iy, ix)
            hull = MultiPoint(np.c_[lo, la]).convex_hull.buffer(0.0004).simplify(0.0001)
            gj = json.loads(json.dumps(mapping(hull)), parse_float=lambda s: round(float(s), 5))
            bateas.append({'type': 'Feature', 'geometry': gj,
                           'properties': {'flosse_ca': int(ruf), 'ria': ria_von(float(la.mean()), float(lo.mean()))}})
    kelp = wasser & ~ndi.binary_dilation(felder, iterations=3) & (n_niedrig >= 2) & (f_veg >= 0.25)
    kelp = ndi.binary_opening(kelp, iterations=1) | (kelp & ndi.binary_erosion(kelp))
    frei = np.where(wasser, np.where(n_niedrig >= 2, f_veg * 100, np.nan), np.nan)
    frei[~kelp & np.isfinite(frei)] = 0
    d = os.path.join(ziel, 'kelp')
    datei = schreibe_raster(os.path.join(d, f'kelp_{jahr}.i16.gz'), frei, 1)
    wdatei = schreibe_raster(os.path.join(d, f'wasser_{jahr}.i16.gz'), np.where(wasser, 1, 0), 1)
    polys = maske_zu_polygonen(kelp, G20, toleranz_grad=0.00012, min_flaeche_px=4)
    feats = []
    for gj, sh in polys:
        c = sh.representative_point()
        feats.append({'type': 'Feature', 'geometry': gj,
                      'properties': {'flaeche_ha': round(sh.area * (111.2e3 ** 2) * math.cos(math.radians(c.y)) / 1e4, 2),
                                     'ria': ria_von(c.y, c.x)}})
    schreibe_json(os.path.join(d, f'kelp_{jahr}.geojson'), fc(feats))
    schreibe_json(os.path.join(d, f'bateas_{jahr}.geojson'), fc(bateas))
    meta = dict(jahr=jahr, version=VERSION['kelp'], stand=iso(JETZT), sensor='Sentinel-2 MSI L2A (10 m, gelesen auf 20 m)',
                methode='FAI (Hu 2009) > 0,02 und NDVI > 0,15 in mindestens 25 % der klaren Aufnahmen bei Niedrigwasser '
                        '(Pegel ≤ -0,8 m über MSL, Wellen ≤ 1,8 m), Juni bis Mitte Oktober; Wasser = SCL Wasser bei Hochwasser; '
                        'Bateas = FAI 0,005 bis 0,06 in mindestens 60 % aller Aufnahmen, über 200 m vom Ufer, Gruppen ab 12 Flößen',
                raster=dict(G20.meta(1), datei=datei, einheit='Prozent der Niedrigwasser-Aufnahmen mit Makroalgen '
                                                         '(0 = Wasser ohne, fehlend = Land oder zu wenige Aufnahmen)'),
                wasser=dict(G20.meta(1), datei=wdatei, einheit='1 = Wasser bei Hochwasser, 0 = Land'),
                polygone=f'kelp_{jahr}.geojson', bateas=f'bateas_{jahr}.geojson', aufnahmen=genutzt,
                flaeche_ha=round(float(kelp.sum()) * 0.022 * 0.021 * 100, 1), bateafelder=len(bateas))
    schreibe_json(os.path.join(d, 'meta.json'), meta)
    melde(f'kelp {jahr}: {meta["flaeche_ha"]} ha Makroalgen, {len(bateas)} Bateafelder')
    return meta


def ria_von(lat, lon):
    if lat >= 42.45:
        return 'Arousa'
    if lat >= 42.33 and lon > -8.95:
        return 'Pontevedra'
    if lat <= 42.165 and lon > -8.92:
        return 'Baiona'
    if lon > -8.95:
        return 'Vigo'
    return 'Schelf'


def wassermaske(ziel, g):
    """Wassermaske (bool) für Gitter g aus der Jahreskarte; ohne Karte None."""
    m = lies_json(os.path.join(ziel, 'kelp', 'meta.json'))
    if not m:
        return None
    w = m['wasser']
    a = lies_raster(os.path.join(ziel, 'kelp', w['datei']), w['nlat'], w['nlon'], 1)
    if g.dlat == G20.dlat:
        return a > 0.5
    return resample_auf(np.where(a > 0.5, 1.0, 0.0), G20, g, 'mittel') > 0.5


# ---------------------------------------------------------------- Sentinel-1: Wind und Strömungskanten
GSAR = Gitter(0.0004, 0.0005)   # ~44 m x 41 m
GWIND = Gitter(0.01, 0.0125)     # ~1,1 km x 1,0 km


def einfallswinkel(item, g):
    """Näherung des Einfallswinkels (IW 30,0 bis 45,9°) aus der Lage quer zur Flugrichtung im Szenen-Umriss."""
    asc = item.properties.get('sat:orbit_state') == 'ascending'
    kurs = -12.5 if asc else 192.5
    blick = math.radians(kurs + 90.0)  # rechts blickend
    ex, ey = math.sin(blick), math.cos(blick)
    ring = np.array(item.geometry['coordinates'][0])
    def quer(lon, lat):
        return (lon - (-8.95)) * 82.3 * ex + (lat - 42.25) * 111.2 * ey
    q = quer(ring[:, 0], ring[:, 1])
    lo, la = np.meshgrid(g.lons(), g.lats())
    s = (quer(lo, la) - q.min()) / max(q.max() - q.min(), 1)
    return 30.0 + 15.9 * np.clip(s, 0, 1), (kurs + 90.0) % 360


def sar_szene(it, ziel, wasser):
    from scipy import ndimage as ndi
    from skimage.morphology import skeletonize
    t = parse_t(it.properties['datetime'])
    vv = lies_auf_gitter(it.assets['vv'].href, GSAR, 40, nodata_werte=(0, -32768))
    theta, blick = einfallswinkel(it, GSAR)
    s0 = vv * np.cos(np.radians(theta))  # gamma0 (Ellipsoid) zu sigma0
    ok = np.isfinite(s0) & (s0 > 0) & wasser
    if ok.mean() < 0.05:
        raise RuntimeError('Szene deckt kaum Wasser im Ausschnitt')
    db = np.where(ok, 10 * np.log10(np.where(ok, s0, 1)), np.nan)
    # Hintergrund: Normierte Faltung (Gauß 1 km) nur über Wasser
    w = ok.astype('float32')
    def glatt(x, s):
        return ndi.gaussian_filter(np.where(ok, x, 0), s) / np.maximum(ndi.gaussian_filter(w, s), 1e-3)
    bg = glatt(db, 25)
    anom = np.where(ok, glatt(db, 1.0) - bg, np.nan)
    # helle Ziele: Schiffe, Bateas, Felsen, Bojen; mit 300 m Rand ausgeschlossen
    hell = ok & (db - bg > 6)
    hell_r = ndi.binary_dilation(hell, iterations=7)
    kueste = ndi.binary_dilation(~wasser, iterations=4)  # 160 m
    # Wind aus CMOD5.N auf 1 km
    s0w = np.where(ok & ~hell_r, s0, np.nan)
    fy, fx = int(round(GWIND.dlat / GSAR.dlat)), int(round(GWIND.dlon / GSAR.dlon))
    def block(a):
        b = a[:GWIND.nlat * fy, :GWIND.nlon * fx].reshape(GWIND.nlat, fy, GWIND.nlon, fx)
        with np.errstate(invalid='ignore'):
            return np.nanmean(b, axis=(1, 3)), np.isfinite(b).mean(axis=(1, 3))
    s0b, anteil = block(s0w)
    thb, _ = block(theta)
    pk = om_punkte(5)
    mw = om_wind(t, pk)
    from scipy.interpolate import griddata
    lo, la = np.meshgrid(GWIND.lons(), GWIND.lats())
    pts = np.array([(b, a) for a, b in pk])
    u = np.array([-s * math.sin(math.radians(d)) for s, d in mw])
    v = np.array([-s * math.cos(math.radians(d)) for s, d in mw])
    ug = griddata(pts, u, (lo, la), method='linear'); vg = griddata(pts, v, (lo, la), method='linear')
    ug = np.where(np.isfinite(ug), ug, griddata(pts, u, (lo, la), method='nearest'))
    vg = np.where(np.isfinite(vg), vg, griddata(pts, v, (lo, la), method='nearest'))
    richt_von = (np.degrees(np.arctan2(-ug, -vg)) + 360) % 360
    phi = richt_von - blick
    wind = cmod5n_invers(np.where(anteil > 0.4, s0b, np.nan), phi, thb).reshape(GWIND.nlat, GWIND.nlon)
    # Vergleich mit dem Modell an den Punkten (SAR-Median im Umkreis 3 km)
    vergleich = []
    for (a, b), (spd, dr) in zip(pk, mw):
        iy, ix = int(round((a - GWIND.lat0) / GWIND.dlat)), int(round((b - GWIND.lon0) / GWIND.dlon))
        w3 = wind[max(0, iy - 1):iy + 2, max(0, ix - 1):ix + 2]
        if np.isfinite(w3).sum() >= 3:
            vergleich.append({'lat': round(a, 3), 'lon': round(b, 3), 'sar': round(float(np.nanmedian(w3)), 1),
                              'modell': round(spd, 1), 'richtung': round(dr)})
    # Strömungskanten: gedämpfte Streifen (Gade/Alpers): Anomalie < -2,5 dB, nur bei Wind 2 bis 12 m/s
    windf = resample_auf(np.nan_to_num(wind, nan=-1), GWIND, GSAR)
    windok = (windf >= 2.0) & (windf <= 12.0)
    dunkel = ok & ~hell_r & ~kueste & windok & (anom < -2.5)
    dunkel = ndi.binary_opening(dunkel, iterations=1)
    lab, n = ndi.label(dunkel)
    feats, oel = [], 0
    kmy, kmx = GSAR.px_km()
    for i, sl in enumerate(ndi.find_objects(lab)):
        if sl is None:
            continue
        m = lab[sl] == i + 1
        npx = int(m.sum())
        if npx < 25:
            continue
        a_mittel = float(np.nanmean(anom[sl][m]))
        iy, ix = np.nonzero(m)
        y, x = iy * kmy, ix * kmx
        cov = np.cov(np.c_[x - x.mean(), y - y.mean()].T)
        ev = np.sort(np.linalg.eigvalsh(cov))[::-1]
        L = 4 * math.sqrt(max(ev[0], 1e-9))
        B = max(4 * math.sqrt(max(ev[1], 1e-9)), kmx)
        flaeche = npx * kmx * kmy
        # sehr starke, kompakte, scharf begrenzte Flecken: möglicher Ölfilm oder Windschatten, nicht als Kante zeigen
        if a_mittel < -7 and L / B < 3 and flaeche > 0.3:
            oel += 1
            continue
        art = 'konvergenz' if (L >= 1.5 and L / B >= 4) else 'film'
        sk = skeletonize(m)
        for kette in linien_aus_skelett(sk, min_px=5):
            kette = [(p[0] + sl[0].start, p[1] + sl[1].start) for p in kette]
            co = kette_zu_linie(GSAR, kette, 1.5)
            if len(co) < 2 or laenge_km(co) < (1.0 if art == 'konvergenz' else 0.3):
                continue
            feats.append({'type': 'Feature', 'geometry': {'type': 'LineString', 'coordinates': co},
                          'properties': {'art': art, 'daempfung_db': round(a_mittel, 1), 'laenge_km': round(laenge_km(co), 2),
                                         'breite_km': round(B, 2)}})
    key = t.strftime('%Y%m%dT%H%M')
    d = os.path.join(ziel, 'sar')
    os.makedirs(d, exist_ok=True)
    wd = schreibe_raster(os.path.join(d, f'wind_{key}.i16.gz'), wind, 10)
    rd = schreibe_raster(os.path.join(d, f'richt_{key}.i16.gz'), np.where(np.isfinite(wind), richt_von, np.nan), 1)
    schreibe_json(os.path.join(d, f'kanten_{key}.geojson'), fc(feats))
    diffs = [e['sar'] - e['modell'] for e in vergleich]
    return dict(key=key, zeit=iso(t), plattform=it.properties.get('platform'), orbit=it.properties.get('sat:orbit_state'),
                id=it.id, wind=dict(GWIND.meta(10), datei=wd, richtung=rd), kanten=f'kanten_{key}.geojson',
                n_konvergenz=sum(1 for f in feats if f['properties']['art'] == 'konvergenz'),
                n_film=sum(1 for f in feats if f['properties']['art'] == 'film'), ausgeschlossen_oel=oel,
                wasser_anteil=round(float(ok.mean()), 3), vergleich=vergleich,
                vergleich_mittel=None if not diffs else round(float(np.mean(diffs)), 2),
                modell='Open-Meteo best_match (10 m, stündlich)')


def produkt_sar(ziel, wasser):
    d = os.path.join(ziel, 'sar')
    os.makedirs(d, exist_ok=True)
    meta = lies_json(os.path.join(d, 'meta.json'), {'szenen': []})
    fertig = {s['id'] for s in meta['szenen']} | set(meta.get('ohne_wasser', []))
    items = stac_suche('sentinel-1-rtc', tage=int(os.environ.get('SAT_TAGE', 10)))
    items = [i for i in items if 'vv' in i.assets]
    items.sort(key=lambda i: i.properties['datetime'], reverse=True)
    neu = 0
    for it in items[:BEHALTEN]:
        if it.id in fertig:
            continue
        try:
            s = sar_szene(it, ziel, wasser)
            meta['szenen'].append(s)
            neu += 1
            melde(f'sar {s["zeit"]}: {s["n_konvergenz"]} Konvergenzlinien, {s["n_film"]} Filme, Wind Mittel '
                  f'SAR-Modell {s["vergleich_mittel"]} m/s')
        except Exception as e:
            melde(f'sar {it.id}: {type(e).__name__}: {str(e)[:160]}')
            if 'kaum Wasser' in str(e):
                meta['ohne_wasser'] = (meta.get('ohne_wasser', []) + [it.id])[-20:]
    meta['szenen'] = aufraeumen(d, meta['szenen'], lambda s: [s['wind']['datei'], s['wind']['richtung'], s['kanten']])
    meta.update(stand=iso(JETZT), sensor='Sentinel-1 C-SAR IW, RTC (Planetary Computer), VV, gelesen auf 40 m',
                methode='Wind: CMOD5.N, Richtung aus dem Modell; Kanten: Dämpfung < -2,5 dB gegen 1-km-Umgebung bei 2 bis 12 m/s')
    schreibe_json(os.path.join(d, 'meta.json'), meta)
    return meta, neu


def aufraeumen(d, liste, dateien_von):
    liste = sorted(liste, key=lambda s: s['zeit'], reverse=True)
    weg, bleib = liste[BEHALTEN:], liste[:BEHALTEN]
    behalten = {f for s in bleib for f in dateien_von(s) if f}
    for s in weg:
        for f in dateien_von(s):
            if f and f not in behalten:
                try:
                    os.remove(os.path.join(d, f))
                except OSError:
                    pass
    return bleib


# ---------------------------------------------------------------- Wassertemperatur: Landsat, SLSTR, Fronten
GL = Gitter(0.001, 0.00125)     # ~111 m x 103 m
GS = Gitter(0.01, 0.0125)


def fronten(sst, g, gueltig, low=0.15, high=0.35, sigma=1.5, min_km=1.0, sensor=''):
    """Canny auf SST (°C): Schwellen in °C/km. Liefert GeoJSON-Linien mit Gradient, Temperatursprung und kalter Seite."""
    from scipy import ndimage as ndi
    from skimage.feature import canny
    w = gueltig.astype('float32')
    x = np.where(gueltig, sst, 0)
    sm = ndi.gaussian_filter(x, sigma) / np.maximum(ndi.gaussian_filter(w, sigma), 1e-3)
    kmy, kmx = g.px_km()
    pkm = (kmy + kmx) / 2
    innen = ndi.binary_erosion(gueltig, iterations=2)
    kanten = canny(sm, sigma=0, low_threshold=8 * low * pkm, high_threshold=8 * high * pkm, mask=innen)
    gy, gx = np.gradient(sm, kmy, kmx)
    gm = np.hypot(gx, gy)
    feats = []
    for kette in linien_aus_skelett(kanten, min_px=max(4, int(min_km / pkm))):
        iy, ix = np.array(kette).T
        grad = float(np.mean(gm[iy, ix]))
        # Sprung quer zur Front: 3 Pixel beidseits entlang des Gradienten
        ux, uy = gx[iy, ix] / np.maximum(gm[iy, ix], 1e-6), gy[iy, ix] / np.maximum(gm[iy, ix], 1e-6)
        def probe(s):
            yy = np.clip(np.round(iy + s * uy).astype(int), 0, g.nlat - 1)
            xx = np.clip(np.round(ix + s * ux).astype(int), 0, g.nlon - 1)
            return np.where(gueltig[yy, xx], sst[yy, xx], np.nan)
        with np.errstate(invalid='ignore'):
            dT = float(np.nanmean(probe(3) - probe(-3)))
        co = kette_zu_linie(g, kette, 1.0)
        L = laenge_km(co)
        if len(co) < 2 or L < min_km:
            continue
        kalt = (math.degrees(math.atan2(-float(np.mean(ux)), -float(np.mean(uy)))) + 360) % 360  # Richtung zur kalten Seite
        warmw = float(np.nanmean(probe(3)))
        kaltw = float(np.nanmean(probe(-3)))
        feats.append({'type': 'Feature', 'geometry': {'type': 'LineString', 'coordinates': co},
                      'properties': {'gradient': round(grad, 2), 'sprung': round(abs(dT), 2) if np.isfinite(dT) else None,
                                     'kalt_richtung': round(kalt), 'warm': round(warmw, 2) if np.isfinite(warmw) else None,
                                     'kalt': round(kaltw, 2) if np.isfinite(kaltw) else None, 'laenge_km': round(L, 2),
                                     'sensor': sensor}})
    return feats


def ordne_fronten(feats, sst, g, gueltig):
    """Art je Front: Auftrieb (kalte Seite auf dem Schelf deutlich unter dem Median), Fahne (in der Ría innen), sonst Temperatur."""
    med = float(np.nanmedian(np.where(gueltig, sst, np.nan)))
    for f in feats:
        co = np.array(f['geometry']['coordinates'])
        lo, la = float(co[:, 0].mean()), float(co[:, 1].mean())
        p = f['properties']
        kalt = p.get('kalt')
        if kalt is not None and kalt < med - 0.6 and lo < -8.95:
            p['art'] = 'auftrieb'
        elif ria_von(la, lo) != 'Schelf' and lo > -8.85:
            p['art'] = 'fahne'
        else:
            p['art'] = 'temperatur'
    return feats


def zungen(sst, g, gueltig):
    """Kalt- und Warmwasserzungen: zusammenhängend über 2 km², Abweichung vom Median über 0,7 °C."""
    from scipy import ndimage as ndi
    med = float(np.nanmedian(np.where(gueltig, sst, np.nan)))
    kmy, kmx = g.px_km()
    sm = ndi.gaussian_filter(np.where(gueltig, sst, med), 2)
    feats = []
    for art, m in (('kalt', gueltig & (sm < med - 0.7)), ('warm', gueltig & (sm > med + 0.7))):
        for gj, sh in maske_zu_polygonen(m, g, toleranz_grad=g.dlat * 1.5, min_flaeche_px=int(2 / (kmy * kmx))):
            c = sh.representative_point()
            lo, la = c.x, c.y
            if art == 'kalt' and sh.bounds[0] < -9.2:
                typ = 'auftrieb'
            elif ria_von(la, lo) != 'Schelf' and lo > -8.85:
                typ = 'fahne'
            else:
                typ = art + 'wasser'
            feats.append({'type': 'Feature', 'geometry': gj, 'properties': {'art': typ, 'abweichung_mittel': None}})
    return feats, med


def landsat_szene(its, ziel, wasser_l):
    from scipy import ndimage as ndi
    t = parse_t(its[0].properties['datetime'])
    st = qa = None
    for it in its:
        st = lies_auf_gitter(it.assets['lwir11'].href, GL, 90, ziel=st, skala=0.00341802, offset=149.0 - 273.15, nodata_werte=(0,))
        qa = lies_auf_gitter(it.assets['qa_pixel'].href, GL, 90, 'nearest', ziel=qa, nodata_werte=(1,))
    q = np.nan_to_num(qa, nan=1).astype('int64')
    klar = ((q & 0b11111) == 0) & ((q >> 7) & 1 == 1)  # keine Füllung, Wolke, Rand, Zirrus, Schatten; Wasser-Bit
    gueltig = klar & wasser_l & np.isfinite(st) & (st > -2) & (st < 35)
    gueltig = ndi.binary_erosion(gueltig, iterations=1)  # Mischpixel an Wolken- und Uferrand weg
    anteil = float(gueltig.sum() / max(wasser_l.sum(), 1))
    sst = np.where(gueltig, st, np.nan)
    key = t.strftime('%Y%m%dT%H%M')
    d = os.path.join(ziel, 'sst')
    s = dict(key=key, zeit=iso(t), plattform=its[0].properties.get('platform'), id=its[0].id, sensor='Landsat TIRS (Collection 2 Level-2 ST)',
             klar_anteil=round(anteil, 3), wolken_pct=round(float(np.mean([i.properties.get('eo:cloud_cover', 0) for i in its])), 1))
    if anteil < 0.03:
        s['ergebnis'] = 'wolken'
        return s
    s['raster'] = dict(GL.meta(100), datei=schreibe_raster(os.path.join(d, f'landsat_{key}.i16.gz'), sst, 100))
    fe = ordne_fronten(fronten(st, GL, gueltig, low=0.35, high=0.7, sigma=2.0, min_km=2.0, sensor='Landsat 100 m'), st, GL, gueltig)
    zu, med = zungen(st, GL, gueltig)
    schreibe_json(os.path.join(d, f'fronten_{key}.geojson'), fc(fe + zu))
    s.update(fronten=f'fronten_{key}.geojson', n_fronten=len(fe), median=round(med, 2), ergebnis='ok')
    return s


def slstr_szene(it, ziel, wasser_s):
    t = parse_t(it.properties['datetime'])
    f = h5_url(it.assets['l2p'].href)
    la, lo = f['lat'][:], f['lon'][:]
    sel = (la > BOX['lat_min'] - 0.05) & (la < BOX['lat_max'] + 0.05) & (lo > BOX['lon_min'] - 0.05) & (lo < BOX['lon_max'] + 0.05)
    if not sel.any():
        raise RuntimeError('Ausschnitt nicht im Schwad')
    r, c = np.nonzero(sel)
    r0, r1, c0, c1 = r.min(), r.max() + 1, c.min(), c.max() + 1
    sstv = f['sea_surface_temperature']
    sl = (0, slice(r0, r1), slice(c0, c1)) if sstv.ndim == 3 else (slice(r0, r1), slice(c0, c1))
    sst = h5_wert(sstv, sl) - 273.15
    ql = f['quality_level'][sl]
    bias = h5_wert(f['sses_bias'], sl) if 'sses_bias' in f else 0
    sst = np.where(ql >= 4, sst - np.nan_to_num(bias), np.nan)
    g = binne(la[r0:r1, c0:c1], lo[r0:r1, c0:c1], sst, GS)
    g[~wasser_s] = np.nan
    anteil = float(np.isfinite(g).sum() / max(wasser_s.sum(), 1))
    key = t.strftime('%Y%m%dT%H%M')
    d = os.path.join(ziel, 'sst')
    s = dict(key=key, zeit=iso(t), plattform=it.properties.get('platform'), id=it.id, sensor='Sentinel-3 SLSTR (L2P WST, 1 km)',
             klar_anteil=round(anteil, 3), wolken_pct=round(float(it.properties.get('eo:cloud_cover', 0)), 1))
    if anteil < 0.05:
        s['ergebnis'] = 'wolken'
        return s
    s['raster'] = dict(GS.meta(100), datei=schreibe_raster(os.path.join(d, f'slstr_{key}.i16.gz'), g, 100))
    gueltig = np.isfinite(g)
    fe = ordne_fronten(fronten(np.nan_to_num(g), GS, gueltig, low=0.06, high=0.12, sigma=0.8, min_km=4, sensor='SLSTR 1 km'),
                       np.nan_to_num(g), GS, gueltig)
    schreibe_json(os.path.join(d, f'fronten_{key}.geojson'), fc(fe))
    s.update(fronten=f'fronten_{key}.geojson', n_fronten=len(fe), median=round(float(np.nanmedian(g)), 2), ergebnis='ok')
    return s


def produkt_sst(ziel):
    d = os.path.join(ziel, 'sst')
    os.makedirs(d, exist_ok=True)
    meta = lies_json(os.path.join(d, 'meta.json'), {'landsat': [], 'slstr': []})
    if meta.get('version') != VERSION['sst']:
        meta['landsat'], meta['slstr'] = [], []
    meta['version'] = VERSION['sst']
    wl, ws = wassermaske(ziel, GL), wassermaske(ziel, GS)
    neu = 0
    fertig = {s['id'] for s in meta['landsat']}
    items = stac_suche('landsat-c2-l2', tage=int(os.environ.get('SAT_TAGE_LS', 24)),
                       extra={'eo:cloud_cover': {'lt': 80}, 'platform': {'in': ['landsat-8', 'landsat-9']}})
    termine = {}
    for i in items:
        termine.setdefault(i.properties['datetime'][:10] + i.properties.get('landsat:wrs_path', ''), []).append(i)
    for k, its in sorted(termine.items(), reverse=True)[:BEHALTEN]:
        its.sort(key=lambda i: i.id)
        if its[0].id in fertig:
            continue
        try:
            s = landsat_szene(its, ziel, wl)
            meta['landsat'].append(s); neu += 1
            melde(f'sst landsat {s["zeit"]}: {s["ergebnis"]}, klar {s["klar_anteil"]:.0%}, {s.get("n_fronten", 0)} Fronten')
        except Exception as e:
            melde(f'sst landsat {k}: {type(e).__name__}: {str(e)[:160]}')
    fertig = {s['id'] for s in meta['slstr']}
    items = stac_suche('sentinel-3-slstr-wst-l2-netcdf', tage=3, extra={'eo:cloud_cover': {'lt': 90}})
    items.sort(key=lambda i: i.properties['datetime'], reverse=True)
    n = 0
    for it in items:
        if n >= 2:
            break
        if it.id in fertig:
            n += 1
            continue
        try:
            s = slstr_szene(it, ziel, ws)
            meta['slstr'].append(s); neu += 1; n += 1
            melde(f'sst slstr {s["zeit"]}: {s["ergebnis"]}, klar {s["klar_anteil"]:.0%}')
        except Exception as e:
            melde(f'sst slstr {it.id[:40]}: {type(e).__name__}: {str(e)[:120]}')
    for k in ('landsat', 'slstr'):
        meta[k] = aufraeumen(d, meta[k], lambda s: [s.get('raster', {}).get('datei'), s.get('fronten')])
    meta.update(stand=iso(JETZT), methode='Fronten: Canny auf geglätteter SST, Schwellen 0,35/0,7 °C/km (Landsat, Linien ab 2 km) bzw. '
                                         '0,06/0,12 °C/km (SLSTR), Linien ab 1 km bzw. 4 km')
    schreibe_json(os.path.join(d, 'meta.json'), meta)
    return meta, neu


# ---------------------------------------------------------------- Flussfahnen (Sentinel-2, letzte klare Aufnahme)
def produkt_fahne(ziel):
    from scipy import ndimage as ndi
    d = os.path.join(ziel, 'fahne')
    os.makedirs(d, exist_ok=True)
    meta = lies_json(os.path.join(d, 'meta.json'), {'szenen': []})
    fertig = {s['termin'] for s in meta['szenen']}
    w = wassermaske(ziel, G60)
    items = stac_suche('sentinel-2-l2a', tage=int(os.environ.get('SAT_TAGE_S2', 12)), extra={'eo:cloud_cover': {'lt': 60}})
    termine = s2_termine(items)
    neu = 0
    for k in sorted(termine, reverse=True)[:3]:
        if k in fertig:
            continue
        its = termine[k]
        t = parse_t(its[0].properties['datetime'])
        sz = s2_szene(its, G60, ('B04', 'B08', 'SCL'))
        klar = np.isin(sz['SCL'], [6]) & w & np.isfinite(sz['B04']) & (sz['B08'] < 0.08)
        anteil = float(klar.sum() / max(w.sum(), 1))
        s = dict(termin=k, key=t.strftime('%Y%m%dT%H%M'), zeit=iso(t), plattform=its[0].properties.get('platform'),
                 sensor='Sentinel-2 MSI L2A (60 m)', klar_anteil=round(anteil, 3))
        if anteil < 0.25:
            s['ergebnis'] = 'wolken'
            meta['szenen'].append(s); neu += 1
            melde(f'fahne {k}: Wolken (klar {anteil:.0%})')
            continue
        rho = np.clip(sz['B04'], 0, 0.15)
        tsm = 355.85 * rho / (1 - rho / 0.1728)  # Nechad et al. 2010, 665 nm, g/m³
        tsm = np.where(klar, tsm, np.nan)
        lo = G60.lons()[None, :] * np.ones((G60.nlat, 1))
        schelf = klar & (lo < -9.0)
        hg = float(np.nanmedian(tsm[schelf])) if schelf.sum() > 200 else float(np.nanpercentile(tsm[klar], 20))
        schwelle = max(3.0, 2.5 * hg)
        sm = ndi.gaussian_filter(np.nan_to_num(tsm, nan=hg), 1.5)
        fahne = klar & (sm > schwelle)
        fahne = ndi.binary_opening(fahne, iterations=1)
        polys = maske_zu_polygonen(fahne, G60, toleranz_grad=0.0008, min_flaeche_px=int(0.3 / (0.067 * 0.062)))
        feats = []
        for gj, sh in polys:
            c = sh.representative_point()
            feats.append({'type': 'Feature', 'geometry': gj, 'properties': {
                'art': 'fahne', 'ria': ria_von(c.y, c.x),
                'flaeche_km2': round(sh.area * 111.2 ** 2 * math.cos(math.radians(c.y)), 2)}})
        # Rand der Fahnen als Linien (für frontAt)
        rand = fahne & ~ndi.binary_erosion(fahne) & ~ndi.binary_dilation(~w & ~klar, iterations=1)
        rand &= ndi.binary_erosion(w, iterations=2)
        for kette in linien_aus_skelett(rand, min_px=10):
            co = kette_zu_linie(G60, kette, 1.0)
            if len(co) >= 2 and laenge_km(co) >= 1:
                feats.append({'type': 'Feature', 'geometry': {'type': 'LineString', 'coordinates': co},
                              'properties': {'art': 'fahnenrand', 'laenge_km': round(laenge_km(co), 2)}})
        try:
            regen = om_regen(t)
        except Exception:
            regen = None
        s.update(raster=dict(G60.meta(10), datei=schreibe_raster(os.path.join(d, f'tsm_{s["key"]}.i16.gz'), tsm, 10),
                             einheit='Schwebstoff g/m³ (Nechad 2010, 665 nm)'),
                 polygone=f'fahne_{s["key"]}.geojson', hintergrund=round(hg, 2), schwelle=round(schwelle, 2),
                 flaeche_km2=round(sum(f['properties'].get('flaeche_km2', 0) for f in feats), 1), regen_3t_mm=regen, ergebnis='ok')
        schreibe_json(os.path.join(d, s['polygone']), fc(feats))
        meta['szenen'].append(s); neu += 1
        melde(f'fahne {k}: Fahnen {s["flaeche_km2"]} km², Schwelle {schwelle:.1f} g/m³, Regen {regen}')
    meta['szenen'] = aufraeumen(d, meta['szenen'], lambda s: [s.get('raster', {}).get('datei'), s.get('polygone')])
    meta.update(stand=iso(JETZT), methode='Schwebstoff nach Nechad et al. (2010) aus der roten Reflexion; Fahne = über '
                                         'max(3 g/m³, 2,5 × Schelfhintergrund)')
    schreibe_json(os.path.join(d, 'meta.json'), meta)
    return meta, neu


# ---------------------------------------------------------------- Algenblüte (Sentinel-3 OLCI WFR)
GO = Gitter(0.003, 0.004)


def olci_szene(it, ziel, wasser_o):
    t = parse_t(it.properties['datetime'])
    tg = h5_url(it.assets['tie-geo-coordinates'].href)
    tla = tg['latitude'][:] * 1e-6
    tlo = tg['longitude'][:] * 1e-6
    sub = int(np.asarray(tg.attrs.get('ac_subsampling_factor', 64)).ravel()[0])
    sel = (tla > BOX['lat_min'] - 0.1) & (tla < BOX['lat_max'] + 0.1) & (tlo > BOX['lon_min'] - 0.1) & (tlo < BOX['lon_max'] + 0.1)
    if not sel.any():
        raise RuntimeError('Ausschnitt nicht im Schwad')
    r, c = np.nonzero(sel)
    r0, r1 = max(0, r.min() - 2), r.max() + 3
    c0, c1 = max(0, (c.min() - 1) * sub), (c.max() + 2) * sub
    sl = (slice(r0, r1), slice(c0, c1))
    geo = h5_url(it.assets['geo-coordinates'].href)
    la, lo = h5_wert(geo['latitude'], sl), h5_wert(geo['longitude'], sl)
    def refl(n):
        f = h5_url(it.assets[f'oa{n:02d}-reflectance'].href)
        return h5_wert(f[f'Oa{n:02d}_reflectance'], sl)
    r681, r709, r753 = refl(10), refl(11), refl(12)
    chl = 10 ** h5_wert(h5_url(it.assets['chl-nn'].href)['CHL_NN'], sl)
    wq = h5_url(it.assets['wqsf'].href)['WQSF']
    fl = wq[sl].astype('uint64')
    masks = np.asarray(wq.attrs['flag_masks']).ravel().astype('uint64')
    mean = wq.attrs['flag_meanings']
    mean = (mean.decode() if isinstance(mean, bytes) else str(mean)).split()
    bits = dict(zip(mean, masks))
    schlecht = np.zeros(fl.shape, bool)
    for k in ('INVALID', 'LAND', 'CLOUD', 'CLOUD_AMBIGUOUS', 'CLOUD_MARGIN', 'SNOW_ICE', 'SUSPECT', 'HISOLZEN', 'SATURATED',
              'HIGHGLINT', 'AC_FAIL', 'WHITECAPS', 'CLOUD_SHADOW'):
        if k in bits:
            schlecht |= (fl & bits[k]) != 0
    chl_bad = schlecht | ((fl & bits.get('OCNN_FAIL', np.uint64(0))) != 0)
    mci = r709 - r681 - (r753 - r681) * (708.75 - 681.25) / (753.75 - 681.25)
    mci = np.where(schlecht, np.nan, mci)
    chl = np.where(chl_bad, np.nan, chl)
    adj = (fl & bits.get('ADJAC', np.uint64(0))) != 0
    gm = binne(la, lo, mci, GO)
    gc = binne(la, lo, chl, GO)
    ga = binne(la, lo, adj.astype(float), GO)
    gm[~wasser_o] = np.nan; gc[~wasser_o] = np.nan
    anteil = float(np.isfinite(gm).sum() / max(wasser_o.sum(), 1))
    key = t.strftime('%Y%m%dT%H%M')
    s = dict(key=key, zeit=iso(t), plattform=it.properties.get('platform'), id=it.id,
             sensor='Sentinel-3 OLCI (L2 WFR, 300 m)', klar_anteil=round(anteil, 3),
             wolken_pct=round(float(it.properties.get('eo:cloud_cover', 0)), 1))
    if anteil < 0.05:
        s['ergebnis'] = 'wolken'
        return s
    # Stufe: 1 erhöht (Chl ≥ 5 mg/m³ oder MCI ≥ 0,0003 sr⁻¹), 2 Blütenhinweis (Chl ≥ 10 oder MCI ≥ 0,0008 sr⁻¹)
    st = np.where(np.isfinite(gm) | np.isfinite(gc), 0.0, np.nan)
    st[(np.nan_to_num(gc) >= 5) | (np.nan_to_num(gm, nan=-1) >= 0.0003)] = 1
    st[(np.nan_to_num(gc) >= 10) | (np.nan_to_num(gm, nan=-1) >= 0.0008)] = 2
    d = os.path.join(ziel, 'bluete')
    s.update(mci=dict(GO.meta(1e6), datei=schreibe_raster(os.path.join(d, f'mci_{key}.i16.gz'), gm, 1e6), einheit='MCI sr⁻¹'),
             chl=dict(GO.meta(1000), datei=schreibe_raster(os.path.join(d, f'chl_{key}.i16.gz'), np.log10(gc), 1000),
                      einheit='log10 Chlorophyll-a mg/m³ (OLCI NN)', log10=True),
             stufe=dict(GO.meta(1), datei=schreibe_raster(os.path.join(d, f'stufe_{key}.i16.gz'), st, 1),
                        einheit='0 normal, 1 erhöht, 2 Blütenhinweis'),
             nachbar=dict(GO.meta(100), datei=schreibe_raster(os.path.join(d, f'adj_{key}.i16.gz'), np.where(np.isfinite(gm), ga, np.nan), 100),
                          einheit='Anteil Pixel mit Nachbarschaftseffekt (Küste)'),
             n_hinweis=int(np.nansum(st == 2)), n_erhoeht=int(np.nansum(st == 1)), ergebnis='ok')
    return s


def produkt_bluete(ziel):
    d = os.path.join(ziel, 'bluete')
    os.makedirs(d, exist_ok=True)
    meta = lies_json(os.path.join(d, 'meta.json'), {'szenen': []})
    fertig = {s['id'] for s in meta['szenen']}
    wo = wassermaske(ziel, GO)
    items = stac_suche('sentinel-3-olci-wfr-l2-netcdf', tage=int(os.environ.get('SAT_TAGE_OL', 4)), extra={'eo:cloud_cover': {'lt': 90}})
    items.sort(key=lambda i: i.properties['datetime'], reverse=True)
    neu = 0
    for it in items[:3]:
        if it.id in fertig:
            continue
        try:
            s = olci_szene(it, ziel, wo)
            meta['szenen'].append(s); neu += 1
            melde(f'bluete {s["zeit"]}: {s["ergebnis"]}, klar {s["klar_anteil"]:.0%}, Hinweis {s.get("n_hinweis", 0)} Zellen')
        except Exception as e:
            melde(f'bluete {it.id[:40]}: {type(e).__name__}: {str(e)[:160]}')
    meta['szenen'] = aufraeumen(d, meta['szenen'], lambda s: [s.get(k, {}).get('datei') for k in ('mci', 'chl', 'stufe', 'nachbar')])
    meta.update(stand=iso(JETZT), methode='MCI (Gower et al. 2005) aus Oa10/Oa11/Oa12 und Chlorophyll NN; Satellitenhinweis, '
                                         'keine Messung von Toxinen')
    schreibe_json(os.path.join(d, 'meta.json'), meta)
    return meta, neu


# ---------------------------------------------------------------- INTECMAR
def produkt_intecmar(ziel):
    d = os.path.join(ziel, 'intecmar')
    os.makedirs(d, exist_ok=True)
    j = hole_json('https://www.intecmar.gal/Api/EstadoZonasProducion/EstadoZonasBiotoxinas', timeout=60)
    zonen = []
    for z in j.get('estadoZonas', []):
        pre = z.get('codigo', '').split('-')[0]
        if pre not in ('VIG', 'PON', 'BAI', 'ARO'):
            continue
        zonen.append({'tipo': z.get('tipo'), 'codigo': z.get('codigo'), 'nome': z.get('nome'), 'estado': z.get('estado'),
                      'toxicidade': z.get('toxicidade') or [], 'detalle': z.get('estadoDetalle'),
                      'dende': (z.get('dataSituacionAdministrativa') or '')[:10],
                      'excepcions': [{'especie': e.get('especieNomeVulgar'), 'estado': e.get('estado')} for e in z.get('excepcions') or []]})
    if not zonen:
        raise RuntimeError('keine Zonen in der Antwort')
    ria = {'VIG': 'Vigo', 'PON': 'Pontevedra', 'BAI': 'Baiona', 'ARO': 'Arousa'}
    for z in zonen:
        z['ria'] = ria[z['codigo'].split('-')[0]]
    out = dict(stand=iso(JETZT), aktualisiert=j.get('dataActualizacion'), quelle='INTECMAR, Servizo Estado Zonas Produción (API REST)',
               zonen=zonen)
    schreibe_json(os.path.join(d, 'estado.json'), out)
    pe = sum(1 for z in zonen if z['tipo'] == 'BI_CV' and z['estado'] == 'Pechada')
    melde(f'intecmar {out["aktualisiert"]}: {len(zonen)} Zonen, davon {pe} Bateapolígonos gesperrt')
    return out, 1


# ---------------------------------------------------------------- Ablauf
def lauf(ziel):
    os.makedirs(ziel, exist_ok=True)
    index = lies_json(os.path.join(ziel, 'index.json'), {'produkte': {}})
    index['stand'] = iso(JETZT)
    neu = 0
    nur = set((os.environ.get('SAT_NUR') or 'kelp,intecmar,sar,sst,fahne,bluete').split(','))

    def schritt(name, fn, *a):
        nonlocal neu
        if name not in nur:
            return None
        t0 = time.monotonic()
        try:
            r = fn(*a)
            m, n = r if isinstance(r, tuple) else (r, 0)
            neu += n
            index['produkte'][name] = {'ok': True, 'stand': iso(JETZT), 'sek': round(time.monotonic() - t0)}
            return m
        except Exception as e:
            traceback.print_exc()
            melde(f'{name}: fehlgeschlagen ({type(e).__name__}: {str(e)[:200]})')
            alt = index['produkte'].get(name, {})
            index['produkte'][name] = dict(alt, ok=False, fehler=type(e).__name__, versucht=iso(JETZT))
            return None

    schritt('kelp', kelp_jahr, ziel)
    schritt('intecmar', produkt_intecmar, ziel)
    w = wassermaske(ziel, GSAR)
    if w is None:
        melde('Ohne Wassermaske keine weiteren Produkte.')
    else:
        schritt('sar', produkt_sar, ziel, w)
        schritt('sst', produkt_sst, ziel)
        schritt('fahne', produkt_fahne, ziel)
        schritt('bluete', produkt_bluete, ziel)
    schreibe_json(os.path.join(ziel, 'index.json'), index)
    out = os.environ.get('GITHUB_OUTPUT')
    if out:
        with open(out, 'a', encoding='utf-8') as f:
            f.write(f'veroeffentlichen={"ja" if neu else "nein"}\n')
    melde(f'neue Ergebnisse: {neu}')
    return 0


def selbsttest():
    # CMOD5.N: bekannte Größenordnung (10 m/s gegen den Wind bei 35°: etwa -11 dB) und Umkehrung
    s = cmod5n(10.0, 0.0, 35.0)
    assert -13 < 10 * math.log10(s) < -7, 10 * math.log10(s)
    assert 10 * math.log10(cmod5n(10.0, 90.0, 35.0)) < 10 * math.log10(s)
    v = cmod5n_invers(np.array([cmod5n(7.3, 40.0, 38.0)]), 40.0, 38.0)
    assert abs(v[0] - 7.3) < 0.15, v
    # Linien aus Skelett
    sk = np.zeros((20, 30), bool)
    sk[10, 2:25] = True
    sk[3:9, 5] = True
    k = linien_aus_skelett(sk, 3)
    assert sorted(len(x) for x in k) == [6, 23], [len(x) for x in k]
    # Raster schreiben und lesen
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        a = np.array([[1.25, np.nan], [3.5, -2.0]])
        schreibe_raster(os.path.join(d, 'x.i16.gz'), a, 100)
        b = lies_raster(os.path.join(d, 'x.i16.gz'), 2, 2, 100)
        assert np.isnan(b[0, 1]) and abs(b[1, 0] - 3.5) < 1e-6
    # Fronten auf einem künstlichen Sprung
    g = Gitter(0.01, 0.0125)
    x = np.full((g.nlat, g.nlon), 14.0)
    x[:, 40:] = 15.5
    fe = fronten(x, g, np.ones_like(x, bool), low=0.06, high=0.12, sigma=1.0, min_km=4)
    assert fe and abs(fe[0]['geometry']['coordinates'][0][0] - (g.lon0 + 39.5 * g.dlon)) < 0.03, fe[:1]
    ga, gb = Gitter(0.0002, 0.00025), Gitter(0.0006, 0.00075)
    m = resample_auf(np.ones((ga.nlat, ga.nlon)), ga, gb, 'mittel')
    assert m.shape == (gb.nlat, gb.nlon) and np.nanmin(m) == 1, m.shape
    w = cmod5n_invers(np.full((3, 4), cmod5n(6.0, 10.0, 35.0)), np.full((3, 4), 10.0), np.full((3, 4), 35.0))
    assert w.shape == (12,) and abs(w[5] - 6.0) < 0.15
    assert ria_von(42.24, -8.75) == 'Vigo' and ria_von(42.12, -8.85) == 'Baiona' and ria_von(42.38, -8.75) == 'Pontevedra'
    print('Selbsttest Satellit: grün')
    return 0


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == '--selbsttest':
        sys.exit(selbsttest())
    sys.exit(lauf(sys.argv[1] if len(sys.argv) > 1 else 'satellit_aus'))
