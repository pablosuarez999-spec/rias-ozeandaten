#!/usr/bin/env python3
"""Chlorophyll-a als Zeitreihe für die Rías Baixas (Rías Spotfinder), seit 2026-12-08.

Quellen (Copernicus Marine, Zugang über die Repository-Secrets wie bei abruf.py):
  - L4 lückengefüllt, mehrere Sensoren, 1 km, täglich: MY seit 1997-09, danach NRT. Für Jahresgang, Anomalie, Trend.
  - L3 mit Wolkenlücken, mehrere Sensoren, 1 km, täglich: MY und NRT. Für die Punkte (echte Beobachtungen).
  - L3 OLCI 300 m NRT, letzte Tage: für die Hotspots.

Gitter: 2 x 2 Bildpunkte der 1-km-Produkte (etwa 0,0208°, 2,3 km) je Zelle. Alle Werte log10(Chl) x 1000 als Int16,
-32768 = keine Messung. Ergebnis im Ordner <ziel> (Zweig chlreihe):
  meta.json            Stand, Gitter, Zeitachsen, Regionen mit Jahresgang und Trend, Hotspots
  zellen.json          je Wasserzelle: Region, Jahresgang (7 Koeffizienten), Trend
  block_<by>_<bx>.i16.gz  je 5 x 5 Zellen: [Zelle][L3 365 Tage | L4 365 Tage | L3 Monate | L4 Monate]
  ria.i16.gz           [Region][L3 alle Tage | L4 alle Tage] seit 1997-09-04
Archiv der Tageswerte (npz) liegt im Actions-Cache, damit nur neue Tage geholt werden.
"""
import datetime as dt
import gzip
import json
import os
import sys

import numpy as np

FEHLT = -32768
BOX = dict(lon_min=-9.35, lon_max=-8.55, lat_min=41.85, lat_max=42.65)
DS = {
    'l4_my': 'cmems_obs-oc_atl_bgc-plankton_my_l4-gapfree-multi-1km_P1D',
    'l4_nrt': 'cmems_obs-oc_atl_bgc-plankton_nrt_l4-gapfree-multi-1km_P1D',
    'l3_my': 'cmems_obs-oc_atl_bgc-plankton_my_l3-multi-1km_P1D',
    'l3_nrt': 'cmems_obs-oc_atl_bgc-plankton_nrt_l3-multi-1km_P1D',
    'olci': 'cmems_obs-oc_atl_bgc-plankton_nrt_l3-olci-300m_P1D',
}
START = dt.date(1997, 9, 4)
BLOCK = 5
REGIONEN = ['Arousa', 'Pontevedra', 'Vigo', 'Baiona', 'Schelf']
VERSION = 1


def region_von(lat, lon):
    """Ría für das Chlorophyll: wie ria_von in satellit.py, aber das offene Meer vor Arousa zählt zum Schelf."""
    if lat >= 42.45 and lon > -9.0:
        return 'Arousa'
    if 42.33 <= lat < 42.45 and lon > -8.95:
        return 'Pontevedra'
    if 42.08 < lat <= 42.165 and lon > -8.92:
        return 'Baiona'
    if 42.165 < lat < 42.33 and lon > -8.95:
        return 'Vigo'
    return 'Schelf'


def tag(d):
    return (d - START).days


def datum(i):
    return START + dt.timedelta(days=int(i))


# ---------------------------------------------------------------- Abruf
def hole(ds_id, von, bis):
    """Tageswerte log10(Chl) [Tage, lat, lon] (lat aufsteigend) und die Daten."""
    import copernicusmarine
    ds = copernicusmarine.open_dataset(
        dataset_id=ds_id, variables=['CHL'],
        minimum_longitude=BOX['lon_min'], maximum_longitude=BOX['lon_max'],
        minimum_latitude=BOX['lat_min'], maximum_latitude=BOX['lat_max'],
        start_datetime=von.isoformat() + 'T00:00:00', end_datetime=bis.isoformat() + 'T23:59:59')
    lat, lon = ds['latitude'].values, ds['longitude'].values
    zeiten = [dt.datetime.utcfromtimestamp(int(z) / 1e9).date() for z in ds['time'].values.astype('datetime64[ns]').astype('int64')]
    teile = []
    for i in range(0, len(zeiten), 120):  # in Stücken laden, sonst sehr große Anfragen
        a = ds['CHL'].isel(time=slice(i, i + 120)).values.astype('float32')
        teile.append(a)
    a = np.concatenate(teile) if teile else np.zeros((0, len(lat), len(lon)), 'float32')
    with np.errstate(invalid='ignore', divide='ignore'):
        a = np.where(a > 0, np.log10(a), np.nan)
    if lat[0] > lat[-1]:
        lat, a = lat[::-1], a[:, ::-1]
    return a, zeiten, lat, lon


def zellen(a, minpix):
    """2 x 2 Bildpunkte je Zelle mitteln (log), Zelle gilt ab minpix gültigen Punkten."""
    t, ny, nx = a.shape
    ny2, nx2 = ny // 2, nx // 2
    b = a[:, :ny2 * 2, :nx2 * 2].reshape(t, ny2, 2, nx2, 2)
    n = np.isfinite(b).sum(axis=(2, 4))
    with np.errstate(invalid='ignore'):
        m = np.nansum(b, axis=(2, 4)) / np.maximum(n, 1)
    m[n < minpix] = np.nan
    return m.reshape(t, ny2 * nx2).astype('float32')


def gitter(lat, lon):
    ny2, nx2 = len(lat) // 2, len(lon) // 2
    la = lat[:ny2 * 2].reshape(ny2, 2).mean(1)
    lo = lon[:nx2 * 2].reshape(nx2, 2).mean(1)
    return dict(lat0=round(float(la[0]), 6), dlat=round(float(la[1] - la[0]), 7), nlat=int(ny2),
                lon0=round(float(lo[0]), 6), dlon=round(float(lo[1] - lo[0]), 7), nlon=int(nx2),
                faktor=1000, fehlt=FEHLT, wert='log10(Chl mg/m³)', reihenfolge=['lat', 'lon'])


def in_archiv(arch, art, a, zeiten):
    for k, z in enumerate(zeiten):
        i = tag(z)
        if 0 <= i < arch[art].shape[0]:
            arch[art][i] = a[k]


def archiv_laden(pfad, ntage, ncell):
    leer = {'l3': np.full((ntage, ncell), np.nan, 'float16'), 'l4': np.full((ntage, ncell), np.nan, 'float16'), 'my_ende': -1}
    if not os.path.exists(pfad):
        return leer
    try:
        z = np.load(pfad)
        if z['l3'].shape[1] != ncell or int(z['version']) != VERSION:
            return leer
        n = min(ntage, z['l3'].shape[0])
        leer['l3'][:n] = z['l3'][:n]
        leer['l4'][:n] = z['l4'][:n]
        leer['my_ende'] = int(z['my_ende'])
    except Exception as e:  # kaputtes Archiv: neu holen
        print('Archiv unlesbar:', e)
    return leer


def archiv_schreiben(pfad, arch):
    os.makedirs(os.path.dirname(pfad) or '.', exist_ok=True)
    np.savez_compressed(pfad, l3=arch['l3'], l4=arch['l4'], my_ende=arch['my_ende'], version=VERSION)


def ende_von(ds_id):
    import copernicusmarine
    r = copernicusmarine.describe(dataset_id=ds_id, disable_progress_bar=True)
    for p in r.products:
        for d in p.datasets:
            for s in d.versions[-1].parts[0].services:
                for v in s.variables:
                    if v.short_name == 'CHL':
                        for c in v.coordinates:
                            if c.coordinate_id == 'time':
                                return dt.datetime.utcfromtimestamp(c.maximum_value / 1000).date()
    return None


# ---------------------------------------------------------------- Auswertung
def harmonische(tage):
    w = 2 * np.pi * np.array([(datum(i).timetuple().tm_yday - 1) / 365.25 for i in tage])
    return np.stack([np.ones_like(w), np.cos(w), np.sin(w), np.cos(2 * w), np.sin(2 * w), np.cos(3 * w), np.sin(3 * w)], 1)


def jahresgang(l4, letzter):
    """Je Spalte (Zelle oder Region): mittlerer Jahresgang log10(Chl) als Mittel plus drei Harmonische,
    angepasst an alle vollen Jahre 1998 bis zum letzten vollen Jahr. Rückgabe [7, n]."""
    j1 = datum(letzter).year - 1
    i0, i1 = tag(dt.date(1998, 1, 1)), min(tag(dt.date(j1, 12, 31)), letzter)
    t = np.arange(i0, i1 + 1)
    X = harmonische(t)
    Y = l4[i0:i1 + 1].astype('float64')
    k = np.full((7, Y.shape[1]), np.nan)
    for j in range(Y.shape[1]):
        ok = np.isfinite(Y[:, j])
        if ok.sum() > 365 * 3:
            k[:, j] = np.linalg.lstsq(X[ok], Y[ok, j], rcond=None)[0]
    return k


def monate(a, mindest):
    """Monatsmittel ab 1997-09: [Monate, n]; Monat zählt ab mindest gültigen Tagen."""
    n = a.shape[0]
    keys = []
    for i in range(n):
        d = datum(i)
        keys.append((d.year - 1997) * 12 + d.month - 9)
    keys = np.array(keys)
    nm = keys.max() + 1
    out = np.full((nm, a.shape[1]), np.nan, 'float32')
    for m in range(nm):
        sel = a[keys == m].astype('float32')
        if not len(sel):
            continue
        c = np.isfinite(sel).sum(0)
        with np.errstate(invalid='ignore'):
            v = np.nansum(sel, 0) / np.maximum(c, 1)
        v[c < mindest] = np.nan
        out[m] = v
    return out


def trend(l4m, koeff, letzter):
    """Linearer Trend der Monatsanomalie (log10) ab 1998-01 bis zum letzten vollen Monat.
    Fehler mit Autokorrelation 1. Ordnung (effektive Anzahl). Rückgabe: % je Jahr und ±, je Spalte."""
    d_l = datum(letzter)
    m0 = (1998 - 1997) * 12 + 1 - 9
    m1 = (d_l.year - 1997) * 12 + d_l.month - 9 - 1
    ms = np.arange(m0, m1 + 1)
    mitte = [dt.date(1997 + (m + 8) // 12, (m + 8) % 12 + 1, 15) for m in ms]
    X = harmonische([tag(d) for d in mitte])
    x = np.array([(d - dt.date(1998, 1, 1)).days / 365.25 for d in mitte])
    pct, se = np.full(l4m.shape[1], np.nan), np.full(l4m.shape[1], np.nan)
    for j in range(l4m.shape[1]):
        if not np.isfinite(koeff[0, j]):
            continue
        y = l4m[ms, j] - X @ koeff[:, j]
        ok = np.isfinite(y)
        if ok.sum() < 60:
            continue
        xx, yy = x[ok], y[ok]
        A = np.stack([np.ones_like(xx), xx], 1)
        b, res, *_ = np.linalg.lstsq(A, yy, rcond=None)
        r = yy - A @ b
        n = len(yy)
        r1 = float(np.corrcoef(r[:-1], r[1:])[0, 1]) if n > 3 else 0.0
        r1 = min(max(r1, 0.0), 0.95)
        neff = n * (1 - r1) / (1 + r1)
        s2 = (r @ r) / max(neff - 2, 1)
        sb = np.sqrt(s2 / ((xx - xx.mean()) @ (xx - xx.mean())))
        pct[j] = (10 ** b[1] - 1) * 100
        se[j] = np.log(10) * sb * 10 ** b[1] * 100
    return pct, se


def klima_wert(koeff, i):
    return harmonische([i])[0] @ koeff


def hotspots(l3, letzter, g, wasser, koeff_z, nmax=8, abstand_km=3.0):
    """Zellen mit dem höchsten Chlorophyll der letzten 1 bis 3 wolkenfreien Tage (L3 mehrere Sensoren, 1 km, Zellen
    2,3 km; OLCI 300 m allein zeigt an der Küste oft über 100 mg/m³ und taugt dafür nicht). Je Zelle die jüngste Messung;
    lokales Maximum (3 x 3 Zellen); 1 bis 30 mg/m³; mindestens 1,25-fach über dem Umfeld (5 x 5 Zellen ohne die Mitte)
    und mindestens 1,5-fach über dem Jahresgang oder dem Umfeld; höchstens nmax mit Mindestabstand."""
    from scipy import ndimage
    ny, nx = g['nlat'], g['nlon']
    wm = np.zeros(ny * nx, bool); wm[wasser] = True; wm = wm.reshape(ny, nx)
    K = np.full((7, ny * nx), np.nan); K[:, wasser] = koeff_z; K = K.reshape(7, ny, nx)
    tage = [k for k in range(max(0, letzter - 6), letzter + 1) if np.isfinite(l3[k].reshape(ny, nx)[wm]).sum() >= 0.3 * wm.sum()]
    info = {'tage_klar': [datum(k).isoformat() for k in tage[-3:]], 'tage_geprueft': 7, 'sensor': 'L3 mehrere Sensoren 1 km'}
    if not tage:
        info['ergebnis'] = 'wolken'
        return [], info
    comp = np.full((ny, nx), np.nan); wann = np.full((ny, nx), -1)
    for k in tage[-3:]:
        v = l3[k].reshape(ny, nx); ok = np.isfinite(v) & wm
        comp[ok] = v[ok]; wann[ok] = k
    klima = np.full((ny, nx), np.nan)
    for y, x in zip(*np.nonzero(np.isfinite(comp))):
        klima[y, x] = klima_wert(K[:, y, x], int(wann[y, x]))
    an = comp - klima
    if np.isfinite(an).sum() > 20:  # ganze Aufnahme über normal: Hinweis auf Szeneneffekt
        info['szene_faktor'] = round(float(10 ** np.nanmedian(an)), 2)
    v = np.nan_to_num(comp); w = np.isfinite(comp).astype(float)
    um = (ndimage.uniform_filter(v, 5) * 25 - v) / np.maximum(ndimage.uniform_filter(w, 5) * 25 - w, 1e-6)
    um[(ndimage.uniform_filter(w, 5) * 25 - w) < 4] = np.nan
    gmax = ndimage.maximum_filter(np.nan_to_num(comp, nan=-9), 3)
    kand = np.isfinite(comp) & (comp >= gmax - 1e-9) & (comp >= 0) & (comp <= np.log10(30))
    liste = []
    for y, x in zip(*np.nonzero(kand)):
        au = float(comp[y, x] - um[y, x]) if np.isfinite(um[y, x]) else None
        ak = float(an[y, x]) if np.isfinite(an[y, x]) else None
        if au is None or au < np.log10(1.25) or max(au, ak if ak is not None else -9) < np.log10(1.5):
            continue
        la, lo = g['lat0'] + y * g['dlat'], g['lon0'] + x * g['dlon']
        liste.append(dict(lat=round(la, 5), lon=round(lo, 5), chl=round(10 ** float(comp[y, x]), 2), datum=datum(int(wann[y, x])).isoformat(),
                          faktor_klima=round(10 ** ak, 2) if ak is not None else None, faktor_umfeld=round(10 ** au, 2),
                          zelle=int(y * nx + x), region=region_von(la, lo)))
    liste.sort(key=lambda h: -h['chl'])
    out = []
    for h in liste:
        if all(np.hypot((h['lat'] - o['lat']) * 111.2, (h['lon'] - o['lon']) * 111.2 * np.cos(np.radians(h['lat']))) >= abstand_km for o in out):
            out.append(h)
        if len(out) >= nmax:
            break
    info['ergebnis'] = 'ok'
    return out, info


def regionen_tage(rl4, letzter, ab=dt.date(2016, 1, 1)):
    """Tagesmittel log10(Chl) aus L4 (lückengefüllt) je Region ab 2016-01-01 bis zum letzten Tag mit Daten,
    für das Köderfisch-Modell. werte[i][r] = Tag start + i, Region regionen[r]; null = kein Wert."""
    i0 = tag(ab)
    w = [[None if not np.isfinite(v) else round(float(v), 3) for v in rl4[i]] for i in range(i0, letzter + 1)]
    return dict(start=ab.isoformat(), ende=datum(letzter).isoformat(), regionen=REGIONEN, wert='log10(Chl mg/m³), L4 lückengefüllt, Mittel aller Wasserzellen der Region',
                quelle='Copernicus OCEANCOLOUR_ATL_BGC_L4_MY_009_118 bis my_ende, danach L4_NRT_009_116', werte=w)


def i16(a):
    a = np.asarray(a, 'float64')
    q = np.where(np.isfinite(a), np.clip(np.round(np.nan_to_num(a) * 1000), -32767, 32767), FEHLT)
    return q.astype('<i2')


def schreibe_gz(pfad, a):
    with open(pfad, 'wb') as f:
        f.write(gzip.compress(i16(a).tobytes(), 9))


# ---------------------------------------------------------------- Lauf
def lauf(ziel, archiv):
    heute = dt.datetime.now(dt.timezone.utc).date()
    ntage = tag(heute) + 1
    # Gitter aus einem kurzen Abruf bestimmen
    a, z, lat, lon = hole(DS['l4_nrt'], heute - dt.timedelta(days=3), heute)
    g = gitter(lat, lon)
    ncell = g['nlat'] * g['nlon']
    arch = archiv_laden(archiv, ntage, ncell)
    my_ende = ende_von(DS['l4_my']) or (heute - dt.timedelta(days=40))
    von = datum(arch['my_ende'] + 1) if arch['my_ende'] >= 0 else START
    # MY nachholen, jahresweise
    j = von
    while j <= my_ende:
        bis = min(dt.date(j.year, 12, 31), my_ende)
        for art, minpix in (('l4', 1), ('l3', 2)):
            x, zz, *_ = hole(DS[art + '_my'], j, bis)
            in_archiv(arch, art, zellen(x, minpix).astype('float16'), zz)
        print(f'MY {j} bis {bis}', flush=True)
        arch['my_ende'] = tag(bis)
        if bis.year % 4 == 0:  # zwischendurch sichern, falls der Lauf abbricht
            archiv_schreiben(archiv, arch)
        j = bis + dt.timedelta(days=1)
    arch['my_ende'] = max(arch['my_ende'], tag(my_ende))
    archiv_schreiben(archiv, arch)
    # NRT danach (nicht archiviert, jedes Mal frisch)
    l3 = arch['l3'].astype('float32')
    l4 = arch['l4'].astype('float32')
    nv = my_ende + dt.timedelta(days=1)
    for art, minpix in (('l4', 1), ('l3', 2)):
        try:
            x, zz, *_ = hole(DS[art + '_nrt'], nv, heute)
            for k, d in enumerate(zz):
                if 0 <= tag(d) < ntage:
                    (l4 if art == 'l4' else l3)[tag(d)] = zellen(x[k:k + 1], minpix)[0]
        except Exception as e:
            print('NRT', art, 'fehlt:', e)
    letzter = int(np.nonzero(np.isfinite(l4).any(1))[0].max())
    l3, l4 = l3[:letzter + 1], l4[:letzter + 1]
    wasser = np.nonzero(np.isfinite(l4).sum(0) > 0.5 * l4.shape[0])[0]
    widx = {int(c): k for k, c in enumerate(wasser)}
    cl = [(g['lat0'] + (c // g['nlon']) * g['dlat'], g['lon0'] + (c % g['nlon']) * g['dlon']) for c in wasser]
    reg = [region_von(la, lo) for la, lo in cl]
    # Jahresgang, Monate, Trend je Wasserzelle
    kz = jahresgang(l4[:, wasser], letzter)
    l3m_all, l4m_all = monate(l3, 3), monate(l4, 15)
    pz, sz = trend(l4m_all[:, wasser], kz, letzter)
    # Regionen: Mittel der Zellen (log), L3 nur bei mindestens 30 % Abdeckung
    rl3 = np.full((letzter + 1, len(REGIONEN)), np.nan, 'float32')
    rl4 = np.full((letzter + 1, len(REGIONEN)), np.nan, 'float32')
    for r, name in enumerate(REGIONEN):
        cols = wasser[[k for k, x in enumerate(reg) if x == name]]
        if not len(cols):
            continue
        with np.errstate(invalid='ignore'):
            rl4[:, r] = np.nanmean(l4[:, cols], 1)
            c = np.isfinite(l3[:, cols]).sum(1)
            v = np.nansum(l3[:, cols], 1) / np.maximum(c, 1)
        v[c < 0.3 * len(cols)] = np.nan
        rl3[:, r] = v
    kr = jahresgang(rl4, letzter)
    pr, sr = trend(monate(rl4, 15), kr, letzter)
    # Hotspots aus den letzten wolkenfreien Tagen
    hs, hinfo = hotspots(l3, letzter, g, wasser, kz)
    # Schreiben
    os.makedirs(ziel, exist_ok=True)
    for f in os.listdir(ziel):
        if f.startswith('block_') or f in ('ria.i16.gz',):
            os.remove(os.path.join(ziel, f))
    n365 = 365
    i0 = letzter + 1 - n365
    seg = lambda a: a[i0:] if i0 >= 0 else np.concatenate([np.full((-i0, a.shape[1]), np.nan, 'float32'), a])
    d3, d4 = seg(l3), seg(l4)
    nby, nbx = -(-g['nlat'] // BLOCK), -(-g['nlon'] // BLOCK)
    bloecke = []
    wset = set(int(c) for c in wasser)
    for by in range(nby):
        for bx in range(nbx):
            cells = [(by * BLOCK + y) * g['nlon'] + bx * BLOCK + x for y in range(BLOCK) for x in range(BLOCK)
                     if by * BLOCK + y < g['nlat'] and bx * BLOCK + x < g['nlon']]
            if not any(c in wset for c in cells):
                continue
            rows = []
            for y in range(BLOCK):
                for x in range(BLOCK):
                    yy, xx = by * BLOCK + y, bx * BLOCK + x
                    if yy < g['nlat'] and xx < g['nlon'] and (yy * g['nlon'] + xx) in wset:
                        c = yy * g['nlon'] + xx
                        rows.append(np.concatenate([d3[:, c], d4[:, c], l3m_all[:, c], l4m_all[:, c]]))
                    else:
                        rows.append(np.full(2 * n365 + 2 * l3m_all.shape[0], np.nan, 'float32'))
            schreibe_gz(os.path.join(ziel, f'block_{by}_{bx}.i16.gz'), np.stack(rows))
            bloecke.append(f'{by}_{bx}')
    schreibe_gz(os.path.join(ziel, 'ria.i16.gz'), np.concatenate([rl3.T, rl4.T], 1))
    with open(os.path.join(ziel, 'regionen_tage.json'), 'w', encoding='utf-8') as f:
        json.dump(regionen_tage(rl4, letzter), f, ensure_ascii=False, separators=(',', ':'))
    r3 = lambda v: None if not np.isfinite(v) else round(float(v), 3)
    zell = dict(zellen=[int(c) for c in wasser], region=reg,
                koeff=[[r3(x) for x in kz[:, k]] for k in range(len(wasser))],
                trend=[[r3(pz[k]), r3(sz[k])] for k in range(len(wasser))])
    with open(os.path.join(ziel, 'zellen.json'), 'w', encoding='utf-8') as f:
        json.dump(zell, f, ensure_ascii=False, separators=(',', ':'))
    meta = dict(
        version=VERSION, stand=dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        start=START.isoformat(), letzter=datum(letzter).isoformat(), n_tage=letzter + 1, my_ende=my_ende.isoformat(),
        gitter=g, block=BLOCK, bloecke=bloecke, segmente=dict(l3_tage=n365, l4_tage=n365, monate=int(l3m_all.shape[0]), tage_ab=datum(letzter + 1 - n365).isoformat(), monate_ab='1997-09'),
        regionen=[dict(name=n, koeff=[r3(x) for x in kr[:, r]], trend_pct_jahr=r3(pr[r]), trend_se=r3(sr[r]),
                       mittel=r3(10 ** kr[0, r]) if np.isfinite(kr[0, r]) else None) for r, n in enumerate(REGIONEN)],
        hotspots=hs, hotspot_info=hinfo,
        jahresgang='Mittel plus drei Harmonische von log10(Chl), L4 lückengefüllt, volle Jahre 1998 bis ' + str(datum(letzter).year - 1),
        trend='linear auf Monatsanomalien L4 ab 1998-01, Fehler mit Autokorrelation 1. Ordnung',
        quellen=dict(l4=[DS['l4_my'], DS['l4_nrt']], l3=[DS['l3_my'], DS['l3_nrt']], hotspots=DS['l3_nrt']),
        attribution='E.U. Copernicus Marine Service Information: OCEANCOLOUR_ATL_BGC_L4_MY_009_118, OCEANCOLOUR_ATL_BGC_L4_NRT_009_116, OCEANCOLOUR_ATL_BGC_L3_MY_009_113, OCEANCOLOUR_ATL_BGC_L3_NRT_009_111')
    with open(os.path.join(ziel, 'meta.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, separators=(',', ':'))
    print(f'chl: bis {meta["letzter"]}, {len(wasser)} Wasserzellen, {len(bloecke)} Blöcke, Hotspots {len(hs)} ({hinfo.get("ergebnis")})')
    for r in meta['regionen']:
        print(f'  {r["name"]}: Mittel {r["mittel"]} mg/m³, Trend {r["trend_pct_jahr"]} ± {r["trend_se"]} %/Jahr')


# ---------------------------------------------------------------- Selbsttest (ohne Netz)
def selbsttest():
    rng = np.random.default_rng(1)
    n = tag(dt.date(2026, 6, 30)) + 1
    t = np.arange(n)
    X = harmonische(t)
    k_true = np.array([0.2, 0.3, -0.1, 0.05, 0.0, 0.0, 0.02])
    jahre = t / 365.25
    y = X @ k_true + np.log10(1.01) * jahre + rng.normal(0, 0.05, n)
    l4 = y[:, None].astype('float32')
    k = jahresgang(l4, n - 1)
    assert np.allclose(k[1:, 0], k_true[1:], atol=0.02), k
    p, s = trend(monate(l4, 15), k, n - 1)
    assert abs(p[0] - 1.0) < 0.3 and 0 < s[0] < 0.5, (p, s)
    # Zellen
    a = np.full((1, 4, 4), np.nan, 'float32'); a[0, 0, 0] = 1; a[0, 0, 1] = 3; a[0, 1, 0] = 2
    m = zellen(a, 2)
    assert abs(m[0, 0] - 2) < 1e-6 and np.isnan(m[0, 1])
    # Hotspot: ein Fleck mit 8 mg/m³ in 1 mg/m³ auf 10 x 10 Zellen
    g = dict(lat0=42.0, dlat=0.02, nlat=10, lon0=-9.0, dlon=0.025, nlon=10)
    wz = np.arange(100); l3 = np.zeros((10, 100), 'float32'); l3[9, 55] = np.log10(8)
    kz0 = np.zeros((7, 100))
    hs, info = hotspots(l3, 9, g, wz, kz0)
    assert len(hs) == 1 and abs(hs[0]['chl'] - 8) < 0.01 and hs[0]['zelle'] == 55 and hs[0]['faktor_klima'] == 8.0, hs
    l3[9, 55] = np.log10(40)
    assert hotspots(l3, 9, g, wz, kz0)[0] == []  # über 30 mg/m³: unplausibel
    hs2, info2 = hotspots(np.full((10, 100), np.nan, 'float32'), 9, g, wz, kz0)
    assert hs2 == [] and info2['ergebnis'] == 'wolken'
    rt = regionen_tage(np.full((tag(dt.date(2016, 1, 3)) + 1, 5), 0.25, 'float32'), tag(dt.date(2016, 1, 3)))
    assert rt['start'] == '2016-01-01' and rt['ende'] == '2016-01-03' and len(rt['werte']) == 3 and rt['werte'][0] == [0.25] * 5
    assert i16(np.array([np.nan, 1.234]))[0] == FEHLT
    assert region_von(42.5, -8.9) == 'Arousa' and region_von(42.5, -9.2) == 'Schelf' and region_von(42.24, -8.75) == 'Vigo'
    print('Selbsttest grün')


if __name__ == '__main__':
    if '--selbsttest' in sys.argv:
        selbsttest()
    else:
        lauf(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else 'archiv/chl.npz')
