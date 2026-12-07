"""Ozeandaten für die App zuschneiden (läuft in der GitHub Action ozean.yml, nicht im Browser).

Liest scripts/produkte.json, holt je Produkt einen kleinen Ausschnitt (Kasten, Tiefen, Stunden)
und schreibt nach <ausgabe>/<produkt>/:
  meta.json                  Raster (lon0, dlon, nlon, lat0, dlat, nlat), Tiefen in m, Stunden, Faktoren
  <var>_<JJJJMMTT>.i16.gz    je Variable und UTC-Tag: Int16 little-endian, Reihenfolge [stunde][tiefe][lat][lon],
                             Wert = round(x * faktor), fehlend (Land, unter Grund) = -32768
und <ausgabe>/index.json mit Stand und Status je Produkt.

Zugang: Copernicus Marine liest Name und Passwort aus den Umgebungsvariablen
COPERNICUSMARINE_SERVICE_USERNAME und COPERNICUSMARINE_SERVICE_PASSWORD (Repository-Secrets).
Fehlen sie, schreibt das Skript nichts, meldet "Zugang fehlt" und endet mit 0.

Aufruf:  python scripts/abruf.py <ausgabe>      (echter Abruf)
         python scripts/abruf.py --nur-zugang   (nur prüfen, ob die Secrets gesetzt sind)
         python scripts/abruf.py --selbsttest   (ohne Netz: erfundenes Feld schreiben und zurücklesen)
"""
import datetime as dt
import gzip
import json

import os
import sys

import numpy as np

HIER = os.path.dirname(os.path.abspath(__file__))
FEHLT = -32768
ENV_NAME = 'COPERNICUSMARINE_SERVICE_USERNAME'
ENV_PW = 'COPERNICUSMARINE_SERVICE_PASSWORD'


def melde(text):
    print(text)
    summ = os.environ.get('GITHUB_STEP_SUMMARY')
    if summ:
        with open(summ, 'a', encoding='utf-8') as f:
            f.write(text + '\n')


def setze_output(key, val):
    out = os.environ.get('GITHUB_OUTPUT')
    if out:
        with open(out, 'a', encoding='utf-8') as f:
            f.write(f'{key}={val}\n')


def zugang_da(quelle):
    if quelle == 'copernicus':
        return bool(os.environ.get(ENV_NAME)) and bool(os.environ.get(ENV_PW))
    return True


def gleichmaessig(achse):
    """Erster Wert, Schritt, Anzahl einer (fast) gleichmäßigen Achse."""
    a = np.asarray(achse, dtype=float)
    if a.size < 2:
        return float(a[0]), 0.0, int(a.size)
    d = float((a[-1] - a[0]) / (a.size - 1))
    if np.max(np.abs(np.diff(a) - d)) > abs(d) * 0.01:
        raise ValueError('Achse nicht gleichmäßig')
    return float(a[0]), d, int(a.size)


def schreibe(ziel, name, p, lon, lat, tiefe, zeiten, felder):
    """felder: {var: ndarray [stunde][tiefe][lat][lon] in physikalischen Einheiten, NaN = fehlend}."""
    os.makedirs(os.path.join(ziel, name), exist_ok=True)
    lon0, dlon, nlon = gleichmaessig(lon)
    lat0, dlat, nlat = gleichmaessig(lat)
    zeiten = [z.replace(minute=0, second=0, microsecond=0) for z in zeiten]
    tage = {}
    for i, z in enumerate(zeiten):
        tage.setdefault(z.strftime('%Y%m%d'), []).append(i)
    dateien = {}
    for var, fak in p['variablen'].items():
        a = felder[var]
        for tag, idx in tage.items():
            x = a[idx]
            if var in p.get('log10', []):
                x = np.where(x > 0, np.log10(np.where(x > 0, x, 1)), np.nan)
            x = x * fak
            q = np.where(np.isfinite(x), np.clip(np.round(x), -32767, 32767), FEHLT).astype('<i2')
            fn = f'{var}_{tag}.i16.gz'
            with open(os.path.join(ziel, name, fn), 'wb') as f:
                f.write(gzip.compress(q.tobytes(), compresslevel=9, mtime=0))
            dateien.setdefault(var, []).append(fn)
    meta = {
        'produkt': name, 'titel': p.get('titel', ''), 'attribution': p.get('attribution', ''),
        'stand': dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%dT%H:%MZ'),
        'lon0': round(lon0, 6), 'dlon': round(dlon, 8), 'nlon': nlon,
        'lat0': round(lat0, 6), 'dlat': round(dlat, 8), 'nlat': nlat,
        'tiefen': [round(float(t), 2) for t in tiefe],
        'stunden': {tag: [zeiten[i].strftime('%Y-%m-%dT%H:00Z') for i in idx] for tag, idx in tage.items()},
        'faktoren': p['variablen'], 'log10': p.get('log10', []), 'fehlt': FEHLT,
        'sensor': p.get('sensor', ''), 'algorithmus': p.get('algorithmus', ''),
        'reihenfolge': ['stunde', 'tiefe', 'lat', 'lon'], 'dateien': dateien,
    }
    with open(os.path.join(ziel, name, 'meta.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, separators=(',', ':'))
    return meta


def hole_copernicus(p):
    import copernicusmarine  # erst hier: ohne Zugang wird das Paket nicht gebraucht
    jetzt = dt.datetime.now(dt.timezone.utc).replace(minute=0, second=0, microsecond=0, tzinfo=None)
    k, t = p['kasten'], p.get('tiefe', {})
    args = dict(
        dataset_id=p['dataset_id'], variables=list(p['variablen']),
        minimum_longitude=k['lon_min'], maximum_longitude=k['lon_max'],
        minimum_latitude=k['lat_min'], maximum_latitude=k['lat_max'],
        start_datetime=(jetzt - dt.timedelta(hours=p.get('stunden_zurueck', 6))).isoformat(),
        end_datetime=(jetzt + dt.timedelta(hours=p.get('stunden_voraus', 120))).isoformat(),
    )
    if t:  # nur Produkte mit Tiefenachse
        args.update(minimum_depth=t.get('min', 0), maximum_depth=t.get('max', 0.5))
    ds = copernicusmarine.open_dataset(**args)
    lon, lat = ds['longitude'].values, ds['latitude'].values
    tiefe = ds['depth'].values if 'depth' in ds.dims else np.array([0.0])
    zeiten = [dt.datetime.utcfromtimestamp(int(z) / 1e9) for z in ds['time'].values.astype('datetime64[ns]').astype('int64')]
    felder = {}
    for var in p['variablen']:
        a = ds[var]
        if 'depth' not in a.dims:
            a = a.expand_dims('depth', axis=1)
        felder[var] = a.transpose('time', 'depth', 'latitude', 'longitude').values.astype('float32')
    return lon, lat, tiefe, zeiten, felder


def _dods_ascii(text, name):
    """Werte einer Gitter-Variable aus einer OPeNDAP-ASCII-Antwort: {zeile: [werte]} aus Zeilen '[0][i], a, b, ...'."""
    import re
    teil = text.split(name + '.' + name + '[', 1)[1].split('\n\n', 1)[0]
    return {int(m.group(1)): [float(x) for x in m.group(2).split(',')]
            for m in re.finditer(r'^\[0\]\[(\d+)\], (.*)$', teil, re.M)}


def _achse(text, name):
    """Eindimensionale Achse aus einer OPeNDAP-ASCII-Antwort (Zeile 'name[n]', darunter die Werte)."""
    teil = text.split('\n' + name + '[', 1)[1].split('\n', 2)[1]
    return np.array([float(x) for x in teil.split(',')])


def hole_pde_hfr(p, laden=None):
    """HF-Radar Galicien (Puertos del Estado, CODAR 5 MHz, 6 km, stündlich): je Stunde eine Datei auf THREDDS,
    davon per OPeNDAP nur der Kasten. Fehlende Stunden werden ausgelassen. laden(url) -> Text (für den Selbsttest)."""
    import urllib.request
    if laden is None:
        def laden(url):
            with urllib.request.urlopen(url, timeout=40) as r:
                return r.read().decode('utf-8', 'replace')
    basis = p['url']
    jetzt = dt.datetime.now(dt.timezone.utc).replace(minute=0, second=0, microsecond=0, tzinfo=None)
    k = p['kasten']
    iy = ix = None
    zeiten, us, vs = [], [], []
    import time
    ende = time.monotonic() + p.get('max_sek', 480)  # hängt der Server, nicht den ganzen Lauf aufhalten
    for h in range(p.get('stunden_zurueck', 72), -1, -1):
        if time.monotonic() > ende:
            break
        z = jetzt - dt.timedelta(hours=h)
        url0 = f"{basis}/{z:%Y}/{z:%m}/CODAR_GALI_{z:%Y_%m_%d_%H}00.nc"
        try:
            if iy is None:
                t = laden(url0 + '.ascii?lat,lon')
                la, lo = _achse(t, 'lat'), _achse(t, 'lon')
                sy = np.where((la >= k['lat_min'] - 0.06) & (la <= k['lat_max'] + 0.06))[0]
                sx = np.where((lo >= k['lon_min'] - 0.08) & (lo <= k['lon_max'] + 0.08))[0]
                iy, ix = (int(sy[0]), int(sy[-1])), (int(sx[0]), int(sx[-1]))
                lat, lon = la[iy[0]:iy[1] + 1], lo[ix[0]:ix[1] + 1]
            sel = f"[0][{iy[0]}:{iy[1]}][{ix[0]}:{ix[1]}]"
            t = laden(url0 + '.ascii?u' + sel.replace('[', '%5B').replace(']', '%5D') + ',v' + sel.replace('[', '%5B').replace(']', '%5D'))
        except Exception:
            continue  # Stunde fehlt (Datei noch nicht da oder Server kurz weg)
        a, b = _dods_ascii(t, 'u'), _dods_ascii(t, 'v')
        ny, nx = len(lat), len(lon)
        if len(a) != ny or len(b) != ny:
            continue
        u = np.array([a[i] for i in range(ny)], dtype='float32')
        v = np.array([b[i] for i in range(ny)], dtype='float32')
        bad = (u < -100) | (v < -100) | (np.hypot(u, v) > p.get('max_ms', 2.0))
        u[bad] = np.nan; v[bad] = np.nan
        zeiten.append(z); us.append(u); vs.append(v)
    if not zeiten:
        raise RuntimeError('keine Stunde erreichbar')
    felder = {'u': np.stack(us)[:, None], 'v': np.stack(vs)[:, None]}
    return lon, lat, np.array([0.0]), zeiten, felder


def lauf(ziel, nur_zugang=False):
    with open(os.path.join(HIER, 'produkte.json'), encoding='utf-8') as f:
        prods = json.load(f)['produkte']
    index = {'stand': dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%dT%H:%MZ'), 'produkte': {}}
    fehlt = [n for n, p in prods.items() if not zugang_da(p['quelle'])]
    if fehlt:
        melde(f'Zugang fehlt: Die Repository-Secrets {ENV_NAME} und {ENV_PW} sind nicht gesetzt. '
              f'Nichts abgerufen, nichts veröffentlicht ({", ".join(fehlt)}).')
        setze_output('zugang', 'fehlt')
        return 0
    setze_output('zugang', 'da')
    if nur_zugang:
        melde('Zugang vorhanden.')
        return 0
    os.makedirs(ziel, exist_ok=True)
    fehler = 0
    for name, p in prods.items():
        try:
            lon, lat, tiefe, zeiten, felder = (hole_pde_hfr(p) if p['quelle'] == 'pde_hfr' else hole_copernicus(p))
            m = schreibe(ziel, name, p, lon, lat, tiefe, zeiten, felder)
            n = sum(len(v) for v in m['stunden'].values())
            index['produkte'][name] = {'ok': True, 'stand': m['stand'], 'stunden': n, 'tiefen': len(m['tiefen'])}
            melde(f'{name}: {n} Stunden, {len(m["tiefen"])} Tiefen, {m["nlon"]}x{m["nlat"]} Zellen')
        except Exception as e:  # ein Produkt darf die anderen nicht aufhalten
            fehler += 1
            index['produkte'][name] = {'ok': False, 'fehler': type(e).__name__}
            melde(f'{name}: Abruf fehlgeschlagen ({type(e).__name__}: {str(e)[:200]})')
    with open(os.path.join(ziel, 'index.json'), 'w', encoding='utf-8') as f:
        json.dump(index, f, ensure_ascii=False, indent=1)
    setze_output('veroeffentlichen', 'ja' if fehler < len(prods) else 'nein')
    return 1 if fehler == len(prods) else 0


def selbsttest():
    import tempfile
    p = {'variablen': {'uo': 1000, 'thetao': 100, 'CHL': 1000}, 'log10': ['CHL'], 'titel': 'Test'}
    lon = -9.0 + 0.0277786 * np.arange(5)
    lat = 42.0 + 0.0277786 * np.arange(4)
    tiefe = np.array([0.49, 5.08, 21.6])
    t0 = dt.datetime(2026, 12, 7, 22)
    zeiten = [t0 + dt.timedelta(hours=h) for h in range(4)]  # über Mitternacht: zwei Tagesdateien
    uo = np.fromfunction(lambda h, z, y, x: 0.1 * h - 0.01 * z + 0.001 * x, (4, 3, 4, 5)).astype('float32')
    uo[:, 2, 0, 0] = np.nan  # unter Grund
    th = np.full((4, 3, 4, 5), 14.37, dtype='float32')
    with tempfile.TemporaryDirectory() as d:
        chl = np.full((4, 3, 4, 5), 2.0, dtype='float32'); chl[0, 0, 0, 0] = np.nan
        m = schreibe(d, 'test', p, lon, lat, tiefe, zeiten, {'uo': uo, 'thetao': th, 'CHL': chl})
        raw = gzip.decompress(open(os.path.join(d, 'test', 'CHL_20261207.i16.gz'), 'rb').read())
        c = np.frombuffer(raw, '<i2')
        assert c[0] == FEHLT and c[1] == 301, c[:3]
        assert m['nlon'] == 5 and m['nlat'] == 4 and list(m['stunden']) == ['20261207', '20261208'], m
        raw = gzip.decompress(open(os.path.join(d, 'test', 'uo_20261208.i16.gz'), 'rb').read())
        q = np.frombuffer(raw, '<i2').reshape(2, 3, 4, 5)
        assert q[0, 2, 0, 0] == FEHLT
        assert abs(q[1, 1, 2, 3] / 1000 - float(uo[3, 1, 2, 3])) < 0.0006
        raw = gzip.decompress(open(os.path.join(d, 'test', 'thetao_20261207.i16.gz'), 'rb').read())
        assert np.frombuffer(raw, '<i2')[0] == 1437
    # HF-Radar: OPeNDAP-Antwort zerlegen, fehlende Stunde auslassen, Ausreißer und Füllwerte als fehlend
    def laden(url):
        if '?lat,lon' in url:
            return 'Dataset {\n} x;\n---\nlat[3]\n41.7, 42.0, 42.3\n\nlon[2]\n-9.1, -9.0\n\n'
        if '_1200.nc' in url:
            raise OSError('404')
        return ('Dataset {\n} x;\n---\nu.u[1][3][2]\n[0][0], 0.1, -9999.0\n[0][1], 0.2, 3.5\n[0][2], 0.3, 0.0\n\n'
                'v.v[1][3][2]\n[0][0], -0.1, -9999.0\n[0][1], 0.0, 0.0\n[0][2], 0.05, 0.0\n\n')
    q = {'url': 'x', 'kasten': {'lon_min': -9.1, 'lon_max': -9.0, 'lat_min': 41.7, 'lat_max': 42.3}, 'stunden_zurueck': 23}
    lon, lat, tf, zt, ff = hole_pde_hfr(q, laden)
    assert len(zt) == 23 and ff['u'].shape == (23, 1, 3, 2), (len(zt), ff['u'].shape)
    assert abs(ff['u'][0, 0, 1, 0] - 0.2) < 1e-6 and np.isnan(ff['u'][0, 0, 0, 1]) and np.isnan(ff['u'][0, 0, 1, 1])
    # Zugang fehlt: nichts schreiben, Rückgabe 0. Still nachgestellt: ohne Ausgabe, ohne Zusammenfassung und ohne
    # Step-Output, sonst stünde im Protokoll des echten Laufs fälschlich "Zugang fehlt".
    stumm = (ENV_NAME, ENV_PW, 'GITHUB_OUTPUT', 'GITHUB_STEP_SUMMARY')
    alt = {k: os.environ.pop(k, None) for k in stumm}
    try:
        import contextlib, io
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()) as buf:
            ziel = os.path.join(d, 'aus')
            assert lauf(ziel) == 0 and not os.path.exists(ziel)
        assert 'Zugang fehlt' in buf.getvalue()
    finally:
        for k, v in alt.items():
            if v is not None:
                os.environ[k] = v
    print('Selbsttest Ozeanabruf: grün')
    return 0


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == '--selbsttest':
        sys.exit(selbsttest())
    if len(sys.argv) > 1 and sys.argv[1] == '--nur-zugang':
        sys.exit(lauf(None, nur_zugang=True))
    sys.exit(lauf(sys.argv[1] if len(sys.argv) > 1 else 'ozean_aus'))
