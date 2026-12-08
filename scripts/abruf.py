"""Ozeandaten für die App zuschneiden (läuft in der GitHub Action ozean.yml, nicht im Browser).

Liest scripts/produkte.json, holt je Produkt einen kleinen Ausschnitt (Kasten, Tiefen, Stunden)
und schreibt nach <ausgabe>/<produkt>/:
  meta.json                  Raster (lon0, dlon, nlon, lat0, dlat, nlat), Tiefen in m, Stunden, Faktoren
  <var>_<JJJJMMTT>.i16.gz    je Variable und UTC-Tag: Int16 little-endian, Reihenfolge [stunde][tiefe][lat][lon],
                             Wert = round(x * faktor), fehlend (Land, unter Grund) = -32768
und <ausgabe>/index.json mit Stand und Status je Produkt.
Ausnahme quelle "pdg_lonxa" (Anlandungen, keine Raster): <ausgabe>/<produkt>/lonxa.json, siehe hole_pdg_lonxa.
Ausnahme quelle "gfw" und "eog_vbd" (Fischereiaktivität, gerastert, ohne Schiffsnamen): <ausgabe>/<produkt>/aktiv.json, siehe
hole_gfw und hole_vbd. Zugang über die Secrets GFW_TOKEN bzw. EOG_USER und EOG_PASS; fehlen sie, wird nur dieses Produkt
übersprungen (Eintrag im index.json mit zugang "fehlt"), die übrigen laufen weiter.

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
import re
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


def grob_mitteln(ds, g):
    """Mittel über g x g Zellen, fehlende Werte ausgelassen; ganz leere Blöcke bleiben fehlend."""
    return ds.coarsen(latitude=g, longitude=g, boundary='trim').mean(skipna=True)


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
    g = int(p.get('grob', 1))
    if g > 1:  # feines Raster (z. B. 100 m) auf g x g Zellen mitteln; Lücken (Wolken) zählen nicht mit
        ds = grob_mitteln(ds, g)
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


# ---------------------------------------------------------------- Anlandungen je Art und Lonja (pescadegalicia.gal)
PDG = 'https://www.pescadegalicia.gal'
PDG_MES = {'xaneiro': 1, 'enero': 1, 'febreiro': 2, 'febrero': 2, 'marzo': 3, 'abril': 4, 'maio': 5, 'mayo': 5,
           'xuño': 6, 'junio': 6, 'xullo': 7, 'julio': 7, 'agosto': 8, 'setembro': 9, 'septiembre': 9,
           'outubro': 10, 'octubre': 10, 'novembro': 11, 'noviembre': 11, 'decembro': 12, 'diciembre': 12}


def _pdg_body(gruppen, von, bis, lonxas, arten, seite, groesse):
    """Abfrage wie das Formular „Principais indicadores de vendas nas lonxas“ (Notas de primeira venda)."""
    g = ['ejercicio', 'fecha', 'diaSemana', 'provincia', 'zonaAdministrativa', 'lonjaAgrupacionView', 'grupoBiologico', 'especie', 'mes']
    ix = ['fechamax', 'cantidadsum', 'importesum', 'precioMedioany', 'precioMinimomin', 'precioMaximomax', 'provinciacdt',
          'zonaAdministrativacdt', 'lonjaAgrupacionViewcdt', 'grupoBiologicocdt', 'especiecdt', 'ejerciciocdt', 'mesAgregadocdt', 'fechacdt']
    col = lambda c, on: {'updated': False, 'selected': False, 'agregated': on, 'codigo': c, 'path': ''}
    tree = lambda c, h, v: {'tipo': 'TYPE_TREE_MULTIPLE', 'codigo': c, 'path': c + '.id', 'treeHierarchy': h, 'treeNodeFinal': True, 'valor': v, 'texto': ''}
    return {'totalRegistros': '1', 'paginaActual': seite, 'tamanhoPagina': groesse, 'ordenacionList': [],
            'columnasAgregateGroups': [col(c, c in gruppen) for c in g],
            'columnasAgregateIndexes': [col(c, c == 'cantidadsum') for c in ix], 'headerOrder': [], 'mailData': {},
            'listaFiltros': [{'tipo': 'TYPE_FECHA', 'codigo': 'fecha', 'path': 'fecha', 'isDatetime': False, 'isTimeOnly': False,
                              'valorDesde': von.strftime('%d/%m/%Y'), 'valorHasta': bis.strftime('%d/%m/%Y'), 'texto': ''},
                             tree('lonjaAgrupacionViewZonaAdministrativa', ['lonjaAgrupacionViewZonaAdministrativa', 'zonaAdministrativa'], []),
                             tree('lonjaAgrupacionView', ['lonjaAgrupacionView', 'provincia'], lonxas),
                             tree('especie', ['especie', 'grupoBiologico'], arten)]}


def _pdg_tabelle(html):
    """Kopfzeile und Zeilen der Ergebnistabelle (HTML-Kommentare und Tags entfernt)."""
    import html as H
    html = re.sub(r'<!--.*?-->', '', html, flags=re.S)
    zeilen = []
    for tr in re.findall(r'<tr[^>]*>(.*?)</tr>', html, re.S):
        zellen = [H.unescape(re.sub(r'\s+', ' ', re.sub(r'<[^>]+>', ' ', z))).strip() for z in re.findall(r'<t[hd][^>]*>(.*?)</t[hd]>', tr, re.S)]
        if zellen:
            zeilen.append(zellen)
    return zeilen


def _pdg_zahl(t):
    return float(t.replace('.', '').replace(',', '.'))


def hole_pdg_lonxa(p, oeffnen=None):
    """Erstverkäufe (kg) je Tag, Lonja und Art der letzten p['tage'] Tage sowie je Monat der letzten p['jahre'] Jahre.
    Öffentliches Formular, ohne Konto: Sitzungs-Cookie und CSRF-Token holen, dann POST mit JSON, Antwort als HTML-Tabelle.
    oeffnen(req) -> Text (für den Selbsttest)."""
    import http.cookiejar
    import urllib.request
    tok = hdr = None
    if oeffnen is None:
        op = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))
        op.addheaders = [('User-Agent', 'rias-spotfinder ozeandaten (datos abiertos, 1 consulta cada 6 h)')]

        def oeffnen(req):
            with op.open(req, timeout=90) as r:
                return r.read().decode('utf-8', 'replace')
    seite0 = oeffnen(PDG + '/informe-notasventa/agregation')
    m1 = re.search(r'name="_csrf" content="([^"]+)"', seite0)
    m2 = re.search(r'name="_csrf_header" content="([^"]+)"', seite0)
    if m1 and m2:
        tok, hdr = m1.group(1), m2.group(1)
    lonxas = {v['id']: k for k, v in p['lonxas'].items()}
    namen = {v['name']: k for k, v in p['lonxas'].items()}
    arten_id = {i: a for a, v in p['arten'].items() for i in v['ids']}
    art_name = {}
    for a, v in p['arten'].items():
        for n in v['namen']:
            art_name[n] = a

    def abfrage(gruppen, von, bis):
        alle, seite = [], 1
        while True:
            body = json.dumps(_pdg_body(gruppen, von, bis, list(lonxas), list(arten_id), seite, 1000)).encode()
            h = {'Content-Type': 'application/json', 'X-Requested-With': 'XMLHttpRequest'}
            if tok:
                h[hdr] = tok
            req = urllib.request.Request(PDG + '/informe-notasventa/agregation?_referer=%252Finforme-notasventa%252Fagregation', data=body, method='POST', headers=h)
            html = oeffnen(req)
            t = _pdg_tabelle(html)
            if not t:
                raise RuntimeError('keine Tabelle in der Antwort')
            kopf, zeilen = t[0], [z for z in t[1:] if len(z) == len(t[0]) and not z[0].startswith('Tota')]
            alle += [dict(zip(kopf, z)) for z in zeilen]
            m = re.search(r'id="total-elements"[^>]*value="(\d+)"', html)
            gesamt = int(m.group(1)) if m else len(alle)
            if len(alle) >= gesamt or not zeilen or seite >= 40:
                return alle
            seite += 1

    def schluessel(z):
        lx = namen.get(z.get('Lonxa', '').strip())
        sp = z.get('Especie', '').strip()
        art = art_name.get(sp)
        if art is None:
            sp0 = sp.split(' (')[0]
            art = art_name.get(sp0)
        return lx, art

    heute = dt.date.today()
    tage, monate = {}, {}
    for z in abfrage(('fecha', 'lonjaAgrupacionView', 'especie'), heute - dt.timedelta(days=p.get('tage', 120)), heute):
        lx, art = schluessel(z)
        if not lx or not art:
            continue
        d = dt.datetime.strptime(z['Data de venda'], '%d/%m/%Y').strftime('%Y%m%d')
        kg = _pdg_zahl(z['Cantidade (kg)'])
        tage.setdefault(d, {}).setdefault(lx, {})
        tage[d][lx][art] = round(tage[d][lx].get(art, 0) + kg, 1)
    for z in abfrage(('ejercicio', 'mes', 'lonjaAgrupacionView', 'especie'), dt.date(heute.year - p.get('jahre', 5), 1, 1), heute):
        lx, art = schluessel(z)
        mo = PDG_MES.get(z.get('Mes', '').strip().lower())
        if not lx or not art or not mo:
            continue
        k = f"{int(z['Ano'])}{mo:02d}"
        kg = _pdg_zahl(z['Cantidade (kg)'])
        monate.setdefault(k, {}).setdefault(lx, {})
        monate[k][lx][art] = round(monate[k][lx].get(art, 0) + kg, 1)
    if not tage and not monate:
        raise RuntimeError('keine Zeile erkannt')
    return {'stand': dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%dT%H:%MZ'), 'titel': p['titel'], 'attribution': p['attribution'],
            'einheit': 'kg Erstverkauf', 'bis': heute.strftime('%Y%m%d'),
            'lonxas': {k: {kk: vv for kk, vv in v.items() if kk != 'id'} for k, v in p['lonxas'].items()},
            'arten': {a: {'namen': v['namen'], 'wiss': v.get('wiss', '')} for a, v in p['arten'].items()},
            'tage': tage, 'monate': monate}


# ---------------------------------------------------------------- Fischereiaktivität (gerastert, keine Schiffsnamen)
class ZugangFehlt(Exception):
    pass


def _zelle(lat, lon, d):
    """Mitte der Rasterzelle (Kantenlänge d Grad), in der der Punkt liegt."""
    import math
    return round((math.floor(lat / d) + 0.5) * d, 4), round((math.floor(lon / d) + 0.5) * d, 4)


def _kasten(p):
    w, s_, e, n = p['kasten']
    return {'type': 'Polygon', 'coordinates': [[[w, s_], [e, s_], [e, n], [w, n], [w, s_]]]}


GFW_GRUPPE = {'purse_seines': 'cerco', 'tuna_purse_seines': 'cerco', 'other_purse_seines': 'cerco', 'squid_jigger': 'angel',
              'pole_and_line': 'angel', 'set_longlines': 'angel', 'drifting_longlines': 'angel', 'trollers': 'angel',
              'trawlers': 'schlepp', 'set_gillnets': 'stellnetz', 'pots_and_traps': 'reusen'}


def hole_gfw(p, oeffnen=None):
    """Fischereiaufwand aus AIS (Global Fishing Watch, 4Wings-Bericht), Stunden je Tag, Zelle und Fanggerät-Gruppe.
    Nur gebündelt nach Fanggerät, nie je Schiff. Kleine Boote ohne AIS fehlen; Daten kommen mit einigen Tagen Verzug."""
    import urllib.request
    tok = os.environ.get('GFW_TOKEN')
    if not tok and oeffnen is None:
        raise ZugangFehlt('GFW_TOKEN')
    if oeffnen is None:
        def oeffnen(req):
            with urllib.request.urlopen(req, timeout=180) as r:
                return r.read().decode('utf-8')
    heute = dt.date.today()
    von = heute - dt.timedelta(days=p.get('tage', 60))
    q = (f"https://gateway.api.globalfishingwatch.org/v3/4wings/report?spatial-resolution=HIGH&temporal-resolution=DAILY"
         f"&group-by=GEARTYPE&datasets[0]={p.get('datensatz', 'public-global-fishing-effort:latest')}"
         f"&date-range={von.isoformat()},{heute.isoformat()}&format=JSON").replace('[', '%5B').replace(']', '%5D')
    req = urllib.request.Request(q, data=json.dumps({'geojson': _kasten(p)}).encode(), method='POST',
                                 headers={'Authorization': f'Bearer {tok}', 'Content-Type': 'application/json'})
    j = json.loads(oeffnen(req))
    d, tage = p.get('zelle', 0.02), {}
    for e in j.get('entries', []):
        for _, zeilen in e.items():
            for z in zeilen or []:
                try:
                    la, lo, h = float(z['lat']), float(z['lon']), float(z.get('hours') or 0)
                except (KeyError, TypeError, ValueError):
                    continue
                tag = str(z.get('date', ''))[:10].replace('-', '')
                if len(tag) != 8 or h <= 0:
                    continue
                g = GFW_GRUPPE.get(str(z.get('geartype', '')).lower(), 'andere')
                k = _zelle(la, lo, d) + (g,)
                tage.setdefault(tag, {})[k] = tage.setdefault(tag, {}).get(k, 0) + h
    return {'stand': dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%dT%H:%MZ'), 'titel': p.get('titel'), 'attribution': p.get('attribution'),
            'art': 'stunden', 'einheit': 'Fischereistunden (AIS)', 'zelle': d, 'gruppen': sorted(set(GFW_GRUPPE.values())) + ['andere'],
            'tage': {t: [[k[0], k[1], k[2], round(v, 2)] for k, v in sorted(z.items())] for t, z in sorted(tage.items())}}


EOG_TOKEN = 'https://eogauth.mines.edu/auth/realms/master/protocol/openid-connect/token'


def hole_vbd(p, oeffnen=None):
    """Beleuchtete Boote nachts (VIIRS Boat Detection, Earth Observation Group, Colorado School of Mines), Anzahl je Nacht und Zelle.
    Lichtfischerei (Kalmarangeln, Ringwade mit Licht) zeigt Kalmar und Köderfisch an. Anmeldung mit EOG-Konto (Passwort-Grant).
    p['basis']: Verzeichnis der täglichen CSV-Dateien; gesucht wird je Nacht eine Datei mit dJJJJMMTT im Namen."""
    import csv as _csv
    import io
    import urllib.parse
    import urllib.request
    nutzer, pw = os.environ.get('EOG_USER'), os.environ.get('EOG_PASS')
    if (not nutzer or not pw) and oeffnen is None:
        raise ZugangFehlt('EOG_USER/EOG_PASS')
    if oeffnen is None:
        def oeffnen(req):
            with urllib.request.urlopen(req, timeout=180) as r:
                return r.read().decode('utf-8', 'replace')
    t = json.loads(oeffnen(urllib.request.Request(EOG_TOKEN, method='POST', data=urllib.parse.urlencode({
        'client_id': p.get('client_id', 'eogdata_oidc'), 'client_secret': p.get('client_secret', ''),
        'username': nutzer or '', 'password': pw or '', 'grant_type': 'password'}).encode())))['access_token']
    auth = {'Authorization': f'Bearer {t}'}
    liste = oeffnen(urllib.request.Request(p['basis'], headers=auth))
    dateien = re.findall(r'href="([^"]+\.csv(?:\.gz)?)"', liste)
    w, s_, e, n = p['kasten']
    d, tage = p.get('zelle', 0.02), {}
    heute = dt.date.today()
    for k in range(1, p.get('tage', 30) + 1):
        tag = (heute - dt.timedelta(days=k)).strftime('%Y%m%d')
        f = next((x for x in dateien if f'd{tag}' in x), None)
        if not f:
            continue
        roh = oeffnen(urllib.request.Request(urllib.parse.urljoin(p['basis'], f), headers=auth))
        zahl = {}
        for z in _csv.DictReader(io.StringIO(roh)):
            try:
                la, lo, qf = float(z.get('Lat_DNB') or z['lat']), float(z.get('Lon_DNB') or z['lon']), int(float(z.get('QF_Detect') or 1))
            except (KeyError, TypeError, ValueError):
                continue
            if not (s_ <= la <= n and w <= lo <= e) or qf not in p.get('qf_boot', [1, 2, 3, 8]):
                continue
            c = _zelle(la, lo, d)
            zahl[c] = zahl.get(c, 0) + 1
        tage[tag] = [[c[0], c[1], 'licht', v] for c, v in sorted(zahl.items())]
    return {'stand': dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%dT%H:%MZ'), 'titel': p.get('titel'), 'attribution': p.get('attribution'),
            'art': 'anzahl', 'einheit': 'beleuchtete Boote je Nacht (VIIRS)', 'zelle': d, 'gruppen': ['licht'], 'tage': dict(sorted(tage.items()))}


def schreibe_lonxa(ziel, name, j):
    os.makedirs(os.path.join(ziel, name), exist_ok=True)
    with open(os.path.join(ziel, name, 'lonxa.json'), 'w', encoding='utf-8') as f:
        json.dump(j, f, ensure_ascii=False, separators=(',', ':'))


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
            if p['quelle'] in ('gfw', 'eog_vbd'):
                try:
                    j = hole_gfw(p) if p['quelle'] == 'gfw' else hole_vbd(p)
                except ZugangFehlt as z:
                    index['produkte'][name] = {'ok': False, 'zugang': 'fehlt', 'secret': str(z)}
                    melde(f'{name}: Zugang fehlt (Secret {z}), übersprungen')
                    continue
                os.makedirs(os.path.join(ziel, name), exist_ok=True)
                with open(os.path.join(ziel, name, 'aktiv.json'), 'w', encoding='utf-8') as f:
                    json.dump(j, f, ensure_ascii=False, separators=(',', ':'))
                index['produkte'][name] = {'ok': True, 'stand': j['stand'], 'tage': len(j['tage'])}
                melde(f'{name}: {len(j["tage"])} Tage')
                continue
            if p['quelle'] == 'pdg_lonxa':
                j = hole_pdg_lonxa(p)
                schreibe_lonxa(ziel, name, j)
                index['produkte'][name] = {'ok': True, 'stand': j['stand'], 'tage': len(j['tage']), 'monate': len(j['monate'])}
                melde(f'{name}: {len(j["tage"])} Tage, {len(j["monate"])} Monate')
                continue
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
    ok = sum(1 for v in index['produkte'].values() if v.get('ok'))
    setze_output('veroeffentlichen', 'ja' if ok else 'nein')
    return 0 if ok else 1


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
    # Anlandungen: Formularantwort zerlegen (Kommentare, Tausenderpunkt, Monatsnamen), Seitenwechsel
    seiten = []

    def oeffnen(req):
        if isinstance(req, str):
            return '<meta name="_csrf" content="abc"/><meta name="_csrf_header" content="X-CSRF-TOKEN"/>'
        seiten.append(req.headers.get('X-csrf-token'))
        b = json.loads(req.data)
        if any(c['agregated'] and c['codigo'] == 'fecha' for c in b['columnasAgregateGroups']):
            return ('<input id="total-elements" type="hidden" value="2"><table><tr><th>Data de venda</th><th>Lonxa</th><th>Especie</th>'
                    '<th>Cantidade (kg)</th></tr><tr><td>03/11/2026</td><td>Baiona</td><td>Sardiña</td><td><!-- x --> 1.296,10</td></tr>'
                    '<tr><td>03/11/2026</td><td>Baiona</td><td>Xarda pintada</td><td>5,20</td></tr><tr><td>Totais:</td><td></td><td></td><td>1</td></tr></table>')
        return ('<input id="total-elements" type="hidden" value="1"><table><tr><th>Ano</th><th>Lonxa</th><th>Especie</th><th>Mes</th>'
                '<th>Cantidade (kg)</th></tr><tr><td>2025</td><td>Baiona</td><td>Lura</td><td>Xaneiro</td><td>1,00</td></tr></table>')
    q = {'titel': 't', 'attribution': 'a', 'tage': 5, 'jahre': 1, 'lonxas': {'baiona': {'id': '1_1', 'name': 'Baiona'}},
         'arten': {'sardina': {'ids': ['1_315'], 'namen': ['Sardiña']}, 'caballa': {'ids': ['1_308'], 'namen': ['Xarda', 'Xarda pintada']},
                   'lura': {'ids': ['1_82'], 'namen': ['Lura']}}}
    j = hole_pdg_lonxa(q, oeffnen)
    assert j['tage']['20261103']['baiona'] == {'sardina': 1296.1, 'caballa': 5.2}, j['tage']
    assert j['monate']['202501']['baiona'] == {'lura': 1.0} and seiten == ['abc', 'abc'], (j['monate'], seiten)
    # Fischereiaktivität mit erfundenen Antworten: gerastert, gebündelt, ohne Schiffsangaben
    kasten = {'kasten': [-9.4, 41.8, -8.5, 42.7], 'zelle': 0.02, 'tage': 3}
    gfw_antwort = json.dumps({'entries': [{'public-global-fishing-effort:v3.0': [
        {'lat': 42.205, 'lon': -8.905, 'hours': 1.5, 'date': '2026-11-30', 'geartype': 'purse_seines', 'shipName': 'X'},
        {'lat': 42.215, 'lon': -8.915, 'hours': 0.5, 'date': '2026-11-30', 'geartype': 'other_purse_seines'},
        {'lat': 42.30, 'lon': -8.80, 'hours': 2, 'date': '2026-12-01', 'geartype': 'squid_jigger'}]}]})
    g = hole_gfw(kasten, lambda req: gfw_antwort)
    assert g['tage']['20261130'] == [[42.21, -8.91, 'cerco', 2.0]] and g['tage']['20261201'] == [[42.31, -8.79, 'angel', 2.0]], g['tage']
    assert 'shipName' not in json.dumps(g) and 'X' not in json.dumps(g['tage'])
    gestern = (dt.date.today() - dt.timedelta(days=1)).strftime('%Y%m%d')

    def vbd_oeffnen(req):
        u = req.full_url
        if 'token' in u:
            return json.dumps({'access_token': 'tok'})
        assert req.headers.get('Authorization') == 'Bearer tok'
        if u.endswith('/'):
            return f'<a href="VBD_npp_d{gestern}_test.csv">x</a>'
        return 'Lat_DNB,Lon_DNB,QF_Detect' + chr(10) + chr(10).join(['42.25,-8.85,1', '42.251,-8.851,2', '42.25,-8.85,10', '45.0,-8.0,1'])
    v = hole_vbd(dict(kasten, basis='https://example.org/vbd/'), vbd_oeffnen)
    assert v['tage'] == {gestern: [[42.25, -8.85, 'licht', 2]]}, v['tage']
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
    # Grobes Raster: Mittel ohne Lücken, leerer Block bleibt leer
    try:
        import xarray as xr
        a = np.arange(36, dtype='float32').reshape(1, 6, 6); a[0, 0, 0] = np.nan; a[0, 3:6, 3:6] = np.nan
        ds = xr.Dataset({'TUR': (('time', 'latitude', 'longitude'), a)}, coords={'latitude': np.arange(6.0), 'longitude': np.arange(6.0)})
        r = grob_mitteln(ds, 3)['TUR'].values
        assert r.shape == (1, 2, 2) and abs(r[0, 0, 0] - np.nanmean(a[0, :3, :3])) < 1e-5 and np.isnan(r[0, 1, 1]), r
    except ImportError:
        pass  # xarray kommt erst mit copernicusmarine
    print('Selbsttest Ozeanabruf: grün')
    return 0


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == '--selbsttest':
        sys.exit(selbsttest())
    if len(sys.argv) > 1 and sys.argv[1] == '--nur-zugang':
        sys.exit(lauf(None, nur_zugang=True))
    sys.exit(lauf(sys.argv[1] if len(sys.argv) > 1 else 'ozean_aus'))
