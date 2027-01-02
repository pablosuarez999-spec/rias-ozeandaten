# rias-ozeandaten

Zugeschnittene Ozeandaten für die private Angel-App Rías Spotfinder (Ría de Vigo, Rías Baixas).
Hier liegen nur das Abrufskript und die daraus erzeugten Dateien, keine App-Dateien und keine Zugangsdaten.

## Quelle und Lizenz

Generated using E.U. Copernicus Marine Service Information.
Es gelten die Lizenzbedingungen des Copernicus Marine Service (https://marine.copernicus.eu/user-corner/service-commitments-and-licence).
Die Daten sind unverändert bis auf den räumlichen und zeitlichen Ausschnitt und die Speicherung als ganze Zahlen.
Das Produkt `hfradar` stammt aus dem HF-Radarnetz Galicien von Puertos del Estado (öffentlicher THREDDS-Server opendap.puertos.es), Quelle: Puertos del Estado. Es misst nur auf dem Schelf; die Rías innen deckt es nicht ab.
Das Produkt `lonxa` stammt aus den öffentlichen Statistiken der Xunta de Galicia (Consellería do Mar, pescadegalicia.gal, „Principais indicadores de vendas nas lonxas“, Notas de primeira venda). Es sind Erstverkäufe, keine Fänge: Schonzeiten, Quoten, Wetter und Preis bestimmen sie mit.

| Produkt | Copernicus-Produkt | Inhalt |
|---|---|---|
| `ibi3d` | IBI_ANALYSISFORECAST_PHY_005_001 (`cmems_mod_ibi_phy_anfc_0.027deg-3D_PT1H-m`) | Strömung uo/vo, Temperatur thetao, Salz so; stündlich, 0 bis 120 m, 6 h zurück bis 120 h voraus |
| `chl_cmems_olci300` | OCEANCOLOUR_ATL_BGC_L3_NRT_009_111 (`cmems_obs-oc_atl_bgc-plankton_nrt_l3-olci-300m_P1D`) | Chlorophyll-a und Unsicherheit, täglich, letzte 31 Tage |
| `hfradar` | Puertos del Estado, HF-Radar Galicien (`radar_local_galicia`, OPeNDAP) | Gemessene Oberflächenströmung u, v (oberste 1 bis 2 m), stündlich, 6 km, letzte 72 Stunden |
| `lonxa` | Xunta de Galicia, pescadegalicia.gal | Erstverkauf in kg je Tag (letzte 120 Tage) und je Monat (5 Jahre), je Lonja der Rías Baixas und Art: Sardine, Stöcker, Makrelen, Sardelle, Sandaal, Kalmare, Sepia |
| `gfw` | Global Fishing Watch (4Wings, AIS) | Fischereistunden je Tag, Zelle 0,02° und Fanggerät-Gruppe (cerco, angel, schlepp, stellnetz, reusen, andere), letzte 60 Tage, ohne Schiffsangaben. Braucht das Secret `GFW_TOKEN` |
| `vbd` | Earth Observation Group, VIIRS Boat Detection | beleuchtete Boote je Nacht und Zelle 0,02°, letzte 30 Nächte. Braucht die Secrets `EOG_USER` und `EOG_PASS` (kostenloses EOG-Konto); Pfad `basis` nach der ersten Anmeldung prüfen |

Ausschnitt für alle Produkte: 41,85 bis 42,65 N, 9,35 bis 8,55 W.

## Satellitenmessungen (Zweig `satellit`)

Der Ablauf `Satellit` (`.github/workflows/satellit.yml`, Skript `scripts/satellit.py`) läuft alle 3 Stunden, braucht
keine Zugangsdaten und legt nur zugeschnittene Ergebnisse auf den eigenen Zweig `satellit` (ein Commit, Force-Push;
der bisherige Stand wird vorher geholt). Quellen: Microsoft Planetary Computer (Sentinel-1 RTC, Sentinel-2 L2A,
Landsat Collection 2 Level-2, Sentinel-3 SLSTR WST und OLCI WFR; Copernicus Sentinel data, USGS Landsat),
Open-Meteo (Modellwind, Wasserstand, Regen), INTECMAR (API Estado Zonas Produción).

| Ordner | Inhalt |
|---|---|
| `kelp` | Jahreskarte: Wassermaske, Makroalgen an der Oberfläche (Prozent der Niedrigwasser-Aufnahmen, 0,0002° × 0,00025°), Bateafelder |
| `sar` | Wind aus Radar (CMOD5.N, 1 km), Strömungskanten als Linien (GeoJSON) |
| `sst` | Wassertemperatur Landsat 100 m und SLSTR 1 km (°C × 100), Fronten und Zungen (GeoJSON) |
| `fahne` | Schwebstoff aus Sentinel-2 (g/m³ × 10, 60 m), Flussfahnen und Fahnenränder, Regen der 3 Tage davor |
| `bluete` | OLCI MCI, Chlorophyll (log10), Stufe des Blütenhinweises, 300 m |
| `intecmar` | Tageslage der Zonen in den Rías Vigo, Pontevedra, Baiona, Arousa |

Raster: gzip, Int16 little-endian, Reihenfolge [lat][lon], lat aufsteigend, Mittelpunkt = `lat0 + i·dlat`,
`lon0 + j·dlon`, Wert = Größe × `faktor`, fehlend = -32768. Angaben je Datei in `<ordner>/meta.json`.

## Ablauf und Format

Der Ablauf `Ozeandaten` (`.github/workflows/ozean.yml`) läuft alle 6 Stunden und legt die Dateien auf den Zweig `daten`
(immer genau ein Commit). Ohne die Secrets `COPERNICUSMARINE_SERVICE_USERNAME` und `COPERNICUSMARINE_SERVICE_PASSWORD` meldet er „Zugang fehlt“.

Zweig `daten`:
- `index.json`: Stand und Erfolg je Produkt
- `<produkt>/meta.json`: Raster (Mittelpunkt = `lat0 + i·dlat`, `lon0 + j·dlon`), Tiefen in m, Stunden je Tag, Faktoren
- `<produkt>/<var>_<JJJJMMTT>.i16.gz`: gzip, Int16 little-endian, Reihenfolge [Stunde][Tiefe][lat][lon],
  Wert = Messgröße × Faktor (bei `log10`-Variablen log10(Messgröße) × Faktor), fehlend = -32768
- `lonxa/lonxa.json`: `lonxas` (Name, Ría, Lage; `hochsee` = landet auch Fang von außerhalb der Rías), `arten`, `tage` {JJJJMMTT: {lonja: {art: kg}}}, `monate` {JJJJMM: {lonja: {art: kg}}}. Kein Eintrag heißt kein Verkauf (oder Lonja geschlossen).
- `gfw/aktiv.json`, `vbd/aktiv.json`: `einheit`, `zelle` (Grad), `gruppen`, `tage` {JJJJMMTT: [[lat, lon, gruppe, wert], ...]} mit Zellmitte. Fehlt das Secret, gibt es den Ordner nicht und `index.json` nennt `zugang: fehlt`. Nur gebündelt, nie je Schiff.

## Chlorophyll-Zeitreihe (Zweig `chlreihe`)

Ablauf `chlreihe.yml`, täglich, Skript `scripts/chlreihe.py`. Copernicus Ocean Colour Atlantik:
L4 lückengefüllt (Jahresgang, Anomalie, Trend) und L3 mit Wolkenlücken (Beobachtungen), je 1 km seit 1997-09-04,
auf Zellen von 2 x 2 Bildpunkten (etwa 2,3 km) gemittelt; OLCI 300 m NRT der letzten Tage für Hotspots.

| Datei | Inhalt |
|---|---|
| `meta.json` | Stand, Gitter, Zeitachsen, Regionen (Arousa, Pontevedra, Vigo, Baiona, Schelf) mit Jahresgang und Trend, Hotspots |
| `zellen.json` | je Wasserzelle: Region, Jahresgang (Mittel plus drei Harmonische von log10 Chl), Trend in % je Jahr mit Fehler |
| `block_<by>_<bx>.i16.gz` | je 5 x 5 Zellen: [Zelle][L3 365 Tage, L4 365 Tage, L3 Monate, L4 Monate seit 1997-09] |
| `ria.i16.gz` | [Region][L3 alle Tage, L4 alle Tage seit 1997-09-04] |
| `regionen_tage.json` | Tagesmittel log10(Chl) aus L4 je Region ab 2016-01-01 (start, ende, regionen, werte[Tag][Region], null = kein Wert) |

Werte log10(Chl mg/m³) x 1000 als Int16 little endian, -32768 = keine Messung (Wolke oder Land).
