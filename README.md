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

Ausschnitt für alle Produkte: 41,85 bis 42,65 N, 9,35 bis 8,55 W.

## Ablauf und Format

Der Ablauf `Ozeandaten` (`.github/workflows/ozean.yml`) läuft alle 6 Stunden und legt die Dateien auf den Zweig `daten`
(immer genau ein Commit). Ohne die Secrets `COPERNICUSMARINE_SERVICE_USERNAME` und `COPERNICUSMARINE_SERVICE_PASSWORD` meldet er „Zugang fehlt“.

Zweig `daten`:
- `index.json`: Stand und Erfolg je Produkt
- `<produkt>/meta.json`: Raster (Mittelpunkt = `lat0 + i·dlat`, `lon0 + j·dlon`), Tiefen in m, Stunden je Tag, Faktoren
- `<produkt>/<var>_<JJJJMMTT>.i16.gz`: gzip, Int16 little-endian, Reihenfolge [Stunde][Tiefe][lat][lon],
  Wert = Messgröße × Faktor (bei `log10`-Variablen log10(Messgröße) × Faktor), fehlend = -32768
- `lonxa/lonxa.json`: `lonxas` (Name, Ría, Lage; `hochsee` = landet auch Fang von außerhalb der Rías), `arten`, `tage` {JJJJMMTT: {lonja: {art: kg}}}, `monate` {JJJJMM: {lonja: {art: kg}}}. Kein Eintrag heißt kein Verkauf (oder Lonja geschlossen).
