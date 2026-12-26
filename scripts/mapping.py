"""Link BTS endpoints to candidate GHCNh records using codes and distance."""

import csv
import gzip
import json
from collections import Counter, defaultdict
from math import asin, cos, radians, sin, sqrt
from zoneinfo import ZoneInfo

from acquire import ROOT, META, YEARS, inventory, write_csv
from flights import STATES, summaries

MAPPING = ROOT / "AIRPORT_WEATHER_STATION_MAPPING.csv"


def read(name):
    with (META / name).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def distance(lat1, lon1, lat2, lon2):
    a, b, c, d = map(radians, map(float, [lat1, lon1, lat2, lon2]))
    h = sin((a - c) / 2) ** 2 + cos(a) * cos(c) * sin((b - d) / 2) ** 2
    return round(12742.0 * asin(sqrt(h)), 3)


def candidates():
    counts = Counter()
    for m in summaries():
        for side, aid, code, state, city, n in m["airports"]:
            counts[aid, code, state, int(m["period"][:4]), side] += n
    if not counts:
        raise ValueError("Run flights.py first")
    oa = read("ourairports.csv")
    airports = {
        r["iata_code"]: r for r in oa if r["iso_country"] in ("US", "AS", "GU", "MP", "VI", "PR")
    }
    timezones = {r["icao"]: r["tz"] for r in read("airportsdata.csv")}
    with gzip.open(META / "stations.cache.json.gz") as f:
        awc = {r["icaoId"]: r for r in json.load(f) if r["icaoId"]}
    # Both names occur as former codes in the OurAirports keyword field.
    for code, ident in [("ISN", "US-11527"), ("PBI", "KPBI")]:
        airports[code] = next(r for r in oa if r["ident"] == ident and code in r["keywords"])
    history = defaultdict(list)
    for r in read("isd-history.csv"):
        if r["ICAO"] and r["WBAN"] != "99999" and r["END"] >= "20180101":
            history[r["ICAO"]].append(r)
    stations = read("ghcnh-station-list.csv")
    by_icao = defaultdict(list)
    by_wban = defaultdict(list)
    for s in stations:
        if s["ICAO"]:
            by_icao[s["ICAO"]].append(s)
        if s["GHCN_ID"][2:6] == "W000":
            by_wban[s["GHCN_ID"][-5:]].append(s)
    for aid, code, state in sorted({k[:3] for k in counts}):
        a = airports.get(code, {})
        icao = (
            {"ISN": "KISN", "PBI": "KPBI"}.get(code) or a.get("icao_code") or a.get("gps_code", "")
        )
        tz = {"ISN": "America/Chicago", "PBI": "America/New_York"}.get(
            code, timezones.get(icao, "")
        )
        if tz:
            ZoneInfo(tz)
        lat, lon = a.get("latitude_deg", ""), a.get("longitude_deg", "")
        site = awc.get(icao, {})
        info = dict(
            airport_id=aid,
            iata=code,
            state=state,
            in_scope=int(state in STATES),
            airport_name=a.get("name", ""),
            ourairports_id=a.get("id", ""),
            icao=icao,
            latitude=lat,
            longitude=lon,
            elevation_ft=a.get("elevation_ft", ""),
            tz=tz,
            awc_lat=site.get("lat", ""),
            awc_lon=site.get("lon", ""),
            awc_km=distance(lat, lon, site["lat"], site["lon"]) if site and lat else "",
        )
        wban = {h["WBAN"] for h in history[icao]}
        matches = {s["GHCN_ID"]: s for s in by_icao[icao]}
        for k in wban:
            matches.update({s["GHCN_ID"]: s for s in by_wban[k]})
        links = []
        for sid, s in matches.items():
            km = distance(lat, lon, s["LATITUDE"], s["LONGITUDE"])
            if km > 16:
                continue
            wb = sid[2:6] == "W000" and sid[-5:] in wban
            exact = icao == s["ICAO"]
            if not wb and not exact:
                continue
            method = "ICAO+WBAN" if exact and wb else "WBAN" if wb else "ICAO"
            links.append(
                dict(
                    station=sid,
                    station_name=s["NAME"],
                    station_icao=s["ICAO"],
                    station_lat=s["LATITUDE"],
                    station_lon=s["LONGITUDE"],
                    station_elevation_m=s["ELEVATION"],
                    km=km,
                    method=method,
                    isd_ids=";".join(
                        sorted(
                            h["USAF"] + "-" + h["WBAN"]
                            for h in history[icao]
                            if h["WBAN"] == sid[-5:]
                        )
                    ),
                )
            )
        yield info, links, counts


def build():
    items = list(candidates())
    inv = inventory({r["station"] for _, links, _ in items for r in links})
    rows = []
    for info, links, counts in items:
        for year in YEARS:
            key = (info["airport_id"], info["iata"], info["state"], year)
            origins, dests = counts[key + ("Origin",)], counts[key + ("Dest",)]
            eligible = [l for l in links if sum(inv.get((l["station"], year), []))]
            eligible.sort(key=lambda l: (not bool(l["isd_ids"]), l["km"], l["station"]))
            link = eligible[0] if eligible else {}
            monthly = inv.get((link.get("station"), year), [])
            rows.append(
                dict(
                    info,
                    year=year,
                    departures=origins,
                    arrivals=dests,
                    **link,
                    inventory_rows=sum(monthly),
                    inventory_months=sum(n > 0 for n in monthly),
                    alternative_ids=";".join(r["station"] for r in eligible[1:]),
                    status=(
                        "unmatched"
                        if not link
                        else "location_review" if link["km"] > 4 else "candidate"
                    )
                )
            )
    fields = list(dict.fromkeys(k for row in rows for k in row))
    write_csv(MAPPING, rows, fields)
    print(
        "Airports",
        len(items),
        "Candidate stations",
        len({r["station"] for r in rows if r.get("station")}),
    )
    print(
        "Check",
        sorted(
            {
                (r["iata"], r.get("station", ""), r.get("km", ""), r["tz"])
                for r in rows
                if (r["departures"] or r["arrivals"])
                and (
                    not r.get("station")
                    or not r["tz"]
                    or r["km"] > 4
                    or r["alternative_ids"]
                    or r["method"] == "WBAN"
                )
            }
        ),
    )


if __name__ == "__main__":
    build()
