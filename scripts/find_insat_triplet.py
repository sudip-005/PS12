"""Find a consecutive INSAT-3DS L1B STD triplet in MOSDAC's public search API."""
import argparse
from datetime import date, datetime, timedelta, timezone
import json
from pathlib import Path
import re
from urllib.parse import urlencode
from urllib.request import urlopen


def find_triplet(day):
    params = dict(datasetId="3SIMG_L1B_STD", startTime=str(day), endTime=str(day + timedelta(days=1)),
                  count=100, startIndex=1)
    url = "https://mosdac.gov.in/apios/datasets.json?" + urlencode(params)
    with urlopen(url, timeout=45) as response:
        catalog = json.load(response)
    records = {}
    for entry in catalog["entries"]:
        identifier = entry["identifier"]
        parts = re.search(r"3SIMG_(\d{2}[A-Z]{3}\d{4})_(\d{4})_L1B_STD(?:_V\d+R\d+)?", identifier.upper())
        if parts:
            dt = datetime.strptime("".join(parts.groups()), "%d%b%Y%H%M").replace(tzinfo=timezone.utc)
            if dt.date() == day:
                records[dt] = dict(identifier=identifier, granule_id=str(entry["id"]), nominal_utc=dt.isoformat())
    half_hour = timedelta(minutes=30)
    for dt in sorted(records):
        times = [dt, dt+half_hour, dt+2*half_hour]
        if all(t in records for t in times):
            return dict(dataset_id=params["datasetId"], search_url=url, retrieved_utc=datetime.now(timezone.utc).isoformat(),
                        evidence="catalogue metadata only", entries=[records[t] for t in times])
    raise ValueError(f"No consecutive triplet found among {len(records)} matching nominal times for {day}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--day", type=date.fromisoformat, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = json.dumps(find_triplet(args.day), indent=2)
    args.output.write_text(result+"\n", encoding="utf-8")
    print(result)
