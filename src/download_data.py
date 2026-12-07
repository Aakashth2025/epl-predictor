"""Download EPL season CSVs from Football-Data.co.uk into data/raw/."""
import sys
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"

BASE = "https://www.football-data.co.uk"
# 2016/17 ... 2025/26 are complete; 2026/27 is still being played
SEASONS = [f"{y:02d}{y + 1:02d}" for y in range(16, 27)]
CURRENT = "2627"


def fetch(url: str) -> bytes:
    req = Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urlopen(req, timeout=30) as resp:
        return resp.read()


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    refresh = "--refresh" in sys.argv
    failed = []

    for season in SEASONS:
        path = RAW_DIR / f"E0_{season}.csv"
        if path.exists() and not (refresh and season == CURRENT):
            print(f"skip  {path.name} (already downloaded)")
            continue
        try:
            content = fetch(f"{BASE}/mmz4281/{season}/E0.csv")
            # Guard against saving an HTML error page as a CSV
            if not content.lstrip(b"\xef\xbb\xbf").startswith(b"Div"):
                raise ValueError("response does not look like a match CSV")
            path.write_bytes(content)
            print(f"saved {path.name} ({len(content):,} bytes)")
        except Exception as exc:
            failed.append(season)
            print(f"FAIL  {season}: {exc}")

    notes = RAW_DIR / "notes.txt"  # column dictionary
    if not notes.exists():
        try:
            notes.write_bytes(fetch(f"{BASE}/notes.txt"))
            print("saved notes.txt")
        except Exception as exc:
            print(f"FAIL  notes.txt: {exc}")

    if failed:
        sys.exit(f"Failed seasons: {failed}")


if __name__ == "__main__":
    main()
