"""
The GitHub Pages site: `docs/index.html`, one self-contained file.

The coach table's numbers are inlined as JSON, so the page needs nothing
but itself -- no build step, no requests, nothing to break when a CDN
moves. `page.html` is the template; `write` fills it from a run's CSVs.
"""

import csv
import json
from datetime import date
from pathlib import Path

TEMPLATE = Path(__file__).with_name("page.html")

_INT = {"games", "timeouts", "first_season", "last_season", "bad_n"}
_TEXT = {"coach", "teams", "seasons"}


def _coach(row: dict[str, str]) -> dict:
    out: dict = {}
    for key, value in row.items():
        if key in _TEXT:
            out[key] = value
        elif key in _INT or key.endswith("_n"):
            out[key] = int(value)
        else:
            out[key] = round(float(value), 3)
    return out


def write(out: Path, docs: Path) -> Path:
    with (out / "coaches.csv").open() as f:
        coaches = [_coach(r) for r in csv.DictReader(f)]
    diagnostics = json.loads((out / "diagnostics.json").read_text())
    with (out / "calls.csv").open() as f:
        timeouts = sum(
            1
            for r in csv.DictReader(f)
            if r["readable"] == "True" and r["status"] == "charged"
        )
    with (out / "team_games.csv").open() as f:
        games = len(
            {r["game_id"] for r in csv.DictReader(f) if r["readable"] == "True"}
        )
    reliability = diagnostics["reliability_even_vs_odd_seasons"][0]
    value = {k: v["mean_value_pts"] for k, v in diagnostics["value_by_kind"].items()}
    meta = {
        "built": date.today().isoformat(),
        "first": min(c["first_season"] for c in coaches),
        "last": max(c["last_season"] for c in coaches),
        "timeouts": timeouts,
        "games": games,
        "coaches": len(coaches),
        "reliability_not_ready": reliability["not_ready_per_game"],
        "value": value,
    }
    payload = json.dumps({"coaches": coaches, "meta": meta}, separators=(",", ":"))
    # Inlined inside <script>: a "</" in a name would close the tag.
    payload = payload.replace("</", "<\\/")
    page = TEMPLATE.read_text().replace("__DATA__", payload)
    docs.mkdir(parents=True, exist_ok=True)
    path = docs / "index.html"
    path.write_text(page)
    # Serve the file as it is: no Jekyll pass over it.
    (docs / ".nojekyll").write_text("")
    return path
