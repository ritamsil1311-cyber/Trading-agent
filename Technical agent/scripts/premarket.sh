#!/bin/zsh
# Weekday premarket: News agent market sentiment (Claude, 1-10) -> NIFTY CE/PE recommendation with the
# confidence matrix -> clickable notification. Paper only. Run by launchd at 08:45 IST.
D="/Users/supriti/Desktop/Trader/Technical agent"
NEWS="/Users/supriti/Desktop/Trader/News agent"
cd "$D" || exit 1
mkdir -p data/premarket
day=$(date +%F)
out="data/premarket/$day.md"
page="$D/data/premarket/$day.html"
news="$D/data/premarket/$day.news.json"
( cd "$NEWS" && .venv/bin/python cli.py market --json ) > "$news" 2>> data/premarket/errors.log || echo '{"error":"news agent failed"}' > "$news"
.venv/bin/python cli.py nifty-options --capital 500000 --news-json "$news" --html "$page" > "$out" 2>> data/premarket/errors.log
rc=$?
summary=$(.venv/bin/python - "${page%.html}.json" <<'PY'
import json, sys
from pathlib import Path
try:
    r = json.loads(Path(sys.argv[1]).read_text())
    n = r.get("news") or {}
    sent = f"Market {n['score']}/10 {n['sentiment'].replace('_', ' ').lower()}" if n.get("score") is not None else "Market sentiment n/a"
    o = (r.get("orders") or [{}])[0]
    sl = f" · SL ₹{o['stop_loss']:.0f}" if o.get("stop_loss") else ""
    print(f"{r['recommendation']} · {sent}{sl}")
    print(f"Tech {r['tech_confidence']}/10 {r['news_adj']:+d} news = {r['confidence']}/10 → {r['verdict']} · click for order")
except Exception:
    print("run failed"); print("see data/premarket")
PY
)
subtitle=${summary%%$'\n'*}
message=${summary#*$'\n'}
[[ $rc -ne 0 ]] && { subtitle="run failed (exit $rc)"; message="see $out"; page="$D/$out"; }
"$D/scripts/notify.sh" "NIFTY premarket" "$subtitle" "$message" "$page"
