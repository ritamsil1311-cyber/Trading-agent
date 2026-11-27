#!/bin/zsh
# Fill / mark / stop-loss / exit open NIFTY paper orders. Run by launchd every 15 min, 09:20-15:20 IST weekdays.
D="/Users/supriti/Desktop/Trader/Technical agent"
cd "$D" || exit 1
mkdir -p data/premarket
page="$D/data/premarket/$(date +%F).html"
res=$(.venv/bin/python cli.py nifty-options --status --html "$page" 2>> data/premarket/errors.log)
print -- "== $(date '+%F %T')\n$res" >> data/premarket/status.log
msg=$(print -- "$res" | grep -v '\[shadow\]' | grep -E 'filled|CLOSED|stop-loss|expired' | head -2 | tr '\n' ' ')
# detached so a waiting notification never blocks the next 15-minute check (plist has AbandonProcessGroup)
[[ -n "$msg" ]] && { "$D/scripts/notify.sh" "NIFTY paper order update" "" "$msg" "$page" 3600 &! }
exit 0
