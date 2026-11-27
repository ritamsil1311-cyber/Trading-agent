#!/bin/zsh
# Installs two weekday launchd jobs (local time = IST):
#   com.trader.nifty-premarket  08:45            -> scripts/premarket.sh
#   com.trader.nifty-status     every 15 min 09:20-15:20 -> scripts/intraday_status.sh
# Uninstall: ./scripts/install_schedule.sh --remove
D="$(cd "$(dirname "$0")/.." && pwd)"
LA=~/Library/LaunchAgents
mk() {
  local label=$1 script=$2; shift 2
  local cal=""
  for t in "$@"; do h=${t%:*}; m=${t#*:}; for wd in 1 2 3 4 5; do
    cal+="<dict><key>Weekday</key><integer>$wd</integer><key>Hour</key><integer>$((10#$h))</integer><key>Minute</key><integer>$((10#$m))</integer></dict>"; done; done
  cat > $LA/$label.plist <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>Label</key><string>$label</string>
<key>ProgramArguments</key><array><string>/bin/zsh</string><string>$D/scripts/$script</string></array>
<key>StartCalendarInterval</key><array>$cal</array>
<key>AbandonProcessGroup</key><true/>
<key>StandardOutPath</key><string>$D/data/premarket/launchd.log</string>
<key>StandardErrorPath</key><string>$D/data/premarket/launchd.log</string>
</dict></plist>
EOF
  plutil -lint -s $LA/$label.plist
  launchctl bootout gui/$(id -u)/$label 2>/dev/null
  launchctl bootstrap gui/$(id -u) $LA/$label.plist && echo "loaded $label"
}
if [[ "$1" == "--remove" ]]; then
  for l in com.trader.nifty-premarket com.trader.nifty-status; do
    launchctl bootout gui/$(id -u)/$l 2>/dev/null; rm -f $LA/$l.plist; echo "removed $l"; done
  exit 0
fi
mkdir -p "$D/data/premarket"
mk com.trader.nifty-premarket premarket.sh 08:45
mk com.trader.nifty-status intraday_status.sh $(for h in 09 10 11 12 13 14 15; do for m in 05 20 35 50; do t="$h:$m"; [[ "$t" > "09:19" && "$t" < "15:21" ]] && print -n "$t "; done; done)
echo "Test now with:  launchctl kickstart gui/$(id -u)/com.trader.nifty-premarket"
