#!/bin/zsh
# notify.sh TITLE SUBTITLE MESSAGE [FILE_TO_OPEN] [WAIT_SECONDS]
# terminal-notifier only reports a click while it is still running, so this WAITS (up to WAIT_SECONDS,
# default 6h) for a click on the banner or its "Open order" button, then opens FILE. Falls back to a
# plain (non-clickable) notification if terminal-notifier is missing or not allowed.
tn=$(command -v terminal-notifier || ls /opt/homebrew/bin/terminal-notifier 2>/dev/null)
if [[ -n "$tn" ]]; then
  if [[ -z "$4" ]]; then
    "$tn" -title "$1" -subtitle "$2" -message "$3" -sound Glass -group nifty-paper 2>/dev/null && exit 0
  else
    res=$("$tn" -title "$1" -subtitle "$2" -message "$3" -sound Glass -group nifty-paper \
          -action "Open order" -timeout "${5:-21600}" 2>/dev/null)
    rc=$?
    print -- "$(date '+%F %T') [$1] click result: ${res:-none} (rc $rc)" >> "${0:A:h}/../data/premarket/notify.log"
    case "$res" in
      @TIMEOUT|@CLOSED|"") ;;                       # expired or dismissed: do nothing
      *) /usr/bin/open "$4" ;;                      # body click (@CONTENTCLICKED / @ACTIONCLICKED) or button
    esac
    [[ $rc -eq 0 || $rc -eq 6 ]] && exit 0
  fi
fi
osascript -e "display notification \"$3\" with title \"$1\" subtitle \"$2\" sound name \"Glass\""
