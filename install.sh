#!/usr/bin/env bash
# Makes this Mac serve the proxy all the time and to the tailnet only:
#   1. a LaunchAgent runs the proxy (python -m local_llm) at login and restarts it if it dies;
#      the proxy loads the weights on demand and drops them after idle_unload_minutes;
#   2. a LaunchAgent opens Tailscale at login, since the app's own login item was off;
#   3. `tailscale serve` publishes 127.0.0.1:<port> as https://<this machine>.<tailnet>.ts.net,
#      reachable from tailnet devices only (that is serve; funnel would be the public internet).
# Usage: install.sh [uninstall]
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
agents=$HOME/Library/LaunchAgents
proxy_label=local-llm.proxy
ts_label=local-llm.tailscale
port=$(awk -F' *= *' '/^port/ {print $2; exit}' "$here/config.toml")
domain=gui/$(id -u)

unload() {
  for label in "$proxy_label" "$ts_label"; do
    launchctl bootout "$domain/$label" 2>/dev/null || true
    # bootout returns before the job is gone; bootstrapping meanwhile fails with error 5
    for _ in $(seq 1 30); do
      launchctl print "$domain/$label" >/dev/null 2>&1 || break
      sleep 1
    done
  done
}

if [ "${1:-}" = uninstall ]; then
  unload
  rm -f "$agents/$proxy_label.plist" "$agents/$ts_label.plist"
  tailscale serve --https=443 off 2>/dev/null || true
  echo "removed"
  exit 0
fi

mkdir -p "$agents" "$here/.cache/logs"
(cd "$here" && uv sync --quiet)
cat > "$agents/$proxy_label.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>$proxy_label</string>
  <key>ProgramArguments</key>
  <array><string>$here/.venv/bin/python</string><string>-m</string><string>local_llm</string></array>
  <key>WorkingDirectory</key><string>$here</string>
  <key>EnvironmentVariables</key>
  <dict><key>PATH</key><string>/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin</string></dict>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><true/>
  <key>ThrottleInterval</key><integer>10</integer>
  <key>StandardOutPath</key><string>$here/.cache/logs/proxy.log</string>
  <key>StandardErrorPath</key><string>$here/.cache/logs/proxy.log</string>
</dict>
</plist>
EOF
cat > "$agents/$ts_label.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>$ts_label</string>
  <key>ProgramArguments</key>
  <array><string>/usr/bin/open</string><string>-g</string><string>-a</string><string>Tailscale</string></array>
  <key>RunAtLoad</key><true/>
</dict>
</plist>
EOF
unload
launchctl bootstrap "$domain" "$agents/$proxy_label.plist"
launchctl bootstrap "$domain" "$agents/$ts_label.plist"
tailscale serve --bg --https=443 "http://127.0.0.1:$port"
echo "token for remote callers: $here/.cache/token"
