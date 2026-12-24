#!/usr/bin/env bash
# Runs from LocalLLM.app/Contents/Resources (dist.sh puts it there; ship.sh calls it on the host).
# Makes this Mac serve the proxy all the time, and to the tailnet only when Tailscale.app is
# installed (steps 2 and 3 are skipped without it):
#   1. a LaunchAgent runs the app at login and restarts it if it dies; the proxy loads the
#      weights on demand and drops them after idle_unload_minutes. The app is its own name and
#      identity in System Settings > Login Items, which shows a bare unsigned binary as "python";
#   2. a LaunchAgent opens Tailscale at login, since the app's own login item was off; it is
#      attributed to Tailscale's bundle so Login Items does not list it as "open";
#   3. `tailscale serve` publishes 127.0.0.1:<port> as https://<this machine>.<tailnet>.ts.net,
#      reachable from tailnet devices only (that is serve; funnel would be the public internet).
# State (models, slots, logs, token, a config.toml overriding the bundled one) stays in the
# state directory, outside the app, so a new app replaces the old one whole.
# Usage: install.sh [uninstall]
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd -P)
app=$(cd "$here/../.." && pwd -P)
state=${XDG_CONFIG_HOME:-$HOME/.config}/partlab/local-llm
agents=$HOME/Library/LaunchAgents
proxy_label=local-llm.proxy
ts_label=local-llm.tailscale
bundle_id=dev.partwright.local-llm
ts_app=/Applications/Tailscale.app
lsregister=/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister
# ssh runs this with a bare PATH; Tailscale's CLI sits in /usr/local/bin or Homebrew's
export PATH=/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin
domain=gui/$(id -u)

# the proxy's own reading of the bundled config.toml under the Mac overlay and the state's override
port=$(PYTHONPATH="$here/app:$here/app/site" "$here/python/bin/python3" -B -c '
import sys
from pathlib import Path
from local_llm.config import Config
print(Config.load(Path(sys.argv[1]), Path(sys.argv[2]), "", "mac").port)' "$here/app/config.toml" "$state")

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
  "$lsregister" -u "$app"
  tailscale serve --https=443 off 2>/dev/null || true
  echo "removed the agents and the tailnet route; $app and $state stay"
  exit 0
fi

mkdir -p "$agents" "$state/logs"
codesign --force --sign - --identifier "$bundle_id" "$app"
"$lsregister" -f "$app"

cat > "$agents/$proxy_label.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>$proxy_label</string>
  <key>ProgramArguments</key>
  <array><string>$app/Contents/MacOS/local-llm</string><string>--state</string><string>$state</string></array>
  <key>AssociatedBundleIdentifiers</key><string>$bundle_id</string>
  <key>WorkingDirectory</key><string>$state</string>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><true/>
  <key>ThrottleInterval</key><integer>10</integer>
  <key>StandardOutPath</key><string>$state/logs/proxy.log</string>
  <key>StandardErrorPath</key><string>$state/logs/proxy.log</string>
</dict>
</plist>
EOF
# Tailscale is optional: without it the proxy serves this Mac only.
if [ -d "$ts_app" ]; then
cat > "$agents/$ts_label.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>$ts_label</string>
  <key>ProgramArguments</key>
  <array><string>/usr/bin/open</string><string>-g</string><string>$ts_app</string></array>
  <key>AssociatedBundleIdentifiers</key>
  <string>$(/usr/libexec/PlistBuddy -c 'Print CFBundleIdentifier' "$ts_app/Contents/Info.plist")</string>
  <key>RunAtLoad</key><true/>
</dict>
</plist>
EOF
fi
unload
launchctl bootstrap "$domain" "$agents/$proxy_label.plist"
if [ -d "$ts_app" ]; then
  launchctl bootstrap "$domain" "$agents/$ts_label.plist"
  tailscale serve --bg --https=443 "http://127.0.0.1:$port" >/dev/null
fi
curl -fsS --retry 20 --retry-connrefused --retry-delay 1 "http://127.0.0.1:$port/health" >/dev/null
echo "LocalLLM $(/usr/libexec/PlistBuddy -c 'Print CFBundleVersion' "$app/Contents/Info.plist") healthy on :$port; token for remote callers: $state/token"
