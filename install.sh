#!/usr/bin/env bash
# Makes this Mac serve the proxy all the time and to the tailnet only:
#   1. a LaunchAgent runs the proxy (python -m local_llm) at login and restarts it if it dies;
#      the proxy loads the weights on demand and drops them after idle_unload_minutes. It starts
#      through ~/Applications/LocalLLM.app, a wrapper whose only job is a name and identity for
#      System Settings > Login Items, which shows a bare unsigned binary as "python";
#   2. a LaunchAgent opens Tailscale at login, since the app's own login item was off; it is
#      attributed to Tailscale's bundle so Login Items does not list it as "open";
#   3. `tailscale serve` publishes 127.0.0.1:<port> as https://<this machine>.<tailnet>.ts.net,
#      reachable from tailnet devices only (that is serve; funnel would be the public internet).
# Usage: install.sh [uninstall]
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
agents=$HOME/Library/LaunchAgents
proxy_label=local-llm.proxy
ts_label=local-llm.tailscale
app=$HOME/Applications/LocalLLM.app
bundle_id=dev.partwright.local-llm
ts_app=/Applications/Tailscale.app
lsregister=/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister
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
  [ -d "$app" ] && "$lsregister" -u "$app"
  rm -rf "$app"
  tailscale serve --https=443 off 2>/dev/null || true
  echo "removed"
  exit 0
fi

mkdir -p "$agents" "$here/.cache/logs"
(cd "$here" && uv sync --quiet)

mkdir -p "$app/Contents/MacOS" "$app/Contents/Resources"
cp "$here/assets/LocalLLM.icns" "$app/Contents/Resources/"  # drawn by tools/icon.py
cat > "$app/Contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key><string>LocalLLM</string>
  <key>CFBundleDisplayName</key><string>LocalLLM</string>
  <key>CFBundleIdentifier</key><string>$bundle_id</string>
  <key>CFBundleExecutable</key><string>local-llm</string>
  <key>CFBundleIconFile</key><string>LocalLLM</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>LSUIElement</key><true/>
</dict>
</plist>
EOF
cat > "$app/Contents/MacOS/local-llm" <<EOF
#!/bin/sh
# exec keeps one pid, so launchd's KeepAlive and process-group kill still see the proxy
exec "$here/.venv/bin/python" -m local_llm "\$@"
EOF
chmod +x "$app/Contents/MacOS/local-llm"
codesign --force --sign - --identifier "$bundle_id" "$app"
"$lsregister" -f "$app"

cat > "$agents/$proxy_label.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>$proxy_label</string>
  <key>ProgramArguments</key>
  <array><string>$app/Contents/MacOS/local-llm</string></array>
  <key>AssociatedBundleIdentifiers</key><string>$bundle_id</string>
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
  <array><string>/usr/bin/open</string><string>-g</string><string>$ts_app</string></array>
  <key>AssociatedBundleIdentifiers</key>
  <string>$(/usr/libexec/PlistBuddy -c 'Print CFBundleIdentifier' "$ts_app/Contents/Info.plist")</string>
  <key>RunAtLoad</key><true/>
</dict>
</plist>
EOF
unload
launchctl bootstrap "$domain" "$agents/$proxy_label.plist"
launchctl bootstrap "$domain" "$agents/$ts_label.plist"
tailscale serve --bg --https=443 "http://127.0.0.1:$port"
echo "token for remote callers: $here/.cache/token"
