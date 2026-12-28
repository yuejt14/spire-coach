# Copies the newest fight the real game recorded and checks our environment against it.
F=$(find /mnt/c/Users/*/AppData/Roaming/SlayTheSpire2/steam -name latest.mcr -printf '%T@ %p\n' 2>/dev/null | sort -n | tail -1 | cut -d' ' -f2-)
[ -z "$F" ] && { echo "no recorded fight found"; exit 1; }
echo "fight recorded $(date -r "$F" '+%Y-%m-%d %H:%M:%S')"
mkdir -p /opt/sts2lab/replays; C=/opt/sts2lab/replays/$(date -r "$F" +%Y%m%d-%H%M%S).mcr; cp "$F" "$C"
/opt/dotnet/dotnet /opt/sts2lab/SimHost/bin/Release/net9.0/SimHost.dll replay "$C" $(echo "$F" | sed -E "s#.*/steam/([0-9]+)/.*#\1#") 2>&1 | grep -v Sentry | cut -c1-600 | head -60