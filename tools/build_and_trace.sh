SRC=$(dirname "$(dirname "$(realpath "$0")")")/src
export DOTNET_CLI_TELEMETRY_OPTOUT=1 DOTNET_NOLOGO=1
rm -rf /opt/sts2lab/SimHost/*.cs; mkdir -p /opt/sts2lab/SimHost; cp "$SRC"/SimHost/*.cs "$SRC"/SimHost/*.csproj /opt/sts2lab/SimHost/
cd /opt/sts2lab/SimHost && /opt/dotnet/dotnet build -c Release -v q --nologo 2>&1 | grep -E 'error|Warn|Error' | sort -u | head -30
[ -f bin/Release/net9.0/SimHost.dll ] && timeout 60 /opt/dotnet/dotnet bin/Release/net9.0/SimHost.dll trace ${1:-1} 2>&1 | head -80