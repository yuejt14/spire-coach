SRC=$(dirname "$(dirname "$(realpath "$0")")")/src
export DOTNET_CLI_TELEMETRY_OPTOUT=1 DOTNET_NOLOGO=1
cp "$SRC"/SimHost/*.cs "$SRC"/SimHost/*.csproj /opt/sts2lab/SimHost/
cd /opt/sts2lab/SimHost && /opt/dotnet/dotnet build -c Release -v q --nologo 2>&1 | grep -E ' error |Error' | sort -u | cut -c1-260 | head -20
D="timeout 60 /opt/dotnet/dotnet bin/Release/net9.0/SimHost.dll"
$D selfcheck 40 2>&1 | grep -v Sentry | cut -c1-1500 | head -60
echo '--- old replay'; $D replay /opt/sts2lab/replays/r1.mcr 2>&1 | grep -v Sentry | cut -c1-600 | head