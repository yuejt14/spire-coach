D="/opt/dotnet/dotnet /opt/sts2lab/SimHost/bin/Release/net9.0/SimHost.dll"; O=/tmp/bench; rm -rf $O; mkdir -p $O
echo "--- repeatability"; for s in 5 13 21; do a=$($D trace $s 2>/dev/null | tail -n +2 | grep -v '^boot' | md5sum); b=$($D trace $s 2>/dev/null | tail -n +2 | grep -v '^boot' | md5sum); [ "$a" = "$b" ] && echo "seed $s same" || echo "seed $s DIFFERENT"; done
for n in ${PROCS:-1 8 16}; do
  for i in $(seq 1 $n); do $D bench 12 $((i*1000000)) 7 2>/dev/null | tail -1 > $O/$n.$i & done; sleep 14; free -m | awk -v n=$n '/Mem/{print "procs " n ": memory used MB " $3 " of " $2}'; wait
done
python3 - <<'P'
import json,glob,collections
import os
for n in map(int,os.environ.get("PROCS","1 8 16").split()):
    r=[json.loads(open(f).read()) for f in glob.glob(f"/tmp/bench/{n}.*") if open(f).read().strip()]
    S=lambda k:sum(x[k] for x in r); fail=collections.Counter()
    for x in r: fail.update(x["failures"])
    print(f"procs {n} ok {len(r)}: decisions/s {S('decisionsPerSec'):.0f}, fights/s {S('fightsPerSec'):.0f}, per proc {S('decisionsPerSec')/len(r):.0f}, dec/fight {S('decisions')/S('fights'):.1f}, win% {100*S('wins')/S('fights'):.1f}, fights {S('fights')}, failed {sum(fail.values())}, gameErrors {S('gameErrors')}, foreign {S('foreignPosts')}, mem/proc {S('memoryMb')/len(r):.0f}MB, cpu {S('cpuShare')/len(r):.2f}, boot {max(x['boot'] for x in r)}")
    for k,v in fail.most_common(12): print("   ",v,k)
    e=[x["firstError"] for x in r if x["firstError"]]
    if e: print("   first error:",e[0][:300])
P