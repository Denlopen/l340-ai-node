#!/usr/bin/env bash
# CPU undervolt stability test (run ON the machine being tested). No root needed.
#
# Two failure modes it catches:
#   1. crashes/freezes under heavy AVX2 load (all threads, llama.cpp CPU inference)
#   2. SILENT calculation errors: greedy decoding with a fixed seed must give bit-identical
#      output every run on a healthy CPU; any hash mismatch = the CPU miscalculated
# It alternates heavy load with 20 s idle gaps, because undervolts often fail on load transitions,
# and logs package temperature, average clock and new kernel MCE/segfault lines.
#
# Usage:  ./uvtest.sh [seconds]       (default 900 = 15 min; run overnight for real confidence)
# Env:    LLAMA_BIN (~/llama.cpp/build/bin/llama-server)  MODEL (a small .gguf)  THREADS (nproc)
# A 15-minute pass is a good sign, not proof: also watch for random freezes in normal use.
set -u
DUR=${1:-900}
LOG=/tmp/uvtest.log
BIN=${LLAMA_BIN:-$HOME/llama.cpp/build/bin/llama-server}
M=${MODEL:-$(ls "$HOME"/models/*.gguf 2>/dev/null | head -1)}
THREADS=${THREADS:-$(nproc)}
: > "$LOG"
echo "start $(date +%T) duration=${DUR}s model=$(basename "$M")" | tee -a "$LOG"
count_errs() { journalctl -k -b --no-pager 2>/dev/null | grep -ciE 'mce|machine check|hardware error|general protection|segfault'; }
echo "kernel MCE/err lines before: $(count_errs)" | tee -a "$LOG"

# CPU-only server on a separate port (-dev none keeps any GPU out of it)
nohup "$BIN" --model "$M" --host 127.0.0.1 --port 46151 -dev none -ngl 0 -t "$THREADS" -tb "$THREADS" -c 2048 -np 1 \
  > /tmp/uvtest-server.log 2>&1 < /dev/null &
SPID=$!
for _ in $(seq 60); do curl -sf localhost:46151/health >/dev/null && break; sleep 1; done

python3 - "$DUR" "$SPID" <<'PY' 2>&1 | tee -a "$LOG"
import glob, hashlib, json, os, sys, time, urllib.request
dur, spid = int(sys.argv[1]), int(sys.argv[2])
URL = "http://127.0.0.1:46151/v1/completions"
PROMPT = ("Write a detailed technical explanation of how a CPU pipeline works, covering fetch, decode, "
          "execute, memory and writeback stages, hazards, and branch prediction.")
def pkg_temp():
    for z in sorted(glob.glob("/sys/class/hwmon/hwmon*/temp*_input")):
        lbl = z.replace("_input", "_label")
        if os.path.exists(lbl) and open(lbl).read().startswith("Package"):
            return int(open(z).read()) // 1000
    return -1
def avg_mhz():
    v = [float(l.split(":")[1]) for l in open("/proc/cpuinfo") if l.startswith("cpu MHz")]
    return int(sum(v) / len(v))
def run():
    body = json.dumps({"prompt": PROMPT, "max_tokens": 256, "temperature": 0, "top_k": 1, "seed": 42,
                       "cache_prompt": False}).encode()
    r = json.load(urllib.request.urlopen(urllib.request.Request(URL, body, {"Content-Type": "application/json"}), timeout=300))
    return hashlib.sha256(r["choices"][0]["text"].encode()).hexdigest()[:16], r["timings"]["predicted_per_second"]
ref, n, bad, max_t, t0 = None, 0, 0, 0, time.time()
while time.time() - t0 < dur:
    for _ in range(3):  # heavy phase, then idle, to provoke load transitions
        try:
            h, tps = run()
        except Exception as e:
            print(f"{time.strftime('%T')} REQUEST FAILED: {e!r}  server_alive={os.path.exists(f'/proc/{spid}')}", flush=True)
            sys.exit(2)
        n += 1; ref = ref or h; bad += h != ref
        t = pkg_temp(); max_t = max(max_t, t)
        print(f"{time.strftime('%T')} run {n:3d} {'OK ' if h == ref else 'MISMATCH'} hash={h} {tps:5.1f} tok/s pkg={t}C avgMHz={avg_mhz()}", flush=True)
    time.sleep(20)
print(f"SUMMARY runs={n} mismatches={bad} max_pkg_temp={max_t}C", flush=True)
sys.exit(1 if bad else 0)
PY
RC=${PIPESTATUS[0]}
kill $SPID 2>/dev/null
echo "kernel MCE/err lines after: $(count_errs)" | tee -a "$LOG"
echo "end $(date +%T) rc=$RC (0 = pass)" | tee -a "$LOG"
