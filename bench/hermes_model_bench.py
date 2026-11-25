"""Compare llama-server configs/models on a remote node: speed, real Hermes tool use, long-context correctness.

For each variant it (re)starts llama-server on the node, then measures:
  * speed:   short reply, a ~12K-token prompt read, and generation after that 12K context
  * hermes:  real `hermes chat -q` tasks with checkable answers (2 reps each); a run only passes if
             the answer is right AND Hermes reports >= 1 tool call (parsed from its session summary)
  * --deep:  a ~60K-token synthetic log + a question with a known answer (catches configs that are
             fast but wrong at depth, e.g. aggressive KV-cache quantization or thinking loops)

Configure with env vars, edit VARIANTS below, then:
    NODE=user@host URL=http://host:46150 python3 hermes_model_bench.py <variant> [...] [--hard] [--deep]

It stops the node's `llama-server` systemd user service first; restore afterwards with
    ssh $NODE systemctl --user start llama-server
Lesson learned: lenient answer checkers give false passes, so read the printed answers yourself.
"""
import json, os, re, shlex, subprocess, sys, time, urllib.request

NODE = os.environ.get("NODE", "user@node")              # ssh target (e.g. a Tailscale name)
URL = os.environ.get("URL", "http://node:46150")         # llama-server as seen from this machine
BIN = os.environ.get("LLAMA_BIN", "~/llama.cpp/build/bin/llama-server")
M = os.environ.get("MODELS_DIR", "~/models") + "/"
HERMES = os.environ.get("HERMES_BIN", "~/.local/bin/hermes")
COMMON = "--host 0.0.0.0 --port 46150 -t 4 -tb 8 -np 1 --jinja"
NOTHINK = "--chat-template-kwargs " + shlex.quote('{"enable_thinking":false}')
YARN = "--rope-scaling yarn --rope-scale 2 --yarn-orig-ctx 32768"   # Qwen2.5: 32K -> 64K

VARIANTS = {  # examples from a GTX 1050 3 GB; adjust -ngl to your free VRAM
    "qwen25_3b": f"{BIN} -m {M}qwen2.5-3b-instruct-q4_k_m.gguf {COMMON} -c 65536 {YARN} -ngl 99 -nkvo -fa on -ctk q8_0 -ctv q8_0",
    "qwen35_2b": f"{BIN} -m {M}Qwen3.5-2B-Q5_K_M.gguf {COMMON} -c 65536 -ngl 99 -fa on -ctk q8_0 -ctv q8_0 {NOTHINK}",
    "qwen35_4b_iq4": f"{BIN} -m {M}Qwen3.5-4B-IQ4_XS.gguf {COMMON} -c 65536 -ngl 22 -ub 256 -nkvo -fa on -ctk q8_0 -ctv q8_0 {NOTHINK}",
}


def ssh(cmd, timeout=900):
    # `bash -c` + one quoted string survives non-POSIX login shells (e.g. fish) on the node
    return subprocess.run(["ssh", NODE, "bash -c " + shlex.quote(cmd)], capture_output=True, text=True, timeout=timeout).stdout


def start(cmd):
    ssh("systemctl --user stop llama-server; pkill -x llama-server; sleep 2; nohup " + cmd
        + " > /tmp/llama-bench-run.log 2>&1 < /dev/null & disown")
    for _ in range(90):
        try:
            if json.load(urllib.request.urlopen(URL + "/health", timeout=3)).get("status") == "ok":
                return True
        except Exception:
            pass
        time.sleep(2)
    return False


def chat(messages, n, timeout=900):
    body = json.dumps({"messages": messages, "max_tokens": n, "cache_prompt": False}).encode()
    req = urllib.request.Request(URL + "/v1/chat/completions", body, {"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=timeout))
    return r["choices"][0]["message"], r["timings"]


LOG12 = "The following is a log of system events.\n" + "".join(
    f"Event {i}: service worker-{i % 17} reported status code {200 + i % 5} after {i * 7 % 900} ms.\n" for i in range(500))
LOG60 = "Below is a long server log.\n" + "".join(
    f"Event {i}: worker-{i%23} on node-{i%7} returned {200+i%5} in {i*13%977} ms, queue={i%41}.\n" for i in range(1900))

TASKS = [  # (prompt, checker on the final answer)
    ("Use the terminal tool to read the first line of /etc/os-release. Reply with exactly that line.",
     lambda out, node: node["os_line"].split("=")[-1].strip('"') in out),
    ("Create the file ~/hermes_test.txt containing only the word banana, then read it back with a tool and tell me what it contains.",
     lambda out, node: "[file:banana" in out),
]
if "--hard" in sys.argv:
    TASKS = [
        ("Write a Python script ~/primes.py that prints the sum of all prime numbers below 1000, run it, and tell me the result.",
         lambda out, node: "76127" in out.replace(",", "")),
    ]
REPS = 2


def hermes(prompt):
    ssh("rm -f ~/hermes_test.txt ~/primes.py")
    t0 = time.time()
    out = ssh(f"cd ~ && timeout 600 {HERMES} chat -q {shlex.quote(prompt)} 2>&1")
    m = re.search(r"☤ Hermes\s*\r?\n(.*?)\r?\n─{10,}", out, re.S)
    ans = m.group(1).strip() if m else ""
    k = re.search(r"Messages:\s+\d+ \(\d+ user, (\d+) tool calls?\)", out)
    if "banana" in prompt:  # verify the side effect really happened
        ans += " [file:" + ssh("cat ~/hermes_test.txt 2>/dev/null").strip()[:20] + "]"
    return ans, round(time.time() - t0), int(k.group(1)) if k else -1


node = {"os_line": ssh("head -1 /etc/os-release").strip()}
for name in [a for a in sys.argv[1:] if not a.startswith("--")]:
    res = {"variant": name}
    if not start(VARIANTS[name]):
        res["error"] = ssh("grep -E ' E |error|out of memory' /tmp/llama-bench-run.log | head -4")
        print(json.dumps(res), flush=True)
        continue
    res["vram_MiB"] = ssh("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits").strip()
    _, t = chat([{"role": "user", "content": "Explain what a GPU is in three sentences."}], 160)
    res["short_gen_tps"] = round(t["predicted_per_second"], 1)
    _, t = chat([{"role": "user", "content": LOG12 + "\nWhich status codes appear? Answer in one line."}], 400)
    res.update(read12k_s=round(t["prompt_ms"] / 1000), gen_after12k_tps=round(t["predicted_per_second"], 1))
    runs = []
    for prompt, ok in TASKS:
        for _ in range(REPS):
            ans, secs, tools = hermes(prompt)
            runs.append({"task": prompt[:30], "pass": bool(ok(ans, node)) and tools >= 1, "tools": tools, "secs": secs, "answer": ans[:80]})
    res["hermes"] = runs
    res["hermes_pass"] = f'{sum(r["pass"] for r in runs)}/{len(runs)}'
    if "--deep" in sys.argv:
        msg, t = chat([{"role": "user", "content": LOG60 + "\nQuestion: which status codes appear in the log? Answer briefly."}], 600, timeout=1500)
        text = msg.get("content") or ""
        res["deep"] = {"prompt_tokens": t["prompt_n"], "read_s": round(t["prompt_ms"] / 1000),
                       "correct": all(str(c) in text for c in range(200, 205)), "answer": text.strip()[:120]}
    print(json.dumps(res, ensure_ascii=False), flush=True)
ssh("rm -f ~/hermes_test.txt ~/primes.py")
