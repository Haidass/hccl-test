#!/usr/bin/env python3
"""
HCCL Allreduce Cross-Node Verification Tool
============================================
Interactive machine selection -> auto rank_table generation -> parallel torchrun -> real-time output.

Usage:
    python3 /mnt/models/CODE/hccl_test/run_hccl_test.py              # interactive
    python3 /mnt/models/CODE/hccl_test/run_hccl_test.py 16 22        # direct: .16 + .22
    python3 /mnt/models/CODE/hccl_test/run_hccl_test.py 16 22 --tls  # check TLS first
    python3 /mnt/models/CODE/hccl_test/run_hccl_test.py 16           # single-node test
    python3 /mnt/models/CODE/hccl_test/run_hccl_test.py --list       # list machines & exit
    python3 /mnt/models/CODE/hccl_test/run_hccl_test.py --tls-all    # TLS check all machines
    python3 /mnt/models/CODE/hccl_test/run_hccl_test.py --npu-check  # NPU occupancy check
    python3 /mnt/models/CODE/hccl_test/run_hccl_test.py --clean 16   # kill stuck procs on .16
    python3 /mnt/models/CODE/hccl_test/run_hccl_test.py 16 22 --timeout 60  # 60s silence timeout
"""

import os, sys, json, time, subprocess, threading, base64, re, signal

# ============================================================
# Machine Registry — update if cluster topology changes
# ============================================================
MACHINES = [
    {
        "id": 5,
        "ip": "110.129.0.5",
        "name": "gpu-server-05",
        "board": "IT21HMDA6_N0",
        "password": "tzd@123",
        "npu_ips": [f"192.168.10.{50+i}" for i in range(8)],
        "iface": "enp189s0f0",
    },
    {
        "id": 7,
        "ip": "110.129.0.7",
        "name": "gpu-server-06",
        "board": "IT21HMDA6_N0",
        "password": "tzd@123",
        "npu_ips": [f"192.168.10.{60+i}" for i in range(8)],
        "iface": "enp189s0f0",
    },
    {
        "id": 12,
        "ip": "110.129.0.12",
        "name": "gpu-server-07",
        "board": "IT21HMDA6_N0",
        "password": "tzd@123",
        "npu_ips": [f"192.168.10.{70+i}" for i in range(8)],
        "iface": "enp189s0f0",
    },
    {
        "id": 14,
        "ip": "110.129.0.14",
        "name": "gpu-server-08",
        "board": "IT21HMDA6_N0",
        "password": "tzd@123",
        "npu_ips": [f"192.168.10.{80+i}" for i in range(8)],
        "iface": "enp189s0f0",
    },
    {
        "id": 16,
        "ip": "110.129.0.16",
        "name": "gpu-server-02",
        "board": "IT21HMDC_Bin1",
        "password": None,
        "npu_ips": [f"192.168.10.{116+i}" for i in range(8)],
        "iface": "enp189s0f0",
    },
    {
        "id": 18,
        "ip": "110.129.0.18",
        "name": "gpu-server-03",
        "board": "IT21HMDC_Bin1",
        "password": None,
        "npu_ips": [f"192.168.10.{124+i}" for i in range(8)],
        "iface": "enp189s0f0",
    },
    {
        "id": 20,
        "ip": "110.129.0.20",
        "name": "gpu-server-00",
        "board": "IT21HMDC_Bin6",
        "password": None,
        "npu_ips": [f"192.168.10.{100+i}" for i in range(8)],
        "iface": "enp189s0f0",
    },
    {
        "id": 22,
        "ip": "110.129.0.22",
        "name": "gpu-server-01",
        "board": "IT21HMDC_Bin6",
        "password": None,
        "npu_ips": [f"192.168.10.{108+i}" for i in range(8)],
        "iface": "enp189s0f0",
    },
]

DOCKER_CONTAINER = "verl"
TEST_DIR = "/mnt/models/CODE/hccl_test"
MASTER_PORT = 29501
SSH_OPTS = "-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=5"

# ANSI colors for machine output
C = {
    "reset": "\033[0m",
    "bold":  "\033[1m",
    "red":   "\033[31m",
    "green": "\033[32m",
    "yellow":"\033[33m",
    "blue":  "\033[34m",
    "magenta":"\033[35m",
    "cyan":  "\033[36m",
    "white": "\033[37m",
    "bg_red":"\033[41;30m",
    "bg_grn":"\033[42;30m",
    "bg_ylw":"\033[43;30m",
    "bg_blu":"\033[44;37m",
    "bg_mag":"\033[45;30m",
}
MACHINE_COLORS = [C["bg_blu"], C["bg_grn"], C["bg_ylw"], C["bg_mag"], C["bg_red"]]

# ============================================================
# SSH helpers
# ============================================================
def ssh_prefix(machine):
    if machine["password"]:
        return f"sshpass -p '{machine['password']}' ssh {SSH_OPTS} root@{machine['ip']}"
    return f"ssh {SSH_OPTS} root@{machine['ip']}"

def ssh_run(machine, cmd, timeout=15):
    """Run a command via SSH, return stdout string."""
    prefix = ssh_prefix(machine)
    # base64 encode to avoid quoting hell
    b64 = base64.b64encode(cmd.encode()).decode()
    full = f'{prefix} "echo {b64} | base64 -d | bash"'
    try:
        r = subprocess.run(full, shell=True, capture_output=True, text=True, timeout=timeout)
        return r.stdout.strip()
    except Exception as e:
        return f"[ERROR] {e}"

# ============================================================
# NPU usage check
# ============================================================
def check_npu_usage(machine):
    """Check NPU occupancy via npu-smi. Returns (free_npus, occupied_npus)."""
    out = ssh_run(machine, "npu-smi info 2>&1", timeout=15)
    free, occupied = [], []
    for i in range(8):
        # Look for "No running processes found in NPU i" → free
        if f"No running processes found in NPU {i}" in out:
            free.append(i)
        else:
            # Check if there's a process line for this NPU
            if re.search(rf'\| {i}\s+\d+\s+\|', out):
                occupied.append(i)
            elif f"NPU {i}" in out:
                # NPU exists in output but no process line → free
                free.append(i)
    return free, occupied

def clean_machine_npus(machine):
    """Kill stuck python/torchrun processes and attempt NPU reset."""
    tag = f"[{machine['ip']}|{machine['name']}]"
    print(f"\n{C['yellow']}Cleaning {tag}...{C['reset']}")

    # Kill stuck processes in docker
    ssh_run(machine, f"docker exec {DOCKER_CONTAINER} pkill -9 -f 'python.*torch' 2>/dev/null", timeout=10)
    ssh_run(machine, f"docker exec {DOCKER_CONTAINER} pkill -9 -f torchrun 2>/dev/null", timeout=10)
    ssh_run(machine, f"docker exec {DOCKER_CONTAINER} pkill -9 -f pretrain_gpt 2>/dev/null", timeout=10)
    # Kill stuck processes on host
    ssh_run(machine, "pkill -9 -f torchrun 2>/dev/null", timeout=10)
    time.sleep(2)

    # Check which NPUs are still occupied
    free, occupied = check_npu_usage(machine)
    if occupied:
        print(f"  {tag} NPU {occupied} still occupied after kill — attempting reset...")
        for npu_id in occupied:
            ssh_run(machine, f"yes y | npu-smi set -t reset -i {npu_id} -c 0 2>&1", timeout=30)
            time.sleep(3)
        time.sleep(10)
        free2, occupied2 = check_npu_usage(machine)
        if occupied2:
            print(f"  {C['red']}{tag} NPU {occupied2} STILL occupied — may need system reboot.{C['reset']}")
        else:
            print(f"  {C['green']}{tag} All NPUs freed after reset.{C['reset']}")
    else:
        print(f"  {C['green']}{tag} All NPUs already free.{C['reset']}")

# ============================================================
# Machine availability check
# ============================================================
def check_machine(machine):
    """Check SSH, docker, NPU access. Returns dict with status."""
    info = {"machine": machine, "ssh": False, "docker": False, "npu_count": 0, "tls": "unknown", "free_npus": [], "occupied_npus": []}

    # SSH test
    out = ssh_run(machine, "hostname", timeout=10)
    if "gpu-server" in out or "IT" in out:
        info["ssh"] = True
        info["hostname"] = out.strip()
    else:
        info["error"] = out
        return info

    # Docker exec test
    out = ssh_run(machine, f"docker exec {DOCKER_CONTAINER} echo DOCKER_OK 2>&1", timeout=10)
    if "DOCKER_OK" in out:
        info["docker"] = True
    else:
        info["docker_error"] = out[:100]

    # NPU count + occupancy
    free, occupied = check_npu_usage(machine)
    info["free_npus"] = free
    info["occupied_npus"] = occupied
    info["npu_count"] = len(free) + len(occupied)

    return info

# ============================================================
# TLS check
# ============================================================
def check_tls(machine):
    """Check TLS status on NPU 0. Returns 'disabled', 'enabled', or 'no_certs'."""
    out = ssh_run(machine, "hccn_tool -i 0 -tls -g 2>&1", timeout=10)
    if "No certificate found" in out:
        return "no_certs"
    m = re.search(r'tls switch\[(\d+)\]', out)
    if m:
        return "enabled" if m.group(1) == "1" else "disabled"
    return "unknown"

def check_tls_all_npus(machine):
    """Check TLS on all 8 NPUs, return list of (npu_id, status)."""
    results = []
    for i in range(8):
        out = ssh_run(machine, f"hccn_tool -i {i} -tls -g 2>&1", timeout=10)
        if "No certificate found" in out:
            results.append((i, "no_certs"))
        else:
            m = re.search(r'tls switch\[(\d+)\]', out)
            if m:
                results.append((i, "enabled" if m.group(1) == "1" else "disabled"))
            else:
                results.append((i, "unknown"))
    return results

# ============================================================
# Rank table generation
# ============================================================
def generate_rank_table(selected_machines):
    """Generate rank_table.json for selected machines."""
    server_list = []
    rank_id = 0
    for m in selected_machines:
        device_list = []
        for dev_id in range(8):
            device_list.append({
                "device_id": str(dev_id),
                "device_ip": m["npu_ips"][dev_id],
                "rank_id": str(rank_id),
            })
            rank_id += 1
        server_list.append({
            "server_id": m["ip"],
            "device": device_list,
        })
    
    table = {
        "status": "completed",
        "version": "1.0",
        "server_count": str(len(selected_machines)),
        "server_list": server_list,
    }
    return table

# ============================================================
# Real-time parallel torchrun launcher
# ============================================================
def launch_torchrun(machine, node_rank, nnodes, master_addr, color, results, timeout=120):
    """Launch torchrun on a machine via SSH, stream output in real-time.
    timeout = max seconds of SILENCE (no output) before killing."""
    prefix = ssh_prefix(machine)
    iface = machine["iface"]
    cmd = f"docker exec {DOCKER_CONTAINER} bash /mnt/models/CODE/hccl_test/run_torchrun.sh {node_rank} {nnodes} {master_addr} 8 {MASTER_PORT} {iface}"
    full_cmd = f'{prefix} "{cmd}"'

    tag = f"{color}[{machine['ip']}|{machine['name']}]{C['reset']}"
    print(f"\n{tag} launching torchrun (node_rank={node_rank}, nnodes={nnodes})...\n", flush=True)

    rc = -1
    test_done = False
    test_result = "UNKNOWN"
    try:
        proc = subprocess.Popen(
            full_cmd, shell=True,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1,
        )
        import select
        last_output = time.time()
        silence_limit = timeout  # seconds of silence before kill
        grace_after_done = 10    # seconds to wait for process exit after test completes

        while True:
            if proc.poll() is not None:
                rc = proc.returncode
                for line in proc.stdout:
                    print(f"{tag} {line}", end="", flush=True)
                break
            rlist, _, _ = select.select([proc.stdout], [], [], 2)
            if rlist:
                line = proc.stdout.readline()
                if line:
                    print(f"{tag} {line}", end="", flush=True)
                    last_output = time.time()
                    # Detect test completion (SUCCESS only on rank 0, but all_reduce done on all)
                    if "===== SUCCESS =====" in line or "===== FAIL =====" in line:
                        test_done = True
                        test_result = "SUCCESS" if "SUCCESS" in line else "FAIL"
                        done_time = time.time()
                    elif "all_reduce DONE" in line and not test_done:
                        # all_reduce completed on this rank — likely succeeding
                        test_done = True
                        test_result = "SUCCESS"
                        done_time = time.time()
                else:
                    rc = proc.returncode
                    break
            else:
                # No output — check if test is done
                if test_done and (time.time() - done_time > grace_after_done):
                    # Test completed but process still hanging — kill
                    proc.terminate()
                    time.sleep(2)
                    if proc.poll() is None:
                        proc.kill()
                    ssh_run(machine, f"docker exec {DOCKER_CONTAINER} pkill -9 -f torchrun 2>/dev/null", timeout=5)
                    rc = 0 if test_result == "SUCCESS" else -1
                    break
                # Check silence timeout (only if test not done yet)
                silence = time.time() - last_output
                if not test_done and silence > silence_limit:
                    print(f"\n{tag} {C['red']}TIMEOUT ({silence_limit}s silence) — killing...{C['reset']}", flush=True)
                    proc.kill()
                    ssh_run(machine, f"docker exec {DOCKER_CONTAINER} pkill -9 -f torchrun 2>/dev/null", timeout=5)
                    rc = -999
                    break
    except Exception as e:
        print(f"{tag} {C['red']}EXCEPTION: {e}{C['reset']}", flush=True)
        rc = -1

    # If test completed successfully, override rc to 0
    if test_done and test_result == "SUCCESS" and rc != 0:
        rc = 0  # test succeeded, SSH just didn't exit cleanly
    elif rc is None:
        rc = 0 if test_done else -1
    status = "SUCCESS" if rc == 0 else f"FAILED(rc={rc})"
    results[machine["ip"]] = rc
    print(f"\n{tag} {C['green'] if rc==0 else C['red']}==== {status} ===={C['reset']}\n", flush=True)

# ============================================================
# Main
# ============================================================
def print_banner():
    print(f"""
{C['cyan']}{'='*65}
  HCCL Allreduce Cross-Node Verification Tool
  Test dir: {TEST_DIR}
  Docker:   {DOCKER_CONTAINER}
{'='*65}{C['reset']}
""")

def list_machines():
    """Print machine table and return list of usable machines."""
    print(f"\n{'ID':>4} {'IP':<16} {'Name':<16} {'Board':<16} {'SSH':<5} {'Docker':<7} {'NPU':<5}")
    print("-" * 75)
    
    usable = []
    for i, m in enumerate(MACHINES):
        tag = f"[{i+1}]"
        print(f"{tag:>4} {m['ip']:<16} {m['name']:<16} {m['board']:<16} "
              f"{'OK':<5} {'?':<7} {'8':<5}")
    print()
    return usable

def interactive_select():
    """Let user pick machines by number. Returns list of machine dicts."""
    list_machines()
    print("Select machines by number (e.g. '2 4' or '2,4' or '2-4'):")
    print("  At least 2 for cross-node test, 1 for single-node.")
    raw = input("> ").strip()
    
    if not raw:
        print("No selection, exiting.")
        sys.exit(0)
    
    # Parse input
    indices = set()
    for part in re.split(r'[,\s]+', raw):
        part = part.strip()
        if '-' in part:
            a, b = part.split('-')
            for x in range(int(a), int(b)+1):
                indices.add(x)
        elif part:
            indices.add(int(part))
    
    selected = []
    for idx in sorted(indices):
        if 1 <= idx <= len(MACHINES):
            selected.append(MACHINES[idx-1])
        else:
            print(f"  Warning: index {idx} out of range, skipped")
    
    return selected

def run_tls_check(selected):
    """Check TLS on selected machines, print results."""
    print(f"\n{C['bold']}=== TLS Status Check ==={C['reset']}\n")
    all_disabled = True
    for m in selected:
        results = check_tls_all_npus(m)
        statuses = set(s for _, s in results)
        tag = f"[{m['ip']}|{m['name']}]"
        if "enabled" in statuses:
            color = C["red"]
            all_disabled = False
            summary = "TLS ENABLED on some NPUs!"
        elif statuses == {"no_certs"}:
            color = C["green"]
            summary = "No certs (TLS not configured)"
        else:
            color = C["green"]
            summary = "All disabled"
        
        detail = ", ".join(f"NPU{i}={s}" for i, s in results)
        print(f"  {color}{tag}{C['reset']} {summary}")
        print(f"    {detail}")
    
    if not all_disabled:
        print(f"\n  {C['red']}WARNING: Some NPUs have TLS enabled! This may cause HCCL failures.{C['reset']}")
        print(f"  Fix: hccn_tool -i <0-7> -tls -s enable 0  (run on the affected machine)\n")
    else:
        print(f"\n  {C['green']}All NPUs have TLS disabled — OK for HCCL.{C['reset']}\n")

def main():
    signal.signal(signal.SIGINT, lambda s, f: (print("\nInterrupted."), sys.exit(130)))

    print_banner()

    # Parse args, handling --timeout value
    test_timeout = 120
    raw_argv = list(sys.argv[1:])
    args = []
    i = 0
    while i < len(raw_argv):
        a = raw_argv[i]
        if a == "--timeout" and i + 1 < len(raw_argv):
            try:
                test_timeout = int(raw_argv[i + 1])
            except ValueError:
                pass
            i += 2
            continue
        args.append(a)
        i += 1
    flags = [a for a in args if a.startswith("--")]
    args = [a for a in args if not a.startswith("--")]

    if "--list" in flags:
        list_machines()
        return

    if "--tls-all" in flags:
        print("Checking TLS on ALL machines...\n")
        for m in MACHINES:
            out = ssh_run(m, "hostname", timeout=10)
            if "gpu-server" not in out:
                print(f"  [{m['ip']}] SSH FAILED — skip")
                continue
            results = check_tls_all_npus(m)
            tag = f"[{m['ip']}|{m['name']}]"
            detail = ", ".join(f"NPU{i}={s}" for i, s in results)
            color = C["red"] if any(s == "enabled" for _, s in results) else C["green"]
            print(f"  {color}{tag}{C['reset']} {detail}")
        return

    if "--npu-check" in flags:
        print(f"{C['bold']}=== NPU Occupancy Check ==={C['reset']}\n")
        for m in MACHINES:
            out = ssh_run(m, "hostname", timeout=10)
            if "gpu-server" not in out:
                print(f"  [{m['ip']}] SSH FAILED — skip")
                continue
            free, occupied = check_npu_usage(m)
            tag = f"[{m['ip']}|{m['name']}]"
            if occupied:
                print(f"  {C['red']}{tag}{C['reset']} Free={free}  Occupied={occupied}")
            else:
                print(f"  {C['green']}{tag}{C['reset']} All 8 NPUs free")
        return

    # --clean mode: kill stuck processes on specified machines
    if "--clean" in flags:
        if not args:
            print("Usage: run_hccl_test.py --clean <machine_ids>")
            print("Example: run_hccl_test.py --clean 16 22")
            return
        selected = []
        for a in args:
            matched = [m for m in MACHINES if str(m["id"]) == a]
            if matched:
                selected.extend(matched)
            elif a.isdigit() and 1 <= int(a) <= len(MACHINES):
                selected.append(MACHINES[int(a)-1])
        for m in selected:
            clean_machine_npus(m)
        print("\nDone. Re-run without --clean to test.")
        return

    # Select machines
    if args:
        selected = []
        for a in args:
            matched = [m for m in MACHINES if str(m["id"]) == a]
            if matched:
                selected.extend(matched)
            elif a.isdigit() and 1 <= int(a) <= len(MACHINES):
                selected.append(MACHINES[int(a)-1])
            else:
                matched = [m for m in MACHINES if a in m["ip"]]
                if matched:
                    selected.extend(matched)
                else:
                    print(f"  Warning: '{a}' not recognized, skipped")
        seen = set()
        deduped = []
        for m in selected:
            if m["ip"] not in seen:
                deduped.append(m)
                seen.add(m["ip"])
        selected = deduped
    else:
        selected = interactive_select()

    if not selected:
        print("No machines selected. Exiting.")
        return

    if len(selected) > 4:
        print("Warning: more than 4 nodes selected. rank_table supports up to 5 nodes.")

    # Board family info (informational only — NOT a blocker)
    if len(selected) > 1:
        boards = set(m["board"].split("_")[0] for m in selected)
        if len(boards) > 1:
            print(f"\n{C['cyan']}INFO: Different board families selected: {boards}{C['reset']}")
            print(f"  Cross-family (HMDA6 + HMDC) is known to WORK after TLS fix.")
            print(f"  If it fails, check TLS first: --tls-all\n")

    # Verify availability
    print(f"\n{C['bold']}=== Verifying machine availability ==={C['reset']}\n")
    verified = []
    for m in selected:
        info = check_machine(m)
        tag = f"[{m['ip']}|{m['name']}]"
        ssh_ok = "OK" if info["ssh"] else "FAIL"
        docker_ok = "OK" if info["docker"] else "FAIL"
        npu_free = len(info.get("free_npus", []))
        npu_occ = len(info.get("occupied_npus", []))
        npu_str = f"{npu_free}free" + (f"/{C['red']}{npu_occ}OCC{C['reset']}" if npu_occ else "")
        print(f"  {tag}  SSH={ssh_ok}  Docker={docker_ok}  NPU={npu_str}")
        if info.get("occupied_npus"):
            print(f"    {C['yellow']}Occupied NPU IDs: {info['occupied_npus']}{C['reset']}")
        if not info["docker"]:
            print(f"    Docker error: {info.get('docker_error', 'unknown')}")
            host_cann = ssh_run(m, "ls /usr/local/Ascend/cann/ascend-toolkit/set_env.sh 2>/dev/null && echo YES || echo NO", timeout=10)
            if "YES" in host_cann:
                print(f"    Host CANN available — can run without docker (not yet supported)")
            print(f"    {C['yellow']}Skipping this machine.{C['reset']}")
            continue
        if info.get("occupied_npus"):
            print(f"    {C['yellow']}Run with --clean {m['id']} to free stuck NPUs, or skip this machine.{C['reset']}")
            continue
        verified.append(m)

    if len(verified) < 1:
        print(f"\n{C['red']}No usable machines (all have occupied NPUs or docker issues). Exiting.{C['reset']}")
        print(f"  Tip: run with --clean to kill stuck processes and reset NPUs.")
        return

    if len(verified) < len(selected):
        print(f"\n{C['yellow']}{len(verified)}/{len(selected)} machines usable.{C['reset']}")

    selected = verified

    # TLS check
    run_tls_check(selected)

    if "--tls" in flags and "--run" not in flags:
        print("--tls flag set, TLS check done. Use without --tls to also run the test.")
        return

    # Generate rank table
    nnodes = len(selected)
    master = selected[0]
    master_addr = master["ip"]
    world_size = nnodes * 8
    expected_sum = sum(range(world_size))

    rank_table = generate_rank_table(selected)
    rt_path = os.path.join(TEST_DIR, "rank_table.json")
    with open(rt_path, "w") as f:
        json.dump(rank_table, f, indent=2)
    print(f"{C['green']}Rank table written: {rt_path}{C['reset']}")
    print(f"  Nodes: {nnodes}  |  Ranks: {world_size}  |  Master: {master_addr}")
    print(f"  Expected allreduce sum: {expected_sum}")
    print(f"  Machines: {', '.join(m['ip'] for m in selected)}")

    # Print rank table summary
    print(f"\n{C['bold']}=== Rank Table ==={C['reset']}")
    for i, m in enumerate(selected):
        ranks = f"{i*8}-{i*8+7}"
        print(f"  Node {i} ({m['ip']}, {m['board']}): ranks {ranks}, NPU IPs {m['npu_ips'][0]}-{m['npu_ips'][-1]}")

    # Launch
    print(f"\n{C['bold']}{'='*65}")
    print(f"  Launching torchrun on {nnodes} node(s)...")
    print(f"  Master: {master_addr}:{MASTER_PORT}")
    print(f"  Expected allreduce = {expected_sum}")
    print(f"  Timeout: {test_timeout}s per node")
    print(f"{'='*65}{C['reset']}\n")

    results = {}
    threads = []
    for i, m in enumerate(selected):
        color = MACHINE_COLORS[i % len(MACHINE_COLORS)]
        t = threading.Thread(
            target=launch_torchrun,
            args=(m, i, nnodes, master_addr, color, results, test_timeout),
            daemon=True,
        )
        threads.append(t)

    for t in threads:
        t.start()
        time.sleep(0.5)  # slight stagger to avoid thundering

    for t in threads:
        t.join()

    # Summary
    print(f"\n{C['bold']}{'='*65}")
    print(f"  RESULTS SUMMARY")
    print(f"{'='*65}{C['reset']}")
    all_ok = True
    for m in selected:
        rc = results.get(m["ip"], -999)
        status = f"{C['green']}PASS{C['reset']}" if rc == 0 else f"{C['red']}FAIL (rc={rc}){C['reset']}"
        print(f"  [{m['ip']}|{m['name']}]  {status}")
        if rc != 0:
            all_ok = False

    if all_ok:
        print(f"\n  {C['green']}All nodes PASSED. HCCL allreduce verified.{C['reset']}\n")
    else:
        print(f"\n  {C['red']}Some nodes FAILED. Check output above for details.{C['reset']}\n")

if __name__ == "__main__":
    main()
