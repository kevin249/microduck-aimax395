"""在 Linux 上启动仿真前采样 CPU、可用内存和交换写入。"""
import argparse
import json
import os
from pathlib import Path
import time


def snapshot():
    stat = Path("/proc/stat").read_text(encoding="utf-8")
    cpu = [int(value) for value in stat.splitlines()[0].split()[1:9]]
    vm = dict(row.split() for row in Path("/proc/vmstat").read_text(encoding="utf-8").splitlines())
    return sum(cpu), cpu[3], int(vm["pswpout"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, required=True)
    args = parser.parse_args()
    cores = len(os.sched_getaffinity(0))
    if not 1 <= args.workers <= cores:
        parser.error("workers must be positive and within the CPU affinity mask")
    total, idle, swap = snapshot()
    start = time.monotonic()
    time.sleep(3)
    new_total, new_idle, new_swap = snapshot()
    elapsed = time.monotonic() - start
    busy = 100 * (1 - (new_idle - idle) / (new_total - total))
    reserve = 100 * args.workers / cores
    mem = {row.split(":")[0]: int(row.split()[1]) for row in
           Path("/proc/meminfo").read_text(encoding="utf-8").splitlines()}
    available_pct = 100 * mem["MemAvailable"] / mem["MemTotal"]
    swap_mib_s = (new_swap - swap) * os.sysconf("SC_PAGE_SIZE") / (1024**2 * elapsed)
    ok = (busy + reserve <= 85 and available_pct >= 20
          and mem["MemAvailable"] >= 16 * 1024**2 and swap_mib_s < 16)
    print(json.dumps(dict(ok=ok, workers=args.workers, cpu_busy_pct=round(busy, 1),
                          proposed_cpu_pct=round(busy + reserve, 1),
                          memory_used_pct=round(100 - available_pct, 1),
                          memory_available_gib=round(mem["MemAvailable"] / 1024**2, 1),
                          swap_write_mib_s=round(swap_mib_s, 2))), flush=True)
    raise SystemExit(0 if ok else 2)


if __name__ == "__main__":
    main()
