"""PPPO Phase 3 - empirical worker-count benchmark (2026-11-30). Measures real
episodes/sec for a given worker count N on Gateway's actual hardware (AMD Ryzen 7
3700U, 4 physical cores / 8 threads), per the plan's explicit ask to measure rather
than assume. Reuses worker_main() from pppo_phase2_test.py unchanged - this script
only adds timing/throughput measurement around the same verified mechanism.

Usage: pppo_phase3_bench.py <n_workers> [episodes_per_worker] [max_steps] [weights_path]
Disposable - operates on a /tmp scratch weights copy, same as pppo_phase2_test.py.
Each worker runs episodes_per_worker episodes back-to-back (RUN_EPISODE only, no
TRAIN/reload in the timed region) so this measures pure rollout throughput, the
thing that actually determines how many episodes/sec PPPO can collect.
"""
import sys
import shutil
import time
import multiprocessing as mp
import numpy as np

sys.path.insert(0, "/home/foxo/gateway-vulkan-rl")  # -I doesn't add the
                                                    # script's own dir on this box
from pppo_phase2_test import worker_main


def main():
    n_workers = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    episodes_per_worker = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    max_steps = int(sys.argv[3]) if len(sys.argv) > 3 else 600
    real_weights = sys.argv[4] if len(sys.argv) > 4 else "/home/foxo/gateway-vulkan-rl/sonic_policy_weights_bc_pretrained.bin"

    weights_path = f"/tmp/pppo_phase3_bench_weights_n{n_workers}.bin"
    shutil.copy(real_weights, weights_path)

    task_qs = [mp.Queue() for _ in range(n_workers)]
    result_q = mp.Queue()
    procs = [mp.Process(target=worker_main, args=(i, weights_path, task_qs[i], result_q))
             for i in range(n_workers)]

    t_launch = time.time()
    for p in procs:
        p.start()
    print(f"[bench N={n_workers}] launched {n_workers} workers, PIDs {[p.pid for p in procs]}")

    # Warm-up: let every worker's env/server fully init (Vulkan device init, shader
    # compile, etc.) BEFORE starting the timed region - this is a one-time per-process
    # cost this benchmark should not count against steady-state throughput.
    for i in range(n_workers):
        task_qs[i].put(("RUN_EPISODE", 9000 + i, 50))  # tiny warm-up episode
    for _ in range(n_workers):
        result_q.get()
    t_warm = time.time()
    print(f"[bench N={n_workers}] warm-up done in {t_warm - t_launch:.1f}s (excluded from throughput)")

    total_episodes = n_workers * episodes_per_worker
    t0 = time.time()
    for i in range(n_workers):
        for e in range(episodes_per_worker):
            task_qs[i].put(("RUN_EPISODE", 2000 + i * 1000 + e, max_steps))
    rewards = []
    for _ in range(total_episodes):
        _, kind, payload = result_q.get()
        assert kind == "EPISODE"
        rewards.append(np.sum(payload["rewards"]))
    elapsed = time.time() - t0
    eps_per_sec = total_episodes / elapsed
    steps_per_sec = (total_episodes * max_steps) / elapsed

    print(f"[bench N={n_workers}] {total_episodes} episodes ({episodes_per_worker}/worker, "
          f"max_steps={max_steps}) in {elapsed:.1f}s")
    print(f"[bench N={n_workers}] RESULT: {eps_per_sec:.3f} episodes/sec, "
          f"{steps_per_sec:.1f} steps/sec, mean_reward={np.mean(rewards):+.3f}")

    for i in range(n_workers):
        task_qs[i].put(("STOP",))
    for p in procs:
        p.join(timeout=15)
        if p.is_alive():
            print(f"[bench N={n_workers}] WARNING: PID {p.pid} did not exit, killing")
            p.kill()


if __name__ == "__main__":
    main()
