"""PPPO Phase 2 verification harness (2026-11-30) - exercises the NEW multi-process
rollout mechanism in ISOLATION (plan sub-steps 2a/2b/2c) before integrating it into
sonic_rl_train.py's full production main() loop. Deliberately uses the plain default
game/state (no coords/anchor/health-check complexity from main()) and reuses the
already-verified pieces (run_episode, CheckpointTracker, train_on_batch,
PolicyServerClient) imported directly from sonic_rl_train.py, not reimplemented.

Usage: pppo_phase2_test.py [weights_path] [max_steps] [n_workers]
Disposable test - does NOT touch the real sonic_policy_weights.bin; writes a scratch
copy to /tmp and trains against that.
"""
import sys
import shutil
import numpy as np
import multiprocessing as mp

sys.path.insert(0, "/home/foxo/gateway-vulkan-rl")  # -I doesn't add the
                                                    # script's own dir on this box
from sonic_rl_train import (
    train_on_batch, parse_coords_file, GAME, COORDS_FILE, SERVER_BIN,
    IW, IH, N_BUTTONS, LR, PolicyNet, PolicyServerClient,
)
from pppo_worker import ppo_worker_main


def worker_main(worker_id, weights_path, task_q, result_q):
    """Thin wrapper around the shared ppo_worker_main() (see pppo_worker.py), fixed
    to this test harness's plain default game/state/boxes - kept as its own name so
    pppo_phase3_bench.py's existing `from pppo_phase2_test import worker_main` import
    doesn't need to change."""
    boxes = parse_coords_file(COORDS_FILE)
    ppo_worker_main(worker_id, weights_path, task_q, result_q,
                     game=GAME, state=None, boxes=boxes, extend_past_end=False)


def main():
    real_weights = sys.argv[1] if len(sys.argv) > 1 else "/home/foxo/gateway-vulkan-rl/sonic_policy_weights_bc_pretrained.bin"
    max_steps = int(sys.argv[2]) if len(sys.argv) > 2 else 600
    n_workers = int(sys.argv[3]) if len(sys.argv) > 3 else 2

    weights_path = "/tmp/pppo_phase2_test_weights.bin"
    shutil.copy(real_weights, weights_path)

    task_qs = [mp.Queue() for _ in range(n_workers)]
    result_q = mp.Queue()
    procs = []
    for i in range(n_workers):
        p = mp.Process(target=worker_main, args=(i, weights_path, task_qs[i], result_q))
        p.start()
        procs.append(p)
    print(f"Spawned {n_workers} worker processes: PIDs {[p.pid for p in procs]}")

    # ---- 2a: one independent episode per worker, confirm no cross-talk ----
    for i in range(n_workers):
        task_qs[i].put(("RUN_EPISODE", 1000 + i, max_steps))

    episodes = [None] * n_workers
    for _ in range(n_workers):
        wid, kind, payload = result_q.get()
        assert kind == "EPISODE", f"expected EPISODE, got {kind}"
        episodes[wid] = payload
        print(f"  worker {wid}: reward={np.sum(payload['rewards']):+.3f} "
              f"len={len(payload['rewards'])} frames.shape={payload['frames'].shape}")
    assert all(ep is not None for ep in episodes), "a worker's episode never routed back correctly"
    print("2a PASSED: both workers produced independent episodes, correctly routed by worker_id\n")

    # ---- 2b: aggregate exactly like sequential collection's train_on_batch() would ----
    trainer_server = PolicyServerClient(SERVER_BIN, weights_path, IW, IH, N_BUTTONS)
    policy = PolicyNet(N_BUTTONS)
    rng = np.random.default_rng(42)
    result = train_on_batch(
        episodes, trainer_server, policy,
        anchor_frames=np.zeros((0, IW * IH * 4), dtype=np.float32),
        anchor_actions=np.zeros((0, N_BUTTONS), dtype=np.float32),
        rng=rng, lr=LR,
    )
    result = np.asarray(result)
    print(f"2b: combined-batch train_on_batch() result shape={result.shape} "
          f"mean={result.mean():.4f} all_finite={np.isfinite(result).all()}")
    assert np.isfinite(result).all(), "train_on_batch produced non-finite output"
    trainer_server.quit()
    print("2b PASSED: coordinator-side aggregation + TRAIN call ran cleanly on the combined episodes\n")

    # ---- 2c: reload propagation - trainer above just wrote updated weights to disk ----
    for i in range(n_workers):
        task_qs[i].put(("RELOAD",))
    acked = set()
    for _ in range(n_workers):
        wid, kind, _ = result_q.get()
        assert kind == "RELOADED", f"expected RELOADED, got {kind}"
        acked.add(wid)
    assert acked == set(range(n_workers)), f"not all workers acked: {acked}"
    print(f"2c PASSED: reload propagated to and acked by all {n_workers} workers\n")

    for i in range(n_workers):
        task_qs[i].put(("STOP",))
    for p in procs:
        p.join(timeout=15)
        if p.is_alive():
            print(f"WARNING: worker PID {p.pid} did not exit cleanly, killing")
            p.kill()

    print("ALL PHASE 2 SUB-STEPS PASSED")


if __name__ == "__main__":
    main()
