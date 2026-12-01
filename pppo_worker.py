"""PPPO worker process body (2026-11-30) - shared by pppo_phase2_test.py's isolated
verification harness AND sonic_rl_train.py's real main() training loop (--workers=N),
so there's exactly one implementation of "what a worker does," not two copies that
could silently drift apart. Each worker owns one stable_retro env (hard one-emulator-
per-process constraint, confirmed in retro_env.py) and one persistent, INFER-only
PolicyServerClient - never issues TRAIN itself, only RUN_EPISODE/RELOAD/STOP tasks
from its own queue.
"""
import ctypes
import numpy as np
import stable_retro as retro

from sonic_rl_train import (
    run_episode, CheckpointTracker, PolicyNet, PolicyServerClient,
    SERVER_BIN, IW, IH, N_BUTTONS,
)

# 2026-11-30 (Foxo's ask, memory-growth investigation): each worker is a long-lived
# process that runs MANY full-length (up to 7191-step) episodes over a run's
# lifetime, one large frame array at a time. PSS measurement (via
# /proc/<pid>/smaps_rollup, which correctly accounts for COW-shared pages unlike
# raw ps RSS) showed real, if modest, per-worker Private_Dirty growth across
# episodes - consistent with glibc heap fragmentation from varying per-episode
# allocation sizes (episodes end at different lengths on death/timeout/hazard)
# pinning the heap at a high-water mark rather than returning freed memory to the
# OS. MALLOC_ARENA_MAX alone didn't show a clear improvement (that knob controls
# multi-threaded arena proliferation; these workers are single-threaded from
# malloc's perspective, so there was likely only ever one arena to begin with -
# wrong mechanism for this specific symptom). malloc_trim(0) asks glibc directly
# to hand back whatever's reclaimable, regardless of why it's stuck - a more
# direct fix for the actual observed symptom.
_libc = ctypes.CDLL("libc.so.6")


def ppo_worker_main(worker_id, weights_path, task_q, result_q,
                     game, state, boxes, extend_past_end, pre_visited=None):
    if state is None:
        env = retro.make(game=game, render_mode=None)
    else:
        env = retro.make(game=game, state=state,
                          inttype=retro.data.Integrations.ALL, render_mode=None)
    tracker = CheckpointTracker(boxes, extend_past_end=extend_past_end)
    policy = PolicyNet(N_BUTTONS)
    # Muse's review (2026-12-01), point 3: PolicyNet.__init__ is all-zeros, and this
    # was never loaded here. Currently harmless - rollout goes through server=
    # (server.infer(), see run_episode()'s docstring for why), and run_episode()
    # only ever checks `policy is None` vs not, never reads its weights when a
    # server is passed. But an unloaded zero policy sitting here is a latent trap
    # for any future change that reintroduces a CPU-fallback read of it (and costs
    # nothing to avoid) - load it for real, and keep it current on every RELOAD too.
    policy.load(weights_path)
    server = PolicyServerClient(SERVER_BIN, weights_path, IW, IH, N_BUTTONS)
    try:
        while True:
            task = task_q.get()
            if task[0] == "STOP":
                break
            if task[0] == "RELOAD":
                server.reload()
                policy.load(weights_path)
                result_q.put((worker_id, "RELOADED", None))
                continue
            if task[0] == "RUN_EPISODE":
                _, seed, max_steps = task
                rng = np.random.default_rng(seed)
                # PPPO-fix (2026-12-01, Foxo's catch): run_episode() DOES take a
                # server= argument again, and this worker's own INFER-only server
                # IS the right thing to pass here - see run_episode()'s own
                # docstring for why GPU-offloaded rollout is specifically what
                # makes the parallel (multi-worker) case scale, unlike the
                # single-process path.
                ep = run_episode(env, tracker, policy=policy, rng=rng, max_steps=max_steps,
                                  pre_visited=pre_visited, server=server)
                result_q.put((worker_id, "EPISODE", ep))
                del ep  # drop our own reference before trimming - the queue already
                        # pickled a copy, this process doesn't need to hold one too
                _libc.malloc_trim(0)
    finally:
        server.quit()
        env.close()
