"""Pure playback - no training, no TRAIN calls, no demo ingestion (demos only feed
BC-anchor rows during TRAIN, never needed for rollout). Watch the CURRENT weights play
live at real speed, repeatedly, so you can see exactly where it gets stuck without
waiting through multi-minute demo ingestion each time. Ctrl+C to stop; nothing is
written back (weights file is never touched)."""
import sys
sys.path.insert(0, "/home/foxo/gateway-vulkan-rl")
import numpy as np
import stable_retro as retro
from sonic_rl_train import (
    GAME, COORDS_FILE, WEIGHTS_FILE, parse_coords_file, CheckpointTracker,
    run_episode, RENDER_FPS, N_BUTTONS,
)
from policy_net import PolicyNet

boxes = parse_coords_file(COORDS_FILE)
tracker = CheckpointTracker(boxes, extend_past_end=False)
print(f"Loaded {len(boxes)} checkpoint boxes ({tracker.n_checkpoints} checkpoint, "
      f"{tracker.n_enemy} enemy, {sum(1 for b in boxes if b.kind=='hazard')} hazard, "
      f"1 end-trigger)")

policy = PolicyNet(N_BUTTONS)
policy.load(WEIGHTS_FILE)
print(f"Loaded weights from {WEIGHTS_FILE} (no training will occur, this is pure playback)")

env = retro.make(game=GAME, render_mode="human")
rng = np.random.default_rng()

ep = 0
try:
    while True:
        ep += 1
        policy.load(WEIGHTS_FILE)  # in case you update weights between watches
        ep_result = run_episode(env, tracker, policy=policy, rng=rng, max_steps=7200,
                                 pre_visited=None, render_fps=RENDER_FPS)
        print(f"[watch ep{ep}] reward={ep_result['total_reward']:+.1f} "
              f"checkpoints={ep_result['n_checkpoints']} outcome={ep_result['outcome']} "
              f"len={ep_result['length']}")
except KeyboardInterrupt:
    print("\nStopped.")
finally:
    env.close()
