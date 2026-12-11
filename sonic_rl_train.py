"""
Step 4/5 real-RL driver: trains the tiny conv policy net (sonic_policy_train.cpp, run
via Vulkan+CPU-fallback ggml backend_sched) against stable-retro's
SonicAndKnuckles3-Genesis-v0, Angel Island Zone Act 1, using the user's hand-traced
checkpoint coordinate list (coords.list) for reward shaping - replacing the earlier
Delta-score/rings placeholder entirely.

Algorithm: PPO (clipped-surrogate objective, learned value-head critic, entropy
bonus) with batch-level standardized advantage (return minus the critic's own value
prediction) - see train_on_batch()'s own comment for the full PPO-upgrade history
(Phases 1-4, 2026-11-22) and sonic_policy_server.cpp's matching C++ TRAIN graph.

PPO-promotion (2026-12-01): this file previously drifted from the architecture that
actually trained the live weights - it carried a since-abandoned 2.3M-param/4-frame-
stacking architecture upgrade (N_STACK, server.infer()-based rollout) that was never
finished (policy_net.py never gained the matching N_STACK import) and would have
needed a from-scratch retrain against Gateway's real, much smaller trained backbone.
Reverted rollout/architecture back to the single-frame, numpy-CPU-forward design this
file's own Step 14/37 comments already say is correct at this model's real size
(288,658 params) - see run_episode()'s own CPU-fallback branch, now the ONLY rollout
path. The --interactive human-play mode from the same drifted period is removed for
the same reason (untested against this reverted path); re-add properly, independently
verified, if still wanted.

Usage: python3 -I sonic_rl_train.py [n_train_episodes] [n_baseline_episodes] [max_steps] [fresh_init] [extend_past_end] [start_mode]

start_mode (default/boss/mid, default "default"): Step 28, selects the three-way
boss-training comparison method. "default" = method 2a (full-level-replay, real
ROM, normal Act1 start, extend_past_end as given above). "boss" = method 2b
(decomp ROM, AngelIslandZone.Act1Boss save-state, extend_past_end forced True).
"mid" = method 2c (decomp ROM, AngelIslandZone.Act1Midpoint save-state,
extend_past_end forced True). See START_MODES above and CheckpointTracker.reset()'s
pre_visited parameter for why 2b/2c need to pre-seed the cutscene-trigger box as
already-visited (they start past it in-game, and it would otherwise never
naturally re-fire in that episode's x range, permanently locking the boss trigger).

fresh_init (0/1, default 0): if 1, deletes any existing WEIGHTS_FILE before training so
the run starts from the trainer's own random init, matching this script's original
unconditional-delete behavior. Default 0 PRESERVES an existing WEIGHTS_FILE (e.g. a
BC-pretrained checkpoint deliberately copied into place beforehand) and warm-starts from
it instead. This default was changed deliberately (see AGENTS.md "Step 13") - the old
unconditional `os.remove(WEIGHTS_FILE)` at the top of main() silently discarded any
BC-pretrained starting point every single time this script ran, which would have thrown
away a confirmed-clean, independently fit-checked 60-epoch BC-pretrain result the first
time this script was invoked after copying it into place. Pass fresh_init=1 explicitly
to get the old from-scratch behavior back.

extend_past_end (0/1, default 0): Step 22, method 2a (full-level-replay-to-boss). If 1,
the original end-trigger (x>=12210) becomes a one-time milestone reward instead of an
episode terminator, so the episode continues through the merged AIZ1-continuation boxes
toward the boss trigger (x>=4465) instead of stopping at the original Act1 finish. Needs
a correspondingly larger max_steps - see AGENTS.md "Step 22" for the real per-episode
timing this implies. Default 0 preserves the exact original Act1-only behavior.
"""
import ctypes
import json
import os
import shutil
import struct
import sys
import time
import subprocess
from collections import deque

import numpy as np
import stable_retro as retro

sys.path.insert(0, "/home/foxo/gateway-vulkan-rl")
from checkpoints import parse_coords_file, CheckpointTracker

# Opt-in live-visible rendering (added for a TUF-only smoke-test visibility request,
# not part of Gateway's normal fast/headless training path - OFF by default, zero
# behavior change for any run that doesn't set these env vars). When RENDER_HUMAN=1,
# every RENDER_EVERYth episode is rendered to a real on-screen window
# (retro_env's own render_mode="human" path, auto-called from env.step()/reset())
# and paced to roughly RENDER_FPS so a human can actually watch it, instead of
# running near-instantly like the normal headless rollout.
RENDER_HUMAN = os.environ.get("RENDER_HUMAN", "0") == "1"
RENDER_EVERY = int(os.environ.get("RENDER_EVERY", "1"))
RENDER_FPS = float(os.environ.get("RENDER_FPS", "60"))  # 2026-11-21 (Foxo's ask): was
# 30 - no reason to run this already-slow (single-frame-per-step, serial-subprocess
# IPC) rollout at half the Genesis's own ~60Hz native rate by default; 30 only ever
# made sense as a deliberately-slowed-down pace, not the default.
from policy_net import PolicyNet, IW, IH
from boss_hit_counter import check_boss_hit_counter_sanity, BossHitDetector, structural_offset
# NOTE: `from bc_pretrain import build_combined_batch` is deliberately NOT imported
# here at module level - bc_pretrain imports ingest_demo, which itself imports GAME/
# COORDS_FILE/etc. FROM THIS FILE, creating a real circular import
# (sonic_rl_train -> bc_pretrain -> ingest_demo -> sonic_rl_train) that crashes with
# "cannot import name 'build_combined_batch' from partially initialized module" if
# done at the top. Imported instead inside main(), right where it's used - by the
# time main() runs, this deferred import only matters when this file is executed
# directly as __main__ (ingest_demo's nested re-import of "sonic_rl_train" as a
# plain module never reaches main() at all, since that import's __name__ is
# "sonic_rl_train" not "__main__", so the cycle never actually closes).

# Fixed, policy-independent reference batch for the standing health check (Step 15) -
# the SAME 5 real human demos used for BC-pretraining, loaded with the real (not
# diagnostic-override) coords.list end-trigger threshold.
HEALTH_CHECK_DEMOS = [
    "/home/foxo/gateway-vulkan-rl/demos/SonicAndKnuckles3-Genesis-v0-AngelIslandZone.Act1-BottomRoute-000000.npz",
    "/home/foxo/gateway-vulkan-rl/demos/SonicAndKnuckles3-Genesis-v0-AngelIslandZone.Act1-BottomRoute-000001.npz",
    "/home/foxo/gateway-vulkan-rl/demos/SonicAndKnuckles3-Genesis-v0-AngelIslandZone.Act1-TopRoute-000000.npz",
    "/home/foxo/gateway-vulkan-rl/demos/SonicAndKnuckles3-Genesis-v0-AngelIslandZone.Act1-TopRoute-000001.npz",
    "/home/foxo/gateway-vulkan-rl/demos/SonicAndKnuckles3-Genesis-v0-AngelIslandZone.Act1-TopToBottomRoute-000000.npz",
    # 2026-11-20 (Foxo's ask): new full-act recordings made specifically to add speed/
    # trajectory variety into the loop sections, after the frame-stacking-vs-momentum
    # investigation found the policy's own rollout approaches the loop differently
    # than any of the original 5 demos ever did. "demos_fullact/" in the path is what
    # build_combined_batch() uses to auto-detect full_act=True (continues past the old
    # cutscene trigger instead of truncating there) - see bc_pretrain.py's own comment.
    "/home/foxo/gateway-vulkan-rl/demos_fullact/SonicAndKnuckles3-Genesis-v0-AngelIslandZone.Act1-FullAct-FullSpeedAhead-000000.npz",
    "/home/foxo/gateway-vulkan-rl/demos_fullact/SonicAndKnuckles3-Genesis-v0-AngelIslandZone.Act1-FullAct-HighSpeed-000000.npz",
    "/home/foxo/gateway-vulkan-rl/demos_fullact/SonicAndKnuckles3-Genesis-v0-AngelIslandZone.Act1-FullAct-HighSpeed-000001.npz",
    "/home/foxo/gateway-vulkan-rl/demos_fullact/SonicAndKnuckles3-Genesis-v0-AngelIslandZone.Act1-FullAct-HighSpeed-000002.npz",
    "/home/foxo/gateway-vulkan-rl/demos_fullact/SonicAndKnuckles3-Genesis-v0-AngelIslandZone.Act1-FullAct-HighSpeed-000003.npz",
    "/home/foxo/gateway-vulkan-rl/demos_fullact/SonicAndKnuckles3-Genesis-v0-AngelIslandZone.Act1-FullAct-HighSpeed-000004.npz",
    "/home/foxo/gateway-vulkan-rl/demos_fullact/SonicAndKnuckles3-Genesis-v0-AngelIslandZone.Act1-FullAct-HighSpeed-000005.npz",
    "/home/foxo/gateway-vulkan-rl/demos_fullact/SonicAndKnuckles3-Genesis-v0-AngelIslandZone.Act1-FullAct-HighSpeed-000006.npz",
    "/home/foxo/gateway-vulkan-rl/demos_fullact/SonicAndKnuckles3-Genesis-v0-AngelIslandZone.Act1-FullAct-HighSpeed-000007.npz",
    "/home/foxo/gateway-vulkan-rl/demos_fullact/SonicAndKnuckles3-Genesis-v0-AngelIslandZone.Act1-FullAct-HighSpeedWithWater-000000.npz",
    "/home/foxo/gateway-vulkan-rl/demos_fullact/SonicAndKnuckles3-Genesis-v0-AngelIslandZone.Act1-FullAct-LoopRetryWithScuffedBossFight-000000.npz",
    "/home/foxo/gateway-vulkan-rl/demos_fullact/SonicAndKnuckles3-Genesis-v0-AngelIslandZone.Act1-FullAct-MidSpeed-000000.npz",
    "/home/foxo/gateway-vulkan-rl/demos_fullact/SonicAndKnuckles3-Genesis-v0-AngelIslandZone.Act1-FullAct-MidSpeed-000001.npz",
    "/home/foxo/gateway-vulkan-rl/demos_fullact/SonicAndKnuckles3-Genesis-v0-AngelIslandZone.Act1-FullAct-OtherRoute-000000.npz",
    "/home/foxo/gateway-vulkan-rl/demos_fullact/SonicAndKnuckles3-Genesis-v0-AngelIslandZone.Act1-FullAct-SlowLoopRetry-000000.npz",
]


def vmrss_mb() -> float:
    """Current resident set size of THIS process, in MiB, read straight from the
    kernel via /proc/self/status - used to get a real, externally-verifiable memory
    timeline (not an estimate) proving the frame-retention fix actually keeps memory
    flat across the run, instead of growing with episode count as it did before."""
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024.0
    return -1.0


def sys_mem_available_mb() -> float:
    """Step 17: system-wide MemAvailable (MiB), read straight from /proc/meminfo -
    added after a real thrashing incident where THIS process's own VmRSS stayed
    flat/healthy the whole time while something else (a now-fixed einsum-driven
    memory spike in policy_net.py, triggered by the periodic health check) took the
    whole machine down. VmRSS alone was NOT sufficient to catch that in the log - this
    is the system-level complement, printed every episode now (not every 10) per the
    explicit ask after that incident, so a repeat of ANY large, sudden allocation
    (this one or a different one) shows up immediately rather than being inferred
    after the fact from a stalled log."""
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024.0
    return -1.0

GAME = "SonicAndKnuckles3-Genesis-v0"
COORDS_FILE = "/home/foxo/gateway-vulkan-rl/coords.list"
# 2026-11-19 (Foxo's ask, after a real live-watching session where an episode's
# `outcome=died` termination was suspected - wrongly, confirmed by direct replay - to
# be the water, when it was actually an unrelated pit-fall): both former water-hazard
# boxes (now commented out of coords.list, so CheckpointTracker no longer sees them at
# all) are duplicated here PURELY for this passive debug print - zero effect on
# reward/outcome, just so a future "did it touch water" question is answered directly
# in the log instead of requiring a replay-and-trace exercise every time.
# NOTE field order here is (x_min, x_max, y_min, y_max) - deliberately NOT the same
# convention as coords.list's own ((x1,y1),(x2,y2)) corner-pair notation (caused a
# real mix-up, 2026-11-19: reading these 4 bare numbers as (x1,y1,x2,y2) by pattern-
# matching coords.list's convention makes them look transposed/overlapping when
# they're not - verify against parse_coords_file()'s own x_min/x_max/y_min/y_max
# output, not against the raw file's corner-pair layout, if this ever looks wrong
# again).
WATER_BOXES = [
    (1526, 1821, 1328, 1443, "first water (near start, has spikes+spring nearby)"),
    (9149, 9794, 1340, 1393, "second water (deeper, leads into underwater route)"),
]
# Step 28: three-way boss-training comparison (2a/2b/2c). 2a (full-level-replay) uses
# the real ROM/default start exactly as before. 2b/2c start from a save-state already
# past the Act1->Act2 cutscene, captured against the DECOMP ROM (confirmed
# RAM-compatible with the real ROM per the earlier lockstep test, but the save files
# themselves are ROM-build-specific) - these need a different `game`/`state`/`inttype`
# for retro.make(), selected via main()'s start_mode argument, not GAME/COORDS_FILE
# above (coords.list itself is unchanged - same x/y checkpoint definitions apply to
# both ROMs given the confirmed RAM compatibility).
DECOMP_GAME = "SonicKnuckles3Decomp-Genesis"
START_MODES = {
    "default": {"game": GAME, "state": None},                               # 2a
    "boss":    {"game": DECOMP_GAME, "state": "AngelIslandZone.Act1Boss"},   # 2b
    "mid":     {"game": DECOMP_GAME, "state": "AngelIslandZone.Act1Midpoint"},  # 2c
}
WEIGHTS_FILE = "/home/foxo/gateway-vulkan-rl/sonic_policy_weights.bin"
# Step 22: opportunistic save-state capture for boss-training method 2b - the FIRST
# time EVER (across however many runs of this script, not per-episode) that a real
# episode reaches the boss trigger, the emulator state at that moment is persisted
# here. Checked via simple file-existence (idempotent across repeated script
# invocations, not just within one run) rather than re-captured every time, since
# method 2b specifically wants ONE canonical, reusable save-state, not a different
# one each time.
BOSS_SAVESTATE_PATH = "/home/foxo/gateway-vulkan-rl/boss_pretrigger_savestate.state"
# Step 24/25: boss-defeated is now a clean episode-end condition, same tier as the
# existing end-trigger/hazard/death terminations - per explicit instruction, "going
# forward" not just for the one bulk-analysis run. Multi-act/Act2 continuation is
# explicitly deferred - defeating the boss just ends the episode cleanly, it does
# NOT try to continue into Act 2. Reward magnitude: no specific value was given, so
# this picks END_REWARD's own value (5.0) - "same tier" as the other terminal
# conditions, not a new arbitrary scale - flagged here as a judgment call, open to
# adjustment if the coordinator wants a different value once real boss-defeat data
# exists to calibrate against.
BOSS_DEFEATED_REWARD = 5.0
# Step 30: PRIMARY defeat-detection signal, replacing BossHitDetector's RAM
# hit-counter-address tracking (which is kept running below purely as a secondary/
# informational metric - it no longer gates outcome or BOSS_DEFEATED_REWARD at all).
# Confirmed tonight via 11/11 full visual verification (explosion animation +
# victory signpost, every single time) and a real 300-episode re-scan: the
# hit-counter's WARP_WINDOW_FRAMES=10 candidate-capture window closes long before
# the real boss-object RAM event (observed 400-600+ frames after boss_trigger),
# so it silently missed 111/300 genuine defeats in the smoke test this was built to
# re-verify. The game's own engine reliably freezes the in-game clock the instant a
# boss defeat resolves (independent of the hit-counter's RAM-slot-tracking
# unreliability) - a score jump while the boss fight is active, immediately
# followed by the Timer byte holding perfectly constant for
# SCORE_JUMP_CONFIRM_FRAMES straight frames, is what tonight's investigation
# actually confirmed as the real signature; neither condition alone was ever
# checked as sufficient on its own (an ordinary non-fatal score tick without a
# clock freeze isn't a defeat; a Timer byte that happens to hold for only 1-2
# frames without a preceding score jump is not distinguished from normal
# frame-to-frame emulation jitter) - this mirrors the identical fix just landed in
# Gateway's own sonic_rl_train.py.
TIMER_BYTE_ADDR = 0xFE25  # in-game clock byte within get_ram()'s concatenated array -
                           # same address used throughout tonight's freeze-signature
                           # investigation (scan_freeze_300.py/scan_freeze_signature.py),
                           # visually cross-referenced against the on-screen TIME HUD.
SCORE_JUMP_CONFIRM_FRAMES = 10  # frames the Timer byte must hold constant after a score
                                 # jump before trusting it as a real defeat, not a
                                 # coincidental 1-2-frame emulation stall.
# Step 14: replaced the old per-episode sonic_policy_train subprocess spawn (one fresh
# process + full Vulkan device/shader re-init per episode) with ONE persistent server
# process that keeps the Vulkan device + weight tensors resident for the whole run,
# used for the TRAIN (REINFORCE gradient update) call every episode. Directly measured
# win: ~17s -> ~7s per TRAIN call (time_split_test.py), confirmed numerically
# equivalent to the old subprocess trainer first (verify_server_equivalence.py:
# max|loss diff|=4.2e-7, byte-identical final weights).
#
# Rollout action-selection stays on numpy CPU (PolicyNet.forward_with_value()) rather
# than the server's INFER opcode: at the real, currently-trained 288,658-param
# architecture, the fixed per-call IPC/scheduling overhead dominates (numpy-CPU
# rollout = 2.817ms/step vs server-IPC rollout = 4.679ms/step, rollout_compare_test.py).
# A since-abandoned 2.3M-param architecture upgrade briefly flipped this (per-call
# compute dominating IPC at that size, confirmed live on TUF), but that upgrade was
# never finished/retrained (see this file's own module docstring, PPO-promotion
# 2026-12-01) - if a real larger architecture is ever retrained, re-measure before
# reverting this, since the flip is a function of model size, not a universal rule.
SERVER_BIN = "/home/foxo/gateway-vulkan-rl/sonic_policy_server"
GAMMA = 0.95
# 2026-11-19 (Foxo's ask): linear LR warmup for the RL loop itself, same fix pattern
# that solved BC-pretraining's clamp-boundary-lockup saturation bug (narrower output
# init + LR warmup). Motivation: a correctly BC-pretrained warm start now begins
# already confident (near 0/1 outputs, close to the server's [0.02,0.98] logit clamp)
# instead of near-0.5 like a random init - so it has much less room before a few
# noisy/wrong-direction REINFORCE updates push it into the clamp's flat zero-gradient
# zone. Observed directly: a correctly-pretrained run collapsed to the same
# deterministic (checkpoints=2, reward=+0.0) flatline within ~15-20 episodes, right
# after starting strong (10-16/66 checkpoints). Warming LR up over the first
# RL_LR_WARMUP_EPISODES episodes gives the optimizer gentler early steps while the
# policy is at its most saturated/fragile, the same way it did for BC-pretraining.
# Also plausibly helps with today's unrelated momentum-reset issue (AdamW momentum
# only persists within one server process lifetime, and this project restarted the
# server many times today switching GPU backends) - gentler steps right after any
# fresh process start, warm-started or not, should be strictly safer.
RL_LR_WARMUP_EPISODES = 30
def _warmup_lr(ep_i: int, target_lr: float) -> float:
    if ep_i >= RL_LR_WARMUP_EPISODES:
        return target_lr
    frac = 0.01 + 0.99 * (ep_i / RL_LR_WARMUP_EPISODES)
    return target_lr * frac

# 2026-11-30 (Gemini's "cold critic shock" finding, independently corroborated by this
# project's own [value-check] prints every run: a large mean|return-value| error on the
# very first batch - 2.30 in Run 2, 0.32 in Run 3 - that shrinks fast). BC-pretrain only
# ever trains the actor; the value head (w_v/b_v) starts randomly initialized and has
# never seen a single gradient before RL begins. Since VALUE_COEF is a flat constant
# from episode 1 (no warmup of its own, unlike RL_LR_WARMUP_EPISODES above), a
# miscalibrated early critic can in principle generate much larger advantage magnitudes
# than a calibrated one would, right when the policy is still close to its fragile
# BC-pretrained starting point - the same "fragile-early-steps" window
# RL_LR_WARMUP_EPISODES already exists to protect, just via a different mechanism
# (that one softens EVERY gradient uniformly; this one removes the actor's own gradient
# specifically, so the critic can calibrate without the policy being pushed around by
# its own uncalibrated baseline).
#
# This ggml build's TRAIN graph has no per-call parameter-freeze hook (confirmed:
# sonic_policy_server.cpp marks all 8 tensors - including the shared backbone - as
# params together, once, at server startup; ggml-opt.h has no param_filter/freeze
# equivalent), so a true "freeze the backbone" isn't a flag this project can flip
# without a real new C++ graph (considered, see gateway-vulkan-rl-pppo-2026-11-30
# memory - deliberately NOT done here, chosen as the higher-cost "if this doesn't work"
# fallback). This is the cheap, Python-only approximation Foxo chose to try FIRST:
# zero the actor's own gradient contribution (the PPO advantage coefficient) during the
# warmup window, leaving VALUE_COEF's regression loss untouched so the critic still
# trains fully. `ppo_loss = -min(ratio*adv, clip(ratio,...)*adv)` is exactly 0 when
# adv=0 for every row, so this removes the actor-loss gradient term entirely rather
# than merely shrinking it - not a soft ramp, matching exactly what was proposed and
# agreed. The shared backbone (kernel1/kernel2/w_d1/b_d1) can still move a little from
# the value-regression loss's own backward pass during this window - this is NOT a
# hard freeze of the backbone, only of the actor's own gradient source - a known,
# accepted limitation of this approach versus the real C++ fix.
# Does NOT zero the BC-anchor rows' coefficient (`a_coef`/ANCHOR_WEIGHT) - that's a
# plain, bounded BCE loss unrelated to the critic/advantage mechanism this is meant to
# protect against, and keeping it active during warmup is actively useful: it's the
# stabilizing signal holding the policy near good behavior while the critic catches up.
CRITIC_WARMUP_EPISODES = 30  # same window as RL_LR_WARMUP_EPISODES - no evidence either
# way yet on the right number; reusing an already-precedented magnitude in this exact
# codebase rather than inventing an untested one. Revisit once this run's own
# [value-check] prints show how long the critic actually takes to calibrate.


LR = 0.001  # Step 37k (2026-11-17 morning): raised back up from the 0.0001 stopgap
# after finding and fixing the REAL root cause Foxo asked about ("why does a bigger
# net suddenly not learn?") - w_d1's weight-init std was a hardcoded constant (0.05)
# never re-derived when the architecture upgrade grew its fan-in (FLAT) 8x to 35,840,
# leaving it ~6.7x too large (should be sqrt(2/35840)~=0.0075) - ~44x too much
# pre-activation variance feeding the output sigmoids from initialization, before any
# training at all (see sonic_policy_server.cpp's Step 37k comment for the full
# reasoning). Direct evidence this was dominant, not just a secondary factor:
# overfit_noise_check.py on a trivial fixed 64-sample batch went from "can't even
# get loss below ~5 after 150 calls at lr=0.0001" (old init) to "converges to
# loss~0.0005 almost immediately" at 10x HIGHER lr=0.001 (new, fan-in-corrected
# init) - not a marginal improvement, a different regime. All of this session's
# other mitigations (logit clamp, minibatch cap, direction suppression, death-credit
# decoupling, step penalty) stay in place as layered safety nets regardless - this
# fix address the STARTING CONDITION, not the REINFORCE-specific single-episode-
# batch instability those target, which is likely still real on its own.
# (superseded notes below, keeping for history:)
# the very next above-average episode (episode 2/300: pg_loss=-526.2, then frozen
# saturated at pg_loss=+0.0000 every episode after). Root cause is NOT just LR scale -
# this project trains on one full episode (T~7191) as a single multi-minibatch TRAIN
# call (72 minibatches/epoch, same trajectory), using unclipped BCE-with-logits on the
# C++ server side; a few confidently-wrong steps can blow up loss without bound, and
# because the 72 minibatch updates happen sequentially WITHIN that one call, each
# pushes weights further toward saturation before the next sees it - a compounding
# effect LR alone can only dampen, not fix. This is a stopgap while real gradient
# clipping is added to sonic_policy_server.cpp's TRAIN path (the durable fix) - revisit
# once that's in and verified; this value may be able to come back up afterward.
# (superseded note, keeping for history:) Step 37: lowered from 0.003 - that value caused a one-shot policy
# collapse on the first above-average episode after the 2026-11-12 architecture
# upgrade (16x bigger net): episode 3/300 landed pg_loss=-27898.93 (vs ~0.0-2.1 on
# every ordinary episode), which saturated the policy's sigmoid outputs to exactly
# 0/1 - a self-consistent zero-gradient fixed point (sampled actions always match a
# saturated prediction exactly, so BCE loss is identically 0 every epoch after,
# forever). Confirmed live on TUF: every episode from #5 onward read
# reward=+0.0 checkpoints=0/66 len=7191 outcome=timeout pg_loss=+0.0000, and the
# saved weights (preserved as sonic_policy_weights_COLLAPSED_ep4_lr003_20261116.bin)
# had no NaN/Inf and modest max|weight|=1.07 - the saturation is in the forward
# pass's accumulated activations, not the raw weight magnitudes, so a NaN/Inf check
# alone would have missed this. Mirrors the identical lr=0.01->0.001 fix already
# needed for bc_pretrain.py at this same architecture size - re-tune LR again if the
# net's capacity changes further.
NEPOCH_PER_UPDATE = 1
# PPO-upgrade Phase 2 (2026-11-22): was implicitly 1 (one run_episode() -> one
# train_on_episode() call, every single iteration) - gap #2 against a proven PPO/A2C
# baseline (see gateway-vulkan-rl-step38-39-status-2026-11-22 memory). Small to start -
# verify this empirically before raising it further, same as every other tunable in
# this project; 4 is enough to test the batching/standardization plumbing without
# making each update 4x slower to iterate on during verification.
N_EPISODES_PER_UPDATE = 4
# Step 15: lowered from 0.02 after a real, reproducible entropy-collapse failure was
# found (not by this agent - the user watched the live agent on sc4 and it looked
# wrong). A controlled A/B on sc4 (600 real env steps, same code/frames, BC-only
# checkpoint vs the episode-327+ RL checkpoint) showed: BC-only had RIGHT at p=0.993,
# every other button correctly near 0, clean +1249 x-progress, std 0.11-0.33 across
# the buttons that should vary on real frames (matches the original BC fit-quality
# check in "Step 13"). The RL checkpoint had RIGHT NEVER exceeding p=0.5 (mean 0.47),
# five unrelated buttons stuck "on" ~100% of the time regardless of frame content,
# EVERY button's probability std across real, visually different frames in the
# 0.002-0.017 range (near-zero - the policy stopped responding to the image at all),
# and x-progress collapsed from +1249 to +317 wandering near spawn. `w_d2` (final
# layer) weight magnitude was essentially unchanged between the two checkpoints
# (mean|v| 0.0926 -> 0.0922), ruling out the earlier BC weight-decay fix as the cause.
#
# Mechanism: `entropy_coef` multiplies a dense, EVERY-SINGLE-STEP bonus that is
# maximized exactly when every button sits at p=0.5 regardless of the frame - i.e. the
# loss function literally rewards ignoring the image. The real reward signal
# (CHECKPOINT_REWARD=1.0) is sparse - most steps in a 3000-step episode get ~0 raw
# reward, so after standardizing returns to zero-mean/unit-std, the policy-gradient
# term's advantage is itself near-zero on most steps, meaning the entropy bonus's
# constant, advantage-independent pull is the ONLY consistently-nonzero gradient
# signal on the majority of steps. Accumulated over 300+ episodes, it won the
# tug-of-war and dragged a previously-sharp, correct BC-pretrained policy back toward
# input-independent noise.
#
# Why 0.02 wasn't caught before being used this long: it was chosen to fix the
# OPPOSITE failure mode - real run #1 collapsed to near-DETERMINISTIC (zero-entropy)
# behavior within ~24 episodes at max_steps=600 with no entropy bonus at all (see
# "First real run collapsed" above). 0.02 was validated by (a) an exact-match
# synthetic sanity check confirming the loss formula was wired correctly, and (b) one
# real 80-episode run at max_steps=600 (run #2) that explicitly did NOT collapse and
# showed a real, if modest, learning signal. That validation only ever exercised ONE
# direction of the failure (collapse-to-deterministic) and only at the small scale it
# was tested at. Rough cumulative-pressure accounting: run #2 had 1 gradient
# minibatch/episode (600 steps / SAFE_MINIBATCH=2000 -> 1 chunk) * 80 episodes = 80
# total entropy-weighted gradient steps with no collapse-to-uniform observed. The
# collapsed run used max_steps=3000 -> 2 minibatches/episode, and had reached episode
# 327+ (>= 654 cumulative entropy-weighted gradient steps, over 8x more than the
# validated-safe count) before anyone checked policy sharpness again. Nobody added a
# check for collapse-to-UNIFORM (the opposite direction) when scaling up episode
# length/count 5x and 6x respectively from the validated regime - that's the actual
# gap, not a one-off mistake in picking 0.02 itself at the time.
#
# FIRST attempt was 0.003 (~6.7x lower, inside the 4-10x-lower range suggested when
# this bug was reported) - picked above the naive linear extrapolation of the
# 80-step-safe budget (0.02 * 80/654 =~ 0.0024) to keep a safety margin against the
# ORIGINAL failure mode. The standing health check below caught a THIRD failure mode
# at that value, within the very first 40-episode smoke test it was meant to validate
# against: episodes 1-22 looked genuinely good (episode-20 health check: RIGHT
# mean=0.994, std=0.067 - correctly confident AND still context-sensitive), then at
# episode 23 the policy suddenly locked onto a sharp, WRONG, fully-deterministic
# combo (LEFT+DOWN+C held constant, confirmed via the episode-40 health check: LEFT
# mean=0.990, DOWN mean=0.913, C mean=1.000/std=0.0, RIGHT mean=0.021) and flatlined
# at reward=0.0 for the remaining 17 episodes straight with no recovery - a classic
# "confidently stuck in a bad local optimum, too little residual exploration pressure
# left to escape it" REINFORCE pathology, NOT the same "ignore the image entirely"
# collapse signature as before (that one had every button hovering near p=0.5; this
# one has several buttons pinned at 0 or 1 with near-zero variance, i.e. genuinely
# sharp, just wrong and un-escapable). This means 0.003 over-corrected: it fixed the
# "policy is too flat" problem but removed enough exploration pressure to expose a
# different, faster-onset problem (stuck by episode ~23, not degraded gradually by
# episode ~327).
#
# SECOND attempt was 0.01 (2x lower than the original 0.02, not 4-10x as first
# suggested) - needed real testing to find, not just reasoning: the originally-
# discussed 0.002-0.005 range was too aggressive once actually run. No NaN, no
# permanent flatline this time, BUT a third real failure was found anyway by
# upgrading the verification method: the self-play-frame health check looked clean at
# both episode 20 and 40, but re-checking against the FIXED real demo frames (the
# same ones used for BC-pretraining, independent of whatever this policy's own
# rollout happened to do) showed overall accuracy had fallen to 0.502 - WORSE than
# just always guessing the majority class (0.9644). B/DOWN/C were predicted at ~1.0
# on every frame regardless of the true label. Two different entropy_coef values
# each produced a different, real, independently-confirmed degradation within 25-40
# episodes - not a "find the right constant" problem.
#
# Step 16: REMOVED ENTIRELY, not just weakened further. Foxo's reasoning (via the
# coordinator): "Mashing buttons and holding them isn't a skill; pressing them in the
# right sequence to beat a level is." An entropy bonus structurally rewards the net
# for being UNPREDICTABLE - that was never actually a proxy for "explore useful
# behavior," it's a proxy for "be noisy," and BOTH real failures above (a sharp wrong
# deterministic lock, AND "hold everything" noise) are consistent with that mismatch
# rather than just unlucky constant values. `sonic_policy_train.cpp`/
# `sonic_policy_server.cpp` no longer compute or accept an entropy term at all - the
# TRAIN wire protocol dropped the `entropy_coef` field entirely (see
# `sonic_policy_server.cpp` "Step 16").
#
# Replaced by a BC-anchor loss instead: each TRAIN call now ALSO mixes in a small,
# fixed-weight BCE loss against a random subsample of the same 5 real demo frames
# already loaded for the health check below (see ANCHOR_WEIGHT/ANCHOR_BATCH_SIZE and
# train_on_episode()). This anchors the policy toward known-good, DEMONSTRATED
# behavior rather than toward generic randomness - a far more targeted way to say
# "don't forget what BC already taught you" than entropy ever was.
#
# Real, non-obvious lesson for whoever revisits this regardless of which mechanism is
# in use: validate any such "default" regularizer bidirectionally and at the ACTUAL
# scale it'll run at, not just once at a smaller validated scale, and not just against
# the specific failure mode it was introduced to fix - that exact asymmetry is what
# let the original entropy_coef=0.02 silently drift for 300+ episodes.
ANCHOR_BATCH_SIZE = 300  # frames per TRAIN call, re-sampled fresh each call from the
DIAG_SAMPLE_SIZE = 500  # rows used for the anchor-check print diagnostic only (not training)
# full real-demo pool (health_frames, loaded once in main() - see its own comment).
# ~10% of a full 3000-step episode's own frame count - meaningful but not dominant by
# row count; re-sampling each call (rather than reusing one fixed subset) means the
# full demo pool gets covered in expectation over many episodes instead of overfitting
# to one slice of it.
ANCHOR_WEIGHT = 1.0  # per-sample coefficient for anchor rows, in the SAME units/scale
# as the real REINFORCE advantage (both multiply the same bce_action term - see
# sonic_policy_server.cpp). Real advantages are standardized to ~unit std and clipped
# to +/-3 (ADVANTAGE_CLIP below), so 1.0 sits at "a mildly-better-than-average episode"
# scale - deliberately not large enough to swamp a genuinely strong or weak episode's
# real signal, which can clip up to 3x this value. Validated empirically (not just by
# this reasoning) via a printed per-episode diagnostic comparing the anchor batch's
# mean BCE contribution against the episode batch's mean |advantage|-weighted BCE
# contribution - see train_on_episode().
# Step 15 (second real bug found in the SAME smoke test that validated the
# entropy_coef fix above): raised from 0.01 after the 40-episode smoke test went NaN
# at episode 12/13 - episode 12 scored reward=+16.0 (16/34 checkpoints, the best
# result in the whole run) and the very next TRAIN call on that batch produced
# non-finite loss, with every weight tensor fully NaN-contaminated from that point on
# (confirmed via the [nan-diag] dump already wired into sonic_policy_server.cpp).
# This is the EXACT SAME mechanism as the BC-pretraining NaN saga ("Step 12/13"):
# unbounded weight/logit growth eventually overflows a float32 logit to inf, and
# `inf * 0` (the button-mask multiply, for any button whose target is 0 that step) is
# NaN by IEEE754 definition - wd=0.01 was already shown insufficient to prevent this
# in BC-pretraining (only delayed it, epoch 20->38), and wd=0.1 was needed there for a
# fully clean run. RL's WEIGHT_DECAY was never revisited after that BC-pretraining
# fix - it was left at the original, never-actually-validated-for-RL 0.01.
# Lowering entropy_coef (the fix directly above) made this MUCH worse, not
# unrelated: the old entropy_coef=0.02 was simultaneously (a) causing the entropy-
# collapse correctness bug AND (b) incidentally providing numerical stability as a
# side effect, by constantly pulling every probability back toward 0.5/bounding logit
# magnitude. Removing most of that pull to fix (a) removed the protective side effect
# in (b) too, exposing the same underlying weight-decay-insufficiency this project
# already found and fixed once in BC-pretraining, just never carried over to the RL
# path. Raised to 0.1 - the SAME value validated clean for 60 full epochs with zero
# NaN in BC-pretraining, not a new guess. (AdamW's per-step decay is `lr * wd`, but
# Adam's own gradient normalization means the "wd" value itself, not lr*wd, is what
# mainly governs whether decay keeps pace with weight growth across many steps
# regardless of lr - so directly reusing the validated wd=0.1 is better-justified than
# rescaling it by RL's lower lr=0.003 vs BC's lr=0.01.) Re-verify after this change
# the same way every prior weight-decay change in this project was verified: run it
# for real and check the log for NaN, don't just trust the reasoning.
WEIGHT_DECAY = 0.1
# PPO-upgrade Phase 1 (2026-11-22): the persistent TRAIN graph in sonic_policy_server.cpp
# had NO entropy term at all until this phase - diagnosed as one of the 5 concrete gaps
# between this project's vanilla REINFORCE and a proven PPO/A2C baseline (see
# gateway-vulkan-rl-step38-39-status-2026-11-22 memory for the full list). Starting
# small and tunable, not copying sonic_policy_train.cpp's BC-pretrain default (0.02)
# blindly - that default was tuned for supervised BC loss scale, not this REINFORCE
# loss's scale, and Step 15's own documented incident showed entropy_coef CAN silently
# collapse a correct policy into image-independent behavior if too large - verify this
# empirically (per this phase's own smoke-test plan), don't just trust the number.
ENTROPY_COEF = 0.01
# PPO-upgrade Phase 3 (2026-11-22): weight on the critic's value-regression loss term
# (see sonic_policy_server.cpp's own Phase 3 comment above t_value for the formula).
# 0.5 is the standard A2C/PPO default (e.g. OpenAI Baselines, CleanRL) - starting there
# rather than re-deriving from scratch, but verify empirically per this phase's own
# 3a/3b/3c sub-steps before trusting it at this project's architecture scale, same as
# every other borrowed-default constant in this file.
VALUE_COEF = 0.5
# PPO-upgrade Phase 4 (2026-11-22): the clipped-surrogate objective's ratio-clip width -
# the standard PPO default (Schulman et al. 2017, and the common OpenAI Baselines/
# CleanRL default) - same "start at the standard default, verify empirically before
# trusting it at this project's scale" discipline as every other borrowed constant here.
CLIP_EPS = 0.2
# Deterministic action thresholding (2026-12-05->12-08, Foxo's catch while watching a
# live render session: the policy kept jumping/insta-shielding on a loop section it
# needed to just run through). Independent per-button Bernoulli sampling every single
# step means ANY nonzero probability compounds badly over a sustained run:
# P(fires at least once in N steps) = 1-(1-p)^N, e.g. p=0.01 over 180 steps (~3s at
# 60Hz) is already ~84% likely to fire at least once. First attempt was a
# confidence-gated band (stochastic only inside [0.3, 0.7], deterministic outside) -
# Foxo's direct observation watching real rollouts: low-confidence outputs here
# typically sit in the 25-75% range, i.e. almost exactly that "still stochastic" zone,
# so the band fix barely changed anything. Foxo's call, reasoned directly: a tiny CNN
# may simply never resolve a genuinely hard/ambiguous frame to near-0/near-1, so ANY
# stochastic sampling zone is a coin flip the policy has no real control over. Given
# this project already leans on BC-anchor demo data for most of its real learning
# signal (not pure from-scratch RL exploration), pure deterministic thresholding
# (press if p>0.5, nothing else) is the better default - the entropy bonus still
# shapes the probability distribution during TRAINING, it just no longer decides what
# happens during rollout. Tradeoff, stated plainly: a wrong deterministic call repeats
# identically every time until a gradient update actually moves that probability past
# 0.5 - no stochastic escape hatch anymore. Does NOT change the PPO math -
# old_neg_logprob is computed from the real probs/raw logits crossed with whatever
# action was actually taken, same as before, regardless of how that action was chosen.
# Hysteresis thresholding (2026-12-08, Foxo's design): the flat p>0.5 rule above still
# lets single-frame noise right at the boundary flip a button every step with zero
# actual signal change - straightforward Schmitt-trigger fix, narrow gap per Foxo's own
# reasoning (nets tolerate oscillating between two CLOSE values fine; it's bouncing
# between extremes that's costly, so the press/release gap should be as narrow as it
# can be while still killing boundary noise - a short-travel keyboard switch, not a
# long-travel one). A button already held only releases once prob drops below
# RELEASE_THRESHOLD; a button not held only presses once prob rises above
# PRESS_THRESHOLD. Starting values, not load-bearing constants - widen if it still
# chatters, narrow further if it ever feels sluggish to release.
# Narrowed 2026-12-10: a direct 400-step probability trace at 0.55/0.45 showed RIGHT
# sitting at 0.39-0.44 (never crossing 0.55) through long idle stretches - the band was
# wide enough, relative to this (currently unsmoothed) policy's actual confidence
# range, to suppress real forward-movement signal, not just boundary noise. Narrower
# band trades some noise-suppression back for not costing real movement while label
# smoothing (which should widen the policy's real output spread) isn't live yet.
PRESS_THRESHOLD = 0.52
RELEASE_THRESHOLD = 0.48
ADVANTAGE_CLIP = 3.0
DEATH_PENALTY = -2.0  # same scale as CheckpointTracker.HAZARD_PENALTY
# Step 37c (Foxo's idea, 2026-11-16): tiny per-step time penalty, added after the
# logit-clamp fix (see sonic_policy_server.cpp's Step 37 comment) stopped the
# explosive single-episode blowup but NOT a slower collapse into "hold one action,
# do nothing for the rest of the episode" - confirmed live: episode 3 got
# pg_loss=-1.84 (correctly bounded now, not -526/-27898), but still saturated the
# policy to the same reward=+0.0/pg_loss=+0.0000 dead end every episode after.
# Root cause this targets: a long do-nothing stretch currently gets reward=0 at
# every single step, which is reinforcement-NEUTRAL, not actively discouraged -
# nothing stops 72 sequential AdamW minibatches (all from one correlated
# trajectory) from reinforcing whatever the policy happened to be doing during
# that flat, uninformative stretch. A small negative per-step reward makes that
# stretch genuinely negative-advantage instead, which should push AWAY from
# repeating it, while a policy that reaches checkpoints quickly still nets clearly
# positive (reaching checkpoint 1 in a real human demo's ~45-74 steps costs only
# ~0.09-0.148 against CheckpointTracker.CHECKPOINT_REWARD=1.0). Deliberately much
# smaller than every other reward term here (CHECKPOINT_REWARD=1.0, ENEMY_REWARD=
# 2.0, HAZARD_PENALTY=-2.0, DEATH_PENALTY=-2.0) - this should bias AWAY from
# stalling, not dominate real event rewards. Unvalidated magnitude - picked to be
# clearly smaller than existing terms over a demo-length stretch, not measured;
# revisit if episodes start ending early even when making real progress.
STEP_PENALTY = -2.0 / 7191  # 2026-11-19: aligned with Gateway - a full-length (max_steps=7191) timeout totals -2.0, level with DEATH_PENALTY
# other ONGOING/habitual penalty, keeping only checkpoint+score rewards and the two
# terminal/stalling-specific penalties (DEATH_PENALTY, CheckpointTracker's
# START_ZONE_KILL_PENALTY) that Foxo explicitly asked to keep. See
# SATURATION_PENALTY_RATE's own comment below for the rest of this change's scope.
# Step 23: ring/score reward shaping. Checked first that nothing similar already
# existed - `score` was only ever used internally by CheckpointTracker's enemy-kill
# detection (did score increase within a window after entering an enemy box), never
# as its own continuous reward term; `rings` was never read anywhere. This is a new
# addition, not a rename/duplicate of something existing.
#
# Both are DELTA-based (reward the CHANGE this step), not based on the absolute
# current value - an absolute-value ring/score bonus would pay out every single step
# just for continuing to hold whatever was already collected, which isn't "ring
# collection" as a skill, it's "don't lose rings", a completely different (and
# already-covered, see below) signal.
RING_REWARD_RATE = 0.01    # per ring gained this step
SCORE_REWARD_RATE = 0.001  # per 100 points gained this step
# Damage/ring-loss clawback: `ring_delta = rings - prev_rings` is NEGATIVE when rings
# are lost (not gained), so `RING_REWARD_RATE * ring_delta` is already the correctly-
# signed clawback with the SAME formula/rate used for the reward itself - no separate
# constant needed. Verified the math directly before trusting it: collecting N rings
# one at a time earns `RING_REWARD_RATE * N` total; losing all N rings in one later,
# non-fatal hit then applies `RING_REWARD_RATE * (-N)` - nets to exactly 0 (confirmed
# via a standalone calculation, float noise ~2.8e-17 only) - the agent cannot profit
# from a collect-then-lose cycle, exactly as asked.
#
# Gated on `not died` deliberately: a DEATH also resets rings to 0 (the game's own
# respawn behavior), but that's an ALREADY-PENALIZED consequence via DEATH_PENALTY -
# clawing back ring-reward AGAIN on top of DEATH_PENALTY for the exact same incident
# would double-penalize it. The clawback is specifically for a real mid-episode "hit
# and survive" (rings scatter, no life lost), which is the literal mechanic Foxo
# described ("subtracts the accumulated ring-bonus ... for rings lost on that hit").
# Score never decreases in this game (no symmetric clawback needed/possible there).
# Step 18: explicit speed optimization, requested after the 500-episode BC-anchor run
# produced 6 real clears (2216-2957 steps, i.e. ~36.9-49.3s at 60fps) with no
# explicit time pressure - the only existing speed signal was implicit, via gamma
# discounting of the END_REWARD when computing discounted_returns() backward from
# episode end. That signal turns out to be far weaker in practice than it looks: the
# backward recursion G_t = r_t + gamma*G_{t+1} does discount an end-trigger reward's
# credit to EARLIER actions by gamma^(T-t), but across these episode lengths (2200-
# 3000 steps) that discount factor underflows to effectively 0 within a few hundred
# steps of the reward regardless of T - so a clear at step 2216 vs step 2957 gets
# almost identically-shaped backward credit, not a meaningfully different one. Three
# candidate mechanisms were considered:
#   (a) a small constant per-step penalty - rejected: creates a genuine reward-
#       hacking risk. A per-step cost accrues for the FULL episode length regardless
#       of outcome, so "die early to stop paying the per-step cost" becomes
#       attractive unless the penalty is kept so small (well under
#       DEATH_PENALTY/max_steps ~= 0.00067 per step) that it's probably too weak a
#       signal to matter anyway - a bad trade-off between safety and strength.
#   (b) scaling gamma down - rejected: too blunt an instrument. It would discount
#       EVERY future reward (checkpoints, enemy kills, not just the end-trigger)
#       faster, risking destabilizing the already-working checkpoint-collection
#       incentive structure for a signal that's supposed to specifically target
#       end-to-end speed, not general short-termism.
#   (c) a one-time bonus at the end-trigger itself, scaled by how much of the step
#       budget was NOT used - chosen. Zero cost/effect on any episode that doesn't
#       reach the end (can't incentivize dying early, can't touch non-terminal
#       reward shaping at all), continuous (no hard threshold to discover by chance -
#       every speed improvement helps, not just crossing some specific target), and
#       directly targets exactly the metric asked for (time-to-end-trigger).
# SPEED_BONUS_SCALE=10.0 chosen to be comparable to END_REWARD=5.0 itself at
# meaningfully fast clears (e.g. a 1500-step clear, half of max_steps=3000, earns
# 10.0*(1-1500/3000)=5.0 - as much bonus as the whole base end reward) while staying
# well short of the total achievable checkpoint reward (up to 34) - real, motivating,
# not dominant. Verify via a real smoke test: measure time-to-end-trigger with this
# active vs. the 6 real clears already on record, and check n_checkpoints at each
# clear doesn't drop (which would indicate skipped checkpoints / corner-cutting)
# before trusting this.
SPEED_BONUS_SCALE = 10.0
# Mini-batch size cap for sonic_policy_train's internal graph (added after the v3
# two-conv architecture's first real BC-pretraining run crashed Vulkan with
# "Not enough memory for command submission" / "device lost" at ~4049 samples in one
# graph - empirically bisected: 3000 works, 4049 crashes. 2000 gives a comfortable
# margin under that ceiling. Episodes shorter than this just get one minibatch covering
# the whole episode (see train_on_episode()); a full 7200-step episode gets split into
# multiple minibatches/gradient steps per update instead of one giant one.
SAFE_MINIBATCH = 100
# Step 37d: cap on how many SAFE_MINIBATCH-sized chunks get trained per TRAIN call,
# added after three distinct collapse signatures in one night (explosive single-
# episode blowup -> fixed by a logit clamp; near-immediate full saturation -> fixed
# by a per-step time penalty; then, still, a SLOWER multi-episode saturation into a
# held 7-button combo by episode ~15-17, confirmed by direct action-log inspection
# - each fix addressed its own symptom, but a new one kept finding a way through).
# The common thread none of those addressed: a full 7191-step episode forces
# n_chunks=ceil(7191/SAFE_MINIBATCH)=72 sequential AdamW steps against ONE
# correlated trajectory, every single TRAIN call - that number was always an
# emergent side effect of SAFE_MINIBATCH's memory ceiling, never a deliberate
# training-stability choice. MAX_MINIBATCHES_PER_UPDATE randomly subsamples the
# episode down to at most this many chunks' worth of rows before training (see
# train_on_episode()) - can't raise minibatch_size itself past SAFE_MINIBATCH
# (that's a real device-memory limit), but CAN limit how many of those memory-safe
# chunks get used per update, directly bounding how far one trajectory can push the
# policy in a single call regardless of how its reward/loss happens to be shaped.
# Unvalidated choice of 8 (9x fewer sequential steps than an uncapped full episode) -
# revisit if learning looks too noisy/sample-starved once this is confirmed to
# actually stop the collapse.
MAX_MINIBATCHES_PER_UPDATE = 8
ACTION_LOG_ROOT = "/home/foxo/gateway-vulkan-rl/action_logs"

# Step 15: standing lightweight entropy-collapse health check, added after a real
# collapse went undetected for 300+ episodes (caught only by a human watching the
# agent play live, not by anything in this file).
#
# FIRST version of this check reused the current episode's own just-played frames -
# cheap (no extra env steps), but turned out to be an unreliable blind spot: a real
# smoke test (entropy_coef=0.01) that LOOKED healthy on this self-play-frame check at
# episode 20 (RIGHT mean=0.994, confidently correct) had, by episode 40, actually
# degraded into pinning B/DOWN/C to ~1.0 regardless of the real frame content - but
# the self-play-frame check at episode 40 didn't clearly flag it, because the
# policy's OWN rollout frames are survivorship-biased (correlated with whatever the
# current, possibly-already-degrading policy chooses to do), not an independent test
# of real game states. Only checking against the SAME 5 real human demo frames used
# for BC-pretraining (independent of whatever the current policy does) exposed the
# real problem clearly: overall per-button accuracy on those frames had fallen to
# 0.502 - WORSE than just always guessing the majority class (0.964) - with B/DOWN/C
# predicted at ~1.0 on every single spot-checked frame regardless of the true label.
#
# Fixed version below checks against this FIXED, policy-independent reference batch
# (loaded once, reused every check) INSTEAD of the current episode's own frames.
# STD_FLOOR is not a guess: the known-good BC-pretrained checkpoint showed per-button
# std 0.11-0.33 on these exact frames for the buttons that vary (RIGHT/C/LEFT/DOWN -
# see "Step 13" fit-quality check); both real collapses found this session (the
# original entropy_coef=0.02 one AND this one) showed std well below that on the
# buttons that should vary. ACCURACY_FLOOR is the more direct, robust signal found by
# this investigation: flag if accuracy on the real demo frames falls notably below
# the majority-class baseline computed from the SAME frames (0.9644) - a policy that
# can't even match "always guess the common class" on real, independent frames has
# clearly stopped using the image, regardless of what its own self-play std looks like.
POLICY_HEALTH_CHECK_EVERY = 20  # episodes
# Housekeeping (Muse's independent review, 2026-12-01, H6/H8): snapshot the live
# weights every 50 episodes so a degraded policy cannot destroy the good weights in
# place, and stop (not just warn) when the periodic health check fails - the
# try/finally around the training loop still shuts the server down cleanly on exit,
# and the latest snapshot holds the last known-good weights to resume from. Set
# HALT_ON_HEALTH_FAILURE = False to restore plain warn-and-continue.
SNAPSHOT_EVERY = 50  # episodes
HALT_ON_HEALTH_FAILURE = True
# Step 29: for the at-scale 2a/2b/2c comparison, Foxo's explicit ask is to track
# boss-defeat RATE over buckets of episodes (not just a final summary), so a
# long-running (300+ episode) job's progress can be read mid-run by tailing the
# log, and so training-closing-the-gap-with-random-luck can actually be seen
# over time the way checkpoint-progress trends were tracked for 2a's original
# run. Also used as the cadence for a periodic NaN/Inf weights-file check during
# a long run (not just once at the very end) - "verify weights stay clean" per
# Foxo's standing rigor requirement, checked repeatedly, not assumed.
BOSS_DEFEAT_RATE_BUCKET = 50  # episodes
# 2026-11-19 (Foxo's ask): collapse-recovery band-aid, NOT a fix for the underlying
# cause of a given collapse (e.g. a vanishing-gradient clamp-boundary lockup) - just
# a way to knock a saturated, zero-variance policy off a dead local optimum instead
# of burning the rest of a run on an episode that will never change. Triggers when
# the last COLLAPSE_DETECT_WINDOW episodes all produced the EXACT same
# (n_checkpoints, outcome, length) - with sigmoid outputs saturated near 0/1,
# stochastic action sampling stops mattering and the rollout becomes deterministic,
# so this is a cheap, exact way to detect it without guessing at a reward threshold.
COLLAPSE_DETECT_WINDOW = 6  # consecutive identical episodes before triggering
COLLAPSE_NOISE_SCALE = 0.05  # relative to each weight tensor's own current std
POLICY_HEALTH_STD_FLOOR = 0.02
POLICY_HEALTH_ACCURACY_FLOOR = 0.90  # majority-baseline on these frames is 0.9644

# Full Genesis controller, in the order stable-retro/env.buttons reports it (confirmed
# empirically earlier this project). This is the order env.step() expects a MultiBinary
# vector in.
BUTTONS = ['B', 'A', 'MODE', 'START', 'UP', 'DOWN', 'LEFT', 'RIGHT', 'C', 'Y', 'X', 'Z']

# v2 action space: independent per-button sigmoid outputs (multi-label Bernoulli policy),
# NOT a categorical choice over a fixed menu of button-bundles. The earlier v1 design
# (DISCRETE_ACTIONS, a hand-picked list of 7 button-bundles incl. a NOOP) was
# structurally incapable of ever producing a combo that wasn't explicitly one of those 7
# - e.g. DOWN+C (spin dash, needed throughout AIZ and later zones) simply could not come
# out no matter how training went. Now every learnable button crosses its own threshold
# independently each step: no-op falls out naturally (nothing crosses), every one of the
# 2^N_BUTTONS possible subsets (including combos never explicitly enumerated) is
# directly reachable, with no architectural ceiling. See sonic_policy_train.cpp (v2) and
# policy_net.py for the matching training/inference implementations - this required real
# ggml graph and REINFORCE-loss changes (categorical softmax -> per-button sigmoid,
# single categorical log-prob -> sum of independent per-button binary log-probs), not
# just a config tweak.
#
# MODE/START are deliberately excluded from the learnable set entirely (not just given
# low prior probability) - there's no gameplay reason the policy should ever be allowed
# to press them, so they're not part of the output space at all, always 0 in the env
# action vector regardless of what the policy does.
LEARNABLE_BUTTONS = ['B', 'A', 'UP', 'DOWN', 'LEFT', 'RIGHT', 'C', 'Y', 'X', 'Z']
# 2026-12-11 (Phase 3 cutover, see /home/foxo/.claude/plans/sunny-hopping-reef.md):
# N_BUTTONS is now the ACTIVE output count for the 3-output axis action space
# (AXIS_BUTTONS, defined below near demo_actions_to_axis_labels()) - NOT
# len(LEARNABLE_BUTTONS) anymore. LEARNABLE_BUTTONS/buttons_to_multibinary()/
# multibinary_to_buttons() are kept for reference/debugging only; nothing in the
# live rollout/training path reads them post-cutover.
N_BUTTONS = 3
_LEARNABLE_IDX_IN_FULL = [BUTTONS.index(b) for b in LEARNABLE_BUTTONS]

# Step 37m (Foxo's idea, 2026-11-17, scoped with Foxo's S3K domain knowledge): a small
# per-frame penalty for a button held CONTINUOUSLY beyond HOLD_FREE_FRAMES, targeting
# the saturation pattern confirmed directly in action logs this session (B/A/DOWN/Z,
# then UP/X/RIGHT/C/Y, pinned near-constant for an entire episode) - the probability
# floor/ceiling (sonic_policy_server.cpp, Step 37l) stopped literal 0/1 determinism but
# wasn't tight enough to stop practically-constant holding. RIGHT and DOWN are
# EXCLUDED - per Foxo directly: RIGHT is the primary movement direction (legitimately
# held most/all of a run), DOWN has real sustained uses (roll, spin-dash charge,
# dismount-held). Every other learnable button is INCLUDED: LEFT (Foxo: normally held
# under 50% of frames in correct play - sustained LEFT is itself a sign of being stuck,
# not a legitimate strategy), UP (no sustained-hold use in S3K beyond a momentary
# look-up), and B/A/C/X/Y/Z (B/A/C all jump and are mutually blocking - holding one
# past the first jump does nothing, confirmed directly last night: a held jump button
# only fires once; X/Y/Z are unmapped no-ops in this game, so penalizing their
# saturation can't discourage anything real). HOLD_FREE_FRAMES=120 gives real headroom
# for a deliberate jump/roll/spin-dash-charge press without any penalty - only
# continuous holding PAST that window accumulates cost. Unvalidated magnitude
# (SATURATION_PENALTY_RATE) - smaller than real event rewards, meant to bias away from
# stalling on one of these buttons, not dominate genuine progress.
HOLD_FREE_FRAMES = 120
# Step 37p (Foxo's diagnosis, 2026-11-17): this used to be folded directly into `r`
# (the per-step reward feeding discounted_returns()), which turned out to have the
# exact same backward-bleed problem already fixed for DEATH_PENALTY (Step 37h) - a
# long hold anywhere in the episode dragged down the standardized advantage of the
# WHOLE surrounding trajectory via gamma-discounting, including genuinely good
# progress nearby. Confirmed live: a 20-episode run with real, stable checkpoint
# progress (10-16/66, never collapsing) still showed reward=-14 to -28 per episode -
# a single long hold (1000+ frames over threshold) could rack up MORE penalty than
# an entire episode's worth of checkpoint rewards, the opposite of "smaller than
# real event rewards" this constant's own comment originally intended. Now applied
# directly to the ADVANTAGE of only the specific violating steps, in
# train_on_episode(), AFTER standardization - same fix pattern as death. Also cut
# 10x (was -0.01) now that it only has to move the needle on the specific flagged
# steps rather than compete, diluted across gamma-discounting, against a whole
# episode's net advantage.
SATURATION_PENALTY_RATE = -0.001  # 2026-11-19: restored - Step 37t's "back to basics"
# zeroing of this (along with STEP_PENALTY, HAZARD_PENALTY, STAGNATION_PENALTY,
# KILL_CHECKPOINT_PENALTY, and the ring-loss clawback) was a diagnostic experiment to
# rule out reward-shaping as the cause of the night's collapse; the real cause
# (disabled BC-anchor loss) has since been found and fixed, so normal reward shaping
# applies again - see this file's "2026-11-19" entry in AGENTS.md.
# Step 37e (Foxo's ask, 2026-11-16): the independent-per-button Bernoulli action
# space (see sample_buttons' own docstring) allows physically-opposing pairs - LEFT+
# RIGHT, UP+DOWN - to both be pressed at once, which is never useful input, only
# self-cancelling noise for the policy to push through. Confirmed this was actually
# happening live: direct per-button hold-fraction analysis of the Step 37d
# (minibatch-cap) run showed LEFT held 97-99% of the time AND RIGHT held 61-90%
# simultaneously, with RIGHT's share actively falling episode over episode -
# consistent with what Foxo was watching on screen (jump-spamming, holding left
# into the kill wall, never going right).
_IDX_UP, _IDX_DOWN = LEARNABLE_BUTTONS.index("UP"), LEARNABLE_BUTTONS.index("DOWN")
_IDX_LEFT, _IDX_RIGHT = LEARNABLE_BUTTONS.index("LEFT"), LEARNABLE_BUTTONS.index("RIGHT")


# 2026-11-19: no longer called anywhere - see the call site's own comment in
# run_episode() for why (the real Genesis emulator handles a simultaneous LEFT+RIGHT
# or UP+DOWN input sanely on its own; this function's per-step random tiebreak was
# replacing that with noise). Kept defined, not deleted, in case this experiment needs
# to be reverted.
def suppress_opposing_directions(probs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Zeros the LOSING button in each opposing pair (LEFT/RIGHT, UP/DOWN) before
    sampling - only the winner in each pair stays eligible to fire at all, still via
    its own ordinary Bernoulli sample (not forced to 1), so a legitimate "don't move
    in this axis" moment (both near 0) still works exactly as before.

    Step 37q (Foxo's catch, 2026-11-17): the winner used to be picked
    DETERMINISTICALLY (whichever probability was literally larger, every single
    step) - found live that this makes the loser permanently unrecoverable if an
    unlucky random init happens to have it even marginally behind: confirmed two
    separate fresh random-init runs (different seeds) where RIGHT's raw probability
    never once exceeded LEFT's across a whole episode, so RIGHT was hold-frac=0.0
    EXACTLY, every single step, with zero chance to ever be sampled or get gradient
    feedback - the agent was structurally incapable of moving right, independent of
    any training at all (this was episode 1, before any gradient update happened).
    A deterministic tiebreak has no mechanism to recover from that; a real
    Bernoulli sample does. Now the winner is chosen PROBABILISTICALLY, weighted by
    the pair's relative probabilities (normalize p_a/(p_a+p_b), then one weighted
    coin flip) - still guarantees mutual exclusivity (exactly one of the pair can
    fire this step, the original goal), but the "losing" direction still gets a
    real, proportional chance to win the coin flip and be sampled, instead of being
    zeroed with certainty forever."""
    probs = probs.copy()
    for lo, hi in ((_IDX_LEFT, _IDX_RIGHT), (_IDX_UP, _IDX_DOWN)):
        total = probs[lo] + probs[hi]
        p_lo_wins = probs[lo] / total if total > 1e-8 else 0.5
        if rng.random() < p_lo_wins:
            probs[hi] = 0.0
        else:
            probs[lo] = 0.0
    return probs


def buttons_to_multibinary(button_vec: np.ndarray) -> np.ndarray:
    """button_vec: (N_BUTTONS,) 0/1 array in LEARNABLE_BUTTONS order (what the policy
    outputs / what a random baseline samples). Returns the full (len(BUTTONS),) 0/1
    array env.step() expects, with MODE/START (and anything else not in
    LEARNABLE_BUTTONS) always 0."""
    v = np.zeros(len(BUTTONS), dtype=np.int8)
    v[_LEARNABLE_IDX_IN_FULL] = button_vec
    return v


def multibinary_to_buttons(full_vec: np.ndarray) -> np.ndarray:
    """Inverse of buttons_to_multibinary: given a (..., len(BUTTONS)) array in the full
    Genesis-controller order (e.g. straight from a stable-retro recording's "actions"
    array, which stores one column per env.buttons entry - confirmed to match BUTTONS
    exactly, no reordering needed), slice out just the LEARNABLE_BUTTONS columns in
    LEARNABLE_BUTTONS order - i.e. drop MODE/START. Used by the demo-recording
    ingestion pipeline (behavior cloning) to turn a human recording's raw button array
    into the same (T, N_BUTTONS) target format the policy/trainer use everywhere else."""
    return np.asarray(full_vec)[..., _LEARNABLE_IDX_IN_FULL]


# 2026-12-11 (Foxo's call, after ~a month of recurring PPO flat-probability
# collapses - two confirmed instances of LEFT+RIGHT or an equivalent independent-
# sigmoid pair saturating simultaneously): new 3-output axis action space, scoped in
# /home/foxo/.claude/plans/sunny-hopping-reef.md. AXIS_BUTTONS/N_BUTTONS below are the
# NEW single source of truth going forward; LEARNABLE_BUTTONS/the old 10-output
# N_BUTTONS and buttons_to_multibinary()/multibinary_to_buttons() above are kept
# un-renamed for now so nothing currently depending on them silently breaks mid-
# migration - they'll be removed once every caller (rollout decode, policy_net
# construction, the C++ trainer/server CLI args) has moved to the axis scheme.
#
# Label/axis convention (arbitrary but fixed): UD axis label 1.0=DOWN, 0.0=UP,
# 0.5=neither; LR axis label 1.0=RIGHT, 0.0=LEFT, 0.5=neither. JUMP label is a plain
# 1.0/0.0 (B/A/C collapsed via OR - confirmed lossless: these three are never pressed
# simultaneously in any of the 137,245 real demo frames across demos/+demos_fullact/).
AXIS_BUTTONS = ['UD', 'LR', 'JUMP']
N_AXIS_BUTTONS = len(AXIS_BUTTONS)
assert N_AXIS_BUTTONS == N_BUTTONS, "AXIS_BUTTONS and the active N_BUTTONS have drifted apart"

# Tri-state Schmitt-trigger decode for the UD/LR bipolar axes - same spirit as
# PRESS_THRESHOLD/RELEASE_THRESHOLD above (narrow gap tolerates oscillation near a
# boundary without flipping every frame), extended to 3 states instead of 2. A held
# NEG/POS state only releases back to NEUTRAL once it crosses the matching *_EXIT
# threshold; NEUTRAL only enters NEG/POS once it crosses the wider *_ENTER threshold.
# A direct NEG<->POS flip in one step is possible (and correct) if the probability
# swings past the opposite ENTER threshold in a single frame - no need to force a
# pass through NEUTRAL first.
#
# These starting values are a first guess, NOT yet tuned against this policy's real
# post-BC-pretrain probability range - PRESS_THRESHOLD/RELEASE_THRESHOLD went through
# exactly this same trace-then-narrow process (started 0.55/0.45, narrowed to
# 0.52/0.48 after a direct probability trace showed the wider band suppressing real
# signal). Re-trace against the new 3-output checkpoint (Phase 6/7 of
# /home/foxo/.claude/plans/sunny-hopping-reef.md) before trusting these numbers.
AXIS_NEG_ENTER = 0.25
AXIS_NEG_EXIT = 0.35
AXIS_POS_EXIT = 0.65
AXIS_POS_ENTER = 0.75


def decode_axis_tristate(prev_state: int, prob: float) -> int:
    """prev_state/return value in {-1, 0, +1} (NEG, NEUTRAL, POS). See the
    AXIS_NEG_ENTER/AXIS_POS_ENTER comment above for the hysteresis rationale."""
    if prev_state == 1:
        if prob <= AXIS_NEG_ENTER:
            return -1
        return 1 if prob >= AXIS_POS_EXIT else 0
    elif prev_state == -1:
        if prob >= AXIS_POS_ENTER:
            return 1
        return -1 if prob <= AXIS_NEG_EXIT else 0
    else:
        if prob >= AXIS_POS_ENTER:
            return 1
        if prob <= AXIS_NEG_ENTER:
            return -1
        return 0


def axis_probs_to_multibinary(axis_probs: np.ndarray, prev_axis_state: np.ndarray) -> tuple:
    """axis_probs: (3,) float array in AXIS_BUTTONS order (UD, LR, JUMP).
    prev_axis_state: (3,) int8 array - [0]=UD tri-state, [1]=LR tri-state (both in
    {-1,0,1}), [2]=JUMP binary state (0 or 1, using the existing
    PRESS_THRESHOLD/RELEASE_THRESHOLD Schmitt trigger, not the tri-state one).

    Returns (full_button_vec: (len(BUTTONS),) int8, new_axis_state: (3,) int8).
    JUMP decode fires B+A+C together (functionally identical in-game - no need to
    arbitrarily pick one of the three)."""
    ud_state = decode_axis_tristate(int(prev_axis_state[0]), float(axis_probs[0]))
    lr_state = decode_axis_tristate(int(prev_axis_state[1]), float(axis_probs[1]))
    jump_prob = float(axis_probs[2])
    jump_held = bool(prev_axis_state[2])
    jump_state = int(jump_prob > (RELEASE_THRESHOLD if jump_held else PRESS_THRESHOLD))

    v = np.zeros(len(BUTTONS), dtype=np.int8)
    if ud_state == 1:
        v[BUTTONS.index('DOWN')] = 1
    elif ud_state == -1:
        v[BUTTONS.index('UP')] = 1
    if lr_state == 1:
        v[BUTTONS.index('RIGHT')] = 1
    elif lr_state == -1:
        v[BUTTONS.index('LEFT')] = 1
    if jump_state:
        v[BUTTONS.index('B')] = 1
        v[BUTTONS.index('A')] = 1
        v[BUTTONS.index('C')] = 1
    return v, np.array([ud_state, lr_state, jump_state], dtype=np.int8)


def demo_actions_to_axis_labels(full_vec: np.ndarray) -> np.ndarray:
    """Given a (T, len(BUTTONS)) array in the full Genesis-controller order (same
    input multibinary_to_buttons() takes - straight from a stable-retro recording's
    "actions" array), returns (T, 3) float32 soft-label targets in AXIS_BUTTONS order
    (UD, LR, JUMP) for the new axis-based BC-pretrain scheme.

    Simultaneous opposing-direction presses are rare in real demo data (confirmed:
    71/137245 frames for LEFT+RIGHT, 16/137245 for UP+DOWN across every real demo in
    demos/+demos_fullact/) but do happen, and silently picking e.g. "RIGHT always
    wins ties" would bake in a made-up rule no real controller follows. Instead this
    tie-breaks via "last single-direction state wins" - matching the real Genesis
    hardware behavior already documented and relied on elsewhere in this file (see
    the long comment above the hysteresis button_vec assignment in run_episode():
    checked directly what a literal simultaneous LEFT+RIGHT input does on the real
    emulator, and it continues whichever direction was most recently the active one,
    not a coinflip). A frame with both held and NO prior single-direction state this
    demo (i.e. both-held from frame 0) falls back to the neutral 0.5 label - genuinely
    ambiguous, not worth inventing a rule for a case this rare."""
    full_vec = np.asarray(full_vec)
    T = full_vec.shape[0]
    b_col, a_col, c_col = BUTTONS.index('B'), BUTTONS.index('A'), BUTTONS.index('C')
    up_col, down_col = BUTTONS.index('UP'), BUTTONS.index('DOWN')
    left_col, right_col = BUTTONS.index('LEFT'), BUTTONS.index('RIGHT')

    jump_label = np.maximum(np.maximum(full_vec[:, b_col], full_vec[:, a_col]),
                             full_vec[:, c_col]).astype(np.float32)

    def axis_labels(neg_col: int, pos_col: int) -> np.ndarray:
        neg = full_vec[:, neg_col].astype(bool)
        pos = full_vec[:, pos_col].astype(bool)
        out = np.full(T, 0.5, dtype=np.float32)
        out[pos & ~neg] = 1.0
        out[neg & ~pos] = 0.0
        last_state = 0.5  # no prior single-direction state yet this demo
        for t in range(T):
            if pos[t] and neg[t]:
                out[t] = last_state
            elif pos[t] or neg[t]:
                last_state = out[t]
        return out

    ud_label = axis_labels(up_col, down_col)   # neg=UP->0.0, pos=DOWN->1.0
    lr_label = axis_labels(left_col, right_col)  # neg=LEFT->0.0, pos=RIGHT->1.0
    return np.stack([ud_label, lr_label, jump_label], axis=1)


def downsample_gray(frame: np.ndarray, iw: int, ih: int) -> np.ndarray:
    """Returns uint8 (0-255), NOT normalized - Step 37f (2026-11-16): this used to
    return float32 in [0,1] directly, meaning every stored stacked-frame sample cost
    4 bytes/pixel (IC*IH*IW*4) for data whose real information content is 8 bits/pixel
    (the source is RGB24 - 8 bits/channel - averaged down to one grayscale value here,
    which gains at most ~1-2 fractional bits over 8-bit, nowhere near needing float32's
    32). Measured live: 1.17MB/step peak combined client+server memory at 160x112/
    IC=4/float32 storage - this was the single biggest lever available (a clean 4x cut
    on the dominant per-episode array, ep["frames"] in run_episode) once identified.
    Callers now normalize to float32/255.0 at their own point of actual use (right
    before server.infer()/server.train()/policy.forward()), not at capture time -
    see PolicyServerClient.infer(), train_on_episode(), and the CPU-fallback branch
    in run_episode() for where that happens now. ingest_demo.py's call site
    normalizes immediately instead (its own frames array is still pre-allocated
    float32 - unrelated pipeline, left at its existing working behavior, not the
    system under memory pressure tonight)."""
    h, w, _ = frame.shape
    ys = np.linspace(0, h - 1, ih).astype(np.int64)
    xs = np.linspace(0, w - 1, iw).astype(np.int64)
    sub = frame[ys][:, xs]
    return sub.mean(axis=2).round().astype(np.uint8)


def save_action_log(actions: np.ndarray, log_dir: str, tag: str):
    """Standing infrastructure (not a one-off): save the exact per-step button vectors
    for one episode to a tiny file, so that episode can be deterministically replayed
    later - with actual rendering on a non-headless machine - by feeding the same button
    presses to a fresh env in the same order, without needing to watch runs visually
    during headless training on Gateway. `actions` is (T, N_BUTTONS) int8, 0/1 per
    learnable button per step - tiny (~70KB for a full 7200-step episode at 10 buttons)
    compared to the frame data this project already knows not to retain long-term (see
    the memory-leak fix above) - cheap enough to log unconditionally for every episode,
    not just flagged/anomalous ones, since you don't know an episode was interesting
    until after the fact (exactly the situation with episode 8's 7367px jump this
    logging capability was requested in response to). The action sequence alone is
    sufficient to replay exactly: stable-retro/the underlying emulator is deterministic
    given a fixed start state and a fixed input sequence, so no policy weights or RNG
    state need to be saved alongside it."""
    os.makedirs(log_dir, exist_ok=True)
    np.save(os.path.join(log_dir, f"{tag}.npy"), actions.astype(np.int8))


def write_run_metadata(log_dir: str, extra: dict):
    """One small sidecar JSON per run (not per episode) recording everything a replay
    script needs to reconstruct the action->button mapping and know which game/weights
    this run used - the action logs themselves are just raw 0/1 button vectors,
    meaningless without this. `buttons` = the full Genesis controller order env.step()
    expects; `learnable_buttons` = which of those the policy actually controls and in
    what column order the saved (T, N_BUTTONS) arrays are in (MODE/START are never in
    this list and are always 0 in the full vector)."""
    os.makedirs(log_dir, exist_ok=True)
    meta = {
        "game": GAME,
        "buttons": BUTTONS,
        "learnable_buttons": LEARNABLE_BUTTONS,
        "weights_file": WEIGHTS_FILE,
        **extra,
    }
    with open(os.path.join(log_dir, "run_metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)


def discounted_returns(rewards, gamma):
    returns = np.zeros(len(rewards), dtype=np.float32)
    g = 0.0
    for t in range(len(rewards) - 1, -1, -1):
        g = rewards[t] + gamma * g
        returns[t] = g
    return returns


def check_policy_health(policy, frames: np.ndarray, true_actions: np.ndarray = None,
                         chunk_size: int = 2000):
    """Step 15: entropy-collapse/policy-degradation diagnostic. `frames` should be a
    FIXED, policy-independent reference batch (the real human demo frames, loaded
    once - see POLICY_HEALTH_CHECK_EVERY's comment above for why checking against the
    CURRENT episode's own self-play frames turned out to be an unreliable blind spot).
    Returns (per-button mean, per-button std, overall_accuracy_or_None). accuracy is
    only computed if `true_actions` (the demo frames' real recorded actions) is given.
    See AGENTS.md "Step 15" for the full incident this exists to catch earlier next
    time: entropy_coef silently collapsed a correct, sharp BC-pretrained policy into
    image-independent (or wrong-but-confident) behavior over 300+ RL episodes in one
    case and just ~25-40 episodes in two follow-up attempts, undetected by the
    self-play-frame version of this same check.

    2026-11-23 (Foxo's ask, real incident caught live during PPO-upgrade Phase 4's
    first full run - see gateway-vulkan-rl-ppo-upgrade-2026-11-22 memory): `frames` is
    now expected RAW (uint8, 0-255), NOT pre-normalized float32 - this function
    upcasts internally, in `chunk_size`-row pieces, instead of the old call site doing
    `health_frames.astype(np.float32) / 255.0` on the WHOLE reference pool at once.
    Measured directly (isolated synthetic test, nothing else running): that single
    expression peaked at ~12.3 GiB RSS for an 89,635-row pool whose own uint8 size is
    only ~1.5 GiB - the intermediate `.astype()` result and the final `/255.0` result
    are both full-size float32 copies, briefly alive simultaneously. This bug
    predates the PPO upgrade entirely (Step 15's original implementation) - it just
    never got noticed because it was never specifically measured before. Chunking
    bounds the transient to `chunk_size` rows' worth regardless of the reference
    pool's total size, with no loss of statistical fidelity (every row is still
    checked, just not all at once)."""
    T = frames.shape[0]
    probs = np.empty((T, N_BUTTONS), dtype=np.float32)
    for start in range(0, T, chunk_size):
        end = min(start + chunk_size, T)
        chunk = frames[start:end].astype(np.float32) / 255.0
        probs[start:end] = policy.forward(chunk)
    accuracy = None
    if true_actions is not None:
        pred = (probs > 0.5).astype(np.int8)
        accuracy = (pred == true_actions).mean()
    return probs.mean(axis=0), probs.std(axis=0), accuracy


def check_policy_noise_invariance(policy, n_samples: int = 512, rng: np.random.Generator = None):
    """2026-11-23 (Foxo's idea, prompted by a real near-miss during PPO-upgrade Phase
    4's first full run): a sharper companion to check_policy_health() above. That
    check's reference batch is real human-demo frames - and real Sonic frames all
    share structure (the same backgrounds, the same sprite, similar color
    statistics), so a near-collapsed network could in principle show SOME apparent
    probability variance across them just from that shared structure, without
    actually reading the image in any meaningful sense. This check removes that
    confound entirely by feeding literal uniform random noise (no spatial/temporal
    structure at all, nothing in common with a real frame) through the SAME
    forward pass. A std of ~0 here is airtight, ambiguity-free evidence that a
    button's output is genuinely input-invariant (true collapse by the strict
    definition - same output no matter what you feed it) - there is no remaining
    "maybe it's just not sensitive to this particular slice of real-frame
    variation" explanation left once the input isn't a real frame at all.
    Returns (per-button mean, per-button std) across `n_samples` random frames,
    same shape/dtype convention as check_policy_health() expects from `policy.forward`."""
    if rng is None:
        rng = np.random.default_rng()
    noise_frames = rng.random((n_samples, IH, IW)).astype(np.float32)
    probs = policy.forward(noise_frames)
    return probs.mean(axis=0), probs.std(axis=0)


class PolicyServerClient:
    """Thin client for the persistent sonic_policy_server process (see
    sonic_policy_server.cpp for the full protocol/design rationale). Replaces BOTH the
    old per-step numpy CPU forward pass (rollout action-selection) and the old
    per-episode sonic_policy_train subprocess spawn (gradient update) with calls into
    one long-lived process that keeps the Vulkan device + weight tensors resident for
    the whole run - no process restart, no device/shader re-init, per episode.

    Verified numerically equivalent to both of the designs it replaces BEFORE being
    wired into real training (see verify_server_equivalence.py, run once as a
    standalone check): TRAIN matched the old per-process subprocess trainer to
    max|loss diff|=4.2e-7 across 3 epochs on an identical batch+starting weights, with
    byte-identical final weight files; INFER matched the CPU-only forward_check tool to
    max|prob diff|=2.2e-4, consistent with this project's established ~1e-4
    CPU-vs-Vulkan backend tolerance bar (different backends sum floats in a different
    order - expected noise, not a logic difference)."""

    def __init__(self, server_bin: str, weights_file: str, iw: int, ih: int, n_buttons: int):
        self.n_buttons = n_buttons
        self.proc = subprocess.Popen(
            [server_bin, weights_file, str(iw), str(ih), str(n_buttons)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=None,
        )

    def _read_exact(self, n: int) -> bytes:
        buf = b""
        while len(buf) < n:
            chunk = self.proc.stdout.read(n - len(buf))
            if not chunk:
                raise RuntimeError("sonic_policy_server closed its stdout unexpectedly "
                                    "(check its stderr log for a crash)")
            buf += chunk
        return buf

    def infer(self, frame: np.ndarray):
        # Step 37f: frame may now be uint8 (0-255, see downsample_gray()) - normalize
        # to float32 [0,1] here, at the point of actual use, instead of at capture time.
        self.proc.stdin.write(b"I" + (frame.astype(np.float32) / 255.0).tobytes())
        self.proc.stdin.flush()
        # PPO-upgrade Phase 3 (2026-11-22): response grew by one float (the critic's
        # value prediction for this same frame - see sonic_policy_server.cpp's own
        # protocol comment). PPO-upgrade Phase 4 (2026-11-22): response grew again by
        # N_BUTTONS floats (the RAW pre-clamp logits) - needed to reconstruct this
        # step's old-policy log-prob later via the same numerically-stable formula the
        # TRAIN graph uses on the NEW policy; reusing the clamped probs for that would
        # bias the PPO ratio in the saturated-probability regime. Returns
        # (probs, value, raw_logits) now - the only real call site (run_episode()'s
        # rollout loop) is updated to match.
        raw = np.frombuffer(self._read_exact(4 * (2*self.n_buttons + 1)), dtype=np.float32).copy()
        return raw[:self.n_buttons], float(raw[self.n_buttons]), raw[self.n_buttons+1:]

    def train(self, frames: np.ndarray, mask: np.ndarray, coefficients: np.ndarray,
               minibatch_size: int, nepoch: int, lr: float,
               weight_decay: float, entropy_coef: float = 0.0,
               returns: np.ndarray = None, value_coef: float = 0.0,
               clip_eps: float = 0.2, old_neg_logprob: np.ndarray = None,
               is_rollout: np.ndarray = None) -> np.ndarray:
        """`coefficients` is the per-sample multiplier on bce_action (Step 16: no
        more entropy_coef in THAT field) - the real standardized REINFORCE advantage
        for genuine episode rows, or the fixed ANCHOR_WEIGHT for concatenated BC-anchor
        rows. The server treats every row identically; the distinction is made entirely
        by the caller when constructing this array (see train_on_episode()).

        `entropy_coef` (PPO-upgrade Phase 1, 2026-11-22): a SEPARATE, genuinely global
        entropy-bonus weight, not a per-row coefficient - the server's persistent TRAIN
        graph had no entropy term at all until this phase (only the standalone
        sonic_policy_train.cpp BC-pretrain binary ever had one). Default 0.0 keeps
        today's exact behavior (no entropy bonus) for any caller that doesn't pass it.

        `returns` (PPO-upgrade Phase 3, 2026-11-22): the RAW per-sample discounted
        return - the value-regression TARGET, a different quantity from `coefficients`
        (which is already baseline-subtracted and standardized). Required (not
        optional in practice) once value_coef>0 - defaults to zeros matching `frames`'
        length if omitted, which is harmless exactly because value_coef defaults to 0.0
        (the value loss term is then multiplied by 0 regardless of what's in `returns`).

        `clip_eps`/`old_neg_logprob`/`is_rollout` (PPO-upgrade Phase 4, 2026-11-22):
        the PPO clipped-surrogate objective's inputs. `is_rollout` (1.0/0.0 per row)
        picks which objective a row actually gets - 1.0 for a genuine rollout row
        (PPO-clip + entropy + value loss), 0.0 for a BC-anchor row (today's plain
        bce_action*coefficient term, unchanged - an anchor row has no "old policy" to
        form a ratio against). `old_neg_logprob` is the OLD policy's negative-log-prob
        of the taken action, computed by the caller from the raw old logits INFER
        returned at rollout time via `_bce_from_raw_logits_numpy()` (NOT
        `_bce_action_numpy()`, which clips probabilities and is documented as a
        diagnostic-only approximation - using it here would bias the ratio in the
        saturated-probability regime). Both default to "no row is a rollout row",
        matching today's exact behavior for any caller that doesn't pass them."""
        if returns is None:
            returns = np.zeros(frames.shape[0], dtype=np.float32)
        # PPO-upgrade Phase 4 (2026-11-22): old_neg_logprob/is_rollout default to
        # "nothing is a rollout row" (all-zero is_rollout, arbitrary old_neg_logprob) -
        # exactly matches today's behavior for any caller that doesn't pass them
        # (every row takes the existing plain bce_action*coefficient branch, zero PPO
        # ratio/clip/value/entropy contribution), same harmless-default pattern
        # entropy_coef/value_coef already used for Phases 1/3.
        if old_neg_logprob is None:
            old_neg_logprob = np.zeros(frames.shape[0], dtype=np.float32)
        if is_rollout is None:
            is_rollout = np.zeros(frames.shape[0], dtype=np.float32)
        T = frames.shape[0]
        # Step 36: stream the header + each array as SEPARATE writes instead of
        # concatenating everything into one giant bytes object first. At this
        # architecture's frame size (IC=4, 160x112), a single full-length episode's
        # frames array alone is ~2-3GB - the old `req = b"..." + frames.tobytes() +
        # mask.tobytes() + coefficients.tobytes()` expression briefly held the
        # ORIGINAL array, each intermediate concatenation result, AND the final
        # combined buffer all alive at once (Python bytes `+` isn't in-place), on
        # top of train_on_episode()'s own combined_frames copy - a real, confirmed
        # transient peak (RSS hit 8GB/12GB system-wide on a single long episode,
        # caught live while watching htop). copy=False on astype avoids an extra
        # full-size copy on the common case where the array is already float32 (true
        # for everything passed in here, but not assumed - copy=False is a no-op
        # safety net, not a correctness assumption, if dtype ever differs upstream).
        self.proc.stdin.write(b"T" + struct.pack("<qqq", T, minibatch_size, nepoch)
                               + struct.pack("<fffff", lr, weight_decay, entropy_coef, value_coef, clip_eps))
        self.proc.stdin.write(frames.astype(np.float32, copy=False).tobytes())
        self.proc.stdin.write(mask.astype(np.float32, copy=False).tobytes())
        self.proc.stdin.write(coefficients.astype(np.float32, copy=False).tobytes())
        self.proc.stdin.write(returns.astype(np.float32, copy=False).tobytes())
        self.proc.stdin.write(old_neg_logprob.astype(np.float32, copy=False).tobytes())
        self.proc.stdin.write(is_rollout.astype(np.float32, copy=False).tobytes())
        self.proc.stdin.flush()
        status = struct.unpack("<i", self._read_exact(4))[0]
        losses = np.frombuffer(self._read_exact(4 * nepoch), dtype=np.float32).copy()
        if status != 0:
            print(f"WARNING: TRAIN call reported a non-finite loss at least once this "
                  f"episode (status={status}) - see server stderr in this same log for "
                  f"the [nan-diag] parameter dump", file=sys.stderr)
        return losses

    def inject_noise(self, scale: float = 0.05):
        """2026-11-19 (Foxo's ask): collapse-recovery band-aid - perturbs every weight
        tensor server-side by Gaussian noise scaled relative to that tensor's OWN
        current std (see sonic_policy_server.cpp's 'N' opcode), then re-saves weights.
        Does NOT address the underlying cause of a given collapse (e.g. a vanishing-
        gradient clamp-boundary lockup) - it's a last-resort nudge to break a
        zero-variance rollout out of a dead local optimum, nothing more."""
        self.proc.stdin.write(b"N" + struct.pack("<f", scale))
        self.proc.stdin.flush()
        status = struct.unpack("<i", self._read_exact(4))[0]
        return status

    def reload(self):
        """PPPO Phase 2 (2026-11-30): re-reads this server's weights file from disk
        into its already-resident ggml tensors via the 'R' opcode (see
        sonic_policy_server.cpp's Phase 1 addition) - no process restart, no Vulkan
        device/graph re-init. Used by a worker process to pick up the coordinator's
        latest TRAIN update between PPO rounds, cheaply. Blocks until the 1-byte 'K'
        ack is received, so a caller's next infer() is guaranteed to see the new
        weights."""
        self.proc.stdin.write(b"R")
        self.proc.stdin.flush()
        ack = self._read_exact(1)
        if ack != b"K":
            raise RuntimeError(f"reload(): expected ack b'K', got {ack!r}")

    def quit(self):
        """Flush weights to disk and let the server exit cleanly. Safe to call more
        than once / on an already-exited process."""
        if self.proc.poll() is not None:
            return
        try:
            self.proc.stdin.write(b"Q")
            self.proc.stdin.flush()
            self.proc.stdin.close()
        except (BrokenPipeError, OSError):
            pass
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.kill()


def run_episode(env, tracker, policy=None, rng=None, max_steps=1000, pre_visited=None, render_fps=None,
                 server=None):
    """policy=None -> uniform random action selection (baseline run, no learning).
    policy=a PolicyNet, server=None -> numpy CPU forward pass
    (policy.forward_with_value()) - see the SERVER_BIN comment above for the
    single-process measurement this is based on (CPU wins when there's only one
    rollout happening at a time: IPC round-trip overhead exceeds the compute it
    would save).
    policy=a PolicyNet, server=a PolicyServerClient -> each step's action comes
    from the server's GPU-backed INFER opcode instead. PPPO-fix (2026-12-01,
    Foxo's catch): the single-process CPU-wins measurement does NOT generalize to
    the PARALLEL multi-worker case - with N worker processes each running their
    own stable_retro emulator (real CPU cost) AND their own numpy-CPU forward pass,
    the workers compete with each other for the same handful of physical cores.
    Routing each worker's inference through the shared GPU instead frees that CPU
    budget for emulation alone. This is exactly what the original 2026-11-30 PPPO
    benchmark measured (confirmed via AMDGPU sysfs: gpu_busy_percent=100 at N=8,
    ~6.4x throughput over N=1) - lost when PPO-promotion reverted ALL rollout to
    CPU without distinguishing the two cases, which silently broke that scaling
    (N=4/N=8 measured WORSE than N=1 afterward). pppo_worker.py passes its own
    server here; the single-process main() loop does not.
    Returns dict with frames, actions, rewards (for training runs) plus stats.

    Tracks info['lives'] every step and ends the episode the instant it decreases
    (death/respawn). Before this fix, nothing watched lives at all - an episode could
    only end via the end-trigger box, a hazard box, or the step timeout, so a death
    (or, the user's specific worry, any attract-mode demo input that might fire on a
    title/game-over screen) would just keep being stepped and recorded as if it were
    genuine policy behavior, with the respawn's x/y/score silently folded into the same
    trajectory. This closes that gap unconditionally, regardless of whether that
    specific contamination scenario was actually occurring in past runs.
    NOTE: rl_run1 through rl_run4 and the diagnostic batch all predate this fix -
    lives was never logged in any of them, so there is no way to retroactively check
    whether death/demo-mode contamination affected those already-reported numbers.
    We genuinely don't know, and can't find out after the fact."""
    obs, info = env.reset()
    tracker.reset(pre_visited=pre_visited)
    frames, actions, rewards = [], [], []
    values = []  # PPO-upgrade Phase 3: critic's value prediction for the frame that was
                 # actually fed into THIS step's action decision (same causal frame/action
                 # pairing ingest_demo.py's own docstring already documents for frames/actions)
    old_logits_list = []  # PPO-upgrade Phase 4: raw (pre-clamp) per-button logits from the
                           # SAME INFER call as `values` above - the "old policy" snapshot
                           # this step's eventual PPO ratio will be computed against
    saturation_violations = []  # Step 37p: per-step over-threshold button count, NOT folded into `r` - see train_on_episode()
    total_reward = 0.0
    outcome = "timeout"
    prev_lives = info.get("lives")
    prev_rings = info.get("rings")
    prev_score = info.get("score")
    _touched_water = set()  # indices into WATER_BOXES already printed this episode
    ring_reward_total = 0.0   # Step 23 diagnostic - printed per episode to directly
    score_reward_total = 0.0  # verify these are earning/clawing back nonzero amounts
    boss_detector = BossHitDetector()  # Step 24/25 - kept running as a secondary/
    boss_fight_started = False          # informational metric only (Step 30) - see
    # TIMER_BYTE_ADDR's own comment above for why it no longer gates outcome/reward.
    defeat_pending_since = None       # Step 30 primary signal's confirmation-window
    defeat_pending_timer_val = None   # state - see the elif boss_fight_started: block below.
    hold_counters = np.zeros(N_BUTTONS, dtype=np.int32)  # Step 37m: consecutive frames in a PENALIZED state per axis (UP, LEFT, JUMP - see _axis_penalized_mask() below), reset to 0 when not in that state
    prev_axis_state = np.zeros(3, dtype=np.int8)  # 2026-12-11 (Phase 3 cutover): [UD,LR] tri-state in {-1,0,1}, JUMP binary in {0,1} - see axis_probs_to_multibinary()
    for t in range(max_steps):
        gray = downsample_gray(obs, IW, IH)
        if policy is None:
            # random baseline in the new 3-axis space: UD/LR uniform in [0,1] (so the
            # tri-state decode below samples NEG/NEUTRAL/POS roughly per the same
            # entry-threshold geometry a real policy would), JUMP uniform Bernoulli via
            # the same decode. Matches the policy's own action representation exactly,
            # just with an untrained/unbiased random probability vector feeding it.
            probs = rng.random(N_BUTTONS).astype(np.float32)
            step_value = 0.0  # PPO-upgrade Phase 3: no critic estimate for the random baseline
            step_old_logits = np.zeros(N_BUTTONS, dtype=np.float32)  # PPO-upgrade Phase 4: no policy, no logits
        else:
            if server is not None:
                probs, step_value, step_old_logits = server.infer(gray)
            else:
                probs, step_old_logits_full, step_value_full = policy.forward_with_value(
                    (gray[None, :, :].astype(np.float32) / 255.0))
                probs = probs[0]
                step_old_logits = step_old_logits_full[0]
                step_value = float(step_value_full[0])
        # 2026-12-11 (Phase 3 cutover - 3-output axis action space, see
        # /home/foxo/.claude/plans/sunny-hopping-reef.md): tri-state hysteresis decode
        # per axis (axis_probs_to_multibinary()) replaces the old independent
        # per-button Schmitt trigger. A bipolar axis structurally cannot represent
        # LEFT+RIGHT (or UP+DOWN) both held at once - the exact mechanism behind the
        # 2026-11-19/20 and 2026-12-10 flat-probability collapses - so the
        # 2026-11-19 "last pressed wins" real-hardware finding that motivated
        # removing suppress_opposing_directions()'s coinflip is now enforced by the
        # representation itself, not by any runtime tie-break logic.
        mb, new_axis_state = axis_probs_to_multibinary(probs, prev_axis_state)
        # button_vec is the axis-label-space action actually taken this step (what
        # gets stored for training) - NOT the tri-state decode's internal {-1,0,1}
        # representation, which is why this maps back into the same {0,0.5,1}/{0,1}
        # space ingest_demo.py's demo_actions_to_axis_labels() uses, so BC-pretrain
        # demo labels and real-rollout actions live in one consistent space.
        button_vec = np.array([
            (new_axis_state[0] + 1) / 2.0,  # UD: NEG(-1)->0.0, NEUTRAL(0)->0.5, POS(1)->1.0
            (new_axis_state[1] + 1) / 2.0,  # LR: same mapping
            float(new_axis_state[2]),       # JUMP: already 0/1
        ], dtype=np.float32)
        prev_axis_state = new_axis_state
        values.append(step_value)
        old_logits_list.append(step_old_logits)
        _step_t0 = time.time() if render_fps else None
        obs, _env_reward, terminated, truncated, info = env.step(mb)
        if render_fps and getattr(env, "render_mode", None) == "human":
            # pace this step to ~render_fps so the already-triggered auto-render
            # (retro_env.step() calls self.render() itself when render_mode=="human")
            # is actually watchable in real time instead of flying by near-instantly.
            _elapsed = time.time() - _step_t0
            _sleep_s = (1.0 / render_fps) - _elapsed
            if _sleep_s > 0:
                time.sleep(_sleep_s)
        x, y, score = info.get("x", 0), info.get("y", 0), info.get("score", 0)
        lives = info.get("lives")
        rings = info.get("rings")
        for _wi, (wx0, wx1, wy0, wy1, wlabel) in enumerate(WATER_BOXES):
            if _wi not in _touched_water and wx0 <= x <= wx1 and wy0 <= y <= wy1:
                _touched_water.add(_wi)
                print(f"  [TOUCHED_WATER] step={t} x={x} y={y} lives={lives} -> {wlabel}")
        r, cp_terminated, event = tracker.step(x, y, score, t)
        r += STEP_PENALTY
        # Step 37m/37p: saturation violation tracked but NOT folded into `r` here -
        # see HOLD_FREE_FRAMES's own comment for scope, and train_on_episode() for
        # why this moved to a direct post-standardization advantage adjustment on
        # just the violating steps (Foxo's diagnosis, 2026-11-17: folding it into the
        # SAME gamma-discounted reward stream as checkpoints meant a long hold
        # anywhere dragged down the advantage of the WHOLE surrounding trajectory,
        # including genuinely good progress - the identical backward-bleed problem
        # already fixed for DEATH_PENALTY, Step 37h, just not applied here the first
        # time around).
        # 2026-12-11 (Phase 3 cutover): penalized states are UP (UD==-1), LEFT
        # (LR==-1), and JUMP held (JUMP==1) - DOWN (UD==1) and RIGHT (LR==1) stay
        # excluded, same as the original per-button exclusion's reasoning (RIGHT is
        # the primary movement direction, DOWN has real sustained uses: roll,
        # spin-dash charge, dismount-held).
        penalized_now = np.array([new_axis_state[0] == -1, new_axis_state[1] == -1,
                                   new_axis_state[2] == 1])
        hold_counters = np.where(penalized_now, hold_counters + 1, 0)
        over = hold_counters > HOLD_FREE_FRAMES
        saturation_violations.append(int(over.sum()))
        died = prev_lives is not None and lives is not None and lives < prev_lives
        prev_lives = lives
        # Step 37h (Foxo's diagnosis, 2026-11-17): DEATH_PENALTY is deliberately NOT
        # folded into `r` here anymore. It used to be, which meant it entered the SAME
        # gamma-discounted reward stream that discounted_returns() walks backward
        # through (g = r[t] + gamma*g) - at GAMMA=0.95, a step taken 15 frames before
        # death still carries ~46% of DEATH_PENALTY's weight into ITS OWN return
        # (0.95**15), 30 frames back still ~21%. That means the genuinely-correct
        # "going for the risky jump, nearly making it" approach right before an unlucky
        # death got its advantage dragged negative purely by proximity to the death,
        # not because those specific actions were wrong - training the policy that
        # whatever it was doing right before dying was bad, exactly backwards. Live
        # evidence: jumpy-but-dies runs were consistently followed by barely-jumps-at-
        # all runs. DEATH_PENALTY is now applied directly to the terminal advantage
        # only, in train_on_episode(), AFTER discounted returns/standardization are
        # computed from the rest of the trajectory - penalizes the actual fatal action
        # without retroactively poisoning the correct approach that led up to it.
        # Step 23: ring/score reward shaping - see RING_REWARD_RATE's own comment
        # above for the full reasoning (delta-based, symmetric clawback via the same
        # signed formula, gated on `not died` to avoid double-penalizing a death that
        # already resets rings and already gets DEATH_PENALTY).
        if rings is not None and prev_rings is not None:
            ring_delta = rings - prev_rings
            # 2026-11-19: restored - the Step 37t "back to basics" removal of this
            # branch was a diagnostic experiment to rule out reward-shaping as the
            # cause of the collapse; the real cause (disabled BC-anchor) has since
            # been found and fixed, so the normal symmetric clawback applies again.
            if ring_delta > 0 or (ring_delta < 0 and not died):
                this_ring_reward = RING_REWARD_RATE * ring_delta
                r += this_ring_reward
                ring_reward_total += this_ring_reward
        prev_rings = rings
        score_delta = 0  # Step 30: must survive to the boss_fight_started block below
                          # even on a frame where the `if` just below doesn't run.
        if score is not None and prev_score is not None:
            score_delta = score - prev_score
            if score_delta > 0:
                this_score_reward = SCORE_REWARD_RATE * (score_delta / 100.0)
                r += this_score_reward
                score_reward_total += this_score_reward
        prev_score = score
        if event == "level_end_trigger":
            # Step 18: one-time speed bonus, added directly to this step's reward
            # (the same step the base END_REWARD was already added to by
            # tracker.step()) - continuous in how much step budget remains unused,
            # zero effect on any episode that doesn't reach here. `t` is 0-indexed
            # (t=0 on the first step), so (max_steps - (t+1)) is the actual number of
            # steps NOT used out of the budget.
            speed_bonus = SPEED_BONUS_SCALE * max(0.0, (max_steps - (t + 1)) / max_steps)
            r += speed_bonus
        if event is not None and event.startswith("boss_trigger") and info.get("act") != 1:
            # Step 29 follow-up - real bug caught by Foxo replaying episode 218's
            # actual frames (method 2a, structural_offset=47): the checkpoint
            # tracker's own "interactive-cutscene trigger"/"Survived cutscene"
            # threshold chain (boxes 36/37, both bare "x >= N" checks with no
            # coordinate-epoch memory - see that same caveat already documented in
            # coords.list) can apparently be satisfied by x alone WITHOUT the real
            # scripted Act1->Act2 transition ever actually firing: x can cross
            # 12210 while still fully inside the original pre-warp act (confirmed
            # directly by replaying ep218 and tracing every tracker event - act
            # stayed 0 throughout, x never warped to the small post-cutscene
            # range), which then trivially satisfies box37/71's own low
            # thresholds too, firing "boss_trigger" in completely ordinary
            # mid-level terrain. BossHitDetector then starts scanning real RAM in
            # a nonsense context and - over the remaining THOUSANDS of ordinary
            # gameplay frames in a long (max_steps=7200) 2a episode - finds some
            # unrelated byte that coincidentally matches its warp-then-decrease
            # signature, producing a bogus "boss_defeated" outcome. Confirmed:
            # info['act'] cleanly tracks the REAL transition (0->1, see the
            # Step-27 finding this reuses) and 2b/2c's save-states both already
            # have act=1 from frame 0 (checked directly), so gating on act==1
            # here is a pure tightening - it can never block a legitimate 2b/2c
            # boss_trigger, only reject a bogus premature one under 2a.
            print(f"[boss] REJECTED premature boss_trigger at step {t}: event fired but "
                  f"info['act']={info.get('act')} (expected 1) - the real Act1->Act2 "
                  f"transition hasn't actually happened yet, this is almost certainly "
                  f"the ep218-style tracker-threshold false-fire, not a real boss "
                  f"encounter. NOT starting BossHitDetector.")
        elif event is not None and event.startswith("boss_trigger"):
            # Step 22: sanity-check the hit-counter address at the exact moment the
            # boss fight begins, EVERY time this fires (not just once) - per Foxo's
            # explicit instruction, since this address is only verified correct
            # under one specific spawn-context and could silently be tracking the
            # wrong dynamic-object slot under method 2a's varying routes. Warns via
            # boss_hit_counter.py's own stderr message on failure - not silently
            # trusted either way.
            ram = env.unwrapped.get_ram()
            boss_sanity_ok = check_boss_hit_counter_sanity(ram)
            print(f"[boss] trigger reached at step {t}, hit-counter sanity check: "
                  f"{'OK' if boss_sanity_ok else 'FAILED (see warning above)'}")
            # Opportunistic one-time save-state capture for method 2b - see
            # BOSS_SAVESTATE_PATH's own comment above for why this is file-existence
            # gated rather than re-captured every time.
            if not os.path.exists(BOSS_SAVESTATE_PATH):
                snapshot = env.unwrapped.em.get_state()
                with open(BOSS_SAVESTATE_PATH, "wb") as f_state:
                    f_state.write(snapshot)
                print(f"[boss] Captured save-state at boss trigger -> {BOSS_SAVESTATE_PATH} "
                      f"({len(snapshot)} bytes) - first time this has happened this run.")
            # Step 24/25: start the generalized per-episode detector right here too -
            # does NOT rely on the fixed 0xb278 address (confirmed unreliable under
            # method 2a), scans for the real warp-to-6 signature instead.
            boss_detector.start(ram)
            boss_fight_started = True
        elif boss_fight_started:
            # Keep stepping the detector every frame after the boss fight has
            # started, even on steps where nothing else notable happened this
            # frame (event is None or something unrelated) - the boss can be hit
            # on any frame, not just ones with a checkpoint-box event.
            ram = env.unwrapped.get_ram()
            # Step 30: secondary/informational only - does NOT gate outcome/reward
            # any more (see TIMER_BYTE_ADDR's own comment above for why).
            _secondary_confirmed_addr = boss_detector.step(ram)
            if _secondary_confirmed_addr is not None:
                print(f"[boss-hit-counter secondary] would-have-confirmed at step {t} "
                      f"via addr=0x{_secondary_confirmed_addr:04x} structural_offset="
                      f"{structural_offset(_secondary_confirmed_addr)} (informational "
                      f"only now - does not gate outcome/reward, see Step 30)")

            # Step 30 PRIMARY signal: score jump -> Timer byte held constant for
            # SCORE_JUMP_CONFIRM_FRAMES straight frames -> confirmed real defeat.
            timer_val = int(ram[TIMER_BYTE_ADDR])
            if defeat_pending_since is None:
                if score_delta > 0:
                    defeat_pending_since = t
                    defeat_pending_timer_val = timer_val
            elif timer_val != defeat_pending_timer_val:
                # the freeze didn't hold - not a real defeat (or a different score
                # event landed before this window finished confirming).
                if score_delta > 0:
                    defeat_pending_since = t
                    defeat_pending_timer_val = timer_val
                else:
                    defeat_pending_since = None
                    defeat_pending_timer_val = None
            elif t - defeat_pending_since >= SCORE_JUMP_CONFIRM_FRAMES:
                r += BOSS_DEFEATED_REWARD
                outcome = "boss_defeated"
                print(f"[boss] DEFEATED at step {t} (Step 30 primary timer+score signal: "
                      f"score jumped at step {defeat_pending_since}, Timer byte held at "
                      f"{timer_val} for >={SCORE_JUMP_CONFIRM_FRAMES} frames)")
                frames.append(gray)
                actions.append(button_vec)
                rewards.append(r)
                total_reward += r
                break
        frames.append(gray)
        actions.append(button_vec)
        rewards.append(r)
        total_reward += r
        if event == "level_end_trigger":
            outcome = "reached_end"
        elif event is not None and event.startswith("hazard"):
            outcome = "hazard"
        if died:
            outcome = "died"
            break
        if cp_terminated or terminated or truncated:
            if cp_terminated and outcome == "timeout":
                outcome = "cp_terminated"
            elif terminated or truncated:
                outcome = outcome if outcome != "timeout" else "env_done"
            break
    return {
        "frames": np.array(frames, dtype=np.uint8),  # Step 37f: uint8 storage, see downsample_gray()
        "actions": np.array(actions, dtype=np.int8),  # (T, N_BUTTONS) multi-hot, not an index
        "rewards": np.array(rewards, dtype=np.float32),
        "saturation_violations": np.array(saturation_violations, dtype=np.int32),  # Step 37p: see train_on_episode()
        "values": np.array(values, dtype=np.float32),  # PPO-upgrade Phase 3: critic's value prediction per step
        "old_logits": np.array(old_logits_list, dtype=np.float32),  # PPO-upgrade Phase 4: raw per-step logits, (T, N_BUTTONS)
        "total_reward": total_reward,
        "n_checkpoints": tracker.n_reached,
        "length": len(rewards),
        "outcome": outcome,
        "ring_reward_total": ring_reward_total,    # Step 23 diagnostic
        "score_reward_total": score_reward_total,  # Step 23 diagnostic
        "end_x": x,  # 2026-12-10: per-run final x, to distinguish "stalled at the
        "end_y": y,  # same spot as last time" from "made real progress, died/timed
                     # out further along" - the (n_checkpoints, outcome, length) tuple
                     # alone can't tell those apart (see the stall-probe trace that
                     # found this episode's policy repeatedly failing to clear
                     # PRESS_THRESHOLD on the jump buttons at a fixed x).
    }


def _bce_action_numpy(probs: np.ndarray, actions: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    """Read-only numpy diagnostic version of the per-sample BCE the server computes
    from logits internally - clips probabilities away from exact 0/1 (acceptable for
    a diagnostic print, NOT used anywhere in the actual gradient/training path, which
    stays on the numerically-stable logits-based formulation in
    sonic_policy_server.cpp). Returns (T,) per-sample bce_action."""
    p = np.clip(probs, eps, 1 - eps)
    return -(actions * np.log(p) + (1 - actions) * np.log(1 - p)).sum(axis=1)


def _bce_from_raw_logits_numpy(logits: np.ndarray, actions: np.ndarray) -> np.ndarray:
    """PPO-upgrade Phase 4 (2026-11-22): the OLD policy's negative-log-prob of the
    taken action, from RAW (pre-clamp) logits - the exact same numerically-stable
    identity sonic_policy_server.cpp's TRAIN graph uses on the NEW policy
    (BCE(x,a) = relu(x) + log(1+exp(-|x|)) - x*a, summed over buttons), NOT
    _bce_action_numpy() above, which clips PROBABILITIES and is explicitly documented
    as a diagnostic-only approximation - using that here would bias the PPO ratio
    specifically in the saturated-logit regime this project has been bitten by before.
    Same +/-10 logit clamp as the server's own t_logits (bounds the per-button BCE the
    same way), since `logits` here comes straight from INFER's un-clamped ilogits.
    Returns (T,) per-sample old_neg_logprob."""
    x = np.clip(logits, -10.0, 10.0)
    per_button = np.maximum(x, 0.0) + np.log1p(np.exp(-np.abs(x))) - x * actions
    return per_button.sum(axis=1)


def _gather_rows_from_episodes(episodes: list, field: str, sorted_global_idx: np.ndarray) -> np.ndarray:
    """2026-11-23 (Foxo's ask, real measured PPO-Phase-2 memory regression - see
    gateway-vulkan-rl-ppo-upgrade-2026-11-22 memory): gathers exactly the rows named
    by `sorted_global_idx` (indices into the VIRTUAL concatenation of
    episodes[0][field], episodes[1][field], ... in that order) directly from each
    episode's own array, WITHOUT ever materializing that full concatenation first.

    Before this, train_on_batch() built `ep_frames_u8 = np.concatenate([ep["frames"]
    for ep in episodes])` (the full multi-episode frame set, up to ~740MiB measured
    on a real 4-episode/43k-step batch) EVERY update, even though the vast majority
    of those rows get thrown away two steps later by the existing post-concat
    MAX_MINIBATCHES_PER_UPDATE*SAFE_MINIBATCH subsample (down to 800 rows by
    default). This gathers only the rows that subsample would have kept, straight
    from each episode's own (still full-size, but touched ONE AT A TIME and never
    concatenated) array - measured to bound the peak transient to the subsample
    size regardless of how long the source episodes were.

    REQUIRES `sorted_global_idx` to be ascending-sorted (both call sites already
    sort for an unrelated reason - temporal-order-preserving diagnostics - so this
    adds no new sorting cost). Because episodes occupy disjoint, consecutive index
    ranges in the virtual concatenation (episode 0's rows, then episode 1's, ...),
    scanning episodes in order and taking each one's in-range (already-sorted)
    indices reproduces EXACTLY the same row content and order that indexing the
    full concatenation with the same sorted index array would have given -
    confirmed by direct equivalence test before this was relied on, not assumed."""
    lengths = [len(ep["rewards"]) for ep in episodes]
    offsets = np.concatenate([[0], np.cumsum(lengths)])
    pieces = []
    for ep_i, ep in enumerate(episodes):
        lo, hi = offsets[ep_i], offsets[ep_i + 1]
        in_range = (sorted_global_idx >= lo) & (sorted_global_idx < hi)
        if np.any(in_range):
            pieces.append(ep[field][sorted_global_idx[in_range] - lo])
    if not pieces:
        return np.empty((0,) + episodes[0][field].shape[1:], dtype=episodes[0][field].dtype)
    return np.concatenate(pieces, axis=0)


def train_on_batch(episodes: list, server: PolicyServerClient, policy: PolicyNet,
                    anchor_frames: np.ndarray, anchor_actions: np.ndarray, rng: np.random.Generator,
                    lr: float = LR, zero_actor_grad: bool = False):
    """PPO-upgrade Phase 2 (2026-11-22): was train_on_episode(ep, ...), called once per
    SINGLE episode every single update - diagnosed as gap #2 (batch size of exactly one
    episode) and gap #5 (per-episode-only return standardization) against a proven
    PPO/A2C baseline (see gateway-vulkan-rl-step38-39-status-2026-11-22 memory). Now
    takes a LIST of `episodes` (each the same dict run_episode() always returned),
    collected by main()'s training loop across N_EPISODES_PER_UPDATE episodes before
    this is called once - closes both gaps in the same restructuring, since they're the
    same change: standardize the RAW discounted return ACROSS the whole combined batch,
    not per-individual-episode, which only works once multiple episodes are concatenated
    before standardizing at all.

    Per-episode death/saturation penalties still apply to each episode's OWN rows only
    (correctly episode-scoped - a saturation violation in episode 2 shouldn't touch
    episode 1's advantage), applied AFTER the batch-level standardization exactly as
    DEATH_PENALTY was applied after per-episode standardization before - same ordering
    reasoning, just at the new (batch) grouping."""
    # Raw discounted returns, per episode (this computation is correctly per-episode -
    # only the standardization scope changes), concatenated before any standardizing.
    per_ep_returns = [discounted_returns(ep["rewards"], GAMMA) for ep in episodes]
    raw_returns = np.concatenate(per_ep_returns, axis=0)
    # PPO-upgrade Phase 3 (2026-11-22): `advantages` is now return MINUS the critic's
    # OWN value prediction (collected during rollout, same causal frame-before-action
    # pairing as frames/actions - see run_episode()'s own comment on `values`), not the
    # raw return by itself - this is the actual point of having a critic: subtracting a
    # learned baseline is what reduces policy-gradient variance (see
    # gateway-vulkan-rl-step38-39-status-2026-11-22 memory, gap #1). Standardization
    # still happens ONCE across the batch, same as Phase 2, just on the
    # already-baseline-subtracted quantity now. `raw_returns` itself is kept
    # separately below, unstandardized - that's the value-regression TARGET sent to
    # the server, a different quantity from the policy-gradient coefficient.
    raw_values = np.concatenate([ep["values"] for ep in episodes], axis=0)
    raw_advantage = raw_returns - raw_values
    # PPO-upgrade Phase 3 diagnostic: mean |return - value| BEFORE this update's
    # gradient step - the value head's own prediction error on the data it's about to
    # train on. Printed every update (cheap, already-computed arrays) specifically so
    # "is the critic actually learning" is directly verifiable over a run, not assumed -
    # same verify-don't-trust discipline as every other diagnostic print in this file.
    print(f"  [value-check] mean|return-value|(pre-update)={np.abs(raw_advantage).mean():.4f}  "
          f"return: mean={raw_returns.mean():+.3f} std={raw_returns.std():.3f}  "
          f"value: mean={raw_values.mean():+.3f} std={raw_values.std():.3f}")
    std = raw_advantage.std()
    advantages = (raw_advantage - raw_advantage.mean()) / (std + 1e-6) if std > 1e-8 else raw_advantage - raw_advantage.mean()

    # Step 37h/37p's per-step penalties, now applied per-episode at that episode's own
    # offset within the batch-level `advantages` array (still AFTER standardization, so
    # they don't skew the mean/std used for every other episode's steps - same reasoning
    # as before, just computed across the whole batch instead of one episode).
    offset = 0
    for ep in episodes:
        T_ep = len(ep["rewards"])
        if ep["outcome"] == "died":
            advantages[offset + T_ep - 1] += DEATH_PENALTY
        advantages[offset:offset + T_ep] += SATURATION_PENALTY_RATE * ep["saturation_violations"].astype(np.float32)
        offset += T_ep
    advantages = np.clip(advantages, -ADVANTAGE_CLIP, ADVANTAGE_CLIP)

    # 2026-11-30 (CRITIC_WARMUP_EPISODES, see that constant's own comment above for the
    # full rationale): zero the actor's own gradient source entirely during the warmup
    # window, AFTER standardization/per-episode-penalties/clip so this always has the
    # final say regardless of what came before. `ppo_loss = -min(ratio*adv,
    # clip(ratio,...)*adv)` is exactly 0 for every row when adv=0, so this removes the
    # policy-gradient loss term's contribution outright rather than merely shrinking
    # it. Deliberately does NOT touch `a_coef`/ANCHOR_WEIGHT (the BC-anchor rows' own
    # coefficient, set further below) - that term is untouched and stays fully active
    # during warmup, by design (see the constant's comment).
    if zero_actor_grad:
        advantages[:] = 0.0

    # ep["actions"] is already the (T, N_BUTTONS) multi-hot mask the trainer needs - no
    # one-hot construction needed, unlike v1's categorical index -> one-hot conversion.
    # 2026-11-23: NOT concatenating ep["frames"] here any more (that used to be
    # `ep_frames_u8 = np.concatenate([ep["frames"] for ep in episodes], axis=0)` -
    # see _gather_rows_from_episodes()'s own comment for why; frames are gathered
    # lazily, only for the small row-set actually needed, further below).
    ep_mask = np.concatenate([ep["actions"] for ep in episodes], axis=0).astype(np.float32)
    T = sum(len(ep["rewards"]) for ep in episodes)
    assert T == len(raw_returns) == len(advantages)
    # 2026-11-30 (Hy4's Finding 1, confirmed directly against the real Run-4 regressed
    # checkpoint before this fix): a representative 6-episode/24,819-row late-training
    # batch had only 43 rows where anything OTHER than the ambient STEP_PENALTY
    # happened (checkpoint/enemy/hazard/end/stall events - 0.17%), and the OLD uniform
    # subsample below drew ZERO of them - every one of the 800 trained rows was the
    # identical ambient per-step time penalty value. (A naive `reward != 0.0` test
    # does NOT find these 43 rows, since STEP_PENALTY itself makes every single row
    # nonzero - see the stratified subsample further down for why it compares against
    # STEP_PENALTY specifically, not against zero.) See the stratified subsample
    # further down, which needs this raw per-row reward array (distinct from
    # `raw_returns`, the GAMMA-discounted return, and from `advantages`/
    # `combined_coef`) to identify which rows are actually informative.
    ep_reward_raw = np.concatenate([ep["rewards"] for ep in episodes], axis=0).astype(np.float32)

    # PPO-upgrade Phase 4 (2026-11-22): old-policy neg-log-prob of the taken action,
    # from the raw logits INFER captured at rollout time (see run_episode()'s
    # old_logits_list) - every genuine episode row IS a rollout row.
    ep_old_logits = np.concatenate([ep["old_logits"] for ep in episodes], axis=0)
    ep_old_neg_logprob = _bce_from_raw_logits_numpy(ep_old_logits, ep_mask)
    ep_is_rollout = np.ones(T, dtype=np.float32)

    # Re-enabled (2026-11-19): anchor_frames is populated by build_combined_batch via
    # the now stack-aware ingest_demo.py - see main()'s own comment for the full story.
    if anchor_frames is not None and anchor_frames.shape[0] > 0:
        # Step 16: BC-anchor rows, concatenated into the SAME batch/gradient step as the
        # real episode rows (not a separate sequential call) - a fresh random subsample of
        # the real demo pool every UPDATE (was every episode; Phase 2 made "update" a
        # multi-episode batch instead of a single episode), re-sampled each time (not one
        # fixed subset) so the full pool gets covered in expectation over many updates.
        anchor_idx = rng.choice(anchor_frames.shape[0], size=min(ANCHOR_BATCH_SIZE, anchor_frames.shape[0]), replace=False)
        a_frames = anchor_frames[anchor_idx]
        a_actions = anchor_actions[anchor_idx]
        a_coef = np.full(a_frames.shape[0], ANCHOR_WEIGHT, dtype=np.float32)
        # PPO-upgrade Phase 3: anchor/BC-demo rows have no real discounted return (no
        # reward stream, no episode) - using 0.0 here is a KNOWN simplification, not a
        # verified-correct choice: the server's t_valid mask only excludes zero-padded
        # filler rows from the value loss, not anchor rows (anchor rows are "real_rows"
        # from the server's perspective), so this does pull the critic's prediction on
        # real demo frames toward 0 rather than excluding them entirely. Anchor rows are
        # a minority of the combined batch (~5-15% in practice so far) and value_coef is
        # independently tunable, but WATCH FOR THIS during Phase 3's own 3b/3c
        # verification - if value loss or predictions look skewed toward zero
        # disproportionately, excluding anchor rows from the value loss properly (a new
        # per-row mask sent over the wire, not just inferred server-side) is the fix.
        a_return = np.zeros(a_frames.shape[0], dtype=np.float32)
        # PPO-upgrade Phase 4: anchor rows are not rollout rows at all - is_rollout=0.0
        # routes them down the plain bce_action*coefficient branch unchanged, no PPO
        # ratio/clip/value/entropy. a_old_neg_logprob is an arbitrary finite
        # placeholder (never used - masked out by is_rollout=0.0 in-graph, and the
        # exponent feeding exp() is clamped server-side regardless, so this can't
        # overflow into a NaN-poisoning term even though it's never meaningful here).
        a_old_neg_logprob = np.zeros(a_frames.shape[0], dtype=np.float32)
        a_is_rollout = np.zeros(a_frames.shape[0], dtype=np.float32)

        # Diagnostic (printed every UPDATE now, cheap - one extra small numpy forward
        # pass): confirm the anchor term isn't dominating/distorting the real REINFORCE
        # signal. Memory fix (2026-11-19): subsample to DIAG_SAMPLE_SIZE rows first -
        # this used to upcast the FULL batch + full anchor subsample to float32 just for
        # this print-only diagnostic, a repeated multi-GB spike every update.
        diag_ep_idx = rng.choice(T, size=min(DIAG_SAMPLE_SIZE, T), replace=False)
        diag_ep_idx.sort()  # required by _gather_rows_from_episodes - see its own comment
        diag_anchor_idx = rng.choice(a_frames.shape[0], size=min(DIAG_SAMPLE_SIZE, a_frames.shape[0]), replace=False)
        ep_frames_diag = _gather_rows_from_episodes(episodes, "frames", diag_ep_idx)
        ep_probs = policy.forward(ep_frames_diag.astype(np.float32) / 255.0)
        ep_bce = _bce_action_numpy(ep_probs, ep_mask[diag_ep_idx])
        episode_contribution = float(np.mean(ep_bce * advantages[diag_ep_idx]))
        anchor_probs = policy.forward(a_frames[diag_anchor_idx].astype(np.float32) / 255.0)
        anchor_bce = _bce_action_numpy(anchor_probs, a_actions[diag_anchor_idx])
        anchor_contribution = float(np.mean(anchor_bce) * ANCHOR_WEIGHT)

        # Memory fix (2026-11-19): subsample the COMBINED uint8 rows down to max_rows
        # BEFORE upcasting to float32 - the old code built the full float32 combined
        # array (episode length, up to 7191 rows, PLUS anchor rows) first and only
        # subsampled afterward, costing far more peak memory than the ~800-1100 rows
        # that ever actually get trained on. a_frames is now uint8 too (ingest_demo.py
        # matches run_episode()'s own convention) - uint8 concat/indexing is cheap;
        # only the FINAL, already-subsampled float32 array is ever fully materialized.
        # 2026-11-23: frames are NOT concatenated here any more (no more
        # `combined_frames_u8 = np.concatenate([ep_frames_u8, a_frames], axis=0)`) -
        # only the small, non-pixel per-row arrays are combined eagerly. The actual
        # frame gather happens AFTER the subsample decision below, via
        # _gather_rows_from_episodes(), so the full combined frame set (rollout rows
        # from potentially-long episodes PLUS anchor rows) is never materialized.
        combined_mask = np.concatenate([ep_mask, a_actions], axis=0).astype(np.float32)
        combined_coef = np.concatenate([advantages, a_coef], axis=0).astype(np.float32)
        combined_return = np.concatenate([raw_returns, a_return], axis=0).astype(np.float32)
        combined_old_neg_logprob = np.concatenate([ep_old_neg_logprob, a_old_neg_logprob], axis=0).astype(np.float32)
        combined_is_rollout = np.concatenate([ep_is_rollout, a_is_rollout], axis=0).astype(np.float32)
        # Anchor rows have no real reward stream (same reasoning as a_return above).
        # Filled with STEP_PENALTY (the known ambient-baseline sentinel, see the
        # stratified subsample below), NOT 0.0 - anchor rows are already separately
        # resampled fresh every update (anchor_idx above), so this just means "treat
        # like an uneventful rollout step for subsample-priority purposes," not
        # "penalized" or "specially prioritized." Using 0.0 here would have made every
        # anchor row look spuriously "informative" below (0.0 != STEP_PENALTY), which
        # isn't the intent of this fix.
        combined_reward_raw = np.concatenate(
            [ep_reward_raw, np.full(a_frames.shape[0], STEP_PENALTY, dtype=np.float32)], axis=0)
        T_combined = T + a_frames.shape[0]
        anchor_frac_print = a_frames.shape[0] / T_combined
        print(f"  [anchor-check] batch mean(bce*advantage)={episode_contribution:+.4f}  "
              f"anchor mean(bce)*weight={anchor_contribution:+.4f}  "
              f"(anchor rows={a_frames.shape[0]}/{T_combined}={anchor_frac_print:.1%} of combined batch)")
    else:
        a_frames = None  # no anchor rows this update - see the frame-gather block below
        combined_mask = ep_mask
        combined_coef = advantages.astype(np.float32)
        combined_return = raw_returns.astype(np.float32)
        combined_old_neg_logprob = ep_old_neg_logprob.astype(np.float32)
        combined_is_rollout = ep_is_rollout
        combined_reward_raw = ep_reward_raw
        T_combined = T

    # Step 37d: subsample down to at most MAX_MINIBATCHES_PER_UPDATE * SAFE_MINIBATCH
    # rows - done on indices only (no frame data touched yet) so the eventual frame
    # gather below only ever materializes this many rows, regardless of how long the
    # source episodes were.
    #
    # 2026-11-30 (Hy4's Finding 1 fix): this USED to be a flat `rng.choice(T_combined,
    # size=max_rows, replace=False)` - plain uniform over every row. The FIRST version
    # of this fix tried `combined_reward_raw != 0.0` as the "informative" test and
    # looked right on paper, but a real smoke test (never trust a print alone) caught
    # that it does NOTHING: STEP_PENALTY (line ~517, -2.0/7191) is added to literally
    # EVERY rollout step, so every single row already has reward!=0 and the "fix"
    # degenerated back into pure uniform sampling. The real informative test is
    # "did anything OTHER than the ambient per-step penalty happen this step" - i.e.
    # compare against STEP_PENALTY itself, not against 0.0. Confirmed directly against
    # the real regressed checkpoint (see ep_reward_raw's own comment above): a
    # representative late-training 6-episode/24,819-row batch has exactly 43 rows that
    # differ from STEP_PENALTY (checkpoint/enemy/hazard/end/stall events), and the OLD
    # uniform subsample reliably drew zero of them, training on a completely flat
    # batch - believed to be the main mechanism behind the observed late-training
    # regression (policy increasingly stalls near spawn as training proceeds), not an
    # optimizer/algorithm bug. Fix: ALWAYS keep every row that differs from the ambient
    # baseline (there are never more than a handful), then fill the remaining budget
    # with a uniform random draw of the rest, same as before. Same direction as
    # sparse-reward PPO literature's "replay/preserve rare successful transitions
    # rather than discard them under uniform sampling" (e.g. Rewarded Region Replay,
    # arXiv:2405.16383) - not a novel idea, just applying it to this project's own
    # existing subsample step rather than adding a new mechanism.
    max_rows = MAX_MINIBATCHES_PER_UPDATE * SAFE_MINIBATCH
    if T_combined > max_rows:
        informative_idx = np.flatnonzero(~np.isclose(combined_reward_raw, STEP_PENALTY, atol=1e-6))
        n_informative_total = len(informative_idx)
        if n_informative_total >= max_rows:
            # Pathological/edge case (never observed in practice - informative rows
            # are rare by construction) - just uniformly subsample the informative
            # rows themselves rather than crash or silently exceed max_rows.
            sub_idx = rng.choice(informative_idx, size=max_rows, replace=False)
            n_informative_kept, n_fill = max_rows, 0
        else:
            ambient_idx = np.flatnonzero(np.isclose(combined_reward_raw, STEP_PENALTY, atol=1e-6))
            n_fill = max_rows - n_informative_total
            fill_idx = rng.choice(ambient_idx, size=n_fill, replace=False)
            sub_idx = np.concatenate([informative_idx, fill_idx])
            n_informative_kept = n_informative_total
        sub_idx.sort()  # cheap, keeps action-log-adjacent diagnostics in temporal order; also REQUIRED by _gather_rows_from_episodes below
        print(f"  [subsample-check] kept {n_informative_kept}/{n_informative_total} informative "
              f"(!=STEP_PENALTY) rows (of {T_combined} total in the pre-subsample batch) + "
              f"{n_fill} ambient-penalty fill rows = {max_rows} total")
        combined_mask = combined_mask[sub_idx]
        combined_coef = combined_coef[sub_idx]
        combined_return = combined_return[sub_idx]
        combined_old_neg_logprob = combined_old_neg_logprob[sub_idx]
        combined_is_rollout = combined_is_rollout[sub_idx]
        T_combined = max_rows
    else:
        sub_idx = np.arange(T_combined)  # keep everything - already trivially sorted

    # 2026-11-23 (the actual memory fix - see _gather_rows_from_episodes()'s own
    # comment): gather frames for exactly these T_combined rows directly from each
    # episode's own array (rollout rows, sub_idx < T) and from a_frames (anchor
    # rows, sub_idx >= T), instead of ever building the full multi-episode
    # concatenation. sub_idx is ascending-sorted, and rollout rows all occupy
    # indices < T while anchor rows occupy indices >= T (same layout the old
    # `np.concatenate([ep_frames_u8, a_frames])` would have produced), so splitting
    # on that boundary and concatenating [rollout, anchor] reproduces EXACTLY the
    # same rows in the same order the old full-concatenation-then-subsample
    # approach gave - confirmed via a direct equivalence test before relying on
    # this, not assumed.
    rollout_sub_idx = sub_idx[sub_idx < T]
    combined_frames_u8 = _gather_rows_from_episodes(episodes, "frames", rollout_sub_idx)
    if a_frames is not None:
        anchor_sub_idx = sub_idx[sub_idx >= T] - T
        combined_frames_u8 = np.concatenate([combined_frames_u8, a_frames[anchor_sub_idx]], axis=0)

    combined_frames = combined_frames_u8.astype(np.float32) / 255.0

    # Same minibatch-sizing logic as before, now applied to the COMBINED total - see
    # AGENTS.md "Step 12" for the full reasoning (ceil n_chunks, floor minibatch_size,
    # to avoid dropping a full extra chunk via the server's own floor-division).
    n_chunks = max(1, -(-T_combined // SAFE_MINIBATCH))
    minibatch_size = T_combined // n_chunks

    # Sent straight over the server's stdin pipe - no temp batch file needed any more
    # (that was only there to hand data to a fresh subprocess's argv/open() call).
    return server.train(combined_frames, combined_mask, combined_coef,
                         minibatch_size, NEPOCH_PER_UPDATE, lr, WEIGHT_DECAY, ENTROPY_COEF,
                         combined_return, VALUE_COEF, CLIP_EPS,
                         combined_old_neg_logprob, combined_is_rollout)


def main():
    # Step 34 (mirrored from Gateway): --seconds=N, additive (positional max_steps
    # keeps its existing frame-count meaning unchanged). A save-state start (2b/2c)'s
    # in-game clock is whatever value it had when the state was captured, NOT 0:00,
    # so "max_steps=1000" silently meant only ~16.7 real seconds - episodes were
    # hitting this cap mid-fight with zero visible signal (no death, no game-over
    # screen, just a plain timeout), easy to mistake for a stagnation bug. --seconds=N
    # computes max_steps=round(N*GENESIS_FPS) so "give it 3 real minutes" doesn't
    # require mentally multiplying by 60.
    GENESIS_FPS = 59.922738  # NTSC Mega Drive/Genesis frame rate, same constant
    # replay_episode.py already uses - kept consistent rather than a rounded 60.
    seconds_arg = None
    for _a in sys.argv[1:]:
        if _a.startswith("--seconds="):
            seconds_arg = float(_a.split("=", 1)[1])
    sys.argv = [a for a in sys.argv if not a.startswith("--seconds=")]

    # PPPO Phase 2 integration (2026-11-30, Foxo's ask): --workers=N, same additive-
    # flag pattern as --seconds=/--seed= above. Default 1 keeps the exact original
    # single-process sequential rollout path (zero behavior change at the default -
    # see the training loop below for how the two paths diverge). N>1 switches
    # episode COLLECTION to N worker processes (see pppo_worker.py) each with their
    # own stable_retro env + persistent INFER-only policy server - measured on
    # Gateway's real hardware (see gateway-vulkan-rl-pppo-2026-11-30 memory):
    # N=8 gives ~6.4x the single-process steps/sec, GPU/memory headroom confirmed
    # ample at that worker count.
    n_workers = 1
    for _a in sys.argv[1:]:
        if _a.startswith("--workers="):
            n_workers = int(_a.split("=", 1)[1])
    sys.argv = [a for a in sys.argv if not a.startswith("--workers=")]

    # Step 37o (Foxo's idea, 2026-11-17): optional --seed=N, same pattern as
    # --seconds=N above. Keeps the Step 37i randomized-by-default fix (no flag ->
    # OS entropy, genuinely different every process start) while allowing a
    # reproducible debugging run on request (any non-negative int seeds this run's
    # rng deterministically). Matches the equivalent [seed] CLI arg added to
    # sonic_policy_server.cpp/sonic_policy_train.cpp (Step 37o) for the C++ side's
    # own weight-init/shuffle rng - pass the same value to both for a fully
    # reproducible run end-to-end.
    seed_arg = None
    for _a in sys.argv[1:]:
        if _a.startswith("--seed="):
            seed_arg = int(_a.split("=", 1)[1])
    sys.argv = [a for a in sys.argv if not a.startswith("--seed=")]

    n_train = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    n_baseline = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    if seconds_arg is not None:
        max_steps = round(seconds_arg * GENESIS_FPS)
        print(f"--seconds={seconds_arg} -> max_steps={max_steps} "
              f"({seconds_arg}s * {GENESIS_FPS:.4f} fps)")
        # Re-insert the computed value at the normal max_steps slot (index 3) rather
        # than leaving it stripped out - otherwise every arg AFTER max_steps
        # (fresh_init/extend_past_end/start_mode) would silently shift one position
        # left depending on whether --seconds or a plain positional value was used.
        # Caught this the hard way testing it directly, not assumed correct.
        sys.argv.insert(3, str(max_steps))
    elif len(sys.argv) > 3:
        max_steps = int(sys.argv[3])
    else:
        max_steps = 1000
        print("WARNING: no max_steps or --seconds given - defaulting to max_steps=1000 "
              f"({1000/GENESIS_FPS:.1f} real seconds). For a save-state-start method "
              "(2b/2c) this is real episode time, not time since the save-state's own "
              "in-game clock (which does NOT start at 0:00) - a short budget can cut "
              "every non-death episode off mid-fight with no visible signal at all. "
              "Consider --seconds=N (e.g. --seconds=180 for a 3-minute budget) instead "
              "of guessing a raw frame count.")
    fresh_init = bool(int(sys.argv[4])) if len(sys.argv) > 4 else False
    # Step 22, method 2a (full-level-replay-to-boss): extend_past_end=1 makes the
    # "end"-kind box (x>=12210, the original cutscene trigger) a milestone instead of
    # a terminator, so the episode continues through the merged AIZ1-continuation
    # boxes toward the boss trigger instead of stopping at the original Act1 finish.
    # Default 0 preserves the exact original behavior (every existing non-boss run,
    # and all BC-pretraining tooling, is unaffected).
    extend_past_end = bool(int(sys.argv[5])) if len(sys.argv) > 5 else False
    # Step 28: start_mode selects the three-way comparison's method - "default" (2a,
    # real ROM, normal Act1 start), "boss" (2b, decomp ROM, AngelIslandZone.Act1Boss
    # save-state), "mid" (2c, decomp ROM, AngelIslandZone.Act1Midpoint save-state).
    start_mode = sys.argv[6] if len(sys.argv) > 6 else "default"
    if start_mode not in START_MODES:
        raise ValueError(f"start_mode must be one of {list(START_MODES)}, got {start_mode!r}")
    mode_cfg = START_MODES[start_mode]
    if start_mode != "default":
        extend_past_end = True  # 2b/2c always need this - they start past the old end-trigger entirely

    boxes = parse_coords_file(COORDS_FILE)
    tracker = CheckpointTracker(boxes, extend_past_end=extend_past_end)
    print(f"Loaded {len(boxes)} checkpoint boxes "
          f"({tracker.n_checkpoints} checkpoint, {tracker.n_enemy} enemy, "
          f"{sum(1 for b in boxes if b.kind=='hazard')} hazard, 1 end-trigger) "
          f"extend_past_end={extend_past_end} start_mode={start_mode}")
    # Step 28: 2b/2c start already past the old pre-warp cutscene-trigger box, which
    # will never re-fire naturally in that episode's (small, post-warp) x range - see
    # CheckpointTracker.reset()'s own pre_visited docstring for why pre-seeding just
    # this one index is sufficient to unlock the rest of the [requires: Survived
    # cutscene] chain, including the boss trigger itself.
    pre_visited = {tracker.end_idx} if start_mode != "default" else None

    # Fixed reference batch for the standing health check (Step 15) AND the BC-anchor
    # loss (Step 16) - loaded once, independent of whatever this run's policy does.
    # Deferred import - see the top-of-file note on why this can't be a module-level
    # Re-enabled (2026-11-19): anchor data is plain single-frame (IH,IW), matching
    # run_episode()'s own real rollout shape (PPO-promotion 2026-12-01: confirmed
    # directly - ingest_demo.py/bc_pretrain.py never actually gained frame-stacking
    # support, same abandoned-upgrade thread as policy_net.py's N_STACK). The old
    # disable comment's second justification (BC-based regularization harmful)
    # conflated BC-PRETRAINING (a
    # separate technique - warm-starting RL from supervised-pretrained weights) with
    # this BC-ANCHOR LOSS (a per-step regularization term mixed into every RL batch) -
    # the anchor loss itself was never actually shown harmful; the only real reason
    # it was disabled was the shape mismatch, now fixed. A full bisection traced the
    # entire post-Step-33 training collapse to this disabled anchor specifically.
    from bc_pretrain import build_combined_batch
    health_frames, health_actions, _ = build_combined_batch(HEALTH_CHECK_DEMOS)
    health_majority_baseline = np.maximum(health_actions.mean(axis=0), 1 - health_actions.mean(axis=0)).mean()
    print(f"Health-check reference batch: {health_frames.shape[0]} real demo frames, "
          f"majority-class baseline accuracy={health_majority_baseline:.4f}")

    # Step 37i (Foxo's catch, 2026-11-17): was np.random.default_rng(123), a fixed
    # seed with no explanatory comment (unlike everything else in this file) -
    # looks like a leftover from early debugging, never revisited. Combined with the
    # Genesis emulator being fully deterministic from a fixed save-state, a fixed
    # seed means every restart (including every watchdog auto-restart tonight)
    # replays the EXACT SAME weight-init and action-sampling sequence - confirmed by
    # Foxo watching live: "every rerun after stag-reset... Sonic always ends in
    # roughly the same spot." That made the overnight watchdog's auto-restart nearly
    # pointless - a run that collapses via an unlucky random sequence just hits the
    # identical sequence again on "restart", not a genuinely new attempt. No seed
    # argument -> OS entropy, genuinely different every process start. --seed=N
    # (Step 37o) overrides this for a reproducible debugging run on request.
    rng = np.random.default_rng(seed_arg)

    if fresh_init and os.path.exists(WEIGHTS_FILE):
        os.remove(WEIGHTS_FILE)  # explicit opt-in: start this run from scratch
    if os.path.exists(WEIGHTS_FILE):
        print(f"Warm-starting from existing weights file: {WEIGHTS_FILE} "
              f"(e.g. a BC-pretrained checkpoint, or a previous run's progress, "
              f"deliberately left in place)")
    else:
        print(f"No existing weights file at {WEIGHTS_FILE} - starting from fresh "
              f"random init (sonic_policy_server will create+init it on startup)")

    # Step 14: one persistent server process for the whole run, used for the TRAIN call
    # every episode (see the comment above SERVER_BIN for why rollout stays on numpy
    # CPU). It loads WEIGHTS_FILE once at startup (or random-inits if absent) and keeps
    # those tensors resident/updated in-process across TRAIN calls, saving to disk after
    # each one - so `policy` below still needs its own policy.load(WEIGHTS_FILE) per
    # episode to pick up what the server just wrote, same as the old design.
    server = PolicyServerClient(SERVER_BIN, WEIGHTS_FILE, IW, IH, N_BUTTONS)
    policy = PolicyNet(N_BUTTONS)

    # PPPO Phase 2 integration (2026-11-30): when n_workers>1, `server` above becomes
    # TRAIN-only (the coordinator never issues INFER itself) - N separate worker
    # processes each own their own stable_retro env (hard one-emulator-per-process
    # constraint, confirmed in retro_env.py) plus their own INFER-only
    # PolicyServerClient, loaded from the same WEIGHTS_FILE. See pppo_worker.py for
    # the shared worker body (also used by pppo_phase2_test.py's isolated
    # verification harness) and the gateway-vulkan-rl-pppo-2026-11-30 memory for the
    # measured throughput (N=8: ~6.4x single-process steps/sec on Gateway's 4-core/
    # 8-thread hardware, ample GPU/memory headroom at that count).
    worker_procs = None
    if n_workers > 1:
        import multiprocessing as mp
        from pppo_worker import ppo_worker_main
        task_qs = [mp.Queue() for _ in range(n_workers)]
        result_q = mp.Queue()
        worker_procs = [
            mp.Process(target=ppo_worker_main,
                       args=(i, WEIGHTS_FILE, task_qs[i], result_q,
                             mode_cfg["game"], mode_cfg.get("state"), boxes,
                             extend_past_end, pre_visited))
            for i in range(n_workers)
        ]
        for p in worker_procs:
            p.start()
        print(f"[PPPO] spawned {n_workers} worker processes: PIDs {[p.pid for p in worker_procs]}")
        # Batches are dispatched strictly ONE GROUP AT A TIME, never overlapping with
        # a RELOAD broadcast - mixing an in-flight RUN_EPISODE with a RELOAD wait
        # would race (result_q could hand back an EPISODE where a RELOADED ack was
        # expected, or vice versa). Widen the group size to cover every worker when
        # n_workers > N_EPISODES_PER_UPDATE, so a larger --workers=N actually keeps
        # every worker busy each group instead of idling the extra ones.
        _group_cap = max(N_EPISODES_PER_UPDATE, n_workers)

        def _dispatch_new_group(start_ep_i):
            target = min(_group_cap, n_train - start_ep_i)
            n_dispatch = min(n_workers, target)
            for i in range(n_dispatch):
                task_qs[i].put(("RUN_EPISODE", int(rng.integers(0, 2**31 - 1)), max_steps))
            return target, n_dispatch

        _group_target, _group_dispatched = _dispatch_new_group(0)

    # Real bug caught via smoke test (2026-11-30): this used to run BEFORE the
    # worker-spawn block above. `multiprocessing.Process` forks on Linux, which
    # copies the WHOLE parent process's memory - including stable_retro's internal
    # emulator-core state - into every child. Creating the coordinator's own env
    # before forking meant every worker inherited a process that "already has an
    # emulator" from the fork's perspective (it never called retro.make() itself,
    # but fork() copied that state in anyway), so each worker's OWN retro.make()
    # call inside pppo_worker.py failed immediately with "Cannot create multiple
    # emulator instances per process" - confirmed directly: all 4 workers zombied
    # within seconds, each with that exact traceback waiting in the log. Moving env
    # creation to AFTER the fork (here) fixes it: workers are already forked by this
    # point, so the coordinator creating its own env now cannot retroactively poison
    # children that already exist, and does not matter to them.
    if start_mode == "default":
        env = retro.make(game=mode_cfg["game"], render_mode=None)
    else:
        # decomp ROM + a specific save-state, needs the ALL integrations search path
        # (same as used to independently verify these save-states load correctly).
        env = retro.make(game=mode_cfg["game"], state=mode_cfg["state"],
                          inttype=retro.data.Integrations.ALL, render_mode=None)

    try:
        run_id = time.strftime("%Y%m%d_%H%M%S")
        log_dir = os.path.join(ACTION_LOG_ROOT, run_id)
        write_run_metadata(log_dir, {"n_train": n_train, "n_baseline": n_baseline, "max_steps": max_steps})
        print(f"Action-sequence logs for this run -> {log_dir}/ "
              f"(one .npy per episode, replayable later via replay_episode.py)")

        print(f"\n=== Training: {n_train} episodes, max_steps={max_steps}, gamma={GAMMA}, lr={LR} "
              f"(warming up over first {RL_LR_WARMUP_EPISODES} episodes) ===")
        print(f"[mem] VmRSS at training start: {vmrss_mb():.1f} MiB")
        train_stats = []
        _collapse_history = deque(maxlen=COLLAPSE_DETECT_WINDOW)
        t0 = time.time()
        # PPO-upgrade Phase 2 (2026-11-22): episodes still roll out and get their own
        # per-episode print line EVERY episode, same as before - only the TRAIN call
        # itself is now deferred until N_EPISODES_PER_UPDATE episodes have accumulated
        # (or the run ends with a partial group left over). `episode_group` holds the
        # full ep dicts (frames/actions/rewards/etc.) only until that group's
        # train_on_batch() call consumes them - same "heavy arrays freed once consumed"
        # lifetime discipline as before, just scoped to a group instead of one episode.
        episode_group = []
        epoch_losses = None  # most recent batch's losses - printed per-episode once available
        for ep_i in range(n_train):
            if n_workers > 1:
                # PPPO: pull the next COMPLETED episode, whichever worker finished
                # first - episodes are independent, so completion order (not
                # dispatch order) is fine; collapse-detection/bucket-stats below only
                # care about the logical sequence of training episodes, not which
                # physical worker produced which. Only re-assign that worker another
                # episode if the CURRENT group still needs more dispatched - never
                # dispatch into the NEXT group early, since that would race with the
                # RELOAD broadcast below (a RUN_EPISODE in flight during RELOAD could
                # hand back an EPISODE where a RELOADED ack was expected).
                wid, _kind, ep = result_q.get()
                if _group_dispatched < _group_target:
                    task_qs[wid].put(("RUN_EPISODE", int(rng.integers(0, 2**31 - 1)), max_steps))
                    _group_dispatched += 1
            else:
                policy.load(WEIGHTS_FILE)  # pick up whatever the last TRAIN call wrote - unchanged
                # across every episode within the SAME group (no TRAIN call has happened yet),
                # which is exactly the correct on-policy semantics for a multi-episode batch.
                _render_this_ep = RENDER_HUMAN and (ep_i % RENDER_EVERY == 0)
                env.render_mode = "human" if _render_this_ep else None
                ep = run_episode(env, tracker, policy=policy, rng=rng, max_steps=max_steps, pre_visited=pre_visited,
                                  render_fps=RENDER_FPS if _render_this_ep else None)
            _warmed_lr = _warmup_lr(ep_i, LR)
            light = {
                "total_reward": ep["total_reward"],
                "n_checkpoints": ep["n_checkpoints"],
                "length": ep["length"],
                "outcome": ep["outcome"],
                "ring_reward_total": ep["ring_reward_total"],
                "score_reward_total": ep["score_reward_total"],
                "end_x": ep["end_x"],
            }
            train_stats.append(light)
            save_action_log(ep["actions"], log_dir, f"train_ep{ep_i+1:03d}_outcome-{light['outcome']}")

            episode_group.append(ep)
            is_last_episode = (ep_i == n_train - 1)
            _this_group_size = _group_target if n_workers > 1 else N_EPISODES_PER_UPDATE
            if len(episode_group) == _this_group_size or is_last_episode:
                group_start = ep_i + 1 - len(episode_group) + 1
                # PPPO: the per-episode policy.load() above is skipped entirely in the
                # parallel path (policy's own weights are never used for action
                # selection when a server client is active - confirmed by reading
                # run_episode()'s own branch structure - only for train_on_batch()'s
                # print-only anchor/episode-contribution diagnostic below), so load
                # once here, right before that diagnostic actually reads it. Harmless,
                # redundant extra load in the n_workers==1 path (already loaded this
                # same episode, moments ago) - not worth special-casing away.
                policy.load(WEIGHTS_FILE)
                # CRITIC_WARMUP_EPISODES (see that constant's own comment): if ANY part
                # of this batch's episodes falls within the warmup window, treat the
                # whole batch as still warming up - conservative/safe direction (errs
                # toward protecting the policy a little longer, not less).
                _zero_actor_grad = group_start <= CRITIC_WARMUP_EPISODES
                epoch_losses = train_on_batch(episode_group, server, policy, health_frames, health_actions,
                                               rng, lr=_warmed_lr, zero_actor_grad=_zero_actor_grad)
                _warmup_note = " [CRITIC WARMUP - actor advantage zeroed this batch]" if _zero_actor_grad else ""
                print(f"  [batch update] episodes {group_start}-{ep_i + 1} ({len(episode_group)} episodes, "
                      f"{sum(e['length'] for e in episode_group)} total steps): pg_loss={epoch_losses.mean():+.4f}{_warmup_note}")
                episode_group = []  # frees every accumulated ep's heavy frames/actions arrays here
                ctypes.CDLL("libc.so.6").malloc_trim(0)  # see pppo_worker.py's own
                # comment on this same call - the coordinator showed the same kind
                # of PSS growth as workers (up to ~1.9GB at one sampled point),
                # right here is where the group's large arrays just got freed.
                if n_workers > 1:
                    # Broadcast the just-saved weights to every worker's own
                    # inference-only server (Phase 1's 'R' opcode) - no restart, no
                    # Vulkan re-init. Safe to do now and only now: by construction
                    # _group_dispatched has just reached _group_target, so every
                    # RUN_EPISODE task dispatched for this group has already been
                    # received above - no in-flight episode can race with this.
                    # Blocks until every worker has acked, so the NEXT episode any
                    # worker runs is guaranteed to see this update.
                    for i in range(n_workers):
                        task_qs[i].put(("RELOAD",))
                    for _ in range(n_workers):
                        _wid2, _kind2, _ = result_q.get()
                        assert _kind2 == "RELOADED", f"expected RELOADED, got {_kind2}"
                    if not is_last_episode:
                        _group_target, _group_dispatched = _dispatch_new_group(ep_i + 1)

            # Step 17: every episode now, not every 10 - a real thrashing incident's
            # own self-reported VmRSS stayed flat/healthy right up to the stalled
            # line, because the spike happened in the gap AFTER a 10-episode-interval
            # print, not within one. Printing every episode plus system-wide
            # MemAvailable (not just this process's own VmRSS) catches a recurrence
            # (this one or a different one) immediately instead of after the fact.
            mem_note = f" [mem] VmRSS={vmrss_mb():.1f} MiB sys_avail={sys_mem_available_mb():.0f} MiB"
            lr_note = f" lr={_warmed_lr:.5f}" if ep_i < RL_LR_WARMUP_EPISODES else ""
            # PPO-upgrade Phase 2: pg_loss is now the most recently CLOSED batch's loss,
            # not necessarily from training on THIS specific episode's own rows (it won't
            # be, for any episode that isn't the group's last) - labeled accordingly so
            # this isn't misread as a per-episode loss the way it used to be.
            pg_loss_note = f"last_batch_pg_loss={epoch_losses.mean():+.4f}" if epoch_losses is not None else "last_batch_pg_loss=(pending first batch)"
            print(f"[train {ep_i+1:3d}/{n_train}] reward={light['total_reward']:+.1f} "
                  f"checkpoints={light['n_checkpoints']:2d}/{tracker.n_checkpoints+tracker.n_enemy+1} "
                  f"len={light['length']:4d} outcome={light['outcome']} end_x={light['end_x']:5d} "
                  f"ring_r={light['ring_reward_total']:+.3f} score_r={light['score_reward_total']:+.3f} "
                  f"{pg_loss_note}{lr_note}{mem_note}")

            # Collapse detection: see COLLAPSE_DETECT_WINDOW's own comment above.
            # 2026-11-30 (Foxo's catch, confirmed against a real false positive in
            # Run 3): the (n_checkpoints, outcome, length) tuple alone can't tell
            # "the rollout has gone genuinely input-invariant" (a real collapse) apart
            # from "the policy has simply converged on a reliable strategy for its
            # current region of the level" (ordinary, healthy behavior) - `length` is
            # ALWAYS 7191 for any normal `timeout` episode (that's just the fixed step
            # cap, not evidence of determinism), so this reduces to "6 timeout episodes
            # in a row reached the same checkpoint count," which a plateaued-but-
            # healthy policy will do routinely. Confirmed directly: this fired at Run
            # 3's episode 259 on 6 ordinary (4, 'timeout', 7191) episodes, and the
            # health check closest to that point (episode 240) showed EVERY button's
            # std (0.067-0.296) comfortably above POLICY_HEALTH_STD_FLOOR=0.02 - the
            # policy was demonstrably still reading the image, not collapsed. This
            # isn't a harmless false-fire either: this same noise-injection band-aid
            # made things WORSE every time it fired during the original Fullrun1
            # collapse investigation (see gateway-vulkan-rl-fullrun1-collapse-2026-11-23
            # memory) - injecting noise into a healthy, merely-plateaued policy is an
            # actively damaging intervention it didn't need.
            #
            # Fix: before actually injecting noise, re-verify genuine collapse with an
            # ON-DEMAND call to the SAME real-demo-frame check_policy_health() the
            # periodic health check above already trusts - require every button's std
            # to be near-zero against genuinely diverse real images (true input-
            # invariance), not just "this episode's own coarse summary stats repeated."
            # Deliberately NOT reusing the periodic check's last cached result - that
            # could be up to POLICY_HEALTH_CHECK_EVERY=20 episodes stale relative to
            # the exact moment this heuristic fires; an on-demand call costs the same
            # as the existing periodic one (same function, same chunked frame batch)
            # and is one unconditional call, not a loop, so it doesn't change this
            # block's per-episode cost in the (99%-common) non-triggering case at all.
            _collapse_history.append((light["n_checkpoints"], light["outcome"], light["length"]))
            if len(_collapse_history) == COLLAPSE_DETECT_WINDOW and len(set(_collapse_history)) == 1:
                if health_frames is not None:
                    _, _cd_std, _ = check_policy_health(policy, health_frames, health_actions)
                    _is_real_collapse = bool(np.all(_cd_std < POLICY_HEALTH_STD_FLOOR))
                else:
                    # No real-demo-frame reference pool available in this config (see
                    # check_policy_health()'s own Step 33 note) - can't verify, so fall
                    # back to the old unconditional behavior rather than silently never
                    # firing at all.
                    _is_real_collapse = True
                if _is_real_collapse:
                    print(f"  [collapse-detect] last {COLLAPSE_DETECT_WINDOW} episodes all identical "
                          f"({_collapse_history[-1]}) AND check_policy_health() confirmed genuine "
                          f"input-invariance (every button's std < {POLICY_HEALTH_STD_FLOOR}) - "
                          f"rollout has truly gone deterministic, injecting noise "
                          f"(scale={COLLAPSE_NOISE_SCALE}) as a band-aid and clearing the detection window")
                    server.inject_noise(COLLAPSE_NOISE_SCALE)
                else:
                    print(f"  [collapse-detect] last {COLLAPSE_DETECT_WINDOW} episodes all identical "
                          f"({_collapse_history[-1]}) BUT check_policy_health() found the policy still "
                          f"responsive to real image content (std={np.round(_cd_std, 3).tolist()}, "
                          f"floor={POLICY_HEALTH_STD_FLOOR}) - treating as ordinary convergence, NOT a "
                          f"collapse, skipping noise injection")
                _collapse_history.clear()
            if (ep_i + 1) % BOSS_DEFEAT_RATE_BUCKET == 0:
                bucket = train_stats[-BOSS_DEFEAT_RATE_BUCKET:]
                defeat_rate = np.mean([s["outcome"] == "boss_defeated" for s in bucket])
                bucket_rewards = [s["total_reward"] for s in bucket]
                bucket_cps = [s["n_checkpoints"] for s in bucket]
                print(f"  [defeat-rate bucket] episodes {ep_i + 2 - BOSS_DEFEAT_RATE_BUCKET}-{ep_i + 1}: "
                      f"boss_defeat_rate={defeat_rate:.3f} ({int(defeat_rate * BOSS_DEFEAT_RATE_BUCKET)}/{BOSS_DEFEAT_RATE_BUCKET}) "
                      f"mean_reward={np.mean(bucket_rewards):+.2f} mean_checkpoints={np.mean(bucket_cps):.2f}")
                # Periodic NaN/Inf check on the live weights file - checked repeatedly
                # during a long run, not just assumed clean until the very end.
                try:
                    w = np.fromfile(WEIGHTS_FILE, dtype=np.float32)
                    bad = bool(np.isnan(w).any() or np.isinf(w).any())
                    print(f"  [weights check] {WEIGHTS_FILE}: any_nan_or_inf={bad} "
                          f"({'*** CORRUPTED - STOP AND INVESTIGATE ***' if bad else 'clean'})")
                except OSError as e:
                    print(f"  [weights check] could not read {WEIGHTS_FILE}: {e}")
            if (ep_i + 1) % SNAPSHOT_EVERY == 0:
                # Housekeeping (Muse's review, 2026-12-01, H6): snapshot AFTER this
                # episode's (possible) TRAIN call, so the file holds the post-update
                # weights. Same directory as WEIGHTS_FILE, so it survives even if the
                # live file is overwritten next episode. Old snapshots are kept (~1.1MB
                # each for this net); prune by hand if disk gets tight.
                snap = f"{WEIGHTS_FILE}.ep{ep_i + 1}"
                shutil.copyfile(WEIGHTS_FILE, snap)
                print(f"  [snapshot] weights saved to {snap}")
            if (ep_i + 1) % POLICY_HEALTH_CHECK_EVERY == 0 and health_frames is not None:
                # Step 15: standing entropy-collapse check - see its comment above
                # POLICY_HEALTH_CHECK_EVERY for why this exists. Uses the JUST-UPDATED
                # policy (reloaded next iteration) against THIS episode's own real
                # frames - cheap, no extra env steps.
                # Step 33: skipped entirely when health_frames is None (frame-stacked
                # architecture, see the setup comment above) - no shape-compatible
                # reference batch exists for this check right now.
                # 2026-11-23: pass health_frames RAW (uint8) now - check_policy_health()
                # chunks the float32 upcast internally instead of this call site
                # materializing a ~6GB+ copy of the whole pool at once (see that
                # function's own 2026-11-23 comment for the measured numbers).
                # Housekeeping (Muse's review, 2026-12-01, H8): reload first - without
                # this, a health-check episode that ALSO closes a batch (train_on_batch
                # just ran) evaluates the PRE-update policy, one update stale, and could
                # miss a single-episode blowup on the exact episode it happens. Same
                # call main()'s own per-episode policy.load(WEIGHTS_FILE) already makes.
                policy.load(WEIGHTS_FILE)
                mean_p, std_p, acc = check_policy_health(policy, health_frames, health_actions)
                print(f"  [health ep{ep_i+1}] (checked against {health_frames.shape[0]} FIXED real "
                      f"demo frames, not self-play) per-button mean={np.round(mean_p, 3).tolist()} "
                      f"std={np.round(std_p, 3).tolist()} overall_accuracy={acc:.4f} "
                      f"(majority_baseline={health_majority_baseline:.4f}) (buttons={LEARNABLE_BUTTONS})")
                # 2026-11-23 (Foxo's idea): companion check using LITERAL RANDOM NOISE
                # frames instead of real demo frames - disabled as of the PPPO port
                # (2026-11-30). check_policy_noise_invariance() was tested directly
                # during the BC-pretrain saturation investigation and gives a FALSE
                # POSITIVE: every checkpoint tried, including ones never touched by
                # that run, showed "100% collapsed" under pure noise, because wildly-
                # OOD input saturates any trained conv net regardless of training
                # quality (see gateway-vulkan-rl-bc-pretrain-saturation-fix-2026-11-26
                # memory). Not wired into the actual collapse GATE below (`collapse`/
                # `degraded` only use the real-demo-frame check_policy_health() result)
                # - this was only ever a printed diagnostic - but left enabled it would
                # print misleading "collapsed" warnings throughout every PPPO run.
                # Needs reworking to a shuffled-pixel diagnostic (see that memory) before
                # being trusted again; not done here, out of scope for this port.
                collapse = np.all(std_p < POLICY_HEALTH_STD_FLOOR)
                degraded = acc < POLICY_HEALTH_ACCURACY_FLOOR
                if collapse or degraded:
                    reasons = []
                    if collapse:
                        reasons.append(f"EVERY button's probability std on the real demo "
                                       f"frames is below {POLICY_HEALTH_STD_FLOOR} (ignoring the image)")
                    if degraded:
                        reasons.append(f"overall accuracy {acc:.4f} is below the "
                                        f"{POLICY_HEALTH_ACCURACY_FLOOR} floor (majority-class "
                                        f"baseline alone gets {health_majority_baseline:.4f})")
                    print(f"  *** WARNING: POSSIBLE POLICY DEGRADATION at episode {ep_i+1} - "
                          f"{'; '.join(reasons)}. See AGENTS.md 'Step 15'. Consider stopping "
                          f"and inspecting before continuing. ***", file=sys.stderr)
                    if HALT_ON_HEALTH_FAILURE:
                        # Housekeeping (Muse's review, 2026-12-01, H6): stop here instead
                        # of training on for hundreds more episodes over a degraded
                        # policy. The latest SNAPSHOT_EVERY checkpoint (below) holds the
                        # last known-good weights to resume from.
                        print(f"  *** HALTING: health check failed at episode {ep_i+1} "
                              f"(HALT_ON_HEALTH_FAILURE=True). ***", file=sys.stderr)
                        sys.stderr.flush()
                        sys.exit(1)
                sys.stderr.flush()
            sys.stdout.flush()
            del ep
        train_dt = time.time() - t0
        print(f"Training phase took {train_dt:.1f}s for {n_train} episodes")
        print(f"[mem] VmRSS after training phase: {vmrss_mb():.1f} MiB")

        print(f"\n=== Baseline: {n_baseline} random-policy episodes (no learning, no net) ===")
        baseline_stats = []
        for ep_i in range(n_baseline):
            ep = run_episode(env, tracker, policy=None, rng=rng, max_steps=max_steps, pre_visited=pre_visited)
            light = {
                "total_reward": ep["total_reward"],
                "n_checkpoints": ep["n_checkpoints"],
                "length": ep["length"],
                "outcome": ep["outcome"],
            }
            baseline_stats.append(light)
            save_action_log(ep["actions"], log_dir, f"baseline_ep{ep_i+1:03d}_outcome-{light['outcome']}")
            mem_note = f" [mem] VmRSS={vmrss_mb():.1f} MiB sys_avail={sys_mem_available_mb():.0f} MiB"
            print(f"[baseline {ep_i+1:3d}/{n_baseline}] reward={light['total_reward']:+.1f} "
                  f"checkpoints={light['n_checkpoints']:2d} len={light['length']:4d} outcome={light['outcome']}{mem_note}")
            del ep

        print(f"[mem] VmRSS after baseline phase: {vmrss_mb():.1f} MiB")
        env.close()

        import resource
        peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        print(f"[mem] Peak VmRSS for this process (getrusage ru_maxrss), whole run: {peak_rss_mb:.1f} MiB")

        # ---- summary ----
        def summarize(stats, label):
            if not stats:
                print(f"{label}: (no episodes)")
                return
            rewards = [s["total_reward"] for s in stats]
            cps = [s["n_checkpoints"] for s in stats]
            print(f"{label}: mean_reward={np.mean(rewards):+.2f} (std={np.std(rewards):.2f}) "
                  f"mean_checkpoints={np.mean(cps):.2f} max_checkpoints={np.max(cps)}")

        print("\n=== SUMMARY ===")
        half = n_train // 2
        if half > 0:
            summarize(train_stats[:half], f"Training episodes 1-{half} (early)")
            summarize(train_stats[half:], f"Training episodes {half+1}-{n_train} (late)")
        summarize(train_stats, "All training episodes")
        summarize(baseline_stats, "Random-policy baseline")

        def defeat_rate(stats):
            return float(np.mean([s["outcome"] == "boss_defeated" for s in stats])) if stats else float("nan")

        print("\n=== BOSS-DEFEAT RATE BY BUCKET (Step 29, Foxo's explicit ask: see over time, not just final) ===")
        n_buckets = max(1, n_train // BOSS_DEFEAT_RATE_BUCKET)
        for b in range(n_buckets):
            lo, hi = b * BOSS_DEFEAT_RATE_BUCKET, min(n_train, (b + 1) * BOSS_DEFEAT_RATE_BUCKET)
            bucket = train_stats[lo:hi]
            print(f"  episodes {lo+1}-{hi}: boss_defeat_rate={defeat_rate(bucket):.3f} "
                  f"({sum(s['outcome']=='boss_defeated' for s in bucket)}/{len(bucket)})")
        remainder = train_stats[n_buckets * BOSS_DEFEAT_RATE_BUCKET:]
        if remainder:
            print(f"  episodes {n_buckets*BOSS_DEFEAT_RATE_BUCKET+1}-{n_train} (partial bucket): "
                  f"boss_defeat_rate={defeat_rate(remainder):.3f} "
                  f"({sum(s['outcome']=='boss_defeated' for s in remainder)}/{len(remainder)})")
        print(f"  OVERALL: train boss_defeat_rate={defeat_rate(train_stats):.3f} "
              f"({sum(s['outcome']=='boss_defeated' for s in train_stats)}/{len(train_stats)}) vs "
              f"RANDOM BASELINE boss_defeat_rate={defeat_rate(baseline_stats):.3f} "
              f"({sum(s['outcome']=='boss_defeated' for s in baseline_stats)}/{len(baseline_stats)})")
    finally:
        # Always flush weights + let the server exit cleanly, even on an exception/
        # KeyboardInterrupt mid-run - this is the ONLY place weights get written now
        # (every TRAIN call inside the server also saves to disk immediately after,
        # same as the old per-episode subprocess always did, so this is a safety net
        # for a clean shutdown, not the only save point).
        print("Shutting down policy server (flushing weights)...")
        server.quit()
        if worker_procs is not None:
            print(f"Stopping {len(worker_procs)} PPPO worker processes...")
            for i in range(n_workers):
                task_qs[i].put(("STOP",))
            for p in worker_procs:
                p.join(timeout=15)
                if p.is_alive():
                    print(f"  WARNING: worker PID {p.pid} did not exit cleanly, killing")
                    p.kill()


if __name__ == "__main__":
    main()
