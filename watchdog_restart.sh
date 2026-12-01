#!/bin/bash
# Step 37g (2026-11-16/17): overnight watchdog. Detects the collapse signature
# confirmed repeatedly tonight - N consecutive episodes with IDENTICAL
# (reward, checkpoints, len, outcome) - and auto-restarts training from a fresh
# random init when it fires, so an unattended overnight run doesn't just sit
# frozen, wasting hours, after an early collapse. Not a fix for the collapse
# itself (still unresolved as of tonight) - just stops one collapse from
# wasting the whole night's compute budget.
set -u
cd ~/gateway-vulkan-rl || exit 1

LABEL="$1"            # e.g. tuf / gateway - used in filenames/log lines only
RENDER_FPS_VAL="$2"   # e.g. 9999.0, or "0" to mean "no rendering"
SECONDS_ARG="$3"       # the --seconds=N value to pass through
WARM_START="${4:-}"    # Step 37j: optional path to a checkpoint to copy in as the
                        # starting weights on EVERY launch (including every
                        # collapse-restart), instead of random-initing. Each restart
                        # is then an independent trial from the SAME known-good start
                        # (with a genuinely different random seed per Step 37i) -
                        # directly tests whether a BC-pretrained prior avoids the
                        # collapse, rather than either staying stuck in a collapsed
                        # state or reverting to blank random noise on every retry.
WATCHDOG_WINDOW=4      # consecutive identical episodes -> treat as collapsed

EVENTLOG="watchdog_events_${LABEL}.log"
echo "$(date '+%F %T'): watchdog starting (render_fps=${RENDER_FPS_VAL} seconds=${SECONDS_ARG})" >> "$EVENTLOG"

VER=1
while true; do
    TS=$(date '+%Y%m%d_%H%M%S')
    LOG="${LABEL}_overnight_run_v${VER}_${TS}.log"
    if [ -n "$WARM_START" ]; then
        cp "$WARM_START" sonic_policy_weights.bin
        echo "$(date '+%F %T'): v${VER} warm-starting from ${WARM_START}" >> "$EVENTLOG"
    else
        rm -f sonic_policy_weights.bin
    fi

    if [ "$RENDER_FPS_VAL" = "0" ]; then
        env FORCE_VULKAN_ONLY=1 venv/bin/python3 -I sonic_rl_train.py 300 10 "--seconds=${SECONDS_ARG}" 1 1 default > "$LOG" 2>&1 &
    else
        env DISPLAY=:0 FORCE_VULKAN_ONLY=1 RENDER_HUMAN=1 RENDER_EVERY=1 RENDER_FPS="$RENDER_FPS_VAL" \
            venv/bin/python3 -I sonic_rl_train.py 300 10 "--seconds=${SECONDS_ARG}" 1 1 default > "$LOG" 2>&1 &
    fi
    TRAIN_PID=$!
    echo "$(date '+%F %T'): launched v${VER}, PID=${TRAIN_PID}, log=${LOG}" >> "$EVENTLOG"

    while kill -0 "$TRAIN_PID" 2>/dev/null; do
        sleep 20
        LAST_SIGS=$(grep -oE 'reward=[+-][0-9.]+ checkpoints=\s*[0-9]+/[0-9]+ len=\s*[0-9]+ outcome=[a-z_]+' "$LOG" 2>/dev/null | tail -n "$WATCHDOG_WINDOW")
        COUNT=$(printf '%s\n' "$LAST_SIGS" | grep -c .)
        UNIQ=$(printf '%s\n' "$LAST_SIGS" | sort -u | grep -c .)
        if [ "$COUNT" -ge "$WATCHDOG_WINDOW" ] && [ "$UNIQ" -eq 1 ]; then
            echo "$(date '+%F %T'): COLLAPSE DETECTED in v${VER} (${WATCHDOG_WINDOW} identical episodes: $(printf '%s' "$LAST_SIGS" | head -1)) - killing and restarting fresh" >> "$EVENTLOG"
            kill -TERM "$TRAIN_PID" 2>/dev/null
            pkill -TERM -f "$(pwd)/sonic_policy_server" 2>/dev/null
            sleep 3
            break
        fi
    done
    wait "$TRAIN_PID" 2>/dev/null
    EXIT_CODE=$?
    echo "$(date '+%F %T'): v${VER} ended (exit=${EXIT_CODE})" >> "$EVENTLOG"
    VER=$((VER + 1))
done
