// Step 14: unified persistent policy server, replacing BOTH the per-episode
// sonic_policy_train subprocess spawn AND policy_net.py's numpy CPU rollout-inference
// path with one long-lived process holding a single Vulkan context + the live weight
// tensors, serving two request types over stdin(requests)/stdout(binary
// responses)/stderr(human log) for the lifetime of one sonic_rl_train.py run.
//
// Why: observed on the live running process - sonic_policy_train was being spawned
// fresh every single episode (subprocess.run per episode in sonic_rl_train.py),
// paying full process-start + Vulkan device re-init + shader (re-)compile every ~17-18s
// cycle (RSS jumping ~500MB->~3GB with disk-wait each time), while rollout inference ran
// on CPU via numpy despite the model (<1.2MB) being trivially cheap to keep resident on
// the already-open Vulkan device. This file fixes both by keeping ONE process alive:
//   - weight tensors (kernel1,kernel2,w_d1,b_d1,w_d2,b_d2) live in ctx_weights, built
//     ONCE at startup, loaded once from disk (or randomly initialized if missing),
//     allocated once on the Vulkan backend - identical loading code to
//     sonic_policy_train.cpp, copied verbatim for loading-behavior equivalence.
//   - INFER graph (forward-only, batch=1) is ALSO built and allocated exactly ONCE at
//     startup (same forward-pass construction as forward_check.cpp, but on the Vulkan
//     backend instead of CPU, so rollout inference actually uses the GPU). Each INFER
//     request just overwrites the fixed input tensor's data and re-runs
//     ggml_backend_sched_graph_compute on the SAME already-allocated graph - no
//     rebuild, no realloc, no shader recompile after the first call.
//   - TRAIN requests build a FRESH compute context + ggml_opt_context_t sized to that
//     call's minibatch_size (since episode length/minibatch_size can vary call to
//     call), reusing the weight tensors from ctx_weights, and are freed at the end of
//     the call. This is a deliberate choice, not an oversight: AdamW's optimizer state
//     (m/v moment buffers) therefore still resets every TRAIN call, exactly matching
//     the old per-process-per-episode design's behavior - needed for a direct
//     same-loss numeric-equivalence check against the old subprocess-per-episode
//     design. Momentum persisting across episodes would be a real, separate behavior
//     change this file deliberately does NOT make.
//   - The Vulkan device, backend_sched, and ctx_weights buffer are never torn down
//     between calls - only the per-TRAIN-call compute context/graph/optimizer is.
//
// Protocol (all integers/floats little-endian, native x86_64 byte order - no explicit
// byteswap needed since the only client is also x86_64 Python via struct '<'):
//   stdin  request:  1 byte opcode, then opcode-specific payload (see below)
//   stdout response: opcode-specific payload only, flushed immediately after writing
//   stderr: human-readable log lines, same content/style as the old trainer's printf
//           output (epoch/minibatch loss, nan-diagnostics, weights-saved notices) -
//           redirect this to the same kind of log file used for the old per-episode
//           trainer stdout, so existing `grep -ci nan` / `tail` workflows keep working.
//
//   'I' INFER  request:  NE_IN (=IW*IH) float32 = one grayscale frame
//               response: N_BUTTONS float32 = per-button sigmoid probabilities, THEN
//                         1 float32 = the critic's value prediction for this same
//                         frame (PPO-upgrade Phase 3, 2026-11-22 - appended, same
//                         append-only philosophy as the weights-file layout), THEN
//                         N_BUTTONS float32 = the RAW (pre-clamp) per-button logits
//                         (PPO-upgrade Phase 4, 2026-11-22 - appended likewise). The
//                         clamped probabilities above stay the exploration-preserving
//                         0.02/0.98-bounded values rollout action-selection already
//                         used; the raw logits are ONLY for reconstructing this step's
//                         old-policy log-prob later via the exact same numerically-
//                         stable softplus formula the TRAIN graph itself uses on the
//                         NEW policy - reusing the clamped probs for that would bias
//                         the PPO ratio specifically in the saturated-probability
//                         regime this project has been bitten by before.
//   'T' TRAIN  request:  int64 T, int64 minibatch_size, int64 nepoch,
//                        float32 lr, float32 weight_decay, float32 entropy_coef
//                        (PPO-upgrade Phase 1, 2026-11-22: re-added here - Step 16's
//                        removal only ever applied to the per-sample coefficients field
//                        below, not to a persistent entropy BONUS term; this graph had
//                        none at all until now, unlike the standalone
//                        sonic_policy_train.cpp BC-pretrain binary which always kept
//                        its own), float32 value_coef (PPO-upgrade Phase 3,
//                        2026-11-22: weight on the critic's value-regression loss term),
//                        float32 clip_eps (PPO-upgrade Phase 4, 2026-11-22: the PPO
//                        clipped-surrogate objective's ratio-clip width, standard ~0.2),
//                        then T*NE_IN float32 frames, T*N_BUTTONS float32 button masks,
//                        T float32 per-sample coefficients (Step 16: no more
//                        entropy_coef - this field now does double duty as the real
//                        REINFORCE advantage for genuine episode rows, or a small
//                        fixed BC-anchor weight for concatenated real-demo rows; the
//                        server doesn't distinguish the two, that's a caller concern),
//                        THEN T float32 per-sample raw discounted returns (PPO-upgrade
//                        Phase 3: the value-regression TARGET - a separate quantity
//                        from the advantage coefficients just above, which are already
//                        baseline-subtracted and standardized; anchor/BC rows send 0.0
//                        here since they have no real return, same as how they already
//                        get a fixed ANCHOR_WEIGHT instead of a real advantage), THEN
//                        T float32 per-sample old-policy negative-log-prob of the
//                        taken action (PPO-upgrade Phase 4: computed by the CALLER from
//                        the raw old logits INFER returned at rollout time, via the
//                        same stable BCE-from-logits formula this graph uses - anchor/
//                        padding rows send an arbitrary finite placeholder, since the
//                        is_rollout mask below zeroes their contribution regardless),
//                        THEN T float32 per-sample is_rollout mask (PPO-upgrade Phase 4:
//                        1.0 for a genuine rollout row (gets the PPO-clipped objective
//                        + entropy + value loss), 0.0 for an anchor/BC row (keeps
//                        today's plain bce_action*coefficient term only, untouched - an
//                        anchor row has no "old policy" to form a ratio against) - a
//                        third row-type distinction layered on top of Phase 3's
//                        t_valid, which still separately distinguishes real rows from
//                        zero-padded filler ones)
//               response: int32 status (0=all finite, 1=non-finite loss seen at least
//                         once this call - matches the old trainer's nan-diag trigger
//                         condition), then nepoch float32 = average pg_loss per epoch
//   'R' RELOAD request:  no payload. Re-reads weights_path from disk into the
//               already-resident tensors - no process restart, no Vulkan/graph
//               re-init (PPPO Phase 1, 2026-12-01). This is what makes "N
//               inference-only worker servers pick up the coordinator's latest
//               TRAIN update between rounds" cheap.
//               response: 1 byte, literal 'K' - the caller's reload() blocks on
//               exactly this byte, so a subsequent INFER is guaranteed to see the
//               new weights.
//   'Q' QUIT   request:  no payload, no response - flush weights to disk and exit(0)
//   EOF on stdin is treated the same as an explicit QUIT (flush + exit 0), so a client
//   that simply closes the pipe still leaves weights in a consistent, saved state.
//
// Usage: ./sonic_policy_server <weights_file> <IW> <IH> <n_buttons>

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-opt.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

static bool read_exact(void * dst, size_t n) {
    size_t got = fread(dst, 1, n, stdin);
    return got == n;
}
static void write_exact(const void * src, size_t n) {
    fwrite(src, 1, n, stdout);
}

int main(int argc, char ** argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: %s <weights_file> <IW> <IH> <n_buttons> [seed]\n", argv[0]);
        return 1;
    }
    std::string weights_path = argv[1];
    int64_t IW = std::atoll(argv[2]);
    int64_t IH = std::atoll(argv[3]);
    int64_t N_BUTTONS = std::atoll(argv[4]);
    // Step 37o (Foxo's idea, 2026-11-17): optional [seed] arg, keeping the Step 37i
    // randomized-by-default fix while still allowing reproducible debugging runs on
    // request. -1 (or omitted) = random (std::random_device, genuinely different
    // every process start - the Step 37i fix stays the default); any non-negative
    // value seeds BOTH the weight-init rng and every TRAIN call's shuffle_rng
    // deterministically from that same value, for exactly reproducing a run.
    int64_t cli_seed = argc > 5 ? std::atoll(argv[5]) : -1;
    auto make_rng = [cli_seed]() -> std::mt19937 {
        if (cli_seed >= 0) return std::mt19937((unsigned int)cli_seed);
        std::random_device rd;
        return std::mt19937(rd());
    };

    // Step 37r: TEMPORARY revert to pre-Step-33c capacity (OC1,OC2 8,16 not 16,32) -
    // see policy_net.py's Step 37r comment for the full experimental rationale.
    // Step 37s: further revert - IC=1 (no frame-stacking), canon-original architecture.
    // See policy_net.py's Step 37s comment for the full rationale.
    // 2026-12-01 (PPO-promotion merge): this file was captured mid-stream during the
    // TUF-side PPO-upgrade work, after a later capacity/stacking revert (Step 37r/37s)
    // had been un-done again on THAT machine ("restored frame-stacking + unified
    // capacity to match Gateway" - except Gateway's own canonical sonic_policy_server.cpp
    // was never actually updated to match, confirmed directly: it still has IC=1,
    // OC1=8, OC2=16 and a weights file sized accordingly, 288,658 params - see
    // sonic_rl_train.py's own SERVER_BIN comment for that exact figure). Restored to
    // Gateway's real, currently-live architecture here - everything else in this file
    // (critic, PPO clip, entropy, persistent TRAIN graph, collapse-noise opcode,
    // randomized seeding) is kept as-is, since none of it depends on these three
    // constants' values.
    const int64_t IC = 1, OC1 = 8, OC2 = 16;
    const int64_t PW1 = IW/2, PH1 = IH/2;
    const int64_t PW2 = PW1/2, PH2 = PH1/2;
    const int64_t NE_IN = IW*IH*IC;
    const int64_t FLAT = PW2*PH2*OC2;
    const int64_t NHIDDEN = 64;

    // ---- one-time backend/device setup, kept alive for the whole process lifetime ----
    ggml_backend_load_all();
    size_t dev_count = ggml_backend_dev_count();
    ggml_backend_dev_t dev_vulkan = nullptr, dev_cpu = nullptr;
    ggml_backend_dev_t dev_cuda = nullptr;
    for (size_t i = 0; i < dev_count; ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        std::string name = ggml_backend_dev_name(dev);
        if (name.find("CUDA") != std::string::npos && !dev_cuda) {
            dev_cuda = dev;
        }
        if (name.find("Vulkan") != std::string::npos) {
            std::string desc = ggml_backend_dev_description(dev);
            if (!dev_vulkan || desc.find("NVIDIA") != std::string::npos || desc.find("Radeon") != std::string::npos) {
                dev_vulkan = dev;
            }
        }
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU && !dev_cpu) dev_cpu = dev;
    }
    // Step 37e (Foxo's ask, 2026-11-16): FORCE_VULKAN_ONLY=1 skips the CUDA
    // override below, so the GPU backend chosen is whichever Vulkan device this
    // loop found instead - for directly comparing training behavior between
    // backends while debugging the night's collapse pattern. Without it, CUDA is
    // still preferred whenever present, same as always.
    bool force_vulkan_only = false;
    if (const char * fv = std::getenv("FORCE_VULKAN_ONLY")) {
        force_vulkan_only = (std::string(fv) == "1");
    }
    if (dev_cuda && !force_vulkan_only) {
        dev_vulkan = dev_cuda;
    }
    if (force_vulkan_only) {
        fprintf(stderr, "FORCE_VULKAN_ONLY=1 - skipping CUDA override, using Vulkan device selected above\n");
    }
    // 2026-11-19 (Foxo's ask): the Vulkan-device loop above prefers an NVIDIA/Radeon
    // description over anything else, so FORCE_VULKAN_ONLY alone still lands on the
    // 3050 via its Vulkan registration (not the Intel iGPU) on TUF - the same
    // dual-registration quirk already documented in AGENTS.md. FORCE_VULKAN_DEVICE_SUBSTR
    // picks a specific Vulkan device by a substring of its description (e.g. "Intel"),
    // overriding both the NVIDIA/Radeon preference above and the CUDA override, so the
    // dGPU can be left free for something else running on it at the same time.
    if (const char * want = std::getenv("FORCE_VULKAN_DEVICE_SUBSTR")) {
        ggml_backend_dev_t matched = nullptr;
        for (size_t i = 0; i < dev_count; ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            std::string name = ggml_backend_dev_name(dev);
            if (name.find("Vulkan") == std::string::npos) continue;
            std::string desc = ggml_backend_dev_description(dev);
            if (desc.find(want) != std::string::npos) { matched = dev; break; }
        }
        if (matched) {
            dev_vulkan = matched;
            fprintf(stderr, "FORCE_VULKAN_DEVICE_SUBSTR=%s - overriding device selection to match\n", want);
        } else {
            fprintf(stderr, "FORCE_VULKAN_DEVICE_SUBSTR=%s - no matching Vulkan device found, selection unchanged\n", want);
        }
    }
    if (dev_vulkan) {
        fprintf(stderr, "Selected GPU backend device: %s (%s)\n", ggml_backend_dev_name(dev_vulkan), ggml_backend_dev_description(dev_vulkan));
    }
    if (!dev_vulkan || !dev_cpu) { fprintf(stderr, "missing device\n"); return 1; }
    ggml_backend_t backend_vulkan = ggml_backend_dev_init(dev_vulkan, nullptr);
    ggml_backend_t backend_cpu    = ggml_backend_dev_init(dev_cpu, nullptr);
    ggml_backend_t backends[2] = { backend_vulkan, backend_cpu };
    // TWO separate scheds, not one shared between INFER and TRAIN - found by a real
    // crash during integration testing: ggml-backend.h's own documentation for
    // ggml_backend_sched_reset() says allocating a *different* graph on a sched
    // "deallocates all tensors that were previously allocated and leaves them with
    // dangling pointers" for whatever graph was allocated on it before. The original
    // one-sched design allocated the INFER graph once at startup, then every TRAIN
    // call's ggml_opt_init()/ggml_opt_alloc() implicitly allocated ITS OWN graph on the
    // SAME sched - silently invalidating the INFER graph's tensors. First INFER call
    // after the first TRAIN call crashed with
    // "ggml-vulkan.cpp:5757: GGML_ASSERT(buffer != nullptr) failed" inside
    // ggml_backend_sched_graph_compute_async - exactly this mechanism. Fix: give INFER
    // and TRAIN their own independent sched, each managing its own graph/allocation
    // bookkeeping; both still point at the same underlying backend_vulkan/backend_cpu
    // physical devices and the same ctx_weights tensors, so there's no duplicated
    // model memory, only duplicated (tiny) scheduler bookkeeping.
    ggml_backend_sched_t sched_infer = ggml_backend_sched_new(backends, nullptr, 2, GGML_DEFAULT_GRAPH_SIZE, false, true);
    ggml_backend_sched_t sched_train = ggml_backend_sched_new(backends, nullptr, 2, GGML_DEFAULT_GRAPH_SIZE, false, true);

    // ---- persistent weight tensors, loaded/initialized ONCE ----
    struct ggml_context * ctx_weights;
    { struct ggml_init_params p = { 16*ggml_tensor_overhead(), nullptr, true }; ctx_weights = ggml_init(p); }
    struct ggml_tensor * kernel1 = ggml_new_tensor_4d(ctx_weights, GGML_TYPE_F32, 3, 3, IC, OC1);
    struct ggml_tensor * kernel2 = ggml_new_tensor_4d(ctx_weights, GGML_TYPE_F32, 3, 3, OC1, OC2);
    struct ggml_tensor * w_d1 = ggml_new_tensor_2d(ctx_weights, GGML_TYPE_F32, FLAT, NHIDDEN);
    struct ggml_tensor * b_d1 = ggml_new_tensor_1d(ctx_weights, GGML_TYPE_F32, NHIDDEN);
    struct ggml_tensor * w_d2 = ggml_new_tensor_2d(ctx_weights, GGML_TYPE_F32, NHIDDEN, N_BUTTONS);
    struct ggml_tensor * b_d2 = ggml_new_tensor_1d(ctx_weights, GGML_TYPE_F32, N_BUTTONS);
    // PPO-upgrade Phase 3 (2026-11-22): value-head (critic) weights, APPENDED after the
    // six original tensors - a strict append, not a reshape of any existing tensor, so
    // every pre-Phase-3 weights file stays loadable (see the load block below for the
    // "load what fits, random-init the rest" fallback this append makes possible).
    struct ggml_tensor * w_v = ggml_new_tensor_2d(ctx_weights, GGML_TYPE_F32, NHIDDEN, 1);
    struct ggml_tensor * b_v = ggml_new_tensor_1d(ctx_weights, GGML_TYPE_F32, 1);
    for (ggml_tensor * t : {kernel1, kernel2, w_d1, b_d1, w_d2, b_d2, w_v, b_v}) ggml_set_param(t);
    // REAL BUG FOUND AND WORKED AROUND (2026-11-22, TUF only): w_v's single output
    // column (N=1) crashes on this machine's CUDA backend specifically - confirmed via
    // direct test, not guessed: "CUDA error: an unsupported value or parameter was
    // passed to the function... in function ggml_cuda_out_prod ... cublasSgemm_v2(...)"
    // during the TRAIN backward pass (w_d2's identical mul_mat with N=N_BUTTONS=10
    // never hit this - it's specifically the N=1 shape). Same bug CLASS as the
    // ggml-rpc supports_op stub already found+fixed in this project (see
    // ggml-rpc-supports-op-bug memory) - the CUDA backend's own op-support detection
    // doesn't catch this shape and crashes instead of falling back to CPU. Confirmed
    // working around it cleanly: FORCE_VULKAN_ONLY=1 (this file's own Step 37e env
    // var) ran 5 real episodes with value_coef=0.5 active, finite loss throughout, no
    // crash - and since TUF's Vulkan device 1 IS the same RTX 3050 CUDA0 would have
    // used, this costs no real performance, it's not a fallback to CPU or the iGPU.
    // REQUIRED going forward on TUF: launch this server with FORCE_VULKAN_ONLY=1 for
    // any Phase-3-or-later weights file (anything with a value head). Gateway's AMD
    // iGPU setup never had a CUDA device to begin with, so it was never exposed to
    // this bug in the first place.

    ggml_backend_buffer_t weights_buf = ggml_backend_alloc_ctx_tensors(ctx_weights, backend_vulkan);
    if (!weights_buf) { fprintf(stderr, "weight buffer alloc failed\n"); return 2; }

    const int64_t TOTAL_PARAMS = ggml_nelements(kernel1)+ggml_nelements(kernel2)+ggml_nelements(w_d1)
                                +ggml_nelements(b_d1)+ggml_nelements(w_d2)+ggml_nelements(b_d2)
                                +ggml_nelements(w_v)+ggml_nelements(b_v);

    auto save_weights = [&]() {
        std::vector<float> host(TOTAL_PARAMS);
        size_t off = 0;
        auto save_t = [&](ggml_tensor * t) {
            int64_t n = ggml_nelements(t);
            ggml_backend_tensor_get(t, host.data()+off, 0, n*sizeof(float));
            off += n;
        };
        save_t(kernel1); save_t(kernel2); save_t(w_d1); save_t(b_d1); save_t(w_d2); save_t(b_d2);
        save_t(w_v); save_t(b_v);
        std::ofstream wf(weights_path, std::ios::binary);
        wf.write(reinterpret_cast<char*>(host.data()), TOTAL_PARAMS*sizeof(float));
        fprintf(stderr, "Weights saved to %s\n", weights_path.c_str());
        fflush(stderr);
    };

    // PPPO Phase 1 (2026-12-01, gap 2 from Muse's review - docstrings on the Python
    // side already claimed this opcode existed; it didn't): re-read weights_path from
    // disk into the already-resident tensors, no process restart, no Vulkan/graph
    // re-init - this is what makes "N inference-only worker servers pick up the
    // coordinator's latest TRAIN update between rounds" cheap. Unlike the startup
    // load block above, this does NOT fall back to fan-in random-init on a short
    // read - a reload is always loading a file THIS server (or an equivalent one)
    // already wrote via save_weights(), in the exact same TOTAL_PARAMS-length,
    // 8-tensor-order layout, so a short/missing file here is a real error, not an
    // expected "older pre-critic file" case.
    auto reload_weights = [&]() -> bool {
        std::ifstream wf(weights_path, std::ios::binary);
        if (!wf) {
            fprintf(stderr, "RELOAD: could not open %s\n", weights_path.c_str());
            return false;
        }
        std::vector<float> host(TOTAL_PARAMS);
        wf.read(reinterpret_cast<char*>(host.data()), TOTAL_PARAMS*sizeof(float));
        if (!wf) {
            fprintf(stderr, "RELOAD: %s is shorter than expected (%lld params) - not reloading\n",
                    weights_path.c_str(), (long long)TOTAL_PARAMS);
            return false;
        }
        size_t off = 0;
        auto load_t = [&](ggml_tensor * t) {
            int64_t n = ggml_nelements(t);
            ggml_backend_tensor_set(t, host.data()+off, 0, n*sizeof(float));
            off += n;
        };
        load_t(kernel1); load_t(kernel2); load_t(w_d1); load_t(b_d1); load_t(w_d2); load_t(b_d2);
        load_t(w_v); load_t(b_v);
        fprintf(stderr, "RELOAD: re-read %lld params from %s\n", (long long)TOTAL_PARAMS, weights_path.c_str());
        fflush(stderr);
        return true;
    };

    {
        // PPO-upgrade Phase 3 (2026-11-22): was all-or-nothing (load all 6 tensors, or
        // random-init all 6) - a pre-Phase-3 weights file is now SHORTER than
        // TOTAL_PARAMS (missing w_v/b_v), and treating that as "too short, re-init
        // EVERYTHING randomly" would silently throw away a real trained backbone every
        // time this phase first loads an older file. Fixed by reading however many
        // FULL tensors (in order: kernel1,kernel2,w_d1,b_d1,w_d2,b_d2,w_v,b_v) the file
        // actually contains, loading those, and random/zero-initializing only
        // whichever tensors come after that point - matches policy_net.py's own
        // load()'s identical fallback, for the identical reason.
        std::mt19937 rng = make_rng();
        auto init_tensor_fanin = [&](ggml_tensor * t, int64_t fan_in) {
            int64_t n = ggml_nelements(t);
            std::vector<float> host(n);
            float scale = sqrtf(2.0f / (float)fan_in);
            std::normal_distribution<float> nd(0.0f, scale);
            for (int64_t i = 0; i < n; ++i) host[i] = nd(rng);
            ggml_backend_tensor_set(t, host.data(), 0, n*sizeof(float));
        };
        auto init_zero = [&](ggml_tensor * t) {
            int64_t n = ggml_nelements(t);
            std::vector<float> host(n, 0.0f);
            ggml_backend_tensor_set(t, host.data(), 0, n*sizeof(float));
        };

        int64_t file_floats = 0;
        std::vector<float> host;
        {
            std::ifstream wf(weights_path, std::ios::binary | std::ios::ate);
            if (wf) {
                int64_t file_bytes = (int64_t)wf.tellg();
                file_floats = file_bytes / (int64_t)sizeof(float);
                wf.seekg(0);
                host.resize(file_floats);
                wf.read(reinterpret_cast<char*>(host.data()), file_floats*sizeof(float));
            }
        }

        size_t off = 0;
        auto load_or_init_fanin = [&](ggml_tensor * t, int64_t fan_in) {
            int64_t n = ggml_nelements(t);
            if ((int64_t)off + n <= file_floats) {
                ggml_backend_tensor_set(t, host.data()+off, 0, n*sizeof(float));
                off += n;
                return true;
            }
            init_tensor_fanin(t, fan_in);
            return false;
        };
        auto load_or_init_zero = [&](ggml_tensor * t) {
            int64_t n = ggml_nelements(t);
            if ((int64_t)off + n <= file_floats) {
                ggml_backend_tensor_set(t, host.data()+off, 0, n*sizeof(float));
                off += n;
                return true;
            }
            init_zero(t);
            return false;
        };
        bool k1 = load_or_init_fanin(kernel1, 3*3*IC);
        bool k2 = load_or_init_fanin(kernel2, 3*3*OC1);
        bool wd1 = load_or_init_fanin(w_d1, FLAT);
        bool bd1 = load_or_init_zero(b_d1);
        bool wd2 = load_or_init_fanin(w_d2, NHIDDEN);
        bool bd2 = load_or_init_zero(b_d2);
        bool wv = load_or_init_fanin(w_v, NHIDDEN);
        bool bv = load_or_init_zero(b_v);
        int64_t n_loaded = (k1?ggml_nelements(kernel1):0)+(k2?ggml_nelements(kernel2):0)
                          +(wd1?ggml_nelements(w_d1):0)+(bd1?ggml_nelements(b_d1):0)
                          +(wd2?ggml_nelements(w_d2):0)+(bd2?ggml_nelements(b_d2):0)
                          +(wv?ggml_nelements(w_v):0)+(bv?ggml_nelements(b_v):0);
        if (file_floats == 0) {
            fprintf(stderr, "No existing weights at %s - randomly initialized %lld params\n", weights_path.c_str(), (long long)TOTAL_PARAMS);
        } else if (n_loaded == TOTAL_PARAMS) {
            fprintf(stderr, "Loaded existing weights from %s (%lld params)\n", weights_path.c_str(), (long long)TOTAL_PARAMS);
        } else {
            fprintf(stderr, "Loaded %lld/%lld params from %s (older/shorter file - likely pre-value-head); "
                            "remaining %lld params randomly initialized\n",
                    (long long)n_loaded, (long long)TOTAL_PARAMS, weights_path.c_str(), (long long)(TOTAL_PARAMS - n_loaded));
        }
        fflush(stderr);
    }
    // ---- INFER path: built + allocated ONCE, batch=1, reused for every INFER call ----
    struct ggml_context * ctx_infer_static;
    struct ggml_context * ctx_infer_compute;
    { struct ggml_init_params p = { 4*ggml_tensor_overhead(), nullptr, true }; ctx_infer_static = ggml_init(p); }
    // PPO-upgrade Phase 4 (2026-11-22): bumped 64->96 tensor-overheads - marking
    // ilogits as a THIRD forward_expand root (alongside iprobs/ivalue) pushed this
    // fixed-size pool just one tensor-overhead over its old budget (confirmed via a
    // real crash: "ggml_new_object: not enough space... needed 3312, available 2944",
    // a ~368-byte gap, i.e. exactly one ggml_tensor_overhead() short) - generous
    // headroom here rather than the exact minimum, since this is a one-time startup
    // allocation, not a per-call cost.
    { struct ggml_init_params p = { 96*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true }; ctx_infer_compute = ggml_init(p); }
    struct ggml_tensor * infer_input = ggml_new_tensor_2d(ctx_infer_static, GGML_TYPE_F32, NE_IN, 1);
    ggml_set_name(infer_input, "infer_input");
    ggml_backend_buffer_t infer_input_buf = ggml_backend_alloc_ctx_tensors(ctx_infer_static, backend_vulkan);
    if (!infer_input_buf) { fprintf(stderr, "infer input buffer alloc failed\n"); return 2; }

    struct ggml_tensor * iimg   = ggml_reshape_4d(ctx_infer_compute, infer_input, IW, IH, IC, 1);
    struct ggml_tensor * iconv1 = ggml_conv_2d(ctx_infer_compute, kernel1, iimg, 1, 1, 1, 1, 1, 1);
    struct ggml_tensor * iact1  = ggml_silu(ctx_infer_compute, iconv1);
    struct ggml_tensor * ipool1 = ggml_pool_2d(ctx_infer_compute, iact1, GGML_OP_POOL_AVG, 2, 2, 2, 2, 0.0f, 0.0f);
    struct ggml_tensor * iconv2 = ggml_conv_2d(ctx_infer_compute, kernel2, ipool1, 1, 1, 1, 1, 1, 1);
    struct ggml_tensor * iact2  = ggml_silu(ctx_infer_compute, iconv2);
    struct ggml_tensor * ipool2 = ggml_pool_2d(ctx_infer_compute, iact2, GGML_OP_POOL_AVG, 2, 2, 2, 2, 0.0f, 0.0f);
    struct ggml_tensor * iflat  = ggml_reshape_2d(ctx_infer_compute, ggml_cont(ctx_infer_compute, ipool2), FLAT, 1);
    struct ggml_tensor * ih1    = ggml_silu(ctx_infer_compute, ggml_add(ctx_infer_compute, ggml_mul_mat(ctx_infer_compute, w_d1, iflat), b_d1));
    struct ggml_tensor * ilogits= ggml_add(ctx_infer_compute, ggml_mul_mat(ctx_infer_compute, w_d2, ih1), b_d2);
    // 2026-12-01 (PPO-promotion merge, real bug found by direct test): ilogits has no
    // consumer left in the graph's dataflow once sigmoid reads it (nothing else
    // downstream needs the pre-sigmoid value), so even though it's ALSO marked as its
    // own forward_expand root below, ggml's allocator aliased its buffer with iprobs'
    // output on this backend - confirmed directly: feeding an all-zero frame, the
    // "raw logits" the response returned came back byte-identical to the clamped
    // probabilities (~0.47-0.51), which a real pre-sigmoid logit has no reason to
    // equal. ggml_cont() forces a genuinely separate buffer that survives being read
    // after sigmoid has already consumed the original.
    struct ggml_tensor * ilogits_out = ggml_cont(ctx_infer_compute, ilogits);
    struct ggml_tensor * iprobs_raw = ggml_sigmoid(ctx_infer_compute, ilogits); // forward-only, plain sigmoid is fine here
    // Step 37l (2026-11-17 morning): floor/ceiling on the probabilities actually used
    // for ROLLOUT ACTION SELECTION - found that the TRAIN-path logit clamp (Step 37,
    // +/-10) never applied here at all, this is a completely separate graph. Confirmed
    // live: even with the Step 37k fan-in-init fix (which gives a healthy, diverse
    // episode 1), a handful of buttons still saturate to near-exact 0/1 within just
    // ~10-20 episodes (action-log hold-fractions hit 0.99-1.0/0.0 on UP/X by episode
    // 10, down to 4 unique action combos by episode 20) - the logit-level clamp bounds
    // loss magnitude for TRAINING stability, but was never tight enough (and never
    // applied to this graph at all) to stop near-deterministic ACTING. ggml_clamp is
    // safe to use directly here (unlike the TRAIN path) - this graph is forward-only,
    // never differentiated, so CLAMP's missing backward-pass support (see Step 37's
    // own comment) is irrelevant. 0.02/0.98 is a deliberately tighter, exploration-
    // preserving bound (not a loss-numerics bound) - keeps a real, meaningful chance
    // of trying the other action no matter how confident training has made the policy.
    struct ggml_tensor * iprobs = ggml_clamp(ctx_infer_compute, iprobs_raw, 0.02f, 0.98f);
    // PPO-upgrade Phase 3 (2026-11-22): value prediction off the SAME ih1 the policy
    // head already computed above - one extra tiny (NHIDDEN->1) matmul, not a second
    // backbone pass. No clamp here (unlike iprobs) - a value estimate has no natural
    // [0,1] range to bound, nothing analogous to Step 37l's exploration-preserving
    // reasoning applies to it.
    struct ggml_tensor * ivalue = ggml_add(ctx_infer_compute, ggml_mul_mat(ctx_infer_compute, w_v, ih1), b_v);

    struct ggml_cgraph * gf_infer = ggml_new_graph(ctx_infer_compute);
    ggml_build_forward_expand(gf_infer, iprobs);
    ggml_build_forward_expand(gf_infer, ivalue);
    // PPO-upgrade Phase 4: raw (pre-clamp) logits, appended to the INFER response - see
    // this file's own protocol comment at the top for why the clamped iprobs above
    // can't be reused for the old-policy log-prob instead.
    ggml_build_forward_expand(gf_infer, ilogits_out);
    ggml_backend_sched_alloc_graph(sched_infer, gf_infer);  // allocated ONCE - reused for every INFER call below

    // ---- Step 37n (2026-11-17): persistent TRAIN graph + opt_ctx, built ONCE here ----
    // Foxo's own diagnosis, cross-referencing LLM fine-tuning behavior: a single
    // unusual gradient update (in LLM training, these can spike into the hundreds or
    // thousands for one step) normally does NOT cause lasting degeneracy, because the
    // optimizer's persistent momentum/variance history (AdamW's m/v) smooths it
    // against everything that came before. This server's TRAIN path used to rebuild a
    // FRESH ggml_opt_context_t (and therefore fresh, zeroed m/v) on EVERY SINGLE TRAIN
    // call - once per episode, ~300 times over one run - never once building up that
    // stabilizing history. Worse: Adam's bias-correction term is specifically LARGEST
    // in a fresh optimizer's first few steps, so every episode's update re-entered
    // that amplified-step regime from scratch. That design was inherited unchanged
    // from the OLD per-process-per-episode subprocess trainer, where optimizer state
    // literally could not persist across a process boundary - never a deliberate
    // choice for THIS persistent server, just an un-revisited artifact once the
    // persistent server replaced the subprocess-per-episode design.
    //
    // Fixed by matching ggml's own canonical pattern for exactly this situation (see
    // ggml_opt_epoch in ggml/src/ggml-opt.cpp): one ggml_opt_context_t created ONCE,
    // with ggml_opt_alloc()+ggml_opt_eval() called repeatedly inside the training
    // loop - optimizer state lives inside opt_ctx itself and is untouched by repeated
    // alloc/eval calls on it, by design. A static graph (ggml_opt_params.ctx_compute/
    // inputs/outputs set, same mechanism this file's TRAIN path already used, just
    // previously rebuilt fresh every call instead of once) requires a FIXED batch
    // size - TRAIN_NBATCH. An episode whose total row count isn't an exact multiple
    // of it gets its final chunk zero-padded (advantage=0 on the pad rows -> exactly
    // zero loss/gradient contribution from them, not an approximation).
    const int64_t TRAIN_NBATCH = 100;

    struct ggml_context * ctx_train_static;
    struct ggml_context * ctx_train_compute;
    // PPO-upgrade Phase 4 (2026-11-22): bumped 8->16 tensor-overheads - the real cause
    // of the "ggml_new_object: not enough space... needed 3312, available 2944" crash
    // (NOT ctx_infer_compute, which was a separate, independently-real but
    // non-blocking headroom fix made first) - this pool's old budget was sized for
    // exactly the 8 tensors that existed before this phase (t_inputs, t_bmask, t_adv,
    // t_ones_kb, t_entropy_coef, t_return, t_value_coef, t_valid); adding
    // t_old_neg_logprob/t_clip_eps/t_rollout pushed it to 11, one tensor over budget.
    // Generous headroom again, since this is a one-time startup allocation.
    { struct ggml_init_params p = { 16*ggml_tensor_overhead(), nullptr, true }; ctx_train_static = ggml_init(p); }
    { struct ggml_init_params p = { GGML_DEFAULT_GRAPH_SIZE*ggml_tensor_overhead() + 3*ggml_graph_overhead(), nullptr, true }; ctx_train_compute = ggml_init(p); }

    struct ggml_tensor * t_inputs = ggml_new_tensor_2d(ctx_train_static, GGML_TYPE_F32, NE_IN, TRAIN_NBATCH);
    ggml_set_name(t_inputs, "inputs");
    struct ggml_tensor * t_bmask = ggml_new_tensor_2d(ctx_train_static, GGML_TYPE_F32, N_BUTTONS, TRAIN_NBATCH);
    ggml_set_name(t_bmask, "button_mask");
    struct ggml_tensor * t_adv = ggml_new_tensor_2d(ctx_train_static, GGML_TYPE_F32, 1, TRAIN_NBATCH);
    ggml_set_name(t_adv, "advantage");
    struct ggml_tensor * t_ones_kb = ggml_new_tensor_2d(ctx_train_static, GGML_TYPE_F32, N_BUTTONS, TRAIN_NBATCH);
    ggml_set_name(t_ones_kb, "ones_kb");
    // PPO-upgrade Phase 1 (2026-11-22, Foxo's ask): this persistent TRAIN graph had NO
    // entropy term at all - only the separate, rarely-used standalone sonic_policy_train.cpp
    // BC-pretrain binary had one. A (1,1) scalar broadcasts against the (1,TRAIN_NBATCH)
    // per-sample entropy below via ggml_mul's normal broadcasting rules - a plain
    // ggml_scale() constant isn't usable here since this graph is built ONCE at process
    // start (Step 37n) and entropy_coef needs to stay settable per TRAIN call, same
    // reasoning lr/weight_decay already needed (those configure the optimizer struct
    // directly instead, since they aren't part of the loss FORMULA itself - entropy_coef
    // is, so it has to be a real input tensor, not an external parameter).
    struct ggml_tensor * t_entropy_coef = ggml_new_tensor_2d(ctx_train_static, GGML_TYPE_F32, 1, 1);
    ggml_set_name(t_entropy_coef, "entropy_coef");
    // PPO-upgrade Phase 3 (2026-11-22): raw discounted return (the value-regression
    // target - NOT the standardized advantage t_adv above, a separate quantity now)
    // and value_coef, same (1,1)-broadcast-scalar pattern as entropy_coef just above.
    struct ggml_tensor * t_return = ggml_new_tensor_2d(ctx_train_static, GGML_TYPE_F32, 1, TRAIN_NBATCH);
    ggml_set_name(t_return, "return");
    struct ggml_tensor * t_value_coef = ggml_new_tensor_2d(ctx_train_static, GGML_TYPE_F32, 1, 1);
    ggml_set_name(t_value_coef, "value_coef");
    // PPO-upgrade Phase 3: 1.0 for a genuine row, 0.0 for a zero-padded filler row (the
    // final minibatch of a call whose T isn't an exact multiple of TRAIN_NBATCH gets
    // padded with repeated row-0 content below - t_adv is already 0.0 on those rows,
    // which correctly zeroes t_pg_loss there, but t_entropy_bonus was NOT gated by
    // anything and was silently over-weighting row 0's entropy by however many padded
    // copies existed - a real, if minor, bug this phase's own value-loss term would
    // have repeated if added the same ungated way. Fixing both here together since
    // it's the same root cause and the same lines of code.
    struct ggml_tensor * t_valid = ggml_new_tensor_2d(ctx_train_static, GGML_TYPE_F32, 1, TRAIN_NBATCH);
    ggml_set_name(t_valid, "valid_row_mask");
    // PPO-upgrade Phase 4 (2026-11-22): the old-policy per-sample negative-log-prob of
    // the taken action (computed by the Python caller from the raw old logits INFER
    // returned at rollout time), the PPO ratio-clip width (same (1,1)-broadcast-scalar
    // pattern as entropy_coef/value_coef), and a THIRD row-type mask on top of
    // t_valid's real-vs-padded distinction: is_rollout separates genuine rollout rows
    // (get the PPO-clipped objective + entropy + value loss) from BC-anchor rows (keep
    // today's plain bce_action*coefficient term only - an anchor row has no "old
    // policy" to form a ratio against, see this file's protocol comment).
    struct ggml_tensor * t_old_neg_logprob = ggml_new_tensor_2d(ctx_train_static, GGML_TYPE_F32, 1, TRAIN_NBATCH);
    ggml_set_name(t_old_neg_logprob, "old_neg_logprob");
    struct ggml_tensor * t_clip_eps = ggml_new_tensor_2d(ctx_train_static, GGML_TYPE_F32, 1, 1);
    ggml_set_name(t_clip_eps, "clip_eps");
    struct ggml_tensor * t_rollout = ggml_new_tensor_2d(ctx_train_static, GGML_TYPE_F32, 1, TRAIN_NBATCH);
    ggml_set_name(t_rollout, "is_rollout");

    struct ggml_tensor * t_img    = ggml_reshape_4d(ctx_train_compute, t_inputs, IW, IH, IC, TRAIN_NBATCH);
    struct ggml_tensor * t_conv1  = ggml_conv_2d(ctx_train_compute, kernel1, t_img, 1, 1, 1, 1, 1, 1);
    struct ggml_tensor * t_act1   = ggml_silu(ctx_train_compute, t_conv1);
    struct ggml_tensor * t_pool1  = ggml_pool_2d(ctx_train_compute, t_act1, GGML_OP_POOL_AVG, 2, 2, 2, 2, 0.0f, 0.0f);
    struct ggml_tensor * t_conv2  = ggml_conv_2d(ctx_train_compute, kernel2, t_pool1, 1, 1, 1, 1, 1, 1);
    struct ggml_tensor * t_act2   = ggml_silu(ctx_train_compute, t_conv2);
    struct ggml_tensor * t_pool2  = ggml_pool_2d(ctx_train_compute, t_act2, GGML_OP_POOL_AVG, 2, 2, 2, 2, 0.0f, 0.0f);
    struct ggml_tensor * t_flat   = ggml_reshape_2d(ctx_train_compute, ggml_cont(ctx_train_compute, t_pool2), FLAT, TRAIN_NBATCH);
    struct ggml_tensor * t_h1     = ggml_silu(ctx_train_compute, ggml_add(ctx_train_compute, ggml_mul_mat(ctx_train_compute, w_d1, t_flat), b_d1));
    struct ggml_tensor * t_logits_raw = ggml_add(ctx_train_compute, ggml_mul_mat(ctx_train_compute, w_d2, t_h1), b_d2);
    // Same relu-reconstructed clamp as before (ggml_clamp has no backward pass in
    // this ggml build - see the old per-call code's own comment, preserved in spirit
    // here) - +/-10 bounds max per-button BCE and zeros backward gradient past it.
    struct ggml_tensor * t_relu_lo = ggml_relu(ctx_train_compute, ggml_scale_bias(ctx_train_compute, t_logits_raw, 1.0f, 10.0f));
    struct ggml_tensor * t_relu_hi = ggml_relu(ctx_train_compute, ggml_scale_bias(ctx_train_compute, t_logits_raw, 1.0f, -10.0f));
    struct ggml_tensor * t_logits  = ggml_sub(ctx_train_compute,
        ggml_scale_bias(ctx_train_compute, t_relu_lo, 1.0f, -10.0f), t_relu_hi);
    struct ggml_tensor * t_neg_logits    = ggml_neg(ctx_train_compute, t_logits);
    struct ggml_tensor * t_abs_logits    = ggml_abs(ctx_train_compute, t_logits);
    struct ggml_tensor * t_exp_neg_abs   = ggml_exp(ctx_train_compute, ggml_neg(ctx_train_compute, t_abs_logits));
    struct ggml_tensor * t_common_log    = ggml_log(ctx_train_compute, ggml_add(ctx_train_compute, t_ones_kb, t_exp_neg_abs));
    struct ggml_tensor * t_relu_x        = ggml_relu(ctx_train_compute, t_logits);
    struct ggml_tensor * t_x_times_a     = ggml_mul(ctx_train_compute, t_logits, t_bmask);
    struct ggml_tensor * t_bce_per_button = ggml_sub(ctx_train_compute,
        ggml_add(ctx_train_compute, t_relu_x, t_common_log), t_x_times_a);
    struct ggml_tensor * t_bce_action    = ggml_sum_rows(ctx_train_compute, t_bce_per_button);
    struct ggml_tensor * t_pg_loss        = ggml_mul(ctx_train_compute, t_bce_action, t_adv);
    // PPO-upgrade Phase 1: same numerically-stable entropy identity already used in
    // sonic_policy_train.cpp (H(x) = p*softplus(-x) + (1-p)*softplus(x)), computed off
    // the SAME clamped t_logits the BCE term above already uses - reuses t_relu_x/
    // t_common_log directly, only t_relu_negx/t_probs/t_one_minus_probs are new.
    struct ggml_tensor * t_relu_negx      = ggml_relu(ctx_train_compute, t_neg_logits);
    struct ggml_tensor * t_exp_neg_logits = ggml_exp(ctx_train_compute, t_neg_logits);
    struct ggml_tensor * t_denom          = ggml_add(ctx_train_compute, t_ones_kb, t_exp_neg_logits);
    struct ggml_tensor * t_probs          = ggml_div(ctx_train_compute, t_ones_kb, t_denom);
    struct ggml_tensor * t_one_minus_probs = ggml_sub(ctx_train_compute, t_ones_kb, t_probs);
    struct ggml_tensor * t_ent_per_button  = ggml_add(ctx_train_compute,
        ggml_add(ctx_train_compute, ggml_mul(ctx_train_compute, t_probs, t_relu_negx),
                                     ggml_mul(ctx_train_compute, t_one_minus_probs, t_relu_x)),
        t_common_log);
    struct ggml_tensor * t_entropy        = ggml_sum_rows(ctx_train_compute, t_ent_per_button); // [1, TRAIN_NBATCH]
    struct ggml_tensor * t_entropy_bonus_raw = ggml_mul(ctx_train_compute, t_entropy, t_entropy_coef); // (1,1) broadcasts
    // t_entropy_bonus itself is defined further below, gated by t_valid AND t_rollout
    // (PPO-upgrade Phase 4 - anchor rows get no entropy bonus either, see there).
    // PPO-upgrade Phase 3: value head off the SAME t_h1 the policy head already reads -
    // standard shared-backbone actor-critic, gradients from this term flow back through
    // the shared conv/dense trunk together with the policy-gradient term above, which
    // is the normal A2C design, not something to guard against. Computed in Python from
    // a SEPARATE snapshot for the advantage used in t_pg_loss (see train_on_batch()'s
    // own comment for why that avoids needing a stop-gradient/detach primitive here) -
    // this term only ever regresses t_value toward t_return, nothing else reads it.
    struct ggml_tensor * t_value      = ggml_add(ctx_train_compute, ggml_mul_mat(ctx_train_compute, w_v, t_h1), b_v); // [1, TRAIN_NBATCH]
    struct ggml_tensor * t_value_err  = ggml_sub(ctx_train_compute, t_value, t_return);
    struct ggml_tensor * t_value_loss_raw = ggml_sqr(ctx_train_compute, t_value_err);
    struct ggml_tensor * t_value_loss_scaled = ggml_mul(ctx_train_compute, t_value_loss_raw, t_value_coef); // (1,1) broadcasts

    // PPO-upgrade Phase 4 (2026-11-22): clipped surrogate objective, rollout rows only.
    // t_bce_action above IS the new policy's negative-log-prob of the taken action -
    // ratio = P_new/P_old = exp(logP_new - logP_old) = exp(old_neg_logprob - t_bce_action).
    // The exponent is clamped to +/-20 BEFORE exp() - not part of the PPO math itself,
    // a pure overflow guard: anchor/padding rows send an arbitrary old_neg_logprob
    // placeholder (their ratio is masked out by is_rollout/adv=0 below, but 0*inf=nan
    // in IEEE754 would still poison the sum if the exponent were left unclamped - the
    // same saturation-to-NaN failure class this project has been bitten by before,
    // guarded against here proactively rather than after the fact).
    struct ggml_tensor * t_logit_diff = ggml_sub(ctx_train_compute, t_old_neg_logprob, t_bce_action);
    struct ggml_tensor * t_ld_rl1 = ggml_relu(ctx_train_compute, ggml_scale_bias(ctx_train_compute, t_logit_diff, 1.0f, 20.0f));  // x+20
    struct ggml_tensor * t_ld_rl2 = ggml_relu(ctx_train_compute, ggml_scale_bias(ctx_train_compute, t_logit_diff, 1.0f, -20.0f)); // x-20
    struct ggml_tensor * t_logit_diff_clamped = ggml_sub(ctx_train_compute,
        ggml_scale_bias(ctx_train_compute, t_ld_rl1, 1.0f, -20.0f), t_ld_rl2);
    struct ggml_tensor * t_ratio = ggml_exp(ctx_train_compute, t_logit_diff_clamped);

    // clipped_ratio = clamp(ratio, 1-eps, 1+eps) = lo + relu(ratio-lo) - relu(ratio-hi),
    // where lo=1-eps, hi=1+eps - the same relu-reconstruction already used above for
    // the +/-10 logit clamp (ggml_clamp has no backward pass in this ggml build).
    // Confirmed empirically (test_ppo_ops.cpp, standalone, before touching this file)
    // that ggml_sub/ggml_add correctly broadcast a (1,1) second operand against a
    // (1,TRAIN_NBATCH) first operand - the SECOND operand must broadcast into the
    // FIRST's shape (ggml_can_repeat(b,a)), confirmed via an assertion failure with
    // the args reversed. Derived via ratio-1 once (t_r_m1) rather than two independent
    // (1,1) siblings off t_clip_eps directly - an earlier version of that test
    // produced silently-aliased buffers for two same-shape (1,1) tensors both derived
    // straight from the same source, a ggml_gallocr surprise worth avoiding here too.
    struct ggml_tensor * t_r_m1 = ggml_scale_bias(ctx_train_compute, t_ratio, 1.0f, -1.0f); // ratio - 1
    struct ggml_tensor * t_clip_lo = ggml_scale_bias(ctx_train_compute, t_clip_eps, -1.0f, 1.0f); // 1 - eps
    struct ggml_tensor * t_cr_dlo = ggml_add(ctx_train_compute, t_r_m1, t_clip_eps); // ratio - (1-eps)
    struct ggml_tensor * t_cr_dhi = ggml_sub(ctx_train_compute, t_r_m1, t_clip_eps); // ratio - (1+eps)
    struct ggml_tensor * t_cr_rlo = ggml_relu(ctx_train_compute, t_cr_dlo);
    struct ggml_tensor * t_cr_rhi = ggml_relu(ctx_train_compute, t_cr_dhi);
    struct ggml_tensor * t_clipped_ratio = ggml_sub(ctx_train_compute,
        ggml_add(ctx_train_compute, t_cr_rlo, t_clip_lo), t_cr_rhi);

    // ppo_loss = -min(ratio*advantage, clipped_ratio*advantage), via
    // min(a,b) = a - relu(a-b) (confirmed forward+backward correct, same test).
    struct ggml_tensor * t_term_a = ggml_mul(ctx_train_compute, t_ratio, t_adv);
    struct ggml_tensor * t_term_b = ggml_mul(ctx_train_compute, t_clipped_ratio, t_adv);
    struct ggml_tensor * t_ab_diff = ggml_sub(ctx_train_compute, t_term_a, t_term_b);
    struct ggml_tensor * t_ab_relu = ggml_relu(ctx_train_compute, t_ab_diff);
    struct ggml_tensor * t_min_term = ggml_sub(ctx_train_compute, t_term_a, t_ab_relu);
    struct ggml_tensor * t_ppo_loss = ggml_neg(ctx_train_compute, t_min_term);

    // Three-way blend: rollout rows get t_ppo_loss, anchor rows keep the existing
    // plain t_pg_loss (bce_action*coefficient, unchanged) - padding rows are already
    // zero in BOTH branches via adv=0 regardless of is_rollout, so no extra gating
    // is needed here for them specifically.
    struct ggml_tensor * t_not_rollout = ggml_scale_bias(ctx_train_compute, t_rollout, -1.0f, 1.0f); // 1 - is_rollout
    struct ggml_tensor * t_pg_loss_final = ggml_add(ctx_train_compute,
        ggml_mul(ctx_train_compute, t_rollout, t_ppo_loss),
        ggml_mul(ctx_train_compute, t_not_rollout, t_pg_loss));

    // Entropy bonus and value loss are rollout-only too (anchor rows get neither) -
    // this also fixes Phase 3's own flagged simplification (anchor rows no longer
    // pull the critic toward a fabricated 0.0 return target at all, since their value
    // loss is now masked to exactly zero rather than merely regressing toward 0).
    struct ggml_tensor * t_entropy_bonus = ggml_mul(ctx_train_compute,
        ggml_mul(ctx_train_compute, t_entropy_bonus_raw, t_valid), t_rollout);
    struct ggml_tensor * t_value_loss = ggml_mul(ctx_train_compute,
        ggml_mul(ctx_train_compute, t_value_loss_scaled, t_valid), t_rollout);

    struct ggml_tensor * t_per_sample_loss = ggml_add(ctx_train_compute,
        ggml_sub(ctx_train_compute, t_pg_loss_final, t_entropy_bonus), t_value_loss);
    ggml_set_name(t_per_sample_loss, "per_sample_loss_ppo_plus_bc_anchor_plus_entropy_plus_value");

    ggml_backend_buffer_t train_buf = ggml_backend_alloc_ctx_tensors(ctx_train_static, backend_vulkan);
    if (!train_buf) { fprintf(stderr, "FATAL: persistent TRAIN buffer alloc failed\n"); return 1; }
    { std::vector<float> ones(N_BUTTONS*TRAIN_NBATCH, 1.0f); ggml_backend_tensor_set(t_ones_kb, ones.data(), 0, ones.size()*sizeof(float)); }

    struct ggml_opt_params train_opt_params = ggml_opt_default_params(sched_train, GGML_OPT_LOSS_TYPE_MEAN);
    train_opt_params.ctx_compute = ctx_train_compute;
    train_opt_params.inputs  = t_inputs;
    train_opt_params.outputs = t_per_sample_loss;
    train_opt_params.optimizer = GGML_OPT_OPTIMIZER_TYPE_ADAMW;
    struct ggml_opt_optimizer_params persistent_lr_params = ggml_opt_get_default_optimizer_params(nullptr);
    train_opt_params.get_opt_pars = ggml_opt_get_constant_optimizer_params;
    train_opt_params.get_opt_pars_ud = &persistent_lr_params;
    ggml_opt_context_t train_opt_ctx = ggml_opt_init(train_opt_params);

    fprintf(stderr, "sonic_policy_server ready: IW=%lld IH=%lld N_BUTTONS=%lld FLAT=%lld (persistent INFER graph allocated once, TRAIN graph ALSO persistent now - Step 37n, AdamW momentum carries across every episode)\n",
            (long long)IW, (long long)IH, (long long)N_BUTTONS, (long long)FLAT);
    fflush(stderr);

    std::vector<float> infer_frame(NE_IN);
    std::vector<float> infer_out(N_BUTTONS);

    for (;;) {
        unsigned char opcode;
        if (fread(&opcode, 1, 1, stdin) != 1) {
            fprintf(stderr, "stdin closed (EOF) - treating as QUIT, flushing weights\n");
            save_weights();
            break;
        }

        if (opcode == 'Q') {
            fprintf(stderr, "QUIT received - flushing weights\n");
            save_weights();
            break;
        }

        if (opcode == 'R') {
            // PPPO Phase 1 (2026-12-01): no payload - re-read weights_path (see
            // reload_weights()'s own comment), then ack with a single 'K' byte so the
            // caller's reload() (which blocks on exactly 1 byte) is guaranteed the new
            // weights are already resident by the time it returns, before issuing any
            // INFER that depends on them.
            reload_weights();
            const char ack = 'K';
            write_exact(&ack, 1);
            fflush(stdout);
            continue;
        }

        if (opcode == 'I') {
            if (!read_exact(infer_frame.data(), NE_IN*sizeof(float))) { fprintf(stderr, "short INFER read\n"); break; }
            ggml_backend_tensor_set(infer_input, infer_frame.data(), 0, NE_IN*sizeof(float));
            ggml_backend_sched_graph_compute(sched_infer, gf_infer);  // same allocated graph, every call
            ggml_backend_tensor_get(iprobs, infer_out.data(), 0, N_BUTTONS*sizeof(float));
            write_exact(infer_out.data(), N_BUTTONS*sizeof(float));
            // PPO-upgrade Phase 3: one extra float, the critic's value prediction for
            // this same frame - appended after the N_BUTTONS probabilities, same
            // append-only compatibility philosophy as the weights-file layout above.
            float infer_value;
            ggml_backend_tensor_get(ivalue, &infer_value, 0, sizeof(float));
            write_exact(&infer_value, sizeof(float));
            // PPO-upgrade Phase 4: raw (pre-clamp) logits, appended after the value -
            // same append-only compatibility philosophy already used for the value.
            ggml_backend_tensor_get(ilogits_out, infer_out.data(), 0, N_BUTTONS*sizeof(float));
            write_exact(infer_out.data(), N_BUTTONS*sizeof(float));
            fflush(stdout);
            continue;
        }

        if (opcode == 'N') {
            // 2026-11-19 (Foxo's ask): collapse-recovery band-aid, NOT a fix for the
            // underlying cause of a given collapse - just a way to knock a saturated
            // policy (sigmoid outputs pinned near 0/1, zero rollout variance) off of
            // a dead local optimum so training can keep exploring. Perturbs every
            // weight tensor by Gaussian noise scaled relative to THAT tensor's own
            // current std (not a fixed magnitude - a saturated tensor may have
            // drifted to a very different scale than it was initialized with),
            // then re-saves weights immediately so the file reflects the live state.
            float noise_scale;
            if (!read_exact(&noise_scale, 4)) { fprintf(stderr, "short NOISE read\n"); break; }
            static std::mt19937 noise_rng = make_rng();
            auto perturb = [&](ggml_tensor * t) {
                int64_t n = ggml_nelements(t);
                std::vector<float> host(n);
                ggml_backend_tensor_get(t, host.data(), 0, n*sizeof(float));
                double mean = 0.0;
                for (float v : host) mean += v;
                mean /= (double)n;
                double var = 0.0;
                for (float v : host) var += (v - mean) * (v - mean);
                var /= (double)n;
                float sd = (float)std::sqrt(var);
                std::normal_distribution<float> nd(0.0f, noise_scale * (sd > 1e-8f ? sd : 1.0f));
                for (int64_t i = 0; i < n; ++i) host[i] += nd(noise_rng);
                ggml_backend_tensor_set(t, host.data(), 0, n*sizeof(float));
            };
            for (ggml_tensor * t : {kernel1, kernel2, w_d1, b_d1, w_d2, b_d2}) perturb(t);
            save_weights();
            fprintf(stderr, "NOISE INJECTED: scale=%g (relative to each tensor's own std) - "
                             "collapse-recovery band-aid, weights re-saved\n", noise_scale);
            int32_t status = 0;
            write_exact(&status, 4);
            fflush(stdout);
            continue;
        }

        if (opcode == 'T') {
            int64_t T, minibatch_size_from_client, nepoch;
            float lr, weight_decay, entropy_coef, value_coef, clip_eps;
            if (!read_exact(&T, 8) || !read_exact(&minibatch_size_from_client, 8) || !read_exact(&nepoch, 8) ||
                !read_exact(&lr, 4) || !read_exact(&weight_decay, 4) || !read_exact(&entropy_coef, 4) ||
                !read_exact(&value_coef, 4) || !read_exact(&clip_eps, 4)) {
                fprintf(stderr, "short TRAIN header read\n"); break;
            }
            // Step 37n: minibatch_size_from_client is read for wire-format
            // compatibility with the existing Python client, but no longer used to
            // size anything - TRAIN_NBATCH (the persistent graph's fixed batch size,
            // set up once at startup above) is used instead now.
            // PPO-upgrade Phase 3: all_return is the RAW discounted return (the value-
            // regression target) - a separate quantity from all_advantage (the
            // standardized, already-baseline-subtracted policy-gradient coefficient).
            // PPO-upgrade Phase 4: all_old_neg_logprob/all_is_rollout - see this file's
            // own protocol comment at the top for both fields' exact meaning.
            std::vector<float> all_frames(NE_IN*T), all_button_mask(N_BUTTONS*T), all_advantage(T), all_return(T);
            std::vector<float> all_old_neg_logprob(T), all_is_rollout(T);
            if (!read_exact(all_frames.data(), all_frames.size()*sizeof(float)) ||
                !read_exact(all_button_mask.data(), all_button_mask.size()*sizeof(float)) ||
                !read_exact(all_advantage.data(), all_advantage.size()*sizeof(float)) ||
                !read_exact(all_return.data(), all_return.size()*sizeof(float)) ||
                !read_exact(all_old_neg_logprob.data(), all_old_neg_logprob.size()*sizeof(float)) ||
                !read_exact(all_is_rollout.data(), all_is_rollout.size()*sizeof(float))) {
                fprintf(stderr, "short TRAIN batch read\n"); break;
            }

            int64_t n_minibatches = (T + TRAIN_NBATCH - 1) / TRAIN_NBATCH;  // ceil - final one zero-padded if short
            if (n_minibatches < 1) {
                fprintf(stderr, "TRAIN: T (%lld) is empty, skipping\n", (long long)T);
                int32_t status = 1;
                write_exact(&status, 4);
                for (int64_t e = 0; e < nepoch; ++e) { float z = 0.0f; write_exact(&z, 4); }
                fflush(stdout);
                continue;
            }

            persistent_lr_params.adamw.alpha = lr;
            persistent_lr_params.adamw.wd    = weight_decay;
            ggml_backend_tensor_set(t_entropy_coef, &entropy_coef, 0, sizeof(float));
            ggml_backend_tensor_set(t_value_coef, &value_coef, 0, sizeof(float));
            ggml_backend_tensor_set(t_clip_eps, &clip_eps, 0, sizeof(float));

            fprintf(stderr, "TRAIN: T=%lld minibatch_size=%lld n_minibatches/epoch=%lld nepoch=%lld lr=%g weight_decay=%g entropy_coef=%g value_coef=%g clip_eps=%g\n",
                    (long long)T, (long long)TRAIN_NBATCH, (long long)n_minibatches, (long long)nepoch, lr, weight_decay, entropy_coef, value_coef, clip_eps);

            // Step 37i: was a fixed seed (42), originally pinned deliberately to
            // verify this server's TRAIN behavior matched the old per-process
            // trainer bit-for-bit (verify_server_equivalence.py, long since passed -
            // see that script's own history). That verification is done; keeping it
            // fixed forever after was only still contributing to every TRAIN call
            // (every minibatch, every episode, every restart) shuffling in the exact
            // same order - part of the same cross-restart-determinism problem as the
            // weight-init seed above. Also respects the optional [seed] CLI arg
            // (Step 37o) - when set, every TRAIN call's shuffle reseeds from the
            // SAME value (deterministic per-call shuffle order), for reproducing a
            // specific run exactly; default (-1) stays genuinely random per call.
            std::mt19937 shuffle_rng = make_rng();
            std::vector<int64_t> order(T);
            std::iota(order.begin(), order.end(), 0);
            std::vector<float> mb_frames(NE_IN*TRAIN_NBATCH), mb_bmask(N_BUTTONS*TRAIN_NBATCH), mb_adv(TRAIN_NBATCH);
            std::vector<float> mb_return(TRAIN_NBATCH), mb_valid(TRAIN_NBATCH);
            std::vector<float> mb_old_neg_logprob(TRAIN_NBATCH), mb_rollout(TRAIN_NBATCH);

            bool any_nonfinite = false;
            std::vector<float> epoch_avg_losses(nepoch, 0.0f);
            for (int64_t epoch = 0; epoch < nepoch; ++epoch) {
                std::shuffle(order.begin(), order.end(), shuffle_rng);
                double epoch_loss_sum = 0.0;
                for (int64_t mb = 0; mb < n_minibatches; ++mb) {
                    int64_t real_rows = std::min(TRAIN_NBATCH, T - mb*TRAIN_NBATCH);
                    for (int64_t i = 0; i < real_rows; ++i) {
                        int64_t src = order[mb*TRAIN_NBATCH + i];
                        std::copy_n(all_frames.begin() + src*NE_IN, NE_IN, mb_frames.begin() + i*NE_IN);
                        std::copy_n(all_button_mask.begin() + src*N_BUTTONS, N_BUTTONS, mb_bmask.begin() + i*N_BUTTONS);
                        mb_adv[i] = all_advantage[src];
                        mb_return[i] = all_return[src];
                        mb_valid[i] = 1.0f;
                        mb_old_neg_logprob[i] = all_old_neg_logprob[src];
                        mb_rollout[i] = all_is_rollout[src];
                    }
                    // Step 37n: pad a short final chunk with advantage=0 dummy rows
                    // (frame/mask content reused from row 0 - irrelevant, since
                    // advantage=0 makes per_sample_loss exactly 0 for these rows,
                    // zero gradient contribution, not an approximation). PPO-upgrade
                    // Phase 3: mb_valid=0.0 on these same rows now also gates the
                    // entropy bonus and value loss, which (unlike pg_loss) aren't
                    // naturally zeroed by advantage=0 - see t_valid's own comment above.
                    // PPO-upgrade Phase 4: mb_rollout=0.0 on padded rows too (routes
                    // them down the plain-bce_action branch, itself zeroed by adv=0) -
                    // mb_old_neg_logprob=0.0 is an arbitrary finite placeholder, safe
                    // regardless of value thanks to the +/-20 exponent clamp in-graph.
                    for (int64_t i = real_rows; i < TRAIN_NBATCH; ++i) {
                        std::copy_n(all_frames.begin(), NE_IN, mb_frames.begin() + i*NE_IN);
                        std::copy_n(all_button_mask.begin(), N_BUTTONS, mb_bmask.begin() + i*N_BUTTONS);
                        mb_adv[i] = 0.0f;
                        mb_return[i] = 0.0f;
                        mb_valid[i] = 0.0f;
                        mb_old_neg_logprob[i] = 0.0f;
                        mb_rollout[i] = 0.0f;
                    }
                    ggml_opt_alloc(train_opt_ctx, /*backward=*/true);
                    ggml_backend_tensor_set(ggml_opt_inputs(train_opt_ctx), mb_frames.data(), 0, mb_frames.size()*sizeof(float));
                    ggml_backend_tensor_set(t_bmask, mb_bmask.data(), 0, mb_bmask.size()*sizeof(float));
                    ggml_backend_tensor_set(t_adv,   mb_adv.data(), 0, mb_adv.size()*sizeof(float));
                    ggml_backend_tensor_set(t_return, mb_return.data(), 0, mb_return.size()*sizeof(float));
                    ggml_backend_tensor_set(t_valid,  mb_valid.data(), 0, mb_valid.size()*sizeof(float));
                    ggml_backend_tensor_set(t_old_neg_logprob, mb_old_neg_logprob.data(), 0, mb_old_neg_logprob.size()*sizeof(float));
                    ggml_backend_tensor_set(t_rollout, mb_rollout.data(), 0, mb_rollout.size()*sizeof(float));
                    ggml_opt_result_t result = ggml_opt_result_init();
                    ggml_opt_eval(train_opt_ctx, result);
                    double loss, unc;
                    ggml_opt_result_loss(result, &loss, &unc);
                    ggml_opt_result_free(result);

                    if (!std::isfinite(loss)) {
                        any_nonfinite = true;
                        auto max_abs = [&](ggml_tensor * t, const char * name) {
                            int64_t n = ggml_nelements(t);
                            std::vector<float> host(n);
                            ggml_backend_tensor_get(t, host.data(), 0, n*sizeof(float));
                            float m = 0.0f; bool nf = false;
                            for (float v : host) { if (!std::isfinite(v)) nf = true; else m = std::max(m, std::fabs(v)); }
                            fprintf(stderr, "    [nan-diag] %-10s max|finite_val|=%.6g  contains_non_finite=%s\n", name, m, nf ? "YES" : "no");
                        };
                        fprintf(stderr, "  [nan-diag] non-finite loss detected at epoch %lld minibatch %lld - dumping parameter stats:\n",
                                (long long)(epoch+1), (long long)(mb+1));
                        max_abs(kernel1, "kernel1"); max_abs(kernel2, "kernel2");
                        max_abs(w_d1, "w_d1"); max_abs(b_d1, "b_d1");
                        max_abs(w_d2, "w_d2"); max_abs(b_d2, "b_d2");
                    }
                    epoch_loss_sum += loss;
                }
                epoch_avg_losses[epoch] = (float)(epoch_loss_sum / n_minibatches);
                fprintf(stderr, " -> epoch %lld/%lld average pg_loss = %.6f\n", (long long)(epoch+1), (long long)nepoch, epoch_avg_losses[epoch]);
            }
            fflush(stderr);
            // Step 37n: deliberately NOT freeing train_opt_ctx/t_bmask/etc. here -
            // they're the persistent, server-lifetime graph+optimizer built once at
            // startup now, specifically so AdamW's m/v momentum carries across every
            // TRAIN call instead of resetting every episode. See Step 37n's comment
            // above the persistent setup for the full reasoning.

            save_weights();  // keep sonic_policy_weights.bin current after every TRAIN call, same as before

            int32_t status = any_nonfinite ? 1 : 0;
            write_exact(&status, 4);
            write_exact(epoch_avg_losses.data(), epoch_avg_losses.size()*sizeof(float));
            fflush(stdout);
            continue;
        }

        fprintf(stderr, "unknown opcode 0x%02x - exiting\n", opcode);
        break;
    }

    ggml_backend_buffer_free(infer_input_buf);
    ggml_free(ctx_infer_static);
    ggml_free(ctx_infer_compute);
    ggml_backend_buffer_free(weights_buf);
    ggml_free(ctx_weights);
    ggml_backend_sched_free(sched_infer);
    ggml_backend_sched_free(sched_train);
    ggml_backend_free(backend_vulkan);
    ggml_backend_free(backend_cpu);
    return 0;
}
