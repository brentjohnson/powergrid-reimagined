#!/usr/bin/env bash
#
# sweep_selfplay.sh — wave 19: exploit the wave-18 double win (the sharp-gae
# champion + wide-clip runner-up) — stack them, map the clip/gae axes, and spend
# the two crazy slots on moves the 18-wave warm-start lineage has never allowed:
# re-grounding the champion against the heuristic, and an end-game curriculum
# re-anneal. NOT a migration wave: the observation stays 624, so every arm FORKS
# the wave-18 winner's own 624 checkpoint directly (no clone / migrate).
#
# WAVE 19 (2026-09-12). Fork source + eval opponent + h2h yardstick + new
# embedded Expert are all d4-sharp-gae (the wave-18 winner). Its dir is frozen
# (no wave-19 arm writes to it — the continuation control f1-cont is a fresh
# dir), so it is a stable reference.
#
# WAVE 18 (exploit the obs-624 refit + hunt a lever + two real swings) is
# settled. All 8 arms hit their budgets (forks of b1 @~244M -> 550M; e1 from 0).
# THE PERTURBATIONS WON — unlike wave 17, the plain-continuation control did NOT
# top the field. Result: d4-sharp-gae WINS (the ent-0.015 + gae-0.98 lever stack).
#
#   Primary h2h (seat 0 vs 3x the frozen b1 @624; mirror par 26.5%, 200g seed 12345):
#     d1 33.0  e2 30.0  d4 29.0  d6 28.5  d3 26.5=par  d2/d5 25.0  e1 2.5
#   Frozen-champion eval (best mean_reward vs 3x b1, par ~-0.50):
#     d4 -0.26  d1/d3/d5 -0.29  d2/d6/e2 -0.30  e1 -0.83
#   Compare vs 3x hard (saturated, reporting-only, seat-0 all-bots par ~21.5%):
#     d4 89.0  e2 88.0  d3 87.0  d2 84.0  d1/d6 83.5  d5 81.5  e1 55.0
#   The 200-game h2h put the CONTROL d1 on top (33.0) — but that was seed noise.
#   The fresh-seed decider (seed 88888, 400 games/dir) OVERTURNED it: on offense
#   vs 3x b1, e2 29.2 > d4 26.2 ~ d1 26.0, and in the challenger head-to-heads
#   BOTH e2 (28.2 vs 24.2) and d4 (28.0 vs 25.0) BEAT the control d1. A direct
#   e2-vs-d4 tiebreak (seed 88888 400g + seed 55555 800g, pooled 1200g/dir)
#   settled the top: d4 offense 27.9 vs e2 offense 25.5 — d4 beats e2 head-to-head,
#   sign-stable across two seeds — and d4 also leads eval + compare. d4 is the
#   champion and new Expert; e2 (crazy wide-clip) is the strong runner-up.
#
# What wave 18 SETTLED / OPENED:
#   * THE LEVERS BEAT PLAIN CONTINUATION. A second full anneal cycle on the plain
#     champion recipe (d1) did NOT climb — the fresh-seed decider showed both
#     lever arms above it. So the plateau is real for the UNPERTURBED recipe;
#     advancing needs a lever. Wave 19 therefore forks the LEVERED champion (d4)
#     and stacks/pushes the levers rather than trusting continuation alone.
#   * SHARP-GAE (ent 0.015 + gae 0.98) IS THE CHAMPION — the stack that only tied
#     as cold clones in wave 17 became a real, top edge as a warm continuation.
#     gae 0.98 + ent 0.015 are now the champion defaults (baked into every fork).
#   * WIDE-CLIP IS REAL, NOT A RECONVERGENCE. e2 (clip 0.3, "basin escape") landed
#     h2h #2 / compare #2 and the STRONGEST anti-incumbent offense of the wave
#     (29.2 vs b1). The wider trust region reached genuinely different competitive
#     weights. Wave 19 stacks clip 0.3 onto the sharp-gae champion (f2) and maps
#     the axis wider (f3 clip 0.4).
#   * FROM SCRATCH FAILS; WARM-START IS LOAD-BEARING. e1 (random init, bot-heavy)
#     reached only 55% vs hard and h2h 2.5 vs the champion — it learns SOMETHING
#     from zero but plateaus far below the lineage. NEVER re-test from-scratch.
#   * DEAD LEVERS (do not re-test): plain continuation as a *win path*, vf-coef
#     1.0 (d5 below par, 2nd loss), from-scratch, gentle-lr, lr restart 3e-4,
#     relative shaping, n-epochs 8 + target-kl, entropy-UP, placement reward, wide
#     net (192-warm), target-KL, tight clip, gamma 0.99, cross-lineage fork at a
#     new gamma, soups/extrapolation. The 0.20 bot anchor is load-bearing; keep it
#     on every peered arm (only the deliberate g1-reground arm alters the mix).
#
# Budget: all fork arms resume d4's best_model @526M and run to TOTAL_TIMESTEPS
# = 826M (a +300M increment = a full fresh lr 1e-4->0 anneal cycle on the
# converged champion). No clone/scratch arm this wave — all eight are forks and
# run ~300M of new steps, finishing together.
#
# THE STRUCTURE — six progress arms (1 control + 1 headline stack + 2 axis maps
# + 1 confirm + 1 double stack), all 128-wide forks of d4, peered; + two crazies:
#   * FORK_FROM = d4-sharp-gae/best_model (the wave-18 winner @526M, 624 format).
#     f1-f6/g1/g2 all --resume-from it; f1 is the continuation control.
#   * EVAL_OPPONENT = wave19-champion.bin = d4 exported to a PGRLPOL6 .bin
#     (--prepare runs export_policy.py). BASELINE = d4-sharp-gae's own dir (its
#     best_model.zip is the frozen --h2h yardstick; nothing trains it this wave).
#   * runs/sweep4 stays this epoch's home. Only wave-19 progress arms (f1-f6) peer
#     each other; the two crazy arms g1/g2 are SOLO — g1's bot-drifted and g2's
#     short-game snapshots stay out of the progress arms' PAST pool, and each
#     stays a clean test. Inert history (wave-9..18 s*/t*/u*/v*/w*/x*/y*/z*/a*/b*/
#     c*/d*/e*) is never peered.
#
# Arm roles (all gamma 0.999, mix 0.40/0.40/0.20, past_k 8, ent 0.015, gae 0.98,
# lr 1e-4->0, n-steps/batch 4096, vf-coef 0.5, n-epochs 4, clip 0.2, fork of d4,
# unless noted — ent 0.015 + gae 0.98 ARE the champion recipe, repeated on every
# arm because a resume rebuilds all hyperparams from this launch's flags):
#   f1-cont           CONTROL / anchor: fork d4, champion recipe unchanged, +300M.
#                     The reference every other arm is read against on the shared
#                     peers/seeds. Tests whether the sharp-gae line keeps moving
#                     or stalls like the plain recipe did in wave 18.
#   f2-clip03         HEADLINE STACK: f1 + clip-range 0.3 — the wave-18 champion
#                     (sharp-gae) combined with the wave-18 runner-up (e2's
#                     wide-clip trust region). Do the two winners add?
#   f3-clip04         MAP the clip axis: f1 + clip-range 0.4 (past e2's 0.3).
#                     Brackets trust-region width 0.2/0.3/0.4 like n-steps was
#                     bracketed. Wider still, or does it destabilize?
#   f4-gae99          PUSH the winning horizon lever: f1 but gae-lambda 0.99 (from
#                     the champion's 0.98). Further gain, or past the peak?
#   f5-epochs6        RE-CONFIRM the third above-par lever: f1 + n-epochs 6. d6
#                     landed above par in wave 18; re-test on the sharp-gae base.
#   f6-clip03-epochs6 DOUBLE STACK: f1 + clip 0.3 + n-epochs 6 — the two above-par
#                     NON-champion levers from wave 18 stacked together. Most-
#                     perturbed progress arm; watch approx_kl / entropy.
#   g1-reground       *** CRAZY #1 — RE-GROUND against the heuristic. *** Fork d4,
#                     bot-heavy league mix 0.25/0.15/0.60 (from 0.40/0.40/0.20),
#                     +300M, SOLO. The OPPOSITE of e1 (from-scratch bot-heavy,
#                     which faceplanted): does re-grounding a STRONG converged net
#                     against a fixed strong reference escape the self-play
#                     plateau instead of overfitting to the mirror?
#   g2-curriculum     *** CRAZY #2 — END-GAME CURRICULUM re-anneal. *** Fork d4 +
#                     --curriculum-start 3 --curriculum-every 15000000 (trigger
#                     3 -> +2/15M -> rulebook 17 after ~105M, then holds), +300M,
#                     SOLO. The obs sections 22/23 were built to race the end-game
#                     but no champion-line run ever trained under a moving trigger.
#                     Does end-game distribution variety sharpen the push, judged
#                     back at the fixed rulebook trigger?
#
# Sized for a 28-core machine: 8 variants x THREADS=3 = 24 cores, leaving
# headroom for the eval passes and the OS.
#
# Re-running is idempotent and self-healing: launching is the same command as
# resuming. For each selected variant the script inspects its run dir and
# resumes from the furthest-along readable checkpoint; if there is none, a fork
# arm starts from its (pinned) fork source, a scratch arm starts fresh, and a
# resume arm hard-errors rather than silently restarting. The running-check
# verifies the recorded PID is still a train_selfplay.py process for THIS run
# dir, so a stale pidfile can't block a resume or let two trainers write the
# same dir. Operational loop: run it; if the box reboots or an arm crashes, run
# it again.
#
# Resume-lr note: MaskablePPO.load is passed custom_objects built from THIS
# launch's flags, so an arm's lr schedule is its own across resumes (a fork's
# fresh lr 1e-4 overrides the decayed lr stored in d4's checkpoint).
#
# Usage:
#   ./scripts/sweep_selfplay.sh              # launch/resume all 8 in the background
#   ./scripts/sweep_selfplay.sh 3 5          # launch/resume only variants 3 and 5
#   ./scripts/sweep_selfplay.sh --prepare    # format guard + export the eval opponent, launch nothing
#   ./scripts/sweep_selfplay.sh --list       # show the variant table, launch nothing
#   ./scripts/sweep_selfplay.sh --status     # per-variant progress / best eval
#   ./scripts/sweep_selfplay.sh --compare    # ABSOLUTE: each variant vs 3x hard bots
#   ./scripts/sweep_selfplay.sh --h2h        # RELATIVE: each variant vs 3x the frozen champion (d4 @624)
#   ./scripts/sweep_selfplay.sh --stop       # stop every running variant
#
# Env overrides (all optional):
#   TOTAL_TIMESTEPS=826000000  fork-arm cumulative target (d4 @526M + 300M)
#   WAVE_STEPS=300000000       clone/scratch arm budget (unused this wave)
#   FORK_FROM=runs/sweep4/d4-sharp-gae/best_model   wave-18 winner (fork source)
#   CHAMPION_BIN=runs/sweep4/wave19-champion.bin  d4 exported to .bin (eval opponent), built in --prepare
#   EVAL_OPPONENT=$CHAMPION_BIN   frozen champion d4 (par ~ -0.50)
#   BASELINE=d4-sharp-gae      run-dir whose best_model is the frozen --h2h yardstick
#   SWEEP_DIR=runs/sweep4      root for the per-variant run dirs
#   NET_WIDTH=128              hidden width of d4 and all forks
#   NUM_ENVS=8                 parallel envs per variant (keep equal across variants)
#   THREADS=3                  torch/OMP threads per variant (8 x 3 = 24 of 28 cores)
#   COMPARE_GAMES=200  COMPARE_SEED=12345
#   COMPARE_DETERMINISTIC=1    rank with argmax instead of sampling. Training is
#                              stochastic, so the sampled numbers remain primary.
#   NICE=10  STAGGER=15  DRY_RUN=1

set -euo pipefail

cd "$(dirname "$0")/.."          # python/

PY=${PY:-.venv/bin/python}
SWEEP_DIR=${SWEEP_DIR:-runs/sweep4}
# NOT a migration wave: the observation stays 624, so fork arms --resume-from
# the wave-18 winner's own 624 checkpoint directly. FORK_FROM is d4's best_model;
# CHAMPION_BIN is d4 exported to a PGRLPOL6 .bin (the frozen --eval opponent),
# built in --prepare via export_policy.py.
FORK_FROM=${FORK_FROM:-$SWEEP_DIR/d4-sharp-gae/best_model}   # wave-18 winner (624 ckpt @526M); f1-f6/g1/g2 fork it
CHAMPION_BIN=${CHAMPION_BIN:-$SWEEP_DIR/wave19-champion.bin}  # d4 exported to .bin: the frozen --eval opponent
EVAL_OPPONENT=${EVAL_OPPONENT:-$CHAMPION_BIN}
                             # Frozen champion d4 @624. Selects best_model; par ~ -0.50.
WAVE_STEPS=${WAVE_STEPS:-300000000}          # per-wave budget for any clone/scratch arm (unused this wave)
TOTAL_TIMESTEPS=${TOTAL_TIMESTEPS:-826000000}   # fork-arm cumulative target = d4 @526M + 300M
NET_WIDTH=${NET_WIDTH:-128}
NUM_ENVS=${NUM_ENVS:-8}
THREADS=${THREADS:-3}
NICE=${NICE:-10}
STAGGER=${STAGGER:-15}
DRY_RUN=${DRY_RUN:-0}

# The frozen --h2h opponent: the wave-18 winner d4-sharp-gae. Its own
# best_model.zip is already 624-format and runnable, and no wave-19 arm writes to
# its dir (the continuation control is f1-cont, a fresh dir), so this yardstick
# never moves. It is the new embedded Expert (pending the user's in-game test).
BASELINE=${BASELINE:-d4-sharp-gae}

# Shared across all variants — held constant so the comparison is clean.
# A variant's own flags come after these on the command line, so repeating a
# flag there overrides the value set here.
COMMON=(
    --num-players 4
    --num-envs "$NUM_ENVS"
    --net-width "$NET_WIDTH"
    --no-reward-shaping         # terminal reward is the objective (wave 3's
                                # shaped arm was neutral-to-negative)
    --eval-opponent "$EVAL_OPPONENT"
                                # selects best_model vs the frozen champion.
                                # Par ~25% == mean_reward ~ -0.50, so best= in
                                # --status is NEGATIVE by design.
    --save-freq 250000          # ~2M timesteps per checkpoint at 8 envs
    --eval-freq 50000           # ~400k timesteps per eval pass
    --eval-episodes 200         # 20 (the trainer default) is too noisy to rank
)

# name|seed|init|pop|hypothesis|extra flags
#
# `init` is "resume" (own dir; hard-error if it has no checkpoint), "fork"
# (first launch --resume-from $FORK_FROM into a fresh dir), "fork=<stem>"
# (first launch --resume-from that checkpoint stem instead), "clone" (first
# launch is a FRESH run warm-started from a policy .bin via --init-policy-from in
# the arm's extra flags), or "scratch" (a FRESH run from a randomly-initialised
# net — no --resume-from, no --init-policy-from; --net-width comes from COMMON or
# an extra override). clone/scratch arms start at step 0 and get WAVE_STEPS; fork
# arms aim at TOTAL_TIMESTEPS. After the first launch every arm resumes its OWN
# checkpoints.
#
# `pop` is "peers" (the launch loop appends --league-peers with every OTHER
# variant's league dir) or "solo" (no peers).
#
# League mix order is LATEST,PAST,BOTS; the trainer default is 0.5,0.3,0.2.
# The 0.20 bot share is load-bearing (wave-7 q6 faceplant) — do not cut it.
# The wave-18 champion d4-sharp-gae baked TWO levers into the recipe: ent-coef
# 0.015 + gae-lambda 0.98. On a resume the trainer rebuilds EVERY hyperparam from
# THIS launch's flags (COMMON sets none of them), so each arm must repeat
# `--ent-coef 0.015 --gae-lambda 0.98` to keep the champion recipe — dropping
# either would silently revert it to the trainer defaults (0.03 / 0.95).
VARIANTS=(
"f1-cont|1901|fork|peers|CONTROL / anchor: fork the wave-18 winner d4 @526M and continue the champion recipe (ent 0.015, gae 0.98, clip 0.2) unchanged for +300M (a full lr 1e-4 -> 0 anneal cycle re-armed on the converged champion). The reference every other arm is read against on the same peers/seeds. In wave 18 the plain continuation control (d1) did NOT climb past its fork point — the fresh-seed decider showed both lever arms beat it — so this arm now tests whether the champion line stalls again or the sharp-gae base keeps moving. Collapse guard: entropy diving toward ~0.1 nats = kill.|--learning-rate 1e-4 --lr-final 0 --ent-coef 0.015 --gamma 0.999 --gae-lambda 0.98 --n-steps 4096 --batch-size 4096 --league-mix 0.40,0.40,0.20 --league-past-k 8"
"f2-clip03|1902|fork|peers|HEADLINE STACK: f1 + clip-range 0.3. Combine the two wave-18 winners — the sharp-gae champion (this fork's base) and e2's wide-clip trust region (h2h #2, the strongest anti-incumbent arm at 29.2 vs b1). e2 reached a competitive alternative basin from b1 via clip 0.3; does that wider trust region add a further edge ON TOP of the sharp-gae champion, or have the two winning levers already saturated? Watch approx_kl / entropy for instability from the wider clip.|--learning-rate 1e-4 --lr-final 0 --ent-coef 0.015 --gamma 0.999 --gae-lambda 0.98 --clip-range 0.3 --n-steps 4096 --batch-size 4096 --league-mix 0.40,0.40,0.20 --league-past-k 8"
"f3-clip04|1903|fork|peers|MAP the clip axis: f1 + clip-range 0.4 (from the champion's 0.2, past e2's proven 0.3). Brackets the trust-region width 0.2/0.3/0.4 the way n-steps was bracketed 2048/4096/8192. Is a still-wider region better, or does it destabilize the converged champion? lr decays to 0 so large early steps re-settle. Kill guard: entropy collapse or approx_kl blowing past ~0.05.|--learning-rate 1e-4 --lr-final 0 --ent-coef 0.015 --gamma 0.999 --gae-lambda 0.98 --clip-range 0.4 --n-steps 4096 --batch-size 4096 --league-mix 0.40,0.40,0.20 --league-past-k 8"
"f4-gae99|1904|fork|peers|PUSH the winning horizon lever: f1 but gae-lambda 0.99 (from the champion's 0.98). gae 0.98 was half of what made d4 champion; at gamma 0.999 the advantage horizon can lengthen further. Is 0.99 a further gain or past the peak (more variance in the advantage estimate)? Maps the gae axis 0.95(pre-champion)/0.98(champion)/0.99 around the win.|--learning-rate 1e-4 --lr-final 0 --ent-coef 0.015 --gamma 0.999 --gae-lambda 0.99 --n-steps 4096 --batch-size 4096 --league-mix 0.40,0.40,0.20 --league-past-k 8"
"f5-epochs6|1905|fork|peers|RE-CONFIRM the third above-par lever: f1 + n-epochs 6 (from 4) — more reuse of each big 4096 rollout. d6 landed above par in wave 18 (h2h 28.5, compare 83.5); re-test it on the sharp-gae champion. More passes can improve sample efficiency but raise per-update policy drift — watch approx_kl.|--learning-rate 1e-4 --lr-final 0 --ent-coef 0.015 --gamma 0.999 --gae-lambda 0.98 --n-epochs 6 --n-steps 4096 --batch-size 4096 --league-mix 0.40,0.40,0.20 --league-past-k 8"
"f6-clip03-epochs6|1906|fork|peers|DOUBLE-LEVER STACK: f1 + clip-range 0.3 + n-epochs 6 — the two above-par NON-champion levers from wave 18 (e2's wide-clip and d6's extra epochs) stacked onto the sharp-gae champion together. Do the wave-18 also-rans combine into a gain the champion recipe alone does not reach, or does the field sit at converged strength? The most-perturbed progress arm; watch approx_kl / entropy closely.|--learning-rate 1e-4 --lr-final 0 --ent-coef 0.015 --gamma 0.999 --gae-lambda 0.98 --clip-range 0.3 --n-epochs 6 --n-steps 4096 --batch-size 4096 --league-mix 0.40,0.40,0.20 --league-past-k 8"
"g1-reground|1907|fork|solo|CRAZY #1 — RE-GROUND the champion against the heuristic. Fork d4 but flip the league mix to bot-heavy 0.25,0.15,0.60 (from 0.40,0.40,0.20) for the full +300M. Every wave the champion trains mostly against its own reflection (self-heavy) and the field plateaus; this asks the opposite of e1 (from-scratch bot-heavy, which faceplanted at h2h 2.5) — does re-grounding a STRONG converged net against a fixed strong reference (the hard heuristic) escape the self-play plateau and sharpen absolute play, rather than overfit to the mirror? SOLO so its bot-drifted snapshots stay out of the progress arms' PAST pool and it stays a clean test. Keeps ent 0.015 + gae 0.98.|--learning-rate 1e-4 --lr-final 0 --ent-coef 0.015 --gamma 0.999 --gae-lambda 0.98 --n-steps 4096 --batch-size 4096 --league-mix 0.25,0.15,0.60 --league-past-k 8"
"g2-curriculum|1908|fork|solo|CRAZY #2 — END-GAME CURRICULUM re-anneal. Fork d4 + --curriculum-start 3 --curriculum-every 15000000 (end-game-cities trigger starts at 3, +2 every 15M steps, reaching the rulebook 17 after ~105M then holding). The obs sections 22/23 were built precisely to let the policy race the end-game (trigger proximity, powerable-now, cost-to-finish), but no champion-line run has EVER trained under a moving trigger — every wave saw only rulebook-17 games. Short-then-long games force many more end-game decisions per unit time; does that sharpen the push the obs redesign targeted, evaluated back at the fixed rulebook trigger? SOLO (short-game snapshots are odd past opponents). Keeps ent 0.015 + gae 0.98.|--learning-rate 1e-4 --lr-final 0 --ent-coef 0.015 --gamma 0.999 --gae-lambda 0.98 --n-steps 4096 --batch-size 4096 --league-mix 0.40,0.40,0.20 --league-past-k 8 --curriculum-start 3 --curriculum-every 15000000"
)


variant_field() { echo "${VARIANTS[$1]}" | cut -d'|' -f"$2"; }

# Comma-separated league dirs of every variant EXCEPT $1 (by name) — the
# --league-peers value for a "peers" arm. Dirs may not exist yet; the trainer
# tolerates that (empty pool slice until the peer launches). Only wave-19 arms
# (the f* progress arms) are peered — never an inert wave-9-through-18 dir (the
# x*/y*/z*/a*/b*/c*/d*/e* arms, kept for reference only), and never a 582-format
# runs/sweep3. SOLO arms are excluded BOTH ways: no one peers a solo arm, and a
# solo arm peers no one — this wave those are g1-reground (bot-heavy) and
# g2-curriculum (short-game), kept out of the progress arms' PAST pool so their
# off-distribution snapshots don't dilute the opponent mix.
peer_league_dirs() {
    local self=$1 i name out=""
    for i in "${!VARIANTS[@]}"; do
        name=$(variant_field "$i" 1)
        [[ $name == "$self" ]] && continue
        [[ $(variant_field "$i" 4) == solo ]] && continue
        out+="${out:+,}$SWEEP_DIR/$name/league"
    done
    echo "$out"
}

# Echo the live trainer PID for a run dir, or nothing. Guards against a stale
# pidfile whose PID has been recycled by an unrelated process (a reboot resets
# the PID space): the recorded PID must still be alive AND be a
# train_selfplay.py process whose command line names THIS run dir. Without the
# command-line check we could either wrongly skip a resume (a recycled PID that
# happens to be alive) or, if we launched anyway, end up with two trainers
# writing the same dir.
running_pid() {
    local dir=$1 pidfile=$1/train.pid pid cmdline
    [[ -f $pidfile ]] || return 0
    pid=$(cat "$pidfile" 2>/dev/null) || return 0
    [[ $pid =~ ^[0-9]+$ ]] || return 0
    kill -0 "$pid" 2>/dev/null || return 0
    if [[ -r /proc/$pid/cmdline ]]; then
        cmdline=$(tr '\0' ' ' < "/proc/$pid/cmdline")
    else
        cmdline=$(ps -o args= -p "$pid" 2>/dev/null || true)
    fi
    if [[ $cmdline == *train_selfplay.py* && $cmdline == *"--run-dir $dir"* ]]; then
        echo "$pid"
    fi
    return 0
}

# Echo the num_timesteps recorded inside an sb3 checkpoint zip, or fail (also
# fails on a zip truncated by a kill mid-write, which is what makes the resume
# scan below skip unreadable checkpoints).
zip_steps() {
    "$PY" - "$1" <<'EOF' 2>/dev/null
import json, sys, zipfile
try:
    with zipfile.ZipFile(sys.argv[1]) as z:
        print(json.loads(z.read("data"))["num_timesteps"])
except Exception:
    sys.exit(1)
EOF
}

# Echo "<checkpoint-path-without-.zip> <num_timesteps>" for the furthest-along
# *readable* checkpoint in a run dir, or nothing if there is none. Candidates
# are tried highest-step-first; a truncated checkpoint fails the zip read and
# is skipped in favour of the previous one, so an interrupted run always
# resumes from a clean point.
latest_checkpoint() {
    local dir=$1 zip steps
    while IFS= read -r zip; do
        [[ -n $zip ]] || continue
        steps=$(zip_steps "$zip") || continue
        echo "${zip%.zip} $steps"
        return 0
    done < <(ls "$dir"/ckpt_*_steps.zip 2>/dev/null \
                | sed -E 's/.*ckpt_([0-9]+)_steps\.zip/\1 &/' \
                | sort -k1,1nr | cut -d' ' -f2-)
    return 0
}

# --- format guard ----------------------------------------------------------

# Hard guard: the venv must be built for the 624-format encoding (obs 600 -> 624,
# section 23 per-slot market features). Launching a stale 600-format trainer into
# this epoch's dirs wastes a run; refuse instead. Run 'make develop' after the
# encoding change to rebuild powergrid_py.
check_format() {
    "$PY" - <<'EOF' || { echo "venv is not built for the obs-624 encoding (run 'make develop')" >&2; exit 1; }
from powergrid_env.constants import OBS_SIZE
import powergrid_py, numpy as np
assert OBS_SIZE == 624, f"constants OBS_SIZE={OBS_SIZE}, expected 624"
g = powergrid_py.Game(4, 1)
g.start(["a","b","c","d"], ["red","blue","green","yellow"])
n = np.asarray(g.observation(g.player_ids()[0])).shape[0]
assert n == 624, f"native obs is {n}-wide, expected 624 (stale powergrid_py build)"
EOF
}

# All pre-launch setup for wave 19. Idempotent (skips if its output exists);
# exposed as --prepare so it can be staged on a dev box and synced to the
# training machine. NOT a migration wave — obs stays 624, so the only build is:
#   * CHAMPION_BIN   d4's best_model exported to a PGRLPOL6 .bin (the frozen
#                    --eval opponent). The fork source (FORK_FROM) and the --h2h
#                    yardstick ($BASELINE) are d4's own 624 checkpoint directly,
#                    so nothing else needs building.
prepare() {
    check_format
    mkdir -p "$SWEEP_DIR"

    # Export the wave-18 winner d4 -> a PGRLPOL6 .bin for --eval-opponent. d4's
    # best_model.zip is already 624-format, so this is a plain export (no migrate).
    if [[ ! -f $CHAMPION_BIN ]]; then
        if [[ ! -f ${FORK_FROM}.zip ]]; then
            echo "cannot export eval opponent: no checkpoint at ${FORK_FROM}.zip" >&2
            echo "(set FORK_FROM/CHAMPION_BIN, or sync the d4-sharp-gae run dir)" >&2
            exit 1
        fi
        echo "exporting eval opponent (d4) -> $CHAMPION_BIN"
        # Pin --golden next to the .bin: export_policy.py defaults --golden to
        # assets/policies/expert.golden.json, which would clobber the embedded
        # expert's golden. The eval opponent only needs the .bin.
        "$PY" scripts/export_policy.py --model "$FORK_FROM" --out "$CHAMPION_BIN" \
            --golden "${CHAMPION_BIN%.bin}.golden.json"
    fi
}

list_variants() {
    printf '%-20s %-6s %-14s %-6s %s\n' NAME SEED INIT POP FLAGS
    for i in "${!VARIANTS[@]}"; do
        printf '%-20s %-6s %-14s %-6s %s\n' \
            "$(( i + 1 )). $(variant_field "$i" 1)" \
            "$(variant_field "$i" 2)" \
            "$(variant_field "$i" 3)" \
            "$(variant_field "$i" 4)" \
            "$(variant_field "$i" 6)"
    done
}

status() {
    # NOTE: best= is eval/mean_reward vs 3x the frozen champion (d4-sharp-gae);
    # win_rate = (best+1)/2, par ~ -0.50. Negative values are normal.
    for i in "${!VARIANTS[@]}"; do
        local name dir pid state ckpt best when
        name=$(variant_field "$i" 1); dir="$SWEEP_DIR/$name"
        [[ -d $dir ]] || continue
        pid=$(running_pid "$dir")
        if [[ -n $pid ]]; then
            state="running (pid $pid)"
        elif [[ -f $dir/train.pid ]]; then
            state="stopped"      # pidfile present but no live trainer
        else
            state="idle"
        fi
        ckpt=$(ls "$dir"/ckpt_*_steps.zip 2>/dev/null \
                 | sed -E 's/.*ckpt_([0-9]+)_steps\.zip/\1/' | sort -nr | head -1 || true)
        # The bar file is rewritten only when a new best is hit, so its mtime is
        # when that best happened.
        if [[ -f $dir/best_mean_reward.json ]]; then
            best=$(cat "$dir/best_mean_reward.json")
            when=$(date -r "$dir/best_mean_reward.json" '+%Y-%m-%d %H:%M' 2>/dev/null || echo '-')
        else
            best='-'; when='-'
        fi
        printf '%-20s %-20s steps=%-13s best=%-28s best@=%s\n' \
            "$name" "$state" "${ckpt:--}" "$best" "$when"
    done
}

# ABSOLUTE yardstick: each variant's best_model in seat 0 against three `hard`
# bots — the bar the whole project aims at. The all-bots row gives seat 0's
# structural share (~25% plus seat bias), so read a variant against that, not
# against 0. Saturated for ranking since wave 6 (the field crowds 68-79%);
# kept for wave-end reporting and cross-wave comparability.
compare() {
    local games=${COMPARE_GAMES:-200} seed=${COMPARE_SEED:-12345}
    local det=(); [[ ${COMPARE_DETERMINISTIC:-0} == 1 ]] && det=(--deterministic)
    echo "=== baseline: 4x hard bots ($games games) — seat 0's structural share ==="
    "$PY" scripts/evaluate_lineup.py --games "$games" --seed "$seed" --quiet "${det[@]}" \
        --player hard --player hard --player hard --player hard
    for i in "${!VARIANTS[@]}"; do
        local name model
        name=$(variant_field "$i" 1); model="$SWEEP_DIR/$name/best_model"
        [[ -f ${model}.zip ]] || continue
        echo
        echo "=== $name (seat 0) vs 3x hard ($games games) ==="
        "$PY" scripts/evaluate_lineup.py --games "$games" --seed "$seed" --quiet "${det[@]}" \
            --player "$model" --player hard --player hard --player hard
    done
}

# RELATIVE ranking: each variant in seat 0 against three copies of the frozen
# champion (d4-sharp-gae best_model) — the primary ranking. Above-par here ==
# genuinely past the champion. Measure the mirror par (the self-baseline row)
# before reading small edges; expect ~25 +/- 2%. At wave end, run the FULL
# tiebreak: direct matches between the leaders + a fresh-seed 800-game h2h
# (wave 7's one-shot 400-game samples flipped ranks, and wave 9's seed-12345
# and seed-99999 h2h disagreed at the top).
h2h() {
    local games=${COMPARE_GAMES:-200} seed=${COMPARE_SEED:-12345}
    local det=(); [[ ${COMPARE_DETERMINISTIC:-0} == 1 ]] && det=(--deterministic)
    local base="$SWEEP_DIR/$BASELINE/best_model"
    [[ -f ${base}.zip ]] || { echo "baseline $BASELINE has no best_model (sync $SWEEP_DIR/$BASELINE)" >&2; exit 1; }
    echo "=== self-baseline: 4x $BASELINE ($games games) — mirror par ==="
    "$PY" scripts/evaluate_lineup.py --games "$games" --seed "$seed" --quiet "${det[@]}" \
        --player "$base" --player "$base" --player "$base" --player "$base"
    for i in "${!VARIANTS[@]}"; do
        local name model
        name=$(variant_field "$i" 1); model="$SWEEP_DIR/$name/best_model"
        [[ $name == "$BASELINE" ]] && continue
        [[ -f ${model}.zip ]] || continue
        echo
        echo "=== $name (seat 0) vs 3x $BASELINE ($games games) ==="
        "$PY" scripts/evaluate_lineup.py --games "$games" --seed "$seed" --quiet "${det[@]}" \
            --player "$model" --player "$base" --player "$base" --player "$base"
    done
}

stop_all() {
    for i in "${!VARIANTS[@]}"; do
        local name dir pid
        name=$(variant_field "$i" 1); dir="$SWEEP_DIR/$name"
        pid=$(running_pid "$dir")
        if [[ -n $pid ]]; then
            echo "stopping $name (pid $pid)"
            kill "$pid"
        fi
    done
}

case "${1:-}" in
    --list)    list_variants; exit 0 ;;
    --status)  status;        exit 0 ;;
    --stop)    stop_all;      exit 0 ;;
    --compare) compare;       exit 0 ;;
    --h2h)     h2h;           exit 0 ;;
    --prepare) prepare; echo "wave-18 eval opponent ready in $SWEEP_DIR"; exit 0 ;;
esac

# Which variants to launch (1-based indices; default all).
if (( $# )); then
    SELECTED=("$@")
else
    SELECTED=($(seq 1 ${#VARIANTS[@]}))
fi

[[ -x $PY ]] || { echo "no interpreter at $PY (run 'make develop' first)" >&2; exit 1; }

[[ $DRY_RUN == 1 ]] || prepare

echo "fork source    : $FORK_FROM (wave-18 winner d4 @526M; f1-f6/g1/g2 --resume-from it)"
echo "eval opponent  : $EVAL_OPPONENT (d4 exported; frozen; selects best_model)"
echo "h2h baseline   : $SWEEP_DIR/$BASELINE/best_model (frozen d4 @624)"
echo "fork target    : $TOTAL_TIMESTEPS cumulative (d4 @526M + 300M); clone/scratch budget: $WAVE_STEPS"
echo "sweep dir      : $SWEEP_DIR"
echo "launching      : ${SELECTED[*]}"
echo

mkdir -p "$SWEEP_DIR"

for n in "${SELECTED[@]}"; do
    i=$(( n - 1 ))
    (( i >= 0 && i < ${#VARIANTS[@]} )) || { echo "no variant $n" >&2; exit 1; }

    name=$(variant_field "$i" 1)
    seed=$(variant_field "$i" 2)
    init=$(variant_field "$i" 3)
    pop=$(variant_field "$i" 4)
    why=$(variant_field "$i" 5)
    read -r -a extra <<< "$(variant_field "$i" 6)"
    dir="$SWEEP_DIR/$name"

    # Per-arm fork source: "fork" uses $FORK_FROM, "fork=<stem>" its own.
    fork_src=$FORK_FROM
    if [[ $init == fork=* ]]; then
        fork_src=${init#fork=}
        init=fork
    fi

    # Already running? Never start a second writer on the same run dir. The
    # check confirms the pidfile's PID is genuinely this variant's trainer, so
    # a stale/recycled PID neither blocks a needed resume nor risks a duplicate.
    live=$(running_pid "$dir")
    if [[ -n $live ]]; then
        echo "skip $name: already running (pid $live)"
        continue
    fi

    # No eval-metric migration needed: the eval opponent changed (wave-18 frozen
    # b1 -> the new champion d4), but every wave-19 arm is a fresh dir (f*/g*)
    # with no stored best bar, so nothing carries a bar earned against the old
    # opponent. All arms' best bars are earned against d4 from their first eval.

    # Per-arm cumulative target. Fork/resume arms aim at TOTAL_TIMESTEPS (the
    # wave's cumulative budget). A fresh "clone" or "scratch" arm starts at 0
    # steps, so its target is a single per-wave budget (WAVE_STEPS) — otherwise
    # it would run longer than the forks' increment and gate the whole sweep.
    # Using a target (not a hardcoded TOTAL_TIMESTEPS) keeps idempotent relaunch
    # correct: a half-trained clone/scratch arm resumes to WAVE_STEPS.
    if [[ $init == clone || $init == scratch ]]; then target=$WAVE_STEPS; else target=$TOTAL_TIMESTEPS; fi

    # Auto-resume: continue from the arm's own furthest readable checkpoint.
    # Only a fork/clone arm's very first launch uses its fork source; a
    # continuation arm with no checkpoint is an error, not a fresh start.
    start_args=()
    ckpt_stem=""; done_steps=""
    read -r ckpt_stem done_steps < <(latest_checkpoint "$dir") || true
    if [[ -n $ckpt_stem ]]; then
        steps=$(( target - done_steps ))
        if (( steps <= 0 )); then
            echo "skip $name: already at $done_steps >= target $target timesteps"
            continue
        fi
        start_args=(--resume-from "$ckpt_stem")
        echo "resuming $name from $(basename "$ckpt_stem").zip @ $done_steps (+$steps)"
    elif [[ $init == fork ]]; then
        if [[ ! -f ${fork_src}.zip ]]; then
            echo "cannot fork $name: no checkpoint at ${fork_src}.zip" >&2
            echo "(set FORK_FROM, or sync the fork source's run dir first)" >&2
            exit 1
        fi
        fork_steps=$(zip_steps "${fork_src}.zip") || {
            echo "cannot fork $name: ${fork_src}.zip is unreadable" >&2; exit 1; }
        steps=$(( target - fork_steps ))
        if (( steps <= 0 )); then
            echo "skip $name: fork point already at $fork_steps >= target $target" >&2
            continue
        fi
        start_args=(--resume-from "$fork_src")
        echo "forking $name from $(basename "$fork_src").zip @ $fork_steps (+$steps)"
    elif [[ $init == clone ]]; then
        # Fresh warm-start from a behavior clone (--init-policy-from lives in the
        # arm's extra flags). No --resume-from, so the trainer builds a fresh
        # model at the extra's --net-width and resets the step counter. Gets a
        # fixed per-wave budget (not the cumulative TOTAL_TIMESTEPS) because it
        # starts at 0 and would otherwise run ~4x longer than the forks.
        clone_path=""; prev=""
        for e in "${extra[@]}"; do
            [[ $prev == --init-policy-from ]] && clone_path=$e
            prev=$e
        done
        if [[ -z $clone_path || ! -f $clone_path ]]; then
            echo "cannot clone-init $name: --init-policy-from path missing/unreadable ($clone_path)" >&2
            echo "(run: python -m alphazero.pretrain --net-width <W> --export $clone_path)" >&2
            exit 1
        fi
        steps=$target   # WAVE_STEPS; fresh from 0
        start_args=()   # fresh run
        echo "clone-init $name (fresh) from $clone_path (+$steps)"
    elif [[ $init == scratch ]]; then
        # From-scratch run: a randomly-initialised net (no --resume-from, no
        # --init-policy-from). The trainer builds a fresh model at --net-width
        # (COMMON's, or an arm override) and resets the step counter. Gets the
        # per-wave budget (WAVE_STEPS) like a clone arm.
        steps=$target   # WAVE_STEPS; fresh from 0
        start_args=()   # fresh run, random init
        echo "scratch-init $name (random init, fresh) (+$steps)"
    else
        echo "refusing to start $name: it continues an earlier run but $dir has no" >&2
        echo "readable checkpoint. Sync the earlier run dir (or fix SWEEP_DIR)." >&2
        exit 1
    fi

    # Population wiring: peers arms sample every other variant's league dir.
    if [[ $pop == peers ]]; then
        extra+=(--league-peers "$(peer_league_dirs "$name")")
    fi

    cmd=("$PY" scripts/train_selfplay.py
         "${COMMON[@]}"
         --run-dir "$dir"
         --total-timesteps "$steps"
         --seed "$seed"
         "${start_args[@]}"
         "${extra[@]}")

    if [[ $DRY_RUN == 1 ]]; then
        echo "[dry-run] $name:"; printf '  %q' "${cmd[@]}"; echo; continue
    fi

    mkdir -p "$dir"
    # Append (not overwrite): keep every launch's provenance across resumes.
    {
        echo
        echo "# $name — $why"
        echo "# launched: $(date -Is)  init: $init  pop: $pop  target: $TOTAL_TIMESTEPS cumulative"
        printf '%q ' "${cmd[@]}"; echo
    } >> "$dir/variant.txt"

    OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS \
    OPENBLAS_NUM_THREADS=$THREADS NUMEXPR_NUM_THREADS=$THREADS \
        nohup nice -n "$NICE" "${cmd[@]}" >> "$dir/train.log" 2>&1 &
    echo $! > "$dir/train.pid"
    echo "started $name (pid $!, seed $seed) -> $dir"
    echo "  $why"

    # Stagger startup: eight processes importing torch and building envs at the
    # same instant just thrashes.
    (( n == ${SELECTED[-1]} )) || sleep "$STAGGER"
done

cat <<EOF

Monitor:
  ./scripts/sweep_selfplay.sh --status     # best= is vs the frozen champion: win = (best+1)/2, par ~ -0.50
  tail -f $SWEEP_DIR/d4-sharp-gae/train.log
  $PY -m tensorboard.main --logdir $SWEEP_DIR      # league/peer_size, eval/mean_reward
  $PY scripts/run_report.py $SWEEP_DIR/d4-sharp-gae
Rank the variants:
  ./scripts/sweep_selfplay.sh --compare    # absolute: vs 3x hard bots (reporting; saturated)
  ./scripts/sweep_selfplay.sh --h2h        # relative: vs 3x the frozen $BASELINE best (primary ranking)
Stop everything:
  ./scripts/sweep_selfplay.sh --stop
EOF
