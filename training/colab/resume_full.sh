#!/usr/bin/env bash
# Resume (or start) one full training run on a GPU session that already exists, unattended: code sync, restore
# with a Drive check (prepare_bg.sh), an ONNX of the epochs done so far (full_train bank), dry-run check, launch,
# then a watcher for this session. Run it on the always-on server right after `colab new -s SESSION --gpu L4`;
# the Drive sign-in (colab drivemount -s SESSION) must follow within DRIVE_MINUTES (any time: the script waits
# for the mount before it sends anything else to the kernel).
#
# Usage: training/colab/resume_full.sh SESSION RUN UNITS_PER_HOUR [FLOOR] [BATCH] [DRIVE_MINUTES]
#   e.g. setsid nohup training/colab/resume_full.sh hgfull-s3 joints-yolo26s-full 2.73 44.5 64 20 \
#          > training/colab/logs/resume-hgfull-s3.log 2>&1 < /dev/null &
# Ends with RESUME_STARTED (training and watcher running, watcher log training/colab/logs/watch-SESSION.log) or
# RESUME_FAILED. Every failure stops the session, so nothing bills unwatched. The bank step is best effort: when
# it fails, training still starts (the checkpoint stays on Drive either way).
set -uo pipefail
[ -d "$HOME/bin" ] && PATH="$HOME/bin:$PATH"
SESSION="$1"; RUN="$2"; UPH="$3"; FLOOR="${4:-44.5}"; BATCH="${5:-64}"; DRIVE_MINUTES="${6:-20}"
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO"
say() { echo "$(date -u +%H:%M) $*"; }
stop_session() {  # retried: a session that failed to stop bills with nothing watching it
  for _ in 1 2 3 4 5; do
    timeout 120 colab stop -s "$SESSION" </dev/null >/dev/null 2>&1
    sleep 10
    colab sessions </dev/null 2>&1 | grep -q "\[$SESSION\]" || { say "$SESSION stopped"; return 0; }
  done
  say "COULD NOT STOP $SESSION: IT IS STILL BILLING (colab stop -s $SESSION)"; return 1
}
fail() {
  say "$1: stopping $SESSION"
  stop_session
  echo RESUME_FAILED; exit 1
}
module() {  # run `python -m <args>` on the VM through module_cell.py; its last line is "exit N"
  timeout "$1" colab exec -s "$SESSION" -f training/colab/module_cell.py --timeout 0 --env HG_CMD="$2" </dev/null 2>&1 \
    | grep -v '^\[colab\]'
}

# Drive first: `colab drivemount` holds the kernel until the browser sign-in ends, and a code sync queued
# behind it would time out. The check cell is sent with the exec (no synced code needed); prepare_bg.sh checks again.
drive_end=$(( $(date +%s) + DRIVE_MINUTES * 60 ))
say "waiting up to $DRIVE_MINUTES min for the Drive sign-in (colab drivemount -s $SESSION)"
while :; do
  out="$(timeout 120 colab exec -s "$SESSION" -f training/colab/prepare_bg.py --timeout 90 --env HG_PREP=drive </dev/null 2>&1)"
  grep -q "DRIVE=yes" <<<"$out" && break
  [ "$(date +%s)" -ge "$drive_end" ] && fail "Drive not mounted after $DRIVE_MINUTES min"
  sleep 30
done
say "Drive mounted"
training/colab/sync_code.sh "$SESSION" || fail "code sync failed"
training/colab/prepare_bg.sh "$SESSION" 90 "$DRIVE_MINUTES" || fail "restore failed or did not finish"

bank="$(module 1800 "training.full_train bank --run $RUN")"
if grep -q '^BANKED' <<<"$bank"; then say "$(grep -m1 '^BANKED' <<<"$bank" | cut -c1-240)"
else say "bank failed (training starts anyway):"; tail -5 <<<"$bank"; fi

X="--run $RUN --units-per-hour $UPH --batch $BATCH"
check="$(module 1200 "training.full_train check $X")"
tail -15 <<<"$check"
grep -q '^exit 0' <<<"$check" || fail "check failed: not launching"

HG_RUNNER=training.full_train HG_EXTRA="$X" training/colab/launch.sh "$SESSION" "$FLOOR" 2 "$UPH" || fail "launch failed"
sleep 90
pgrep -f "colab exec -s $SESSION -f .*run_cell.py" >/dev/null \
  || { tail -5 "training/colab/logs/$SESSION.keepalive.log"; fail "the keep-alive client is not running"; }
setsid nohup python3 training/colab/watch.py --sessions "$SESSION" --floor "$FLOOR" --max-relaunches 60 --pull-onnx \
  > "training/colab/logs/watch-$SESSION.log" 2>&1 < /dev/null &
watcher=$!
sleep 20
kill -0 "$watcher" 2>/dev/null || { tail -5 "training/colab/logs/watch-$SESSION.log"; fail "the watcher exited"; }
say "keep-alive running, watcher pid $watcher (training/colab/logs/watch-$SESSION.log)"
echo RESUME_STARTED
