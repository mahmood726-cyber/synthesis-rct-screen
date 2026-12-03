#!/usr/bin/env bash
# Waits for a Kaggle token, then: private dataset -> GPU kernel -> poll -> download outputs.
# Never prints credentials (only the username, which is not secret). Logs to $WORK/watch.log.
# Usage: kaggle/watch_and_run.sh <pairs_dir> <work_dir> [--user NAME]
set -u
PAIRS=$1; WORK=$2; shift 2; USERARG="$*"
REPO=$(cd "$(dirname "$0")/.." && pwd)
KJSON="$HOME/.kaggle/kaggle.json"; KTOK="$HOME/.kaggle/access_token"
mkdir -p "$WORK"; LOG="$WORK/watch.log"
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
K() { python -m kaggle "$@" 2>&1; }
# kaggle CLI names its resumable-upload state file by replacing only os.sep and ':' in the
# folder path; a Git Bash path (F:/x/y) keeps '/' and points at a missing directory. Always
# hand the CLI Windows-native paths on Windows.
winpath() { if command -v cygpath >/dev/null 2>&1; then cygpath -w "$1"; else echo "$1"; fi; }

say "waiting for $KJSON (or access_token with --user)"
for i in $(seq 1 720); do                       # up to 24 h, every 2 min
  if [ -f "$KJSON" ] || { [ -f "$KTOK" ] && [ -n "$USERARG" ]; }; then break; fi
  if [ -f "$KTOK" ] && [ -z "$USERARG" ]; then say "STOP: access_token found but no --user given (new-style tokens carry no username)"; exit 3; fi
  sleep 120
done
[ -f "$KJSON" ] || [ -f "$KTOK" ] || { say "STOP: no token after 24 h"; exit 4; }

say "token present; preparing dataset + kernel"
OUT=$(cd "$REPO" && python scripts/kaggle_prepare.py --pairs-dir "$PAIRS" --work "$WORK/pkg" $USERARG 2>&1) \
  || { say "STOP: prepare failed: $(echo "$OUT" | tail -3)"; exit 5; }
USER=$(echo "$OUT" | python -c "import json,sys; print(json.load(sys.stdin)['user'])")
SLUG="$USER/srs-gate2-pairs"; KSLUG="$USER/srs-gate2-train"
say "prepared for user $USER: $(echo "$OUT" | python -c "import json,sys; d=json.load(sys.stdin); print({k: d[k] for k in ('pairs','train_pairs','max_steps','code_sha')})")"

R=$(K datasets create -p "$(winpath "$WORK/pkg/dataset")" -r skip)   # private: no -u/--public; NOT -q (the success check reads the CLI message)
echo "$R" >> "$LOG"
if ! echo "$R" | grep -qi "success\|created\|already exists\|in progress"; then
  say "STOP: dataset create did not report success (see log)"; exit 6
fi
for i in $(seq 1 60); do
  S=$(K datasets status "$SLUG"); say "dataset status: $S"
  echo "$S" | grep -qi "ready" && break
  echo "$S" | grep -qi "error\|failed" && { say "STOP: dataset failed"; exit 7; }
  sleep 30
done
echo "$S" | grep -qi "ready" || { say "STOP: dataset not ready after 30 min"; exit 8; }

P=$(K kernels push -p "$(winpath "$WORK/pkg/kernel")"); echo "$P" >> "$LOG"
echo "$P" | grep -qi "successfully pushed\|version" || { say "STOP: kernel push did not report success"; exit 9; }
say "kernel pushed: $KSLUG"

for i in $(seq 1 90); do                        # 15 h max, every 10 min
  S=$(K kernels status "$KSLUG"); say "kernel status: $S"
  echo "$S" | grep -qi "complete" && break
  echo "$S" | grep -qi "error\|cancel" && break
  sleep 600
done
mkdir -p "$WORK/output"
K kernels output "$KSLUG" -p "$(winpath "$WORK/output")" >> "$LOG"
if [ -f "$WORK/output/run_manifest.json" ]; then
  say "outputs downloaded: $(python -c "import json; m=json.load(open('$WORK/output/run_manifest.json')); print({k: m.get(k) for k in ('gpu','torch','transformers','fatal')}, {n: (v.get('status') or v.get('exit')) for n, v in m['members'].items()})")"
else
  say "STOP: no run_manifest.json in kernel output (kernel may have failed before writing it)"; exit 10
fi
