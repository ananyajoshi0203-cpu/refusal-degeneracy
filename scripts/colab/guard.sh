#!/bin/bash
# Runs locally beside a chain started by launch.sh. Every <seconds> it copies the run's small
# result files (JSON, CSV, reply JSONL, stage checkpoints, run.log) off the VM, and once the
# Colab balance drops below <reserve> units it copies them a last time and stops the session:
# when the units run out Colab deletes the VM, so without this every result not yet copied is
# lost. It also stops the session when the chain writes exit_code, so a finished run does not
# keep billing; set KEEP=1 to leave it running. A free-tier VM can be reclaimed at any time;
# when the session is missing from $GONE_AFTER listings in a row the guard exits 2, and
# launch.sh with RESUME=<local dir> continues the chain from there. One listing is not enough:
# a failed or partial `colab sessions` call looks the same as a session that is gone.
# Usage: guard.sh <session> <VM results root> <local dir> [reserve units] [seconds]
set -uo pipefail
session=$1
remote=$2
dest=$3
reserve=${4:-10}
seconds=${5:-600}
gone_after=${GONE_AFTER:-3}
retry_seconds=${RETRY_SECONDS:-60}
misses=0
call_seconds=${CALL_SECONDS:-180}
colab_bin=$(command -v colab)

colab() {  # `colab exec` can hang for hours past its own --timeout; a stuck call must not stall the guard
  perl -e 'alarm shift; exec @ARGV' "$call_seconds" "$colab_bin" "$@"
}

pull() {
  printf '%s\n' "!find $remote -type f \( -name '*.json' -o -name '*.csv' -o -name '*.jsonl' -o -name '*_stage.pt' -o -name run.log -o -name exit_code \)" |
    colab exec -s "$session" --timeout 90 2>/dev/null | grep "^$remote/" | while read -r path; do
      mkdir -p "$dest/$(dirname "${path#"$remote"/}")"
      colab download -s "$session" "$path" "$dest/${path#"$remote"/}" >/dev/null 2>&1
    done
}

balance() {
  colab usage 2>/dev/null | awk '/balance/ {print $3}'
}

stop() {
  pull
  [ "${KEEP:-0}" = 1 ] || colab stop -s "$session"
}

while true; do
  if colab sessions 2>/dev/null | grep -q "^\[$session\]"; then
    misses=0
  else
    misses=$((misses + 1))
    echo "$(date '+%F %T') session $session not listed ($misses of $gone_after)"
    if [ "$misses" -ge "$gone_after" ]; then
      echo "$(date '+%F %T') session $session is gone; relaunch with RESUME=$dest"
      exit 2
    fi
    sleep "$retry_seconds"
    continue
  fi
  pull
  units=$(balance)
  echo "$(date '+%F %T') balance ${units:-unknown}; $(tail -c 120 "$dest/run.log" 2>/dev/null | tr '\r\n' '  ' | tail -c 100)"
  if [ -f "$dest/exit_code" ]; then
    echo "chain finished with exit code $(cat "$dest/exit_code")"
    stop
    exit 0
  fi
  if [ -n "$units" ] && awk -v u="$units" -v r="$reserve" 'BEGIN {exit !(u < r)}'; then
    echo "balance $units is below the $reserve-unit reserve; stopping before Colab deletes the VM"
    stop
    exit 1
  fi
  sleep "$seconds"
done
