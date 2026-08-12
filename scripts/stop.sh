#!/usr/bin/env bash
#
# Stops the VoxSearch services running on this machine.
#
# Only processes whose working directory is inside this project are touched, so an unrelated
# uvicorn holding 8001 is reported and left alone rather than killed.

set -uo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

use_docker=0
targets=""

usage() {
  cat <<'EOF'
Usage: scripts/stop.sh [options] [service ...]

Services: api frontend mlflow
  With none named, stops every project service that is running: api, frontend, mlflow.

Options:
  --kill           Skip the grace period and SIGKILL immediately
  --docker         Stop the Docker Compose stack instead of local processes
  --status         Report what is running, then exit
  --force          Stop even with ingestion in flight, and skip the prompt
  -h, --help       This message

Examples:
  scripts/stop.sh                    stop the application
  scripts/stop.sh mlflow             stop just MLflow
  scripts/start.sh                   start it back up

Equivalent to `scripts/restart.sh --stop`, which is kept for symmetry with that script.
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --kill)        STOP_TIMEOUT=0 ;;
    --docker)      use_docker=1 ;;
    --status)      print_status; exit 0 ;;
    --force)       force=1 ;;
    -h|--help)     usage; exit 0 ;;
    -*)            usage >&2; die "unknown option: $1" ;;
    *)
      is_service "$1" || { usage >&2; die "unknown service: $1"; }
      targets="$targets $1"
      ;;
  esac
  shift
done
targets="$(printf '%s\n' $targets | sort -u | tr '\n' ' ')"

if [ "$use_docker" -eq 1 ]; then
  docker info >/dev/null 2>&1 || die "the Docker daemon is not reachable; start Docker Desktop first"
  say "compose: stopping${targets:+ $targets}"
  docker compose stop $targets
  exit $?
fi

# Nothing named: stop whatever is up. Naming a service that is already down is harmless, but
# sweeping in the ones that are down makes the output read as though work was done.
if [ -z "$(printf '%s' "$targets" | tr -d ' ')" ]; then
  for svc in $MANAGED; do
    running "$svc" && targets="$targets $svc"
  done
  if [ -z "$(printf '%s' "$targets" | tr -d ' ')" ]; then
    say "nothing running."
    exit 0
  fi
fi

guard_ingestion "$targets" "stopping"

say "stopping:$(printf ' %s' $targets)"
for svc in $targets; do
  stop_service "$svc"
done

# A service that refused to die leaves its port held, and the next start would fail with a
# confusing bind error rather than pointing back here.
survivors=""
for svc in $targets; do
  running "$svc" && survivors="$survivors $svc"
done
if [ -n "$(printf '%s' "$survivors" | tr -d ' ')" ]; then
  warn "still running:$(printf ' %s' $survivors)"
  exit 1
fi

say "done."
