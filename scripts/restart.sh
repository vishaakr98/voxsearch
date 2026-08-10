#!/usr/bin/env bash
#
# Restarts the VoxSearch services running on this machine. Use scripts/start.sh to bring the
# application up from cold; this one is for reloading code into a stack that is already there.

set -uo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

do_stop_only=0
do_status=0
use_docker=0
with_ollama=0
do_all=0
targets=""

usage() {
  cat <<'EOF'
Usage: scripts/restart.sh [options] [service ...]

Services: api frontend mlflow ollama

  Named explicitly, a service is restarted whether or not it is already up.
  Named nothing, every project service currently running is restarted -- and if
  none are, api and frontend are started.

Options:
  --all            Act on api, frontend and mlflow whether or not they are up
  --status         Report what is running, then exit
  --stop           Stop the services; do not start them again
  --docker         Act on the Docker Compose stack instead of local processes
  --with-ollama    (disabled for restart) Ollama is not started by these scripts any more
  --force          Act even with ingestion in flight, and skip the prompt
  --no-wait        Return as soon as the processes are spawned
  -h, --help       This message

Examples:
  scripts/restart.sh                 reload whatever is currently up
  scripts/restart.sh api             reload just the API
  scripts/restart.sh --all           restart the whole local stack
  scripts/restart.sh --stop          shut everything down
EOF
}

docker_stack() {
  docker info >/dev/null 2>&1 || die "the Docker daemon is not reachable; start Docker Desktop first"

  if [ "$do_status" -eq 1 ]; then
    docker compose ps
    return 0
  fi
  if [ "$do_stop_only" -eq 1 ]; then
    say "compose: stopping"
    docker compose stop || return 1
    return 0
  fi

  # `restart` only touches containers that exist, so a stack that was never brought up would
  # silently do nothing.
  if [ -n "$(docker compose ps -q 2>/dev/null)" ]; then
    say "compose: restarting${targets:+ $targets}"
    docker compose restart $targets || return 1
  else
    say "compose: nothing up yet, starting${targets:+ $targets}"
    docker compose up -d $targets || return 1
  fi
  # Reported for the operator, but its status is not the one that matters — `ps` succeeds even
  # when the stack it is describing failed to come up.
  docker compose ps
  return 0
}

while [ $# -gt 0 ]; do
  case "$1" in
    --all)         do_all=1 ;;
    --status)      do_status=1 ;;
    --stop)        do_stop_only=1 ;;
    --docker)      use_docker=1 ;;
    --with-ollama) with_ollama=1 ;;
    --force)       force=1 ;;
    --no-wait)     wait_ready=0 ;;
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
  docker_stack
  exit $?
fi

if [ "$do_status" -eq 1 ]; then
  print_status
  exit 0
fi

# Stopping needs no interpreter. Checking first would refuse to shut down a stack still holding
# the ports at exactly the moment the virtualenv is being rebuilt.
[ "$do_stop_only" -eq 1 ] || [ -x "$PY" ] || \
  die "$PY not found; create the virtualenv first (see README)"

# Nothing named: restart whatever is up. That is the common case -- the ports are occupied by
# a previous run and the point is to reload the code, not to choose a topology.
if [ "$do_all" -eq 1 ] && [ -z "$(printf '%s' "$targets" | tr -d ' ')" ]; then
  targets="$MANAGED"
elif [ -z "$(printf '%s' "$targets" | tr -d ' ')" ]; then
  skipped=""
  for svc in $MANAGED; do
    if running "$svc"; then targets="$targets $svc"; else skipped="$skipped $svc"; fi
  done
  if [ "$with_ollama" -eq 1 ]; then
    targets="$targets ollama"
  fi
  if [ -z "$(printf '%s' "$targets" | tr -d ' ')" ]; then
    if [ "$do_stop_only" -eq 1 ]; then
      say "nothing running."
      exit 0
    fi
    say "nothing running; starting $DEFAULT_START"
    targets="$DEFAULT_START"
  elif [ -n "$(printf '%s' "$skipped" | tr -d ' ')" ]; then
    # Restarting only what is up is the contract, but a half-dead stack looks like a bug
    # unless the services being passed over are named.
    say "down, left alone:$(printf ' %s' $skipped)  (use --all or name them)"
  fi
fi

if [ "$do_stop_only" -eq 1 ]; then
  guard_ingestion "$targets" "stopping"
  say "stopping:$(printf ' %s' $targets)"
else
  guard_ingestion "$targets" "restarting"
  say "restarting:$(printf ' %s' $targets)"
fi

failed=""
for svc in $targets; do
  if [ "$svc" = ollama ]; then
    # Stopping stays live — with the provider on OpenAI, stopping Ollama is the useful
    # direction. Starting it is what this configuration is avoiding.
    if [ "$do_stop_only" -eq 1 ]; then
      ollama_stop
    else
      # ollama_restart || failed="$failed ollama"
      warn "  ollama: restart disabled in this configuration; use scripts/stop.sh --with-ollama"
    fi
    continue
  fi
  if ! stop_service "$svc"; then
    failed="$failed $svc"
    continue
  fi
  [ "$do_stop_only" -eq 1 ] && continue
  start_service "$svc" || failed="$failed $svc"
done

if [ -n "$(printf '%s' "$failed" | tr -d ' ')" ]; then
  warn "did not come up healthy:$(printf ' %s' $failed)"
  exit 1
fi

say "done."
