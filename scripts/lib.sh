#!/usr/bin/env bash
#
# Shared machinery for scripts/start.sh and scripts/restart.sh. Not executable on its own.
#
# A process belongs to this project only if its working directory is inside the project root.
# Matching on the port alone would let these scripts kill an unrelated uvicorn that happens to
# hold 8001; matching on the command alone would catch a second checkout of this repo.
#
# Written for the bash that ships with macOS (3.2), so no mapfile and no associative arrays.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT" || exit 1

PY="${VOXSEARCH_PY:-.venv/bin/python}"
LOG_DIR="${VOXSEARCH_LOG_DIR:-logs}"
DB="${VOXSEARCH_DATABASE_PATH:-data/voxsearch.db}"

MANAGED="api frontend mlflow"   # ollama is deliberately not here: a shared service, and
                                # currently not started at all — the provider is OpenAI
DEFAULT_START="api frontend"    # the pair that constitutes "the application"

STOP_TIMEOUT="${STOP_TIMEOUT:-15}"    # seconds to wait after SIGTERM before SIGKILL
READY_TIMEOUT="${READY_TIMEOUT:-120}" # seconds to wait for a health probe; the API loads the
                                      # embedding model before it binds, which is not quick

# Overridden by each script's argument parsing.
wait_ready=1
force=0

say()  { printf '%s\n' "$*"; }
warn() { printf '%s\n' "$*" >&2; }
die()  { printf 'error: %s\n' "$*" >&2; exit 1; }

# ---------------------------------------------------------------- service table

port_of() {
  case "$1" in
    api) echo 8001 ;; frontend) echo 8501 ;; mlflow) echo 5001 ;; ollama) echo 11434 ;;
  esac
}

# Path that answers 200 once the service is genuinely serving. A bound port is not enough:
# uvicorn binds before the first request can be handled, and Streamlit serves its own port
# while still initialising.
probe_of() {
  case "$1" in
    api) echo /health ;; frontend) echo /_stcore/health ;; mlflow) echo /health ;;
    ollama) echo / ;;
  esac
}

# Seconds to allow one probe. The API gets far more than the rest because /health reports on
# Ollama, which means a synchronous call out to it, and because transcription saturates the CPU
# for hours at a time. Answering slowly under load is not the same as being dead, and treating
# it as such is how a healthy API with an ingestion in flight gets replaced.
probe_timeout_of() {
  case "$1" in
    api) echo 20 ;; *) echo 3 ;;
  esac
}

command_of() {
  case "$1" in
    api)      echo "$PY -m uvicorn app.main:app --port 8001" ;;
    frontend) echo "$PY -m streamlit run frontend/app.py --server.port 8501 --server.headless true" ;;
    mlflow)   echo ".venv/bin/mlflow ui --port 5001" ;;
  esac
}

# Deliberately narrow: the substring identifies this project's invocation, so a stray
# `uvicorn somethingelse:app` is never a candidate in the first place.
pattern_of() {
  case "$1" in
    api)      echo "uvicorn app.main:app" ;;
    frontend) echo "streamlit run frontend/app.py" ;;
    mlflow)   echo "mlflow ui" ;;
  esac
}

url_of() {
  case "$1" in
    api) echo "http://localhost:8001/docs" ;;
    frontend) echo "http://localhost:8501" ;;
    mlflow) echo "http://localhost:5001" ;;
    ollama) echo "http://localhost:11434" ;;
  esac
}

is_service() {
  case "$1" in api|frontend|mlflow|ollama) return 0 ;; *) return 1 ;; esac
}

# ---------------------------------------------------------------- discovery

listeners() { lsof -nP -iTCP:"$1" -sTCP:LISTEN -t 2>/dev/null | sort -u; }

proc_cwd() { lsof -a -p "$1" -d cwd -Fn 2>/dev/null | sed -n 's/^n//p' | head -1; }

pgid_of() { ps -o pgid= -p "$1" 2>/dev/null | tr -d ' '; }
OUR_PGID="$(pgid_of $$)"

owned_here() {
  local cwd
  cwd="$(proc_cwd "$1")"
  [ -n "$cwd" ] && case "$cwd" in "$ROOT"|"$ROOT"/*) return 0 ;; esac
  return 1
}

descendants() {
  local child
  for child in $(pgrep -P "$1" 2>/dev/null); do
    printf '%s\n' "$child"
    descendants "$child"
  done
}

# Signals the whole process group when the process leads one, which every service started by
# these scripts does. `mlflow ui` alone fans out to a uvicorn parent, four workers, a job
# runner and seven queue consumers. Walking children from a PID cannot reach consumers whose
# parent has already died -- they reparent to init -- and those survive as orphans still
# holding the port. The process group outlives that reparenting, so it is the reliable handle.
#
# Falls back to a PID-and-descendants walk for a non-leader, and never signals our own group.
signal_service() {
  local sig="$1" pid pgid
  shift
  for pid in "$@"; do
    pgid="$(pgid_of "$pid")"
    if [ -n "$pgid" ] && [ "$pgid" = "$pid" ] && [ "$pgid" != "$OUR_PGID" ]; then
      kill -"$sig" -- "-$pgid" 2>/dev/null
    else
      kill -"$sig" "$pid" $(descendants "$pid") 2>/dev/null
    fi
  done
  return 0
}

pids_for() {
  local svc="$1" pid found=""
  for pid in $( { listeners "$(port_of "$svc")"; pgrep -f "$(pattern_of "$svc")" 2>/dev/null; } | sort -u ); do
    [ "$pid" = "$$" ] && continue
    [ "$pid" = "${PPID:-0}" ] && continue
    owned_here "$pid" || continue
    found="$found $pid"
  done
  printf '%s\n' $found
}

running() { [ -n "$(pids_for "$1")" ]; }

serving() {
  curl -fsS -m "$(probe_timeout_of "$1")" -o /dev/null \
    "http://localhost:$(port_of "$1")$(probe_of "$1")" 2>/dev/null
}

# Waits for the service we just spawned to serve. The PID matters: a healthy port alone can
# mean an orphan from a previous run answered, which would report success for a process that
# is about to be reaped.
probe_ready() {
  local svc="$1" spawned="$2" deadline=$(( $(date +%s) + READY_TIMEOUT ))
  while [ "$(date +%s)" -lt "$deadline" ]; do
    kill -0 "$spawned" 2>/dev/null || return 2   # died; waiting out the clock tells us nothing
    serving "$svc" && return 0
    sleep 1
  done
  return 1
}

# ---------------------------------------------------------------- safety

# Background ingestion runs inside the API process, so stopping it kills any transcription in
# flight and the job is marked failed at the next startup. Worth a prompt: a long upload can
# be an hour of work.
guard_ingestion() {
  local targets="$1" verb="$2" count reply
  case " $targets " in *" api "*) ;; *) return 0 ;; esac
  running api || return 0
  [ -f "$DB" ] || return 0
  count="$(sqlite3 "$DB" "SELECT count(*) FROM jobs WHERE status IN ('queued','running');" 2>/dev/null)"
  case "$count" in ''|0) return 0 ;; esac

  warn "$count ingestion job(s) still in flight; ${verb} the API will fail them."
  if [ "$force" -eq 1 ]; then
    warn "continuing anyway (--force)"
    return 0
  fi
  [ -t 0 ] || die "refusing to interrupt them without a terminal to ask; pass --force to override"
  printf 'Continue anyway? [y/N] '
  read -r reply
  case "$reply" in y|Y|yes|YES) return 0 ;; *) die "aborted" ;; esac
}

# ---------------------------------------------------------------- stop / start

stop_service() {
  local svc="$1" pids
  pids="$(pids_for "$svc")"
  if [ -z "$pids" ]; then
    say "  $svc: not running"
    return 0
  fi

  say "  $svc: stopping$(printf ' %s' $pids)"
  signal_service TERM $pids

  local deadline=$(( $(date +%s) + STOP_TIMEOUT ))
  while [ "$(date +%s)" -lt "$deadline" ]; do
    if [ -z "$(pids_for "$svc")" ]; then
      # A tree killed mid-startup can spawn one more child after the last one is reaped, so
      # an empty reading is confirmed a second later rather than trusted immediately.
      sleep 1
      pids="$(pids_for "$svc")"
      [ -z "$pids" ] && return 0
      say "  $svc: late arrival$(printf ' %s' $pids), stopping too"
      signal_service TERM $pids
      continue
    fi
    sleep 1
  done

  pids="$(pids_for "$svc")"
  if [ -n "$pids" ]; then
    warn "  $svc: still up after ${STOP_TIMEOUT}s, sending SIGKILL"
    signal_service KILL $pids
    sleep 1
    # SIGKILL is not refusable, but it is not instant either: a process wedged in uninterruptible
    # I/O stays until it returns. Reporting success here would have the caller start a replacement
    # that cannot bind the port, so the failure is passed up instead.
    pids="$(pids_for "$svc")"
    if [ -n "$pids" ]; then
      warn "  $svc: survived SIGKILL$(printf ' %s' $pids); leaving it alone"
      return 1
    fi
  fi
  return 0
}

start_service() {
  local svc="$1" cmd log spawned squatters
  cmd="$(command_of "$svc")"
  log="$LOG_DIR/$svc.log"
  mkdir -p "$LOG_DIR"

  # Anything owned by this project is stopped by the time we get here, so whatever still holds
  # the port belongs to someone else and this service is not going to serve on it.
  squatters="$(listeners "$(port_of "$svc")")"
  if [ -n "$squatters" ]; then
    warn "  $svc: port $(port_of "$svc") is held by pid$(printf ' %s' $squatters) outside this project"
  fi

  printf '\n==== %s: %s ====\n' "$svc" "$(date '+%Y-%m-%d %H:%M:%S')" >>"$log"

  # Job control puts the child in its own process group, which is what lets a later stop
  # signal the whole tree instead of chasing children one at a time.
  set -m
  nohup $cmd >>"$log" 2>&1 &
  spawned=$!
  set +m
  say "  $svc: starting pid $spawned -> $log"

  [ "$wait_ready" -eq 1 ] || return 0
  probe_ready "$svc" "$spawned"
  case $? in
    0) say "  $svc: ready on $(port_of "$svc")"; return 0 ;;
    2) warn "  $svc: exited during startup -- see $log"; return 1 ;;
    *) warn "  $svc: no healthy response within ${READY_TIMEOUT}s -- see $log"; return 1 ;;
  esac
}

# ---------------------------------------------------------------- ollama
#
# Ollama is a shared, launchd-managed service holding gigabytes of weights, not an instance of
# this project. Both scripts leave it alone unless asked, and go through brew when brew owns
# it, so the change survives instead of being undone by launchd.

ollama_brew_managed() { brew services list 2>/dev/null | grep -q '^ollama '; }

# The one signal path that cannot use the cwd rule, since Ollama does not run from this project.
# The command name stands in for it: without a check of some kind, holding port 11434 would be
# enough to be killed, and that port is not reserved to Ollama.
ollama_pids() {
  local pid found=""
  for pid in $(listeners 11434); do
    case "$(ps -o comm= -p "$pid" 2>/dev/null)" in
      *ollama*) found="$found $pid" ;;
      *) warn "  ollama: pid $pid holds 11434 but is not ollama; leaving it alone" ;;
    esac
  done
  printf '%s\n' $found
}

ollama_wait() {
  [ "$wait_ready" -eq 1 ] || return 0
  local deadline=$(( $(date +%s) + 60 ))
  while [ "$(date +%s)" -lt "$deadline" ]; do
    if serving ollama; then
      say "  ollama: ready on 11434"
      return 0
    fi
    sleep 1
  done
  warn "  ollama: no response within 60s"
  return 1
}

ollama_start() {
  if serving ollama; then
    say "  ollama: already up on 11434"
    return 0
  fi
  if ollama_brew_managed; then
    say "  ollama: brew services start"
    brew services start ollama >/dev/null
  else
    command -v ollama >/dev/null 2>&1 || { warn "  ollama: not installed (brew install ollama)"; return 1; }
    say "  ollama: starting"
    mkdir -p "$LOG_DIR"
    nohup ollama serve >>"$LOG_DIR/ollama.log" 2>&1 &
    disown 2>/dev/null || true
  fi
  ollama_wait
}

ollama_restart() {
  local pids
  pids="$(ollama_pids)"
  if ollama_brew_managed; then
    say "  ollama: brew services restart"
    brew services restart ollama >/dev/null
  else
    command -v ollama >/dev/null 2>&1 || { warn "  ollama: not installed (brew install ollama)"; return 1; }
    say "  ollama: restarting directly"
    [ -n "$pids" ] && kill -TERM $pids 2>/dev/null
    sleep 2
    mkdir -p "$LOG_DIR"
    nohup ollama serve >>"$LOG_DIR/ollama.log" 2>&1 &
    disown 2>/dev/null || true
  fi
  ollama_wait
}

ollama_stop() {
  local pids
  pids="$(ollama_pids)"
  if brew services list 2>/dev/null | grep -q '^ollama .*started'; then
    say "  ollama: brew services stop"
    brew services stop ollama >/dev/null
  elif [ -n "$pids" ]; then
    say "  ollama: stopping$(printf ' %s' $pids)"
    kill -TERM $pids 2>/dev/null
  else
    say "  ollama: not running"
  fi
  return 0
}

# ---------------------------------------------------------------- status

print_status() {
  local svc pids
  say "VoxSearch services in $ROOT"
  for svc in $MANAGED ollama; do
    pids="$(pids_for "$svc")"
    if [ "$svc" = ollama ] && [ -z "$pids" ]; then
      pids="$(listeners 11434)"                 # not project-owned, but worth reporting
      [ -n "$pids" ] && pids="$pids (shared)"
    fi
    if [ -n "$pids" ]; then
      printf '  %-9s up    port %-6s pid%s\n' "$svc" "$(port_of "$svc")" "$(printf ' %s' $pids)"
    else
      printf '  %-9s down  port %s\n' "$svc" "$(port_of "$svc")"
    fi
  done
}
