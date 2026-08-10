#!/usr/bin/env bash
#
# Starts VoxSearch: the API and the Streamlit interface, optionally MLflow.
#
# Ollama is no longer started here. The default provider is OpenAI, and keeping an 8B model
# resident locally is the cost this configuration exists to avoid. Both places that would start
# it are commented out rather than deleted, so restoring it is uncommenting two lines.
#
# Idempotent by design. A service already serving is reported and left alone rather than
# bounced, so running this twice is harmless and it can be used to fill in a half-up stack.
# Use scripts/restart.sh when the point is to reload changed code.

set -uo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

do_all=0
with_ollama=0
skip_checks=0
use_docker=0
targets=""

usage() {
  cat <<'EOF'
Usage: scripts/start.sh [options] [service ...]

Services: api frontend mlflow ollama
  With none named, starts api and frontend -- the application proper.
  A service that is already serving is left running untouched.

Options:
  --all            Also start mlflow
  --with-ollama    (disabled) Ollama is not started by these scripts any more
  --docker         Bring up the Docker Compose stack instead of local processes
  --status         Report what is running, then exit
  --skip-checks    Skip the preflight checks
  --force          Replace an unresponsive API even with ingestion in flight
  --no-wait        Return as soon as the processes are spawned
  -h, --help       This message

Examples:
  scripts/start.sh                   the application
  scripts/start.sh --all             the application plus MLflow
  scripts/start.sh mlflow            just MLflow
  scripts/stop.sh                    shut it all down again
EOF
}

# Everything here is checked before anything is spawned, because these failures otherwise
# surface as a log line inside a backgrounded process that the user has to go find. Only a
# missing virtualenv is fatal: the rest degrade in ways worth knowing about but not worth
# refusing to start over.
preflight() {
  local missing

  [ -x "$PY" ] || die "$PY not found -- create the virtualenv first:
  uv venv && VIRTUAL_ENV=.venv uv pip install -r requirements.txt"

  missing="$("$PY" - <<'PYEOF' 2>/dev/null
import importlib.util
print(" ".join(m for m in ("fastapi", "uvicorn", "streamlit") if importlib.util.find_spec(m) is None))
PYEOF
)"
  [ -z "$missing" ] || die "missing packages in $PY: $missing
  VIRTUAL_ENV=.venv uv pip install -r requirements.txt"

  # Required for audio decoding, but only on the ingestion path -- the API and the interface
  # come up fine without it and the failure would not appear until the first upload.
  command -v ffmpeg >/dev/null 2>&1 || \
    warn "note: ffmpeg not on PATH; audio ingestion will fail (brew install ffmpeg)"

  # Answer generation degrades to returning retrieved passages rather than failing, so this
  # is worth a line but never a refusal.
  #
  # Asked of the app rather than by grepping .env: only Settings knows about the unprefixed
  # OPENAI_API_KEY alias, environment-over-file precedence, and llm_provider=none. Prints one
  # token, never the key.
  case "$("$PY" - <<'PYEOF' 2>/dev/null
from app.config import get_settings
s = get_settings()
print(s.llm_provider if s.llm_provider != "openai" else ("ok" if s.openai_api_key else "nokey"))
PYEOF
)" in
    nokey)
      warn "note: llm_provider is openai but no OPENAI_API_KEY was found (in .env or the"
      warn "      environment); answers will be retrieved passages only"
      ;;
    none)
      warn "note: llm_provider is none; answers will be retrieved passages only"
      ;;
    ollama)
      serving ollama || warn "note: llm_provider is ollama but nothing is serving 11434"
      ;;
  esac
}

while [ $# -gt 0 ]; do
  case "$1" in
    --all)         do_all=1 ;;
    --with-ollama) with_ollama=1; warn "note: --with-ollama is disabled and does nothing" ;;
    --docker)      use_docker=1 ;;
    --status)      print_status; exit 0 ;;
    --skip-checks) skip_checks=1 ;;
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
  docker info >/dev/null 2>&1 || die "the Docker daemon is not reachable; start Docker Desktop first"
  say "compose: starting${targets:+ $targets}"
  # `ps` is the last command but not the one that can fail, so its status must not become the
  # script's: a build failure or a port clash would otherwise exit 0.
  docker compose up -d $targets || die "compose up failed"
  docker compose ps
  exit 0
fi

if [ -z "$(printf '%s' "$targets" | tr -d ' ')" ]; then
  targets="$DEFAULT_START"
  [ "$do_all" -eq 1 ] && targets="$MANAGED"
fi
# Ollama is not started by these scripts. The provider defaults to OpenAI, and running an 8B
# model locally is the load this was meant to avoid. To restore: uncomment this line and the
# ollama_start call below.
# [ "$with_ollama" -eq 1 ] && targets="ollama $targets"   # first, so the API sees it at startup

[ "$skip_checks" -eq 1 ] || preflight

say "starting:$(printf ' %s' $targets)"

failed=""
for svc in $targets; do
  if [ "$svc" = ollama ]; then
    # The branch stays even though the call is gone: `is_service ollama` is still true, so removing
    # it would let `scripts/start.sh ollama` fall through to start_service, where command_of returns
    # nothing and the script would nohup an empty command into a log.
    # ollama_start || failed="$failed ollama"
    warn "  ollama: not started by these scripts; see the header comment"
    continue
  fi
  # `running` is process-level and `serving` is behavioural; a process that is up but not
  # answering is a half-dead run worth replacing rather than counting as started.
  if running "$svc" && serving "$svc"; then
    say "  $svc: already up on $(port_of "$svc")"
    continue
  fi
  if running "$svc"; then
    # "Not answering" is inferred from a probe, and a probe can time out on a process that is
    # working hard rather than one that is wedged. Replacing it would fail whatever it is doing,
    # so an in-flight ingestion is confirmed first even though this is the start path.
    guard_ingestion "$svc" "replacing"
    say "  $svc: up but not answering, replacing it"
    if ! stop_service "$svc"; then
      failed="$failed $svc"
      continue
    fi
  fi
  start_service "$svc" || failed="$failed $svc"
done

if [ -n "$(printf '%s' "$failed" | tr -d ' ')" ]; then
  warn "did not come up healthy:$(printf ' %s' $failed)"
  exit 1
fi

say ""
for svc in $targets; do
  [ "$svc" = ollama ] && continue
  printf '  %-9s %s\n' "$svc" "$(url_of "$svc")"
done
