# Shared helpers for the pipeline scripts (sourced).
# run_logged <log file> <grep -E pattern for the console> <command...>
#   full output -> log file, matching lines -> console; returns the command's own exit code.
run_logged() {
  local log=$1 pat=$2; shift 2
  set +e
  "$@" > >(tee "$log" | grep --line-buffered -E "$pat") 2>&1
  local rc=$?
  set -e
  sleep 1   # let the console filter flush
  if [ $rc -ne 0 ]; then echo "[error] exit $rc: $* (full log: $log)" >&2; tail -20 "$log" >&2; fi
  return $rc
}
