#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$PROJECT_ROOT"
mode=${1:-check}
if (($#)); then shift; fi
case "$mode" in
  check|start|estop) ;;
  *) echo 'Usage: demo_research.sh {check|start|estop} [--scenario clear|wall|failure] [--acknowledge-unqualified]' >&2; exit 2;;
esac
exec "${AI_PROJECT_SIM_PYTHON:-$PROJECT_ROOT/.venv-simulation/bin/python}" -B -m tello_nav.simulation.demo "research-$mode" "$@"
