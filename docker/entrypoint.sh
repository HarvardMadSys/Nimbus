#!/bin/sh
set -eu
case "${1:-}" in
    server|manager) mode=$1; shift ;;
    *) echo 'usage: nimbus {server|manager} [options]' >&2; exit 2 ;;
esac
exec python -m "llm_nimbus.$mode" "$@"
