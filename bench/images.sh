#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
d() { docker --context "${DOCKER_CONTEXT:-colima-envdraft}" "$@"; }
home="$HOME/.cache/harbor/tasks/packages/terminal-bench"
if [ "$#" -eq 0 ]; then set -- cancel-async-tasks log-summary-date-ranges regex-log polyglot-c-py; fi
for name in "$@"; do
    rev=$(awk -v t="$name" '$1==t{print $2}' bench/tasks.txt)
    [ -n "$rev" ] || exit 1
    dir="$home/$name/$rev"
    d build --pull=false -t "envdraft-raw:$name" "$dir/environment"
    d build --pull=false -t "envdraft:$name" -f - .local/pi <<EOF
FROM envdraft-raw:$name
COPY node_modules /opt/pi/node_modules
ENV PATH="/opt/pi/node_modules/.bin:\$PATH" PI_SKIP_VERSION_CHECK=1 PI_CODING_AGENT_DIR=/tmp/pi
RUN pi --version
EOF
done
