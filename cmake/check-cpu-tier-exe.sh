#!/bin/sh
# check-cpu-tier-exe.sh <executable> <baseline libggml-cpu.a>
#
# Guard for a STATIC llama-server built with the multi-tier CPU backend
# (LT_STATIC_SERVER + cmake/ggml-cpu-tiers.cmake).  Upstream's llama-server target
# links libggml-cpu.a -- the un-namespaced x86-64 baseline -- through the ggml target,
# and we cannot take it off that link line.  The namespaced tiers and the dispatcher
# are added to the executable as OBJECTS, which always link, so the dispatcher's
# ggml_backend_cpu_reg / ggml_backend_cpu_init satisfy those references first and
# no archive member should ever be pulled.  If one is (the server started calling
# some other ggml-cpu function), that function would silently run the SSE2 baseline
# -- or, if the member also defines a dispatched symbol, the link fails with a
# duplicate.  Catch the silent case: the executable must define no ggml-cpu symbol
# under its un-namespaced name except the two the dispatcher exports.
set -e
exe=$1; cpulib=$2
[ -f "$exe" ] && [ -f "$cpulib" ] || exit 0
nm --defined-only "$cpulib" | awk 'NF==3 && $2 ~ /[TDBR]/ {print $3}' | sort -u > "$exe.cpudef"
nm --defined-only "$exe" | awk 'NF==3 {print $3}' | sort -u > "$exe.def"
pulled=$(comm -12 "$exe.def" "$exe.cpudef" | grep -v -x -E 'ggml_backend_cpu_reg|ggml_backend_cpu_init' || true)
rm -f "$exe.cpudef" "$exe.def"
if [ -n "$pulled" ]; then
    echo "ERROR: $(basename "$exe") links baseline (un-tiered) ggml-cpu code:" >&2
    echo "$pulled" | head -20 | sed 's/^/    /' >&2
    echo "  -> add a forwarder for what it calls in cmake/ggml-cpu-dispatch.c" >&2
    exit 1
fi
