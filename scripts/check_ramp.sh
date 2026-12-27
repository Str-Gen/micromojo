#!/usr/bin/env bash
# Every selected probe must print the same checks and updates as a full run.
set -euo pipefail

device=${1:-cpu}
ramp=build/architecture-ramp
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

"$ramp" "$device" > "$tmp/full"
test "$(grep -c '^PASS ' "$tmp/full")" -eq 59

# Reference checks between probes are reported before the next RUN line.
# Compare each training record from RUN through PASS, including refinements.
check_selection() {
    local ids="$1"
    shift
    awk -v ids="$ids" '
        BEGIN { split(ids, numbers); for (i in numbers) keep[numbers[i]] = 1 }
        /^RUN / { active = keep[++n] }
        active
        /^PASS / { active = 0 }
    ' "$tmp/full" > "$tmp/expected"
    "$ramp" "$device" "$@" | awk '/^RUN /, /^PASS /' > "$tmp/selected"
    diff -u "$tmp/expected" "$tmp/selected"
}

# Deliberately request out of order. Both halves span the two RNG streams.
for first in 59 58; do
    ids=()
    for ((i=first; i>0; i-=2)); do ids+=("$i"); done
    check_selection "${ids[*]}" "${ids[@]}"
done
check_selection '49 58 59' jepa 59 49 58
for invalid in '0' '60' '3 3' 'jepa 45' 'jepa 59 59'; do
    read -r -a ids <<< "$invalid"
    if "$ramp" "$device" "${ids[@]}" > "$tmp/error" 2>&1; then
        echo "accepted invalid selection $invalid" >&2
        exit 1
    fi
    grep -q 'expected distinct' "$tmp/error"
done
echo "Ramp selections matched all 59 probes on $device"
