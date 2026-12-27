#!/usr/bin/env bash
# Compare selected checks and updates against the same probe in the full run.
set -euo pipefail

device=${1:-cpu}
ramp=build/architecture-ramp
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

"$ramp" "$device" > "$tmp/full"
test "$(grep -c '^PASS ' "$tmp/full")" -eq 60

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
    # Repeated embedding IDs scatter-add with GPU atomics. The order can
    # change the last bits of the norm. Keep all other fields exact.
    "$ramp" "$device" "$@" | awk '/^RUN /, /^PASS /' |
        awk -v device="$device" '
            NR == FNR { expected[FNR] = $0; next }
            /^RUN / { repeated = /^RUN embedding \/ repeated ids / }
            device == "gpu" && repeated && $5 == "grad_norm" {
                split(expected[FNR], fields)
                delta = $6 - fields[6]
                if (-1e-7 <= delta && delta <= 1e-7)
                    sub(/grad_norm [^ ]+/, "grad_norm " fields[6])
            }
            { print }
        ' "$tmp/expected" - > "$tmp/selected"
    diff -u "$tmp/expected" "$tmp/selected"
}

# Deliberately request out of order. Both halves span the two RNG streams.
for first in 60 59; do
    ids=()
    for ((i=first; i>0; i-=2)); do ids+=("$i"); done
    check_selection "${ids[*]}" "${ids[@]}"
done
check_selection '49 54 58 59 60' jepa 59 60 49 54 58
for invalid in '0' '61' '3 3' 'jepa 45' 'jepa 60 60'; do
    read -r -a ids <<< "$invalid"
    if "$ramp" "$device" "${ids[@]}" > "$tmp/error" 2>&1; then
        echo "accepted invalid selection $invalid" >&2
        exit 1
    fi
    grep -q 'expected distinct' "$tmp/error"
done
echo "Ramp selections matched all 60 probes on $device"
