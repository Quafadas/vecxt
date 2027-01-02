#!/usr/bin/env bash
# Compile-time cost to a *user* of inline vs plain kernels.
#
# Compiles the kernels in benchmark/src-jvm/chainKernels.scala once, as a library, then times a cold compile of a user
# file holding N methods, each one chain04: sum(add(sub(add(mul(a, b), a), b), a)). The same file is compiled once
# against ChainKernelsInline and once against ChainKernelsPlain, so the only difference is the `inline` keyword.
#
# Prints the median of five runs and the size of the emitted user class. Each run starts a fresh compiler
# (--server=false), so every time includes JVM start-up; compare the slope between sizes, not the absolute figure.
#
# Needs scala-cli. Usage: scripts/inline-compile-time.sh [sizes...]   (default: 50 200 800)
set -euo pipefail

repo=$(cd "$(dirname "$0")/.." && pwd)
sizes=("$@")
[ ${#sizes[@]} -eq 0 ] && sizes=(50 200 800)
scala_version=$(sed -n 's/.*val scalaVersion = "\(.*\)".*/\1/p' "$repo/build.mill" | head -1)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

mkdir -p "$work/lib" "$work/user" "$work/libout"
sed 's/^private\[benchmark\] //' "$repo/benchmark/src-jvm/chainKernels.scala" > "$work/lib/chainKernels.scala"
cat > "$work/lib/check.scala" <<'EOF'
package vecxt.benchmark
object ChainDimCheck:
  def apply(a: Array[Double], b: Array[Double]): Unit =
    if a.length != b.length then throw IllegalArgumentException(s"Dimension mismatch: ${a.length} != ${b.length}")
EOF

scli=(scala-cli compile --server=false -S "$scala_version" --jvm 25)
"${scli[@]}" "$work/lib" -d "$work/libout" > /dev/null

now() { perl -MTime::HiRes=time -e 'printf "%.3f", time'; }

echo "Scala $scala_version"
printf '%-7s %6s %9s %12s\n' variant n median_s class_bytes
for n in "${sizes[@]}"; do
  for v in Plain Inline; do
    src="$work/user/${v}_$n.scala"
    {
      echo "package user"
      echo "import vecxt.benchmark.ChainKernels$v.*"
      echo "object Calls:"
      for i in $(seq 1 "$n"); do
        echo "  def c$i(a: Array[Double], b: Array[Double]): Double = sum(add(sub(add(mul(a, b), a), b), a))"
      done
    } > "$src"
    times=()
    for _ in 1 2 3 4 5; do
      rm -rf "$work/uout"
      t0=$(now)
      "${scli[@]}" "$src" --extra-jars "$work/libout" -d "$work/uout" > /dev/null 2>&1
      t1=$(now)
      times+=("$(echo "$t1 - $t0" | bc)")
    done
    median=$(printf '%s\n' "${times[@]}" | sort -n | sed -n 3p)
    bytes=$(wc -c < "$work/uout/user/Calls\$.class" | tr -d ' ')
    printf '%-7s %6s %9s %12s\n' "$v" "$n" "$median" "$bytes"
  done
done
