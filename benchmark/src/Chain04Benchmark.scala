package vecxt.benchmark

import microbench.*

import vecxt.all.*

/** The kernels' dimension check: a plain `def`, as vecxt's `dimCheck` is for concrete array types, so the cold throw
  * path is one call in every copy rather than an expanded string build.
  */
private[benchmark] object ChainDimCheck:
  def apply(a: Array[Double], b: Array[Double]): Unit =
    if a.length != b.length then throw IllegalArgumentException(s"Dimension mismatch: ${a.length} != ${b.length}")
end ChainDimCheck

/** The user's code in the inlining policy's `chain04` probe: one ordinary method holding `(a * b + a - b + a).sum`.
  *
  * Each variant is a plain `def` so that the benchmark method below plays the role of *its* caller. The policy's claim
  * is that the universally-`inline` version is too big (391 bytecodes against HotSpot's `FreqInlineSize` of 325) to be
  * inlined into that caller, while the plain version (158) is not. Keeping this layer is what lets the benchmark test
  * that claim rather than just the kernels.
  */
private[benchmark] object Chain04User:

  /** vecxt as published: `*` is a Vector API loop on the JVM, `+` and `-` forward to BLAS `daxpy` on the JVM and
    * Native.
    */
  def vecxt(a: Array[Double], b: Array[Double]): Double = (a * b + a - b + a).sum

  /** Same kernels as [[inlined]], plain `def`s: the current policy. */
  def plain(a: Array[Double], b: Array[Double]): Double =
    import ChainKernelsPlain.*
    sum(add(sub(add(mul(a, b), a), b), a))
  end plain

  /** Same kernels as [[plain]], every one `inline`: the convention the policy replaced. */
  def inlined(a: Array[Double], b: Array[Double]): Double =
    import ChainKernelsInline.*
    sum(add(sub(add(mul(a, b), a), b), a))
  end inlined

  /** One pass, no intermediates: what neither `inline` nor plain `def`s give you. */
  def fused(a: Array[Double], b: Array[Double]): Double =
    ChainDimCheck(a, b)
    val n = a.length
    var s = 0.0
    var i = 0
    while i < n do
      val x = a(i)
      val y = b(i)
      s += x * y + x - y + x
      i += 1
    end while
    s
  end fused
end Chain04User

/** Benchmark for the inlining policy (`site/docs/blog/2026-07-28-Inlining.md`): five chained element-wise operations,
  * `(a * b + a - b + a).sum`, built from `inline` kernels against identical plain-`def` kernels.
  *
  *   - `chain04_inline` vs `chain04_plain`: the only difference is the `inline` keyword on the kernels. This is the
  *     comparison the policy rests on.
  *   - `chain04_vecxt`: the library as published, which shares the shape but uses BLAS for `+` and `-`.
  *   - `chain04_fused`: a single hand-written loop, for scale. The policy says intermediates cost more than any
  *     inlining choice; this is the number to check that against.
  *
  * Sizes: 8 is a call and allocation-overhead test, where inlining matters most if it matters at all; 1000 fits in L1;
  * 100000 (four temporaries of 800 KB each) is past L2 on most machines and is bound by memory traffic.
  *
  * On the JVM, add `-prof gc` to see allocation per operation (four intermediate arrays for every variant but fused).
  * To see C2's inlining decisions for the user's method:
  *
  * {{{
  * ./mill benchmark.jvm.microbench    Chain04Benchmark -wi 5 -i 5 -f 2
  * ./mill benchmark.native.microbench Chain04Benchmark -wi 5 -i 5 -f 1
  * ./mill benchmark.js.microbench     Chain04Benchmark -wi 5 -i 5 -f 1
  *
  * ./mill benchmark.jvm.microbench    Chain04Benchmark -f 1 -prof gc
  * ./mill benchmark.jvm.microbench    Chain04Benchmark -f 1 -p len=8 \
  *   -jvmArgsAppend "-XX:+UnlockDiagnosticVMOptions -XX:+PrintInlining" | grep Chain04User
  * }}}
  */
@State(Scope.Thread)
@BenchmarkMode(Array(Mode.Throughput))
class Chain04Benchmark:

  @Param(Array("8", "1000", "100000"))
  var len: Int = 0 // not private: SMH rejects private @Params off the JVM

  var a: Array[Double] = Array.empty
  var b: Array[Double] = Array.empty

  @Setup(Level.Trial)
  def setup(): Unit =
    val rand = new scala.util.Random(0)
    a = Array.fill(len)(rand.nextDouble())
    b = Array.fill(len)(rand.nextDouble())
    // The four variants must agree, or the comparison means nothing. Only the order of the final sum differs.
    val expected = Chain04User.fused(a, b)
    val tol = 1e-9 * math.max(1.0, math.abs(expected))
    for (name, got) <- Seq(
        "vecxt" -> Chain04User.vecxt(a, b),
        "plain" -> Chain04User.plain(a, b),
        "inline" -> Chain04User.inlined(a, b)
      )
    do
      if math.abs(got - expected) > tol then
        throw IllegalStateException(s"chain04 $name = $got, fused = $expected (len $len)")
    end for
  end setup

  @Benchmark
  def chain04_vecxt(bh: Blackhole): Unit = bh.consume(Chain04User.vecxt(a, b))

  @Benchmark
  def chain04_plain(bh: Blackhole): Unit = bh.consume(Chain04User.plain(a, b))

  @Benchmark
  def chain04_inline(bh: Blackhole): Unit = bh.consume(Chain04User.inlined(a, b))

  @Benchmark
  def chain04_fused(bh: Blackhole): Unit = bh.consume(Chain04User.fused(a, b))

end Chain04Benchmark
