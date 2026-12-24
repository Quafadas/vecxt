package vecxt.benchmark

import microbench.*

import vecxt.all.*

/** Portable benchmark for single elementwise operations on `Array[Double]` and `Array[Float]`.
  *
  * The operations take different routes: array `+` is BLAS `daxpy` / `saxpy` on the JVM and Native, `*` is a Vector API
  * loop on the JVM and a scalar loop elsewhere, and `exp` is bound by the platform's math library rather than by
  * memory.
  *
  *   - `double_add_loop` - one plain allocating loop, the baseline for `double_add`
  *   - `double_add_inplace` - `+=`, so the gap to `double_add` is the cost of the fresh output array
  *
  * Sizes: 10 shows call overhead, 1k doubles fit in L1, 100k (800 KB per array) is past L1.
  *
  * {{{
  * ./mill benchmark.jvm.microbench    ElementwiseBenchmark -wi 3 -i 5 -f 1
  * ./mill benchmark.native.microbench ElementwiseBenchmark -wi 3 -i 5 -f 1
  * ./mill benchmark.js.microbench     ElementwiseBenchmark -wi 3 -i 5 -f 1
  * }}}
  */
@State(Scope.Thread)
@BenchmarkMode(Array(Mode.Throughput))
class ElementwiseBenchmark:

  @Param(Array("10", "1000", "100000"))
  var len: Int = 0 // not private: SMH rejects private @Params off the JVM

  var d1: Array[Double] = Array.empty
  var d2: Array[Double] = Array.empty
  var acc: Array[Double] = Array.empty
  var f1: Array[Float] = Array.empty
  var f2: Array[Float] = Array.empty

  @Setup(Level.Trial)
  def setup(): Unit =
    val rand = new scala.util.Random(0)
    d1 = Array.fill(len)(rand.nextDouble())
    d2 = Array.fill(len)(rand.nextDouble())
    // Target of the in-place add: it only grows linearly with the number of calls, so it stays finite and normal.
    acc = Array.fill(len)(rand.nextDouble())
    f1 = Array.fill(len)(rand.nextFloat())
    f2 = Array.fill(len)(rand.nextFloat())
  end setup

  private def addLoop(a: Array[Double], b: Array[Double]): Array[Double] =
    val out = new Array[Double](a.length)
    var i = 0
    while i < a.length do
      out(i) = a(i) + b(i)
      i += 1
    end while
    out
  end addLoop

  @Benchmark
  def double_add_loop(bh: Blackhole): Unit = bh.consume(addLoop(d1, d2))

  @Benchmark
  def double_add(bh: Blackhole): Unit = bh.consume(d1 + d2)

  @Benchmark
  def double_add_inplace(bh: Blackhole): Unit =
    acc += d2
    bh.consume(acc)
  end double_add_inplace

  @Benchmark
  def double_mul(bh: Blackhole): Unit = bh.consume(d1 * d2)

  @Benchmark
  def double_mul_scalar(bh: Blackhole): Unit = bh.consume(d1 * 1.5)

  @Benchmark
  def double_exp(bh: Blackhole): Unit = bh.consume(d1.exp)

  @Benchmark
  def float_add(bh: Blackhole): Unit = bh.consume(f1 + f2)

  @Benchmark
  def float_mul(bh: Blackhole): Unit = bh.consume(f1 * f2)

end ElementwiseBenchmark
