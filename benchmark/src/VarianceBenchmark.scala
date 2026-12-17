package vecxt.benchmark

import microbench.*

import vecxt.all.*

/** Portable sample-variance benchmark: vecxt's `meanAndVariance` (two-pass, independent accumulators, single thread)
  * against a naive two-pass loop with one accumulator per pass.
  *
  * {{{
  * ./mill benchmark.jvm.microbench    VarianceBenchmark -wi 2 -i 3 -f 1
  * ./mill benchmark.native.microbench VarianceBenchmark -wi 2 -i 3 -f 1
  * ./mill benchmark.js.microbench     VarianceBenchmark -wi 2 -i 3 -f 1
  * }}}
  */
@State(Scope.Thread)
@BenchmarkMode(Array(Mode.Throughput))
class VarianceBenchmark:

  @Param(Array("1000", "65536", "10000000"))
  var len: Int = 0 // not private: SMH rejects private @Params off the JVM

  var arr: Array[Double] = Array.empty

  @Setup(Level.Trial)
  def setup(): Unit =
    val rand = new scala.util.Random(0)
    arr = Array.fill(len)(rand.nextDouble())
  end setup

  /** Naive two-pass, single accumulator per pass: the latency-bound baseline. */
  @Benchmark
  def var_loop(bh: Blackhole): Unit =
    var s = 0.0
    var i = 0
    while i < arr.length do
      s += arr(i)
      i += 1
    end while
    val μ = s / arr.length
    var ss = 0.0
    i = 0
    while i < arr.length do
      val d = arr(i) - μ
      ss += d * d
      i += 1
    end while
    bh.consume(ss / (arr.length - 1))
  end var_loop

  @Benchmark
  def var_vecxt(bh: Blackhole): Unit = bh.consume(arr.meanAndVariance(VarianceMode.Sample).variance)

end VarianceBenchmark
