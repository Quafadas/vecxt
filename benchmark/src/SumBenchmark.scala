package vecxt.benchmark

import microbench.*

import vecxt.all.*

/** Portable sum benchmark: vecxt's `sum` against a naive single-accumulator loop.
  *
  * With one accumulator every add waits on the previous result, so the loop runs at FP-add latency (~3-4 cycles) rather
  * than issue rate. vecxt's kernels keep independent accumulators (8 SIMD on the JVM, 4 scalar on JS / Native), all on
  * one thread: the gain is instruction-level parallelism within a core.
  *
  * Sizes: 1k doubles fit in L1, 64k (512 KiB) in L2, 10M (80 MB) is memory-bandwidth bound.
  *
  * {{{
  * ./mill benchmark.jvm.microbench    SumBenchmark -wi 2 -i 3 -f 1
  * ./mill benchmark.native.microbench SumBenchmark -wi 2 -i 3 -f 1
  * ./mill benchmark.js.microbench     SumBenchmark -wi 2 -i 3 -f 1
  * }}}
  */
@State(Scope.Thread)
@BenchmarkMode(Array(Mode.Throughput))
class SumBenchmark:

  @Param(Array("3", "100", "1000", "65536", "10000000"))
  var len: Int = 0 // not private: SMH rejects private @Params off the JVM

  var arr: Array[Double] = Array.empty

  @Setup(Level.Trial)
  def setup(): Unit =
    val rand = new scala.util.Random(0)
    arr = Array.fill(len)(rand.nextDouble())
  end setup

  /** Naive scalar loop, single accumulator: the latency-bound baseline. */
  @Benchmark
  def sum_loop(bh: Blackhole): Unit =
    var s = 0.0
    var i = 0
    while i < arr.length do
      s += arr(i)
      i += 1
    end while
    bh.consume(s)
  end sum_loop

  @Benchmark
  def sum_vecxt(bh: Blackhole): Unit = bh.consume(arr.sum)

end SumBenchmark
