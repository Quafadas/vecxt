package vecxt.benchmark

import microbench.*

import vecxt.all.*

/** Portable benchmark for the boolean-mask pipeline: compare (`<`), combine (`&&`), count (`trues`) and select
  * (`arr.mask(...)`, the spelling that exists on every platform).
  *
  * `cutoff` is the fraction of elements the mask keeps. At 0.5 a kernel that branches on each random element is
  * mispredicted about half the time; at 0.01 the branch is nearly free. A branch-free kernel should score the same for
  * both, `select` aside, whose output size also changes.
  *
  * {{{
  * ./mill benchmark.jvm.microbench    MaskBenchmark -wi 3 -i 5 -f 1
  * ./mill benchmark.native.microbench MaskBenchmark -wi 3 -i 5 -f 1
  * ./mill benchmark.js.microbench     MaskBenchmark -wi 3 -i 5 -f 1
  * }}}
  */
@State(Scope.Thread)
@BenchmarkMode(Array(Mode.Throughput))
class MaskBenchmark:

  // 1000 random elements are few enough for a branch predictor to memorise, so read misprediction off 100000.
  @Param(Array("10", "1000", "100000"))
  var len: Int = 0 // not private: SMH rejects private @Params off the JVM

  @Param(Array("0.01", "0.5"))
  var cutoff: Double = 0.0

  var arr: Array[Double] = Array.empty
  var mask1: Array[Boolean] = Array.empty
  var mask2: Array[Boolean] = Array.empty

  @Setup(Level.Trial)
  def setup(): Unit =
    val rand = new scala.util.Random(0)
    arr = Array.fill(len)(rand.nextDouble())
    mask1 = Array.tabulate(len)(i => arr(i) < cutoff)
    mask2 = Array.fill(len)(rand.nextDouble() < cutoff)
  end setup

  private def truesLoop(mask: Array[Boolean]): Int =
    var count = 0
    var i = 0
    while i < mask.length do
      if mask(i) then count += 1
      end if
      i += 1
    end while
    count
  end truesLoop

  @Benchmark
  def lt(bh: Blackhole): Unit = bh.consume(arr < cutoff)

  @Benchmark
  def and(bh: Blackhole): Unit = bh.consume(mask1 && mask2)

  @Benchmark
  def trues_loop(bh: Blackhole): Unit = bh.consume(truesLoop(mask1))

  @Benchmark
  def trues(bh: Blackhole): Unit = bh.consume(mask1.trues)

  @Benchmark
  def select(bh: Blackhole): Unit = bh.consume(arr.mask(mask1))

end MaskBenchmark
