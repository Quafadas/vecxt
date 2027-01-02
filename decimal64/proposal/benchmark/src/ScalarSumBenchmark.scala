package vecxt.decimal64.proposal.benchmark

import microbench.*

import com.github.plokhotnyuk.jsoniter_scala.decimal64.Decimal64

/** Before and after for upstream, both scalar: a loop over `+`, and `Decimal64.sum` from `sum.patch`. The same data as
  * in `Decimal64SumBenchmark`.
  *
  * {{{
  * ./mill decimal64.proposal.benchmark.microbench ScalarSum -bm avgt -tu ns -wi 3 -i 5 -w 1 -r 1 -f 3
  * }}}
  */
@State(Scope.Thread)
@BenchmarkMode(Array(Mode.Throughput))
class ScalarSumBenchmark:

  @Param(Array("10", "1000", "100000"))
  var len: Int = 0

  @Param(Array("cents", "canonized", "scattered"))
  var data: String = ""

  var arr: Array[Decimal64] = Array.empty

  @Setup(Level.Trial)
  def setup(): Unit =
    val rand = new scala.util.Random(0)
    arr = Array.fill(len) {
      val scale = if data == "scattered" then rand.nextInt(41) - 20 else 2
      val x = Decimal64.fromBigDecimal(java.math.BigDecimal.valueOf(rand.nextLong(2000000L) - 1000000L, scale))
      if data == "canonized" then x.canonize() else x
      end if
    }
  end setup

  @Benchmark
  def before_loop(bh: Blackhole): Unit =
    var acc = Decimal64.fromInt(0)
    var i = 0
    while i < arr.length do
      acc = acc + arr(i)
      i += 1
    end while
    bh.consume(Decimal64.toUnderlying(acc))
  end before_loop

  @Benchmark
  def after_sum(bh: Blackhole): Unit = bh.consume(Decimal64.toUnderlying(Decimal64.sum(arr)))
end ScalarSumBenchmark
