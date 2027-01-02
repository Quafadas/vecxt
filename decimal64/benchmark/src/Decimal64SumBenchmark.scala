package vecxt.decimal64.benchmark

import microbench.*

import com.github.plokhotnyuk.jsoniter_scala.decimal64.Decimal64
import vecxt.decimal64.Decimal64Arrays.*

/** Sum of an `Array[Decimal64]`: the Vector API kernel against a loop over upstream's scalar `+`.
  *
  *   - `cents`: every value has scale 2, as when parsing "12.30". The case the kernel is for.
  *   - `canonized`: the same amounts without trailing zeros, as arithmetic returns them, so about 10% have another
  *     exponent and every block is rescaled.
  *   - `scattered`: scales from -20 to 20, so sums round and every block falls back to `+`: the cost of a wrong guess.
  *
  * {{{
  * ./mill decimal64.benchmark.microbench Decimal64Sum -wi 3 -i 5 -w 1 -r 1 -f 1
  * }}}
  */
@State(Scope.Thread)
@BenchmarkMode(Array(Mode.Throughput))
class Decimal64SumBenchmark:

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
  def sum_loop(bh: Blackhole): Unit =
    var acc = Decimal64.fromInt(0)
    var i = 0
    while i < arr.length do
      acc = acc + arr(i)
      i += 1
    end while
    bh.consume(Decimal64.toUnderlying(acc))
  end sum_loop

  @Benchmark
  def sum_simd(bh: Blackhole): Unit = bh.consume(Decimal64.toUnderlying(arr.sum))

  /** Control: the kernel's idea (add significands as longs, canonize once) without the Vector API, to tell the gain
    * from SIMD apart from the gain from the algorithm. Only valid for `cents`, where it needs no exactness check.
    */
  @Benchmark
  def sum_scalar_significands(bh: Blackhole): Unit =
    val bits = arr.asInstanceOf[Array[Long]]
    val exponent = bits(0) & 0x7fe0000000000000L
    var signed = 0L
    var magnitude = 0L
    var difference = 0L
    var i = 0
    while i < bits.length do
      val x = bits(i)
      val m = x & 0x1fffffffffffffL
      val s = x >> 63
      signed += (m ^ s) - s
      magnitude += m
      difference |= x ^ exponent
      i += 1
    end while
    bh.consume(magnitude)
    bh.consume(difference)
    bh.consume(
      Decimal64.toUnderlying(
        Decimal64.fromUnderlying((signed & Long.MinValue) | exponent | Math.abs(signed)).canonize()
      )
    )
  end sum_scalar_significands

end Decimal64SumBenchmark
