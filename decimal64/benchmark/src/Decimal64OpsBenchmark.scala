package vecxt.decimal64.benchmark

import microbench.*

import com.github.plokhotnyuk.jsoniter_scala.decimal64.Decimal64
import vecxt.decimal64.Decimal64Arrays.*

/** Array kernels against loops over upstream's scalar operations. See `Decimal64SumBenchmark` for the kinds of `data`.
  *
  * {{{
  * ./mill decimal64.benchmark.microbench Decimal64Ops -bm avgt -tu ns -wi 3 -i 5 -w 1 -r 1 -f 1
  * }}}
  */
@State(Scope.Thread)
@BenchmarkMode(Array(Mode.Throughput))
class Decimal64OpsBenchmark:

  @Param(Array("1000"))
  var len: Int = 0

  @Param(Array("cents", "canonized", "scattered"))
  var data: String = ""

  var arr: Array[Decimal64] = Array.empty
  var quantities: Array[Decimal64] = Array.empty
  var others: Array[Decimal64] = Array.empty
  var threshold: Decimal64 = Decimal64.fromInt(1234)

  @Setup(Level.Trial)
  def setup(): Unit =
    val rand = new scala.util.Random(0)
    arr = Array.fill(len) {
      val scale = if data == "scattered" then rand.nextInt(41) - 20 else 2
      val x = Decimal64.fromBigDecimal(java.math.BigDecimal.valueOf(rand.nextLong(2000000L) - 1000000L, scale))
      if data == "canonized" then x.canonize() else x
      end if
    }
    others = arr.reverse
    quantities = Array.fill(len) {
      val x = Decimal64.fromInt(rand.nextInt(1000))
      if data == "canonized" then x.canonize() else x
      end if
    }
  end setup

  @Benchmark
  def max_loop(bh: Blackhole): Unit =
    var best = arr(0)
    var i = 1
    while i < arr.length do
      if Decimal64.>(arr(i))(best) then best = arr(i)
      end if
      i += 1
    end while
    bh.consume(Decimal64.toUnderlying(best))
  end max_loop

  @Benchmark
  def max_kernel(bh: Blackhole): Unit = bh.consume(Decimal64.toUnderlying(arr.max))

  @Benchmark
  def min_loop(bh: Blackhole): Unit =
    var best = arr(0)
    var i = 1
    while i < arr.length do
      if Decimal64.<(arr(i))(best) then best = arr(i)
      end if
      i += 1
    end while
    bh.consume(Decimal64.toUnderlying(best))
  end min_loop

  @Benchmark
  def min_kernel(bh: Blackhole): Unit = bh.consume(Decimal64.toUnderlying(arr.min))

  @Benchmark
  def dot_loop(bh: Blackhole): Unit =
    var acc = Decimal64.fromInt(0)
    var i = 0
    while i < arr.length do
      acc = acc + arr(i) * quantities(i)
      i += 1
    end while
    bh.consume(Decimal64.toUnderlying(acc))
  end dot_loop

  @Benchmark
  def dot_kernel(bh: Blackhole): Unit = bh.consume(Decimal64.toUnderlying(arr.dot(quantities)))

  @Benchmark
  def lt_loop(bh: Blackhole): Unit =
    val out = new Array[Boolean](arr.length)
    var i = 0
    while i < arr.length do
      out(i) = Decimal64.<(arr(i))(threshold)
      i += 1
    end while
    bh.consume(out)
  end lt_loop

  @Benchmark
  def lt_kernel(bh: Blackhole): Unit = bh.consume(arr < threshold)

  @Benchmark
  def toDouble_loop(bh: Blackhole): Unit =
    val out = new Array[Double](arr.length)
    var i = 0
    while i < arr.length do
      out(i) = arr(i).toDouble
      i += 1
    end while
    bh.consume(out)
  end toDouble_loop

  @Benchmark
  def toDouble_kernel(bh: Blackhole): Unit = bh.consume(arr.toDoubleArray)

  @Benchmark
  def add_loop(bh: Blackhole): Unit =
    val out = new Array[Decimal64](arr.length)
    var i = 0
    while i < arr.length do
      out(i) = Decimal64.+(arr(i))(others(i))
      i += 1
    end while
    bh.consume(out)
  end add_loop

  @Benchmark
  def add_kernel(bh: Blackhole): Unit = bh.consume(arr + others)

  @Benchmark
  def sub_loop(bh: Blackhole): Unit =
    val out = new Array[Decimal64](arr.length)
    var i = 0
    while i < arr.length do
      out(i) = Decimal64.-(arr(i))(others(i))
      i += 1
    end while
    bh.consume(out)
  end sub_loop

  @Benchmark
  def sub_kernel(bh: Blackhole): Unit = bh.consume(arr - others)

  /** The kernel, then the removal of trailing zeros that it avoids, for the same bits as `add_loop`. */
  @Benchmark
  def add_kernel_canonized(bh: Blackhole): Unit =
    val out = arr + others
    var i = 0
    while i < out.length do
      out(i) = out(i).canonize()
      i += 1
    end while
    bh.consume(out)
  end add_kernel_canonized

end Decimal64OpsBenchmark
