package vecxt.benchmark

import microbench.*

import vecxt.all.*

/** Integer matrix products on square n × n matrices: SIMD on the JVM, plain loops on JS and Native.
  *
  *   - `int_loop` - plain column-major scalar loops, the baseline
  *   - `int_gemm_transposed` - `a.T @@ b`, where `a.T` is row-major
  *   - `via_double` - convert to `Double`, use its product and convert back, the workaround without an integer one
  *
  * {{{
  * ./mill benchmark.jvm.microbench    IntMatmulBenchmark -wi 3 -i 5 -f 1
  * ./mill benchmark.native.microbench IntMatmulBenchmark -wi 3 -i 5 -f 1
  * ./mill benchmark.js.microbench     IntMatmulBenchmark -wi 3 -i 5 -f 1
  * }}}
  */
@State(Scope.Thread)
@BenchmarkMode(Array(Mode.Throughput))
class IntMatmulBenchmark:

  @Param(Array("4", "10", "16", "100", "500"))
  var n: Int = 0

  var a: Matrix[Int] = scala.compiletime.uninitialized
  var aT: Matrix[Int] = scala.compiletime.uninitialized
  var b: Matrix[Int] = scala.compiletime.uninitialized

  @Setup(Level.Trial)
  def setup(): Unit =
    val rand = new scala.util.Random(0)
    a = Matrix[Int](Array.fill(n * n)(rand.nextInt(1000)), (n, n))
    aT = a.T
    b = Matrix[Int](Array.fill(n * n)(rand.nextInt(1000)), (n, n))
    val expected = loop(a.raw, b.raw, n)
    if !(a @@ b).raw.sameElements(expected) then throw IllegalStateException(s"int_gemm is wrong for n=$n")
    end if
    if !viaDouble().sameElements(expected) then throw IllegalStateException(s"via_double is wrong for n=$n")
    end if
  end setup

  /** Column-major j-k-i order, so the inner loop is a contiguous axpy. */
  private def loop(a: Array[Int], b: Array[Int], n: Int): Array[Int] =
    val c = new Array[Int](n * n)
    var j = 0
    while j < n do
      var k = 0
      while k < n do
        val bkj = b(k + j * n)
        var i = 0
        while i < n do
          c(i + j * n) += a(i + k * n) * bkj
          i += 1
        end while
        k += 1
      end while
      j += 1
    end while
    c
  end loop

  private def toDouble(x: Array[Int]): Array[Double] =
    val out = new Array[Double](x.length)
    var i = 0
    while i < x.length do
      out(i) = x(i).toDouble
      i += 1
    end while
    out
  end toDouble

  private def viaDouble(): Array[Int] =
    val c = (Matrix[Double](toDouble(a.raw), (n, n)) @@ Matrix[Double](toDouble(b.raw), (n, n))).raw
    val out = new Array[Int](c.length)
    var i = 0
    while i < c.length do
      out(i) = c(i).toInt
      i += 1
    end while
    out
  end viaDouble

  @Benchmark
  def int_loop(bh: Blackhole): Unit = bh.consume(loop(a.raw, b.raw, n))

  @Benchmark
  def int_gemm(bh: Blackhole): Unit = bh.consume(a @@ b)

  @Benchmark
  def int_gemm_transposed(bh: Blackhole): Unit = bh.consume(aT @@ b)

  @Benchmark
  def via_double(bh: Blackhole): Unit = bh.consume(viaDouble())

end IntMatmulBenchmark
