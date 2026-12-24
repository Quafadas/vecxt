package vecxt.benchmark

import microbench.*

import vecxt.all.*

/** Portable matrix-matrix (`@@`) and matrix-vector (`*`) products on square n × n matrices, for Double and Float.
  *
  * Each platform has its own backend: netlib BLAS on the JVM, CBLAS on Native, and the `@stdlib/blas` shims on JS, which
  * copy every operand into a typed array and the result back out.
  *
  *   - `*_loop` - plain column-major scalar loops, the baseline a BLAS call has to beat
  *   - `double_gemm_transposed` - `a.T @@ b`, where `a.T` is a dense row-major view, so BLAS runs with `transA = "T"`
  *
  * On JS, `@@` prints a two-line warning on every call, enough output to crash the harness, so [[quietly]] discards it
  * there.
  *
  * {{{
  * ./mill benchmark.jvm.microbench    MatmulBenchmark -wi 3 -i 5 -f 1
  * ./mill benchmark.native.microbench MatmulBenchmark -wi 3 -i 5 -f 1
  * ./mill benchmark.js.microbench     MatmulBenchmark -wi 3 -i 5 -f 1
  * }}}
  */
@State(Scope.Thread)
@BenchmarkMode(Array(Mode.Throughput))
class MatmulBenchmark:

  @Param(Array("10", "100", "500"))
  var n: Int = 0 // square n × n; not private: SMH rejects private @Params off the JVM

  var ad: Matrix[Double] = scala.compiletime.uninitialized
  var adT: Matrix[Double] = scala.compiletime.uninitialized
  var bd: Matrix[Double] = scala.compiletime.uninitialized
  var af: Matrix[Float] = scala.compiletime.uninitialized
  var bf: Matrix[Float] = scala.compiletime.uninitialized
  var xd: Array[Double] = Array.empty
  var xf: Array[Float] = Array.empty

  private val onJs = System.getProperty("java.vm.name") == "Scala.js"
  private val discard = java.io.PrintStream(new java.io.OutputStream:
    def write(b: Int): Unit = ()
    override def write(b: Array[Byte], off: Int, len: Int): Unit = ())

  /** Runs `product`, dropping what it prints on JS. Elsewhere `@@` prints nothing and this is only a branch. */
  private inline def quietly[A](inline product: A): A =
    if onJs then Console.withOut(discard)(product) else product

  @Setup(Level.Trial)
  def setup(): Unit =
    val rand = new scala.util.Random(0)
    ad = Matrix[Double](Array.fill(n * n)(rand.nextDouble()), (n, n))
    adT = ad.T
    bd = Matrix[Double](Array.fill(n * n)(rand.nextDouble()), (n, n))
    af = Matrix[Float](Array.fill(n * n)(rand.nextFloat()), (n, n))
    bf = Matrix[Float](Array.fill(n * n)(rand.nextFloat()), (n, n))
    xd = Array.fill(n)(rand.nextDouble())
    xf = Array.fill(n)(rand.nextFloat())
    // The loops are only a fair baseline if they compute the same thing.
    checkClose("gemm", quietly(ad @@ bd).raw, gemmLoop(ad.raw, bd.raw, n))
    checkClose("gemv", ad * xd, gemvLoop(ad.raw, xd, n))
  end setup

  private def checkClose(what: String, actual: Array[Double], expected: Array[Double]): Unit =
    var i = 0
    while i < expected.length do
      if !(Math.abs(actual(i) - expected(i)) <= 1e-10 * n) then
        throw IllegalStateException(s"$what mismatch at $i for n=$n: vecxt=${actual(i)} loop=${expected(i)}")
      end if
      i += 1
    end while
  end checkClose

  /** Column-major j-k-i order, so the inner loop is a contiguous axpy. */
  private def gemmLoop(a: Array[Double], b: Array[Double], n: Int): Array[Double] =
    val c = new Array[Double](n * n)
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
  end gemmLoop

  private def gemvLoop(a: Array[Double], x: Array[Double], n: Int): Array[Double] =
    val y = new Array[Double](n)
    var j = 0
    while j < n do
      val xj = x(j)
      var i = 0
      while i < n do
        y(i) += a(i + j * n) * xj
        i += 1
      end while
      j += 1
    end while
    y
  end gemvLoop

  @Benchmark
  def double_gemm_loop(bh: Blackhole): Unit = bh.consume(gemmLoop(ad.raw, bd.raw, n))

  @Benchmark
  def double_gemm(bh: Blackhole): Unit = bh.consume(quietly(ad @@ bd))

  @Benchmark
  def double_gemm_transposed(bh: Blackhole): Unit = bh.consume(quietly(adT @@ bd))

  @Benchmark
  def float_gemm(bh: Blackhole): Unit = bh.consume(quietly(af @@ bf))

  @Benchmark
  def double_gemv_loop(bh: Blackhole): Unit = bh.consume(gemvLoop(ad.raw, xd, n))

  @Benchmark
  def double_gemv(bh: Blackhole): Unit = bh.consume(ad * xd)

  @Benchmark
  def float_gemv(bh: Blackhole): Unit = bh.consume(af * xf)

end MatmulBenchmark
