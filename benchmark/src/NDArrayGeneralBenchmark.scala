package vecxt.benchmark

import microbench.*

import vecxt.all.*

/** Portable benchmark for `NDArray` operations whose operands are not contiguous in the same order.
  *
  *   - `add_contiguous` - the fast path, the baseline
  *   - `add_column` / `add_row` - a matrix plus a vector stretched to its shape with `broadcastTo`
  *   - `add_transposed` - a matrix plus a transposed view
  *   - `exp_slice` - a function of some of the rows of a matrix
  *   - `less_row` - a comparison with a stretched vector
  *
  * {{{
  * ./mill benchmark.jvm.microbench    NDArrayGeneralBenchmark -wi 3 -i 5 -f 1
  * ./mill benchmark.native.microbench NDArrayGeneralBenchmark -wi 3 -i 5 -f 1
  * ./mill benchmark.js.microbench     NDArrayGeneralBenchmark -wi 3 -i 5 -f 1
  * }}}
  */
@State(Scope.Thread)
@BenchmarkMode(Array(Mode.Throughput))
class NDArrayGeneralBenchmark:

  @Param(Array("10", "200"))
  var n: Int = 0 // not private: SMH rejects private @Params off the JVM

  var a: NDArray[Double] = NDArray(Array(0.0), Array(1, 1))
  var b: NDArray[Double] = a
  var column: NDArray[Double] = a
  var row: NDArray[Double] = a
  var transposed: NDArray[Double] = a
  var slice: NDArray[Double] = a

  @Setup(Level.Trial)
  def setup(): Unit =
    val rand = new scala.util.Random(0)
    def array(rows: Int, cols: Int) = NDArray(Array.fill(rows * cols)(rand.nextDouble()), Array(rows, cols))
    a = array(n, n)
    b = array(n, n)
    column = array(n, 1).broadcastTo(Array(n, n))
    row = array(1, n).broadcastTo(Array(n, n))
    transposed = array(n, n).T
    slice = array(2 * n, n).slice(0, 0, n)
  end setup

  @Benchmark
  def add_contiguous(bh: Blackhole): Unit = bh.consume(a + b)

  @Benchmark
  def add_column(bh: Blackhole): Unit = bh.consume(a + column)

  @Benchmark
  def add_row(bh: Blackhole): Unit = bh.consume(a + row)

  @Benchmark
  def add_transposed(bh: Blackhole): Unit = bh.consume(a + transposed)

  @Benchmark
  def exp_slice(bh: Blackhole): Unit = bh.consume(slice.exp)

  @Benchmark
  def less_row(bh: Blackhole): Unit = bh.consume(a < row)

end NDArrayGeneralBenchmark
