package vecxt.benchmark

import microbench.*

import vecxt.all.*

/** Portable benchmark for `NDArray` reductions along an axis, and for max of a whole array.
  *
  *   - `*_axis0` - each column reduces to one element
  *   - `*_axis1` - each row reduces to one element
  *   - `max_double` / `max_float` / `max_slice` - the whole array, contiguous or not
  *
  * {{{
  * ./mill benchmark.jvm.microbench    NDArrayReductionBenchmark -wi 3 -i 5 -f 1
  * ./mill benchmark.native.microbench NDArrayReductionBenchmark -wi 3 -i 5 -f 1
  * ./mill benchmark.js.microbench     NDArrayReductionBenchmark -wi 3 -i 5 -f 1
  * }}}
  */
@State(Scope.Thread)
@BenchmarkMode(Array(Mode.Throughput))
class NDArrayReductionBenchmark:

  @Param(Array("10", "200"))
  var n: Int = 0 // not private: SMH rejects private @Params off the JVM

  var a: NDArray[Double] = NDArray(Array(0.0), Array(1, 1))
  var slice: NDArray[Double] = a
  var float: NDArray[Float] = NDArray(Array(0.0f), Array(1, 1))

  @Setup(Level.Trial)
  def setup(): Unit =
    val rand = new scala.util.Random(0)
    a = NDArray(Array.fill(n * n)(rand.nextDouble()), Array(n, n))
    slice = NDArray(Array.fill(2 * n * n)(rand.nextDouble()), Array(2 * n, n)).slice(0, 0, n)
    float = NDArray(Array.fill(n * n)(rand.nextFloat()), Array(n, n))
  end setup

  @Benchmark
  def sum_axis0(bh: Blackhole): Unit = bh.consume(a.sum(0))

  @Benchmark
  def sum_axis1(bh: Blackhole): Unit = bh.consume(a.sum(1))

  @Benchmark
  def max_axis0(bh: Blackhole): Unit = bh.consume(a.max(0))

  @Benchmark
  def max_axis1(bh: Blackhole): Unit = bh.consume(a.max(1))

  @Benchmark
  def argmax_axis0(bh: Blackhole): Unit = bh.consume(a.argmax(0))

  @Benchmark
  def argmax_axis1(bh: Blackhole): Unit = bh.consume(a.argmax(1))

  @Benchmark
  def max_double(bh: Blackhole): Unit = bh.consume(a.max)

  @Benchmark
  def max_float(bh: Blackhole): Unit = bh.consume(float.max)

  @Benchmark
  def max_slice(bh: Blackhole): Unit = bh.consume(slice.max)

end NDArrayReductionBenchmark
