package vecxt.benchmark

import microbench.*

import vecxt.all.*

/** Portable benchmark for reductions of a whole `NDArray`: contiguous, or a slice of some of the rows of a matrix.
  *
  * {{{
  * ./mill benchmark.jvm.microbench    NDArrayWholeBenchmark -wi 3 -i 5 -f 1
  * ./mill benchmark.native.microbench NDArrayWholeBenchmark -wi 3 -i 5 -f 1
  * ./mill benchmark.js.microbench     NDArrayWholeBenchmark -wi 3 -i 5 -f 1
  * }}}
  */
@State(Scope.Thread)
@BenchmarkMode(Array(Mode.Throughput))
class NDArrayWholeBenchmark:

  @Param(Array("10", "200"))
  var n: Int = 0 // not private: SMH rejects private @Params off the JVM

  var slice: NDArray[Double] = NDArray(Array(0.0), Array(1, 1))
  var sliceT: NDArray[Double] = slice
  var float: NDArray[Float] = NDArray(Array(0.0f), Array(1, 1))
  var floatSlice: NDArray[Float] = float
  var int: NDArray[Int] = NDArray(Array(0), Array(1, 1))
  var intSlice: NDArray[Int] = int
  var mask: NDArray[Boolean] = NDArray(Array(false), Array(1, 1))
  var maskSlice: NDArray[Boolean] = mask

  @Setup(Level.Trial)
  def setup(): Unit =
    val rand = new scala.util.Random(0)
    val m = 2 * n * n
    slice = NDArray(Array.fill(m)(rand.nextDouble()), Array(2 * n, n)).slice(0, 0, n)
    sliceT = slice.T
    float = NDArray(Array.fill(n * n)(rand.nextFloat()), Array(n, n))
    floatSlice = NDArray(Array.fill(m)(rand.nextFloat()), Array(2 * n, n)).slice(0, 0, n)
    int = NDArray(Array.fill(n * n)(rand.nextInt(1000)), Array(n, n))
    intSlice = NDArray(Array.fill(m)(rand.nextInt(1000)), Array(2 * n, n)).slice(0, 0, n)
    mask = NDArray(Array.fill(n * n)(rand.nextBoolean()), Array(n, n))
    maskSlice = NDArray(Array.fill(m)(rand.nextBoolean()), Array(2 * n, n)).slice(0, 0, n)
  end setup

  @Benchmark def slice_sum(bh: Blackhole): Unit = bh.consume(slice.sum)
  @Benchmark def slice_max(bh: Blackhole): Unit = bh.consume(slice.max)
  @Benchmark def slice_variance(bh: Blackhole): Unit = bh.consume(slice.variance)
  @Benchmark def slice_argmax(bh: Blackhole): Unit = bh.consume(slice.argmax)
  @Benchmark def sliceT_sum(bh: Blackhole): Unit = bh.consume(sliceT.sum)
  @Benchmark def float_slice_sum(bh: Blackhole): Unit = bh.consume(floatSlice.sum)
  @Benchmark def float_sum(bh: Blackhole): Unit = bh.consume(float.sum)
  @Benchmark def float_max(bh: Blackhole): Unit = bh.consume(float.max)
  @Benchmark def float_norm(bh: Blackhole): Unit = bh.consume(float.norm)
  @Benchmark def int_slice_sum(bh: Blackhole): Unit = bh.consume(intSlice.sum)
  @Benchmark def int_sum(bh: Blackhole): Unit = bh.consume(int.sum)
  @Benchmark def int_max(bh: Blackhole): Unit = bh.consume(int.max)
  @Benchmark def mask_slice_count(bh: Blackhole): Unit = bh.consume(maskSlice.countTrue)
  @Benchmark def mask_count(bh: Blackhole): Unit = bh.consume(mask.countTrue)

end NDArrayWholeBenchmark
