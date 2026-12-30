package vecxt.benchmark

import microbench.*

import vecxt.all.*

/** `NDArray.sigmoid`, on a contiguous array and on a slice.
  *
  * {{{
  * ./mill benchmark.jvm.microbench    SigmoidBenchmark -wi 3 -i 5 -f 1
  * ./mill benchmark.native.microbench SigmoidBenchmark -wi 3 -i 5 -f 1
  * ./mill benchmark.js.microbench     SigmoidBenchmark -wi 3 -i 5 -f 1
  * }}}
  */
@State(Scope.Thread)
@BenchmarkMode(Array(Mode.Throughput))
class SigmoidBenchmark:

  @Param(Array("100", "65536"))
  var len: Int = 0 // not private: SMH rejects private @Params off the JVM

  var double: NDArray[Double] = NDArray(Array(0.0), Array(1))
  var float: NDArray[Float] = NDArray(Array(0.0f), Array(1))
  var slice: NDArray[Double] = double

  @Setup(Level.Trial)
  def setup(): Unit =
    val rand = new scala.util.Random(0)
    double = NDArray(Array.fill(len)(rand.nextGaussian() * 3), Array(len))
    float = NDArray(Array.fill(len)((rand.nextGaussian() * 3).toFloat), Array(len))
    slice = NDArray(Array.fill(2 * len)(rand.nextGaussian() * 3), Array(4, len / 2)).slice(0, 0, 2)
  end setup

  @Benchmark def sigmoid_double(bh: Blackhole): Unit = bh.consume(double.sigmoid)
  @Benchmark def sigmoid_float(bh: Blackhole): Unit = bh.consume(float.sigmoid)
  @Benchmark def sigmoid_slice(bh: Blackhole): Unit = bh.consume(slice.sigmoid)
end SigmoidBenchmark
