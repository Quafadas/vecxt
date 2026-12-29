package vecxt.benchmark

import microbench.*

import vecxt.all.*

/** Portable benchmark for `where` with a random condition.
  *
  * {{{
  * ./mill benchmark.jvm.microbench    WhereBenchmark -wi 3 -i 5 -f 1
  * ./mill benchmark.native.microbench WhereBenchmark -wi 3 -i 5 -f 1
  * ./mill benchmark.js.microbench     WhereBenchmark -wi 3 -i 5 -f 1
  * }}}
  */
@State(Scope.Thread)
@BenchmarkMode(Array(Mode.Throughput))
class WhereBenchmark:

  @Param(Array("10", "200"))
  var n: Int = 0 // not private: SMH rejects private @Params off the JVM

  var c: NDArray[Boolean] = NDArray(Array(false), Array(1, 1))
  var x: NDArray[Double] = NDArray(Array(0.0), Array(1, 1))
  var y: NDArray[Double] = x
  var row: NDArray[Double] = x
  var slice: NDArray[Double] = x
  var xf: NDArray[Float] = NDArray(Array(0.0f), Array(1, 1))
  var yf: NDArray[Float] = xf

  @Setup(Level.Trial)
  def setup(): Unit =
    val rand = new scala.util.Random(0)
    def random(rows: Int, cols: Int) = NDArray(Array.fill(rows * cols)(rand.nextDouble()), Array(rows, cols))
    c = NDArray(Array.fill(n * n)(rand.nextBoolean()), Array(n, n))
    x = random(n, n)
    y = random(n, n)
    row = random(1, n).broadcastTo(Array(n, n))
    slice = random(2 * n, n).slice(0, 0, n)
    xf = NDArray(x.data.map(_.toFloat), Array(n, n))
    yf = NDArray(y.data.map(_.toFloat), Array(n, n))
  end setup

  @Benchmark def arrays(bh: Blackhole): Unit = bh.consume(where(c, x, y))
  @Benchmark def arrays_float(bh: Blackhole): Unit = bh.consume(where(c, xf, yf))
  @Benchmark def scalar_y(bh: Blackhole): Unit = bh.consume(where(c, x, 0.0))
  @Benchmark def scalars(bh: Blackhole): Unit = bh.consume(where(c, 1.0, 0.0))
  @Benchmark def sliced(bh: Blackhole): Unit = bh.consume(where(c, slice, y))
  @Benchmark def stretched(bh: Blackhole): Unit = bh.consume(where(c, x, row))

end WhereBenchmark
