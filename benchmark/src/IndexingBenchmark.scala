package vecxt.benchmark

import microbench.*

import vecxt.all.*

/** Portable benchmark for selecting and copying elements.
  *
  * {{{
  * ./mill benchmark.jvm.microbench    IndexingBenchmark -wi 3 -i 5 -f 1
  * ./mill benchmark.native.microbench IndexingBenchmark -wi 3 -i 5 -f 1
  * ./mill benchmark.js.microbench     IndexingBenchmark -wi 3 -i 5 -f 1
  * }}}
  */
@State(Scope.Thread)
@BenchmarkMode(Array(Mode.Throughput))
class IndexingBenchmark:

  @Param(Array("10", "200"))
  var n: Int = 0 // not private: SMH rejects private @Params off the JVM

  var a: NDArray[Double] = NDArray(Array(0.0), Array(1, 1))
  var slice: NDArray[Double] = a
  var transposed: NDArray[Double] = a
  var mask: NDArray[Boolean] = NDArray(Array(false), Array(1, 1))
  var index: Array[Int] = Array(0)
  var m: Matrix[Double] = Matrix(Array(0.0), (1, 1))
  var block: Matrix[Double] = m
  var matrixMask: Matrix[Boolean] = Matrix(Array(false), (1, 1))

  @Setup(Level.Trial)
  def setup(): Unit =
    val rand = new scala.util.Random(0)
    def random(size: Int) = Array.fill(size)(rand.nextDouble())
    a = NDArray(random(n * n), Array(n, n))
    slice = NDArray(random(2 * n * n), Array(2 * n, n)).slice(0, 0, n)
    transposed = a.T
    mask = NDArray(Array.fill(n * n)(rand.nextBoolean()), Array(n, n))
    index = Array.fill(n)(rand.nextInt(n))
    m = Matrix(random(n * n), (n, n))
    block = Matrix(random(2 * n * n), (2 * n, n))(0 until n, ::)
    matrixMask = Matrix(mask.data, (n, n))
  end setup

  @Benchmark def matrix_column(bh: Blackhole): Unit = bh.consume(m(::, 3))
  @Benchmark def matrix_rows(bh: Blackhole): Unit = bh.consume(m(index, ::))
  @Benchmark def matrix_deepCopy(bh: Blackhole): Unit = bh.consume(m.deepCopy)
  @Benchmark def block_deepCopy(bh: Blackhole): Unit = bh.consume(block.deepCopy)
  @Benchmark def slice_toArray(bh: Blackhole): Unit = bh.consume(slice.toArray)
  @Benchmark def transposed_toArray(bh: Blackhole): Unit = bh.consume(transposed.toArray)
  @Benchmark def rows(bh: Blackhole): Unit = bh.consume(a(index, ::))
  @Benchmark def masked(bh: Blackhole): Unit = bh.consume(a(mask))
  @Benchmark def stepped(bh: Blackhole): Unit = bh.consume(a(0 until n by 2, ::))
  @Benchmark def stepped_sum(bh: Blackhole): Unit = bh.consume(a(0 until n by 2, ::).sum)
  @Benchmark def stepped_add(bh: Blackhole): Unit = bh.consume(a(0 until n by 2, ::) + 1.0)

  @Benchmark def matrix_stepped(bh: Blackhole): Unit = bh.consume(m(0 until n by 2, ::))
  @Benchmark def matrix_stepped_sum(bh: Blackhole): Unit = bh.consume(m(0 until n by 2, ::).sum)
  @Benchmark def matrix_stepped_add(bh: Blackhole): Unit = bh.consume(m(0 until n by 2, ::) + 1.0)
  @Benchmark def matrix_stepped_matmul(bh: Blackhole): Unit = bh.consume(m(0 until n by 2, ::) @@ m)

  @Benchmark def assign_masked(bh: Blackhole): Unit =
    a(mask) = 1.0
    bh.consume(a)
  end assign_masked

  @Benchmark def assign_masked_transposed(bh: Blackhole): Unit =
    transposed(mask) = 1.0
    bh.consume(transposed)
  end assign_masked_transposed

  @Benchmark def matrix_assign_masked(bh: Blackhole): Unit =
    m(matrixMask) = 1.0
    bh.consume(m)
  end matrix_assign_masked

end IndexingBenchmark
