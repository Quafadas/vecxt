package vecxt.benchmark

import microbench.*

import vecxt.all.*

/** Portable benchmark, run on JVM, JS and Native by SMH.
  *
  * `dot` dispatches to a different backend on each platform: netlib `JavaBLAS.ddot` on the JVM, a while loop on JS and
  * CBLAS on Native.
  *
  * {{{
  * ./mill benchmark.jvm.microbench    CrossPlatformDot -wi 3 -i 5 -f 1
  * ./mill benchmark.native.microbench CrossPlatformDot -wi 3 -i 5 -f 1
  * ./mill benchmark.js.microbench     CrossPlatformDot -wi 3 -i 5 -f 1
  * }}}
  */
@State(Scope.Thread)
@BenchmarkMode(Array(Mode.Throughput))
class CrossPlatformDot:

  @Param(Array("100", "100000"))
  var len: Int = 0 // not private: SMH rejects private @Params off the JVM

  var a: Array[Double] = Array.empty
  var b: Array[Double] = Array.empty

  @Setup(Level.Trial)
  def setup(): Unit =
    val rand = new scala.util.Random(0)
    a = Array.fill(len)(rand.nextDouble())
    b = Array.fill(len)(rand.nextDouble())
  end setup

  @Benchmark
  def dot(bh: Blackhole): Unit = bh.consume(a.dot(b))

end CrossPlatformDot
