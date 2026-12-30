package vecxt.benchmark

import microbench.*

import vecxt.all.*

/** `Array ** power`. 2 and 3 multiply; 2.5 takes the general power function.
  *
  * {{{
  * ./mill benchmark.jvm.microbench    PowerBenchmark -wi 3 -i 5 -f 1
  * ./mill benchmark.native.microbench PowerBenchmark -wi 3 -i 5 -f 1
  * ./mill benchmark.js.microbench     PowerBenchmark -wi 3 -i 5 -f 1
  * }}}
  */
@State(Scope.Thread)
@BenchmarkMode(Array(Mode.Throughput))
class PowerBenchmark:

  @Param(Array("2", "3", "2.5"))
  var power: String = "" // not private: SMH rejects private @Params off the JVM

  var p: Double = 0.0
  var double: Array[Double] = Array.empty
  var float: Array[Float] = Array.empty

  @Setup(Level.Trial)
  def setup(): Unit =
    val rand = new scala.util.Random(0)
    p = power.toDouble
    double = Array.fill(10000)(rand.nextDouble() * 3)
    float = double.map(_.toFloat)
  end setup

  @Benchmark def power_double(bh: Blackhole): Unit = bh.consume(double ** p)
  @Benchmark def power_float(bh: Blackhole): Unit = bh.consume(float ** p.toFloat)
end PowerBenchmark
