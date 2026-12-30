package vecxt.benchmark

import microbench.*

import vecxt.all.*

/** `elementRanks`, which does nearly all the work of `spearmansRankCorrelation`.
  *
  * {{{
  * ./mill benchmark.jvm.microbench    ElementRanksBenchmark -wi 3 -i 5 -f 1
  * ./mill benchmark.native.microbench ElementRanksBenchmark -wi 3 -i 5 -f 1
  * ./mill benchmark.js.microbench     ElementRanksBenchmark -wi 3 -i 5 -f 1
  * }}}
  */
@State(Scope.Thread)
@BenchmarkMode(Array(Mode.Throughput))
class ElementRanksBenchmark:

  @Param(Array("100", "10000", "100000"))
  var len: Int = 0 // not private: SMH rejects private @Params off the JVM

  var distinct: Array[Double] = Array.empty
  var tied: Array[Double] = Array.empty

  @Setup(Level.Trial)
  def setup(): Unit =
    val rand = new scala.util.Random(0)
    distinct = Array.fill(len)(rand.nextDouble())
    tied = Array.fill(len)(rand.nextInt(10).toDouble)
  end setup

  @Benchmark def ranks_distinct(bh: Blackhole): Unit = bh.consume(distinct.elementRanks)
  @Benchmark def ranks_tied(bh: Blackhole): Unit = bh.consume(tied.elementRanks)
end ElementRanksBenchmark
