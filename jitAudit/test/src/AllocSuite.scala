package vecxt.jit

import munit.FunSuite

/** The measurement and the data that the shared allocation suites have in common: see [[RunKernelAllocSuite]].
  *
  * `N` is not a multiple of any number of lanes, so the part that finishes an array is measured too.
  */
abstract class AllocSuite(scope: String) extends FunSuite:

  protected val N = 1027
  protected val Eps = 8L // bytes/op; see D1Suite
  protected val Warmup = 20_000
  protected val Reps = 20_000

  // Storing a result here stops C2 removing the reduction that gave it.
  @volatile protected var doubleSink: Double = 0.0
  @volatile protected var floatSink: Float = 0.0f
  @volatile protected var intSink: Int = 0
  @volatile protected var longSink: Long = 0L
  @volatile protected var booleanSink: Boolean = false

  protected val xd = Array.tabulate(N)(i => 1.0 + i % 7)
  protected val yd = Array.tabulate(N)(i => 1.0 + i % 3)
  protected val xf = xd.map(_.toFloat)
  protected val yf = yd.map(_.toFloat)
  protected val xi = xd.map(_.toInt)
  protected val yi = yd.map(_.toInt)
  protected val mask = Array.tabulate(N)(_ % 2 == 0)
  protected val allTrue = Array.fill(N)(true)
  protected val allFalse = new Array[Boolean](N)
  protected val longs = Array.tabulate(N)(_.toLong)
  protected val od = new Array[Double](N)
  protected val of = new Array[Float](N)
  protected val oi = new Array[Int](N)
  protected val ob = new Array[Boolean](N)

  protected inline def assertAllocFree(label: String)(inline body: => Unit): Unit =
    val total = AllocMeter.measureAlloc(Warmup, Reps)(body)
    if total < 0L && sys.env.contains("CI") then
      fail(s"[$scope] $label: CI detected but ThreadMXBean allocation tracking is unavailable.")
    end if
    assume(total >= 0L, s"[$scope] skip $label — ThreadMXBean allocation tracking not available on this JVM")
    val perOp = total.toDouble / Reps
    assert(
      perOp <= Eps,
      s"$scope github.com/Quafadas/vecxt/issues/105: $label allocated ${perOp.toLong} bytes/op " +
        s"(total $total bytes over $Reps iterations). It is annotated @AllocFree."
    )
  end assertAllocFree
end AllocSuite
