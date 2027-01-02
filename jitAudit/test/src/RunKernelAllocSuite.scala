package vecxt.jit

import munit.FunSuite
import vecxt.ElementwiseRuns
import vecxt.RunReductions
import vecxt.StridedReductions
import vecxt.WhereRuns
import vecxt.all.{*, given}

/** D1 for the kernels that handle one run of an `NDArray` or a `Matrix`, and the array kernels annotated with them.
  *
  * [[D1RunKernelSuite]] runs these with escape analysis on, and `D1EAOffRunKernelSuite` with it off. Each has a JVM of
  * its own, so the call sites stay as monomorphic as in [[D1Suite]], and there is one list of kernels instead of two to
  * keep in step.
  *
  * A kernel has a separate loop for each of the usual steps of its operands, so each of those is measured. `N` is not a
  * multiple of any number of lanes, so the scalar loop that finishes a run is measured too.
  */
abstract class RunKernelAllocSuite(scope: String) extends FunSuite:

  private val N = 1027
  private val Eps = 8L // bytes/op; see D1Suite
  private val Warmup = 20_000
  private val Reps = 20_000

  // Storing a result here stops C2 removing the reduction that gave it.
  @volatile private var doubleSink: Double = 0.0
  @volatile private var floatSink: Float = 0.0f
  @volatile private var intSink: Int = 0
  @volatile private var longSink: Long = 0L
  @volatile private var booleanSink: Boolean = false

  private val xd = Array.tabulate(N)(i => 1.0 + i % 7)
  private val yd = Array.tabulate(N)(i => 1.0 + i % 3)
  private val xf = xd.map(_.toFloat)
  private val yf = yd.map(_.toFloat)
  private val xi = xd.map(_.toInt)
  private val yi = yd.map(_.toInt)
  private val mask = Array.tabulate(N)(_ % 2 == 0)
  private val allTrue = Array.fill(N)(true)
  private val allFalse = new Array[Boolean](N)
  private val longs = Array.tabulate(N)(_.toLong)
  private val od = new Array[Double](N)
  private val of = new Array[Float](N)
  private val oi = new Array[Int](N)
  private val ob = new Array[Boolean](N)

  private inline def assertAllocFree(label: String)(inline body: => Unit): Unit =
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

  /** Two adjacent operands, then a number on the right, then a number on the left. */
  private inline def eachStep(label: String)(inline kernel: (Int, Int) => Unit): Unit =
    test(s"$scope: $label") {
      assertAllocFree(s"$label, steps 1 and 1")(kernel(1, 1))
      assertAllocFree(s"$label, steps 1 and 0")(kernel(1, 0))
      assertAllocFree(s"$label, steps 0 and 1")(kernel(0, 1))
    }

  // ── ElementwiseRuns ─────────────────────────────────────────────────────────

  eachStep("ElementwiseRuns.add(Double)")((sx, sy) => ElementwiseRuns.add(xd, 0, sx, yd, 0, sy, od, 0, N))

  eachStep("ElementwiseRuns.subtract(Double)")((sx, sy) => ElementwiseRuns.subtract(xd, 0, sx, yd, 0, sy, od, 0, N))

  eachStep("ElementwiseRuns.multiply(Double)")((sx, sy) => ElementwiseRuns.multiply(xd, 0, sx, yd, 0, sy, od, 0, N))

  eachStep("ElementwiseRuns.divide(Double)")((sx, sy) => ElementwiseRuns.divide(xd, 0, sx, yd, 0, sy, od, 0, N))

  eachStep("ElementwiseRuns.greater(Double)")((sx, sy) => ElementwiseRuns.greater(xd, 0, sx, yd, 0, sy, ob, 0, N))

  eachStep("ElementwiseRuns.greaterOrEqual(Double)")((sx, sy) =>
    ElementwiseRuns.greaterOrEqual(xd, 0, sx, yd, 0, sy, ob, 0, N)
  )

  eachStep("ElementwiseRuns.equal(Double)")((sx, sy) => ElementwiseRuns.equal(xd, 0, sx, yd, 0, sy, ob, 0, N))

  eachStep("ElementwiseRuns.notEqual(Double)")((sx, sy) => ElementwiseRuns.notEqual(xd, 0, sx, yd, 0, sy, ob, 0, N))

  eachStep("ElementwiseRuns.add(Float)")((sx, sy) => ElementwiseRuns.add(xf, 0, sx, yf, 0, sy, of, 0, N))

  eachStep("ElementwiseRuns.subtract(Float)")((sx, sy) => ElementwiseRuns.subtract(xf, 0, sx, yf, 0, sy, of, 0, N))

  eachStep("ElementwiseRuns.multiply(Float)")((sx, sy) => ElementwiseRuns.multiply(xf, 0, sx, yf, 0, sy, of, 0, N))

  eachStep("ElementwiseRuns.divide(Float)")((sx, sy) => ElementwiseRuns.divide(xf, 0, sx, yf, 0, sy, of, 0, N))

  eachStep("ElementwiseRuns.greater(Float)")((sx, sy) => ElementwiseRuns.greater(xf, 0, sx, yf, 0, sy, ob, 0, N))

  eachStep("ElementwiseRuns.greaterOrEqual(Float)")((sx, sy) =>
    ElementwiseRuns.greaterOrEqual(xf, 0, sx, yf, 0, sy, ob, 0, N)
  )

  eachStep("ElementwiseRuns.equal(Float)")((sx, sy) => ElementwiseRuns.equal(xf, 0, sx, yf, 0, sy, ob, 0, N))

  eachStep("ElementwiseRuns.notEqual(Float)")((sx, sy) => ElementwiseRuns.notEqual(xf, 0, sx, yf, 0, sy, ob, 0, N))

  eachStep("ElementwiseRuns.add(Int)")((sx, sy) => ElementwiseRuns.add(xi, 0, sx, yi, 0, sy, oi, 0, N))

  eachStep("ElementwiseRuns.subtract(Int)")((sx, sy) => ElementwiseRuns.subtract(xi, 0, sx, yi, 0, sy, oi, 0, N))

  eachStep("ElementwiseRuns.multiply(Int)")((sx, sy) => ElementwiseRuns.multiply(xi, 0, sx, yi, 0, sy, oi, 0, N))

  eachStep("ElementwiseRuns.divide(Int)")((sx, sy) => ElementwiseRuns.divide(xi, 0, sx, yi, 0, sy, oi, 0, N))

  eachStep("ElementwiseRuns.remainder(Int)")((sx, sy) => ElementwiseRuns.remainder(xi, 0, sx, yi, 0, sy, oi, 0, N))

  eachStep("ElementwiseRuns.greater(Int)")((sx, sy) => ElementwiseRuns.greater(xi, 0, sx, yi, 0, sy, ob, 0, N))

  eachStep("ElementwiseRuns.greaterOrEqual(Int)")((sx, sy) =>
    ElementwiseRuns.greaterOrEqual(xi, 0, sx, yi, 0, sy, ob, 0, N)
  )

  eachStep("ElementwiseRuns.equal(Int)")((sx, sy) => ElementwiseRuns.equal(xi, 0, sx, yi, 0, sy, ob, 0, N))

  eachStep("ElementwiseRuns.notEqual(Int)")((sx, sy) => ElementwiseRuns.notEqual(xi, 0, sx, yi, 0, sy, ob, 0, N))

  // ── WhereRuns ───────────────────────────────────────────────────────────────

  eachStep("WhereRuns.select(Double)")((sx, sy) => WhereRuns.select(mask, 0, 1, xd, 0, sx, yd, 0, sy, od, 0, N))

  test(s"$scope: WhereRuns.select(Double) of two numbers") {
    assertAllocFree("WhereRuns.select(Double), steps 0 and 0")(
      WhereRuns.select(mask, 0, 1, xd, 0, 0, yd, 0, 0, od, 0, N)
    )
  }

  eachStep("WhereRuns.select(Float)")((sx, sy) => WhereRuns.select(mask, 0, 1, xf, 0, sx, yf, 0, sy, of, 0, N))

  test(s"$scope: WhereRuns.select(Float) of two numbers") {
    assertAllocFree("WhereRuns.select(Float), steps 0 and 0")(
      WhereRuns.select(mask, 0, 1, xf, 0, 0, yf, 0, 0, of, 0, N)
    )
  }

  eachStep("WhereRuns.select(Int)")((sx, sy) => WhereRuns.select(mask, 0, 1, xi, 0, sx, yi, 0, sy, oi, 0, N))

  test(s"$scope: WhereRuns.select(Int) of two numbers") {
    assertAllocFree("WhereRuns.select(Int), steps 0 and 0")(
      WhereRuns.select(mask, 0, 1, xi, 0, 0, yi, 0, 0, oi, 0, N)
    )
  }

  // ── RunReductions, for adjacent elements ────────────────────────────────────

  test(s"$scope: RunReductions.sum(Double)") {
    assertAllocFree("RunReductions.sum(Double)") { doubleSink = RunReductions.sum(xd, 0, N, 1) }
  }

  test(s"$scope: RunReductions.product(Double)") {
    assertAllocFree("RunReductions.product(Double)") { doubleSink = RunReductions.product(xd, 0, N, 1) }
  }

  test(s"$scope: RunReductions.max(Double)") {
    assertAllocFree("RunReductions.max(Double)") { doubleSink = RunReductions.max(xd, 0, N, 1) }
  }

  test(s"$scope: RunReductions.min(Double)") {
    assertAllocFree("RunReductions.min(Double)") { doubleSink = RunReductions.min(xd, 0, N, 1) }
  }

  test(s"$scope: RunReductions.sumSqDev(Double)") {
    assertAllocFree("RunReductions.sumSqDev(Double)") { doubleSink = RunReductions.sumSqDev(xd, 0, N, 1, 2.0) }
  }

  test(s"$scope: RunReductions.sum(Float)") {
    assertAllocFree("RunReductions.sum(Float)") { doubleSink = RunReductions.sum(xf, 0, N, 1) }
  }

  test(s"$scope: RunReductions.product(Float)") {
    assertAllocFree("RunReductions.product(Float)") { doubleSink = RunReductions.product(xf, 0, N, 1) }
  }

  test(s"$scope: RunReductions.max(Float)") {
    assertAllocFree("RunReductions.max(Float)") { floatSink = RunReductions.max(xf, 0, N, 1) }
  }

  test(s"$scope: RunReductions.min(Float)") {
    assertAllocFree("RunReductions.min(Float)") { floatSink = RunReductions.min(xf, 0, N, 1) }
  }

  test(s"$scope: RunReductions.sumSqDev(Float)") {
    assertAllocFree("RunReductions.sumSqDev(Float)") { doubleSink = RunReductions.sumSqDev(xf, 0, N, 1, 2.0) }
  }

  test(s"$scope: RunReductions.sum(Int)") {
    assertAllocFree("RunReductions.sum(Int)") { intSink = RunReductions.sum(xi, 0, N, 1) }
  }

  test(s"$scope: RunReductions.product(Int)") {
    assertAllocFree("RunReductions.product(Int)") { intSink = RunReductions.product(xi, 0, N, 1) }
  }

  test(s"$scope: RunReductions.max(Int)") {
    assertAllocFree("RunReductions.max(Int)") { intSink = RunReductions.max(xi, 0, N, 1) }
  }

  test(s"$scope: RunReductions.min(Int)") {
    assertAllocFree("RunReductions.min(Int)") { intSink = RunReductions.min(xi, 0, N, 1) }
  }

  test(s"$scope: RunReductions.countTrue") {
    assertAllocFree("RunReductions.countTrue") { intSink = RunReductions.countTrue(mask, 0, N, 1) }
  }

  // Looks for a value that is not there, so that it reads the whole run.
  test(s"$scope: RunReductions.contains") {
    assertAllocFree("RunReductions.contains, looking for false") {
      booleanSink = RunReductions.contains(allTrue, 0, N, 1, false)
    }
    assertAllocFree("RunReductions.contains, looking for true") {
      booleanSink = RunReductions.contains(allFalse, 0, N, 1, true)
    }
  }

  // ── StridedReductions, for elements further apart ───────────────────────────

  test(s"$scope: StridedReductions.sum(Double)") {
    assertAllocFree("StridedReductions.sum(Double)") { doubleSink = StridedReductions.sum(xd, 0, N / 2, 2) }
  }

  test(s"$scope: StridedReductions.product(Double)") {
    assertAllocFree("StridedReductions.product(Double)") { doubleSink = StridedReductions.product(xd, 0, N / 2, 2) }
  }

  test(s"$scope: StridedReductions.max(Double)") {
    assertAllocFree("StridedReductions.max(Double)") { doubleSink = StridedReductions.max(xd, 0, N / 2, 2) }
  }

  test(s"$scope: StridedReductions.min(Double)") {
    assertAllocFree("StridedReductions.min(Double)") { doubleSink = StridedReductions.min(xd, 0, N / 2, 2) }
  }

  test(s"$scope: StridedReductions.sumSqDev(Double)") {
    assertAllocFree("StridedReductions.sumSqDev(Double)") {
      doubleSink = StridedReductions.sumSqDev(xd, 0, N / 2, 2, 2.0)
    }
  }

  test(s"$scope: StridedReductions.sum(Float)") {
    assertAllocFree("StridedReductions.sum(Float)") { doubleSink = StridedReductions.sum(xf, 0, N / 2, 2) }
  }

  test(s"$scope: StridedReductions.product(Float)") {
    assertAllocFree("StridedReductions.product(Float)") { doubleSink = StridedReductions.product(xf, 0, N / 2, 2) }
  }

  test(s"$scope: StridedReductions.max(Float)") {
    assertAllocFree("StridedReductions.max(Float)") { floatSink = StridedReductions.max(xf, 0, N / 2, 2) }
  }

  test(s"$scope: StridedReductions.min(Float)") {
    assertAllocFree("StridedReductions.min(Float)") { floatSink = StridedReductions.min(xf, 0, N / 2, 2) }
  }

  test(s"$scope: StridedReductions.sumSqDev(Float)") {
    assertAllocFree("StridedReductions.sumSqDev(Float)") {
      doubleSink = StridedReductions.sumSqDev(xf, 0, N / 2, 2, 2.0)
    }
  }

  test(s"$scope: StridedReductions.sum(Int)") {
    assertAllocFree("StridedReductions.sum(Int)") { intSink = StridedReductions.sum(xi, 0, N / 2, 2) }
  }

  test(s"$scope: StridedReductions.product(Int)") {
    assertAllocFree("StridedReductions.product(Int)") { intSink = StridedReductions.product(xi, 0, N / 2, 2) }
  }

  test(s"$scope: StridedReductions.max(Int)") {
    assertAllocFree("StridedReductions.max(Int)") { intSink = StridedReductions.max(xi, 0, N / 2, 2) }
  }

  test(s"$scope: StridedReductions.min(Int)") {
    assertAllocFree("StridedReductions.min(Int)") { intSink = StridedReductions.min(xi, 0, N / 2, 2) }
  }

  test(s"$scope: StridedReductions.sumInDouble(Int)") {
    assertAllocFree("StridedReductions.sumInDouble(Int)") {
      doubleSink = StridedReductions.sumInDouble(xi, 0, N / 2, 2)
    }
  }

  test(s"$scope: StridedReductions.dot") {
    assertAllocFree("StridedReductions.dot") { doubleSink = StridedReductions.dot(xd, 0, 2, yd, 0, 2, N / 2) }
  }

  test(s"$scope: StridedReductions.countTrue") {
    assertAllocFree("StridedReductions.countTrue") { intSink = StridedReductions.countTrue(mask, 0, N / 2, 2) }
  }

  // Looks for a value that is not there, so that it reads the whole run.
  test(s"$scope: StridedReductions.contains") {
    assertAllocFree("StridedReductions.contains, looking for false") {
      booleanSink = StridedReductions.contains(allTrue, 0, N / 2, 2, false)
    }
    assertAllocFree("StridedReductions.contains, looking for true") {
      booleanSink = StridedReductions.contains(allFalse, 0, N / 2, 2, true)
    }
  }

  // ── Array kernels ───────────────────────────────────────────────────────────

  test(s"$scope: doublearrays.maxSIMD") {
    assertAllocFree("doublearrays.maxSIMD") { doubleSink = xd.maxSIMD }
  }

  test(s"$scope: doublearrays.minSIMD") {
    assertAllocFree("doublearrays.minSIMD") { doubleSink = xd.minSIMD }
  }

  test(s"$scope: floatarrays.maxSIMD") {
    assertAllocFree("floatarrays.maxSIMD") { floatSink = xf.maxSIMD }
  }

  test(s"$scope: floatarrays.minSIMD") {
    assertAllocFree("floatarrays.minSIMD") { floatSink = xf.minSIMD }
  }

  test(s"$scope: LongArrays.sumSIMD") {
    assertAllocFree("LongArrays.sumSIMD") { longSink = longs.sumSIMD }
  }

  test(s"$scope: BooleanArrays.trues") {
    assertAllocFree("BooleanArrays.trues") { intSink = mask.trues }
  }

  test(s"$scope: BooleanArrays.not!") {
    val flipped = mask.clone()
    assertAllocFree("BooleanArrays.not!")(flipped.`not!`)
  }
end RunKernelAllocSuite
