package vecxt

import all.*

/** `argmax` / `argmin` follow numpy on NaN: the index of the first NaN is returned, on every platform.
  *
  * `n` is large enough that the JVM's block-based SIMD `argmax` / `argmin` run their main loop at any lane width up to
  * AVX-512 (blocks of at most 32 doubles), and the NaN / extremum pairs below sit beyond the first block. That is where
  * a lanewise `max` that propagated NaN used to hide a real maximum in the same lane.
  */
class ArgNaNSuite extends munit.FunSuite:

  private val n = 200

  /** numpy semantics, written as plainly as possible. */
  private def refArg(v: Array[Double], better: (Double, Double) => Boolean): Int =
    if v.isEmpty then -1
    else
      val firstNaN = v.indexWhere(_.isNaN)
      if firstNaN >= 0 then firstNaN
      else
        var best = 0
        var i = 1
        while i < v.length do
          if better(v(i), v(best)) then best = i
          end if
          i += 1
        end while
        best
      end if

  private def refArgmax(v: Array[Double]) = refArg(v, _ > _)
  private def refArgmin(v: Array[Double]) = refArg(v, _ < _)

  private def base(len: Int): Array[Double] = Array.tabulate(len)(i => (i % 7) * 0.1)

  test("Double argmax / argmin: first NaN wins, wherever it is") {
    for at <- Seq(0, 1, 5, 31, 32, 33, 100, n - 1) do
      val v = base(n)
      v(at) = Double.NaN
      assertEquals(v.argmax, at, s"argmax NaN@$at")
      assertEquals(v.argmin, at, s"argmin NaN@$at")
    end for
  }

  test("Float argmax / argmin: first NaN wins, wherever it is") {
    for at <- Seq(0, 1, 5, 31, 32, 33, 100, n - 1) do
      val v = Array.tabulate(n)(i => ((i % 7) * 0.1).toFloat)
      v(at) = Float.NaN
      assertEquals(v.argmax, at, s"argmax NaN@$at")
      assertEquals(v.argmin, at, s"argmin NaN@$at")
    end for
  }

  test("several NaNs: the first is returned") {
    val v = base(n)
    v(150) = Double.NaN
    v(40) = Double.NaN
    v(90) = Double.NaN
    assertEquals(v.argmax, 40)
    assertEquals(v.argmin, 40)
    val f = v.map(_.toFloat)
    assertEquals(f.argmax, 40)
    assertEquals(f.argmin, 40)
  }

  test("all NaN returns 0") {
    for len <- Seq(1, 3, n) do
      assertEquals(Array.fill(len)(Double.NaN).argmax, 0, s"len=$len")
      assertEquals(Array.fill(len)(Double.NaN).argmin, 0, s"len=$len")
      assertEquals(Array.fill(len)(Float.NaN).argmax, 0, s"len=$len")
      assertEquals(Array.fill(len)(Float.NaN).argmin, 0, s"len=$len")
    end for
  }

  test("the first NaN is found wherever it sits relative to a new extremum, beyond the first block") {
    for nanAt <- 32 until 96; extAt <- 32 until 96 if nanAt != extAt do
      val v = base(n)
      v(0) = 50.0 // settle the running max early, so later blocks are only rescanned if they beat it
      v(1) = -50.0 // likewise for the running min
      v(nanAt) = Double.NaN
      v(extAt) = 100.0
      assertEquals(v.argmax, refArgmax(v), s"argmax NaN@$nanAt max@$extAt")
      v(extAt) = -100.0
      assertEquals(v.argmin, refArgmin(v), s"argmin NaN@$nanAt min@$extAt")
    end for
  }

  test("no NaN: unchanged, first occurrence of the extremum") {
    val v = base(n)
    v(120) = 9.0
    v(170) = 9.0
    v(60) = -9.0
    v(130) = -9.0
    assertEquals(v.argmax, 120)
    assertEquals(v.argmin, 60)
    assertEquals(Array.fill(n)(Double.NegativeInfinity).argmax, 0)
    assertEquals(Array.fill(n)(Double.PositiveInfinity).argmin, 0)
  }

  test("NDArray[Double] flat argmax / argmin, contiguous and strided") {
    val arr = NDArray(Array(1.0, Double.NaN, 3.0, Double.NaN, 5.0, 0.0), Array(2, 3))
    assertEquals(arr.argmax, 1)
    assertEquals(arr.argmin, 1)
    // t is [3,2]; col-major traversal of t: 1, 3, 5, NaN, NaN, 0 → first NaN at flat index 3
    val t = arr.T
    assertEquals(t.argmax, 3)
    assertEquals(t.argmin, 3)
  }

  test("NDArray[Float] flat argmax / argmin, contiguous and strided") {
    val arr = NDArray(Array(1.0f, Float.NaN, 3.0f, Float.NaN, 5.0f, 0.0f), Array(2, 3))
    assertEquals(arr.argmax, 1)
    assertEquals(arr.argmin, 1)
    val t = arr.T
    assertEquals(t.argmax, 3)
    assertEquals(t.argmin, 3)
  }

  test("NDArray[Double] argmax / argmin along an axis: first NaN in each slice") {
    // [3,3] col-major. Columns: (1, NaN, 9), (NaN, 7, NaN), (4, 2, 8)
    val arr = NDArray(Array(1.0, Double.NaN, 9.0, Double.NaN, 7.0, Double.NaN, 4.0, 2.0, 8.0), Array(3, 3))
    assertEquals(arr.argmax(0).toArray.toSeq, Seq(1, 0, 2))
    assertEquals(arr.argmin(0).toArray.toSeq, Seq(1, 0, 1))
    // Rows: (1, NaN, 4), (NaN, 7, 2), (9, NaN, 8)
    assertEquals(arr.argmax(1).toArray.toSeq, Seq(1, 0, 1))
    assertEquals(arr.argmin(1).toArray.toSeq, Seq(1, 0, 1))
  }

  test("NDArray[Float] argmax / argmin along an axis: first NaN in each slice") {
    val arr = NDArray(Array(1.0f, Float.NaN, 9.0f, Float.NaN, 7.0f, Float.NaN, 4.0f, 2.0f, 8.0f), Array(3, 3))
    assertEquals(arr.argmax(0).toArray.toSeq, Seq(1, 0, 2))
    assertEquals(arr.argmin(0).toArray.toSeq, Seq(1, 0, 1))
    assertEquals(arr.argmax(1).toArray.toSeq, Seq(1, 0, 1))
    assertEquals(arr.argmin(1).toArray.toSeq, Seq(1, 0, 1))
  }

end ArgNaNSuite
