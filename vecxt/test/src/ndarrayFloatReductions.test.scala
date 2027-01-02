package vecxt

import munit.FunSuite

import all.*

class NDArrayFloatReductionsSuite extends FunSuite:

  test("NDArray[Float] sum") {
    val a = NDArray(Array(1.0f, 2.0f, 3.0f, 4.0f), Array(4))
    assertEqualsDouble(a.sum.toDouble, 10.0, 1e-6)
  }

  test("NDArray[Float] mean") {
    val a = NDArray(Array(2.0f, 4.0f, 6.0f, 8.0f), Array(4))
    assertEqualsDouble(a.mean.toDouble, 5.0, 1e-6)
  }

  test("NDArray[Float] min / max") {
    val a = NDArray(Array(3.0f, 1.0f, 4.0f, 1.0f, 5.0f, 9.0f), Array(6))
    assertEqualsDouble(a.min.toDouble, 1.0, 1e-6)
    assertEqualsDouble(a.max.toDouble, 9.0, 1e-6)
  }

  test("NDArray[Float] product") {
    val a = NDArray(Array(1.0f, 2.0f, 3.0f, 4.0f), Array(4))
    assertEqualsDouble(a.product.toDouble, 24.0, 1e-6)
  }

  test("NDArray[Float] norm") {
    val a = NDArray(Array(3.0f, 4.0f), Array(2))
    assertEqualsDouble(a.norm.toDouble, 5.0, 1e-6)
  }

  test("NDArray[Float] argmax / argmin") {
    val a = NDArray(Array(3.0f, 1.0f, 4.0f, 1.0f, 5.0f, 9.0f), Array(6))
    assertEquals(a.argmax, 5)
    assertEquals(a.argmin, 1)
  }

  test("NDArray[Float] sum(axis=0) on 2×3") {
    val a = NDArray(Array(1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f), Array(2, 3))
    val result = a.sum(0)
    assertEquals(result.shape.toSeq, Seq(3))
    assertEquals(result.toArray.toSeq, Seq(3.0f, 7.0f, 11.0f))
  }

  test("NDArray[Float] max(axis=0) on 2×3") {
    val a = NDArray(Array(1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f), Array(2, 3))
    val result = a.max(0)
    assertEquals(result.shape.toSeq, Seq(3))
    assertEquals(result.toArray.toSeq, Seq(2.0f, 4.0f, 6.0f))
  }

  test("NDArray[Float] argmax(axis=0) on 2×3") {
    val a = NDArray(Array(1.0f, 4.0f, 3.0f, 2.0f, 5.0f, 6.0f), Array(2, 3))
    val result = a.argmax(0)
    assertEquals(result.shape.toSeq, Seq(3))
    assertEquals(result.toArray.toSeq, Seq(1, 0, 1))
  }

  test("NDArray[Float] axis out of range throws") {
    val a = NDArray(Array(1.0f, 2.0f, 3.0f), Array(3))
    intercept[InvalidNDArray](a.sum(-1))
    intercept[InvalidNDArray](a.sum(1))
  }

  // Long enough for the SIMD loops of the JVM, which must not add up in `Float`.
  private def assertRelative(actual: Float, expected: Double, clue: String)(using munit.Location): Unit =
    assertEqualsDouble(actual / expected, 1.0, 1e-6, clue)

  /** `rows x cols` elements, `f(i, j)`, as a dense array, its transpose, a padded view and a reversed view. */
  private def layouts(rows: Int, cols: Int)(f: (Int, Int) => Float): List[(String, NDArray[Float])] =
    val dense = Array.tabulate(rows * cols)(k => f(k % rows, k / rows))
    val padded = Array.fill((rows + 1) * cols + 1)(Float.NaN)
    val reversed = new Array[Float](rows * cols)
    for j <- 0 until cols; i <- 0 until rows do
      padded(1 + i + j * (rows + 1)) = f(i, j)
      reversed(rows * cols - 1 - i - j * rows) = f(i, j)
    end for
    List(
      "dense" -> NDArray(dense, Array(rows, cols)),
      "padded" -> mkNDArray(padded, Array(rows, cols), Array(1, rows + 1), 1),
      "reversed" -> mkNDArray(reversed, Array(rows, cols), Array(-1, -rows), rows * cols - 1)
    )
  end layouts

  test("NDArray[Float] norm does not overflow or underflow part way, in any layout") {
    for x <- List(3e20f, 3e-25f); (name, a) <- layouts(64, 64)((_, _) => x) do
      assertRelative(a.norm, x.toDouble * 64, name)
      assertRelative(a.norm(0).data(5), x.toDouble * 8, name)
      assertRelative(a.norm(1).data(5), x.toDouble * 8, name)
    end for
  }

  test("NDArray[Float] reductions of a view do not lose the small elements") {
    // 2^24 and then ones: adding 1 to a `Float` of 2^24 does not change it.
    val (rows, cols) = (4096, 3)
    def big(x: Float)(i: Int, j: Int): Float = if i < 64 then x else 1.0f
    val n = rows * cols
    val sum = 64.0 * cols * 16777216.0 + (rows - 64) * cols
    for (name, a) <- layouts(rows, cols)(big(4096.0f)) do assertRelative(a.norm, Math.sqrt(sum), s"norm $name")
    end for
    for (name, a) <- layouts(rows, cols)(big(16777216.0f)) if name != "dense" do
      assertRelative(a.sum, sum, s"sum $name")
      assertRelative(a.mean, sum / n, s"mean $name")
    end for
  }

  test("NDArray[Float] variance of a view with a large mean") {
    // The deviations are 0.5, and the mean needs more digits than the sum has in `Float`.
    for (name, a) <- layouts(1024, 9)((i, _) => if i % 2 == 0 then 4096.0f else 4097.0f) if name != "dense" do
      assertEqualsDouble(a.variance, 0.25, 1e-6, name)
      assertEqualsDouble(a.std, 0.5, 1e-6, name)
      assertEqualsDouble(a.variance(0).data(3), 0.25, 1e-6, name)
    end for
  }

  test("NDArray[Float] reductions of runs of every length up to 70") {
    for rows <- 1 to 70; (name, a) <- layouts(rows, 3)((i, j) => i - 7.5f + j) do
      val v = for j <- 0 until 3; i <- 0 until rows yield i - 7.5 + j
      val clue = s"$name, $rows rows"
      assertEqualsDouble(a.sum, v.sum, 1e-3, clue)
      assertRelative(a.norm, Math.sqrt(v.map(x => x * x).sum), clue)
      val col = v.slice(rows, 2 * rows)
      val mean = col.sum / rows
      assertEqualsDouble(a.sum(0).data(1), col.sum, 1e-3, clue)
      assertEqualsDouble(a.variance(0).data(1), col.map(x => (x - mean) * (x - mean)).sum / rows, 1e-3, clue)
      assertRelative(a.norm(0).data(1), Math.sqrt(col.map(x => x * x).sum), clue)
    end for
  }

  test("NDArray[Float] reductions of a long run with NaN or infinity") {
    for (name, a) <- layouts(40, 2)((i, j) => if i == 3 && j == 0 then Float.NaN else 1.0f) do
      assert(a.sum.isNaN && a.norm.isNaN && a.sum(0).data(0).isNaN && a.norm(0).data(0).isNaN, name)
      assertEquals(a.sum(0).data(1), 40.0f, name)
    end for
    for (name, a) <- layouts(40, 2)((i, j) => if i == 3 && j == 0 then Float.NegativeInfinity else 1.0f) do
      assertEquals((a.sum, a.norm), (Float.NegativeInfinity, Float.PositiveInfinity), name)
    end for
  }
end NDArrayFloatReductionsSuite
