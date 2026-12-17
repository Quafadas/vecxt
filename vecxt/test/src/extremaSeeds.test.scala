package vecxt

import all.*
import dimensionExtender.DimensionExtender.Dimension.*

/** The identity element for `max` is -∞ and for `min` is +∞. Seeding a reduction with `±MaxValue` instead gives the
  * wrong answer whenever every element lies beyond it, and must agree across platforms.
  *
  * `n` is large enough that the vectorised main loops run (not only their scalar tails) at any lane width up to
  * AVX-512, and `at` lies beyond the first `argmax` / `argmin` block.
  */
class ExtremaSeedsSuite extends munit.FunSuite:

  private val n = 200
  private val at = 150

  test("Double max / min of all-infinite arrays") {
    for len <- Seq(1, 3, n) do
      assertEquals(Array.fill(len)(Double.NegativeInfinity).max, Double.NegativeInfinity, s"len=$len")
      assertEquals(Array.fill(len)(Double.PositiveInfinity).min, Double.PositiveInfinity, s"len=$len")
    end for
  }

  test("Float max / min of all-infinite arrays") {
    for len <- Seq(1, 3, n) do
      assertEquals(Array.fill(len)(Float.NegativeInfinity).max, Float.NegativeInfinity, s"len=$len")
      assertEquals(Array.fill(len)(Float.PositiveInfinity).min, Float.PositiveInfinity, s"len=$len")
    end for
  }

  test("Double max / min of an empty array are -∞ / +∞") {
    assertEquals(Array.empty[Double].max, Double.NegativeInfinity)
    assertEquals(Array.empty[Double].min, Double.PositiveInfinity)
  }

  test("Float max / min of an empty array are -∞ / +∞") {
    assertEquals(Array.empty[Float].max, Float.NegativeInfinity)
    assertEquals(Array.empty[Float].min, Float.PositiveInfinity)
  }

  test("Double argmax finds -MaxValue among -∞ beyond the first block") {
    val v = Array.fill(n)(Double.NegativeInfinity)
    v(at) = Double.MinValue
    assertEquals(v.argmax, at)
    assertEquals(v.max, Double.MinValue)
  }

  test("Double argmin finds MaxValue among +∞ beyond the first block") {
    val v = Array.fill(n)(Double.PositiveInfinity)
    v(at) = Double.MaxValue
    assertEquals(v.argmin, at)
    assertEquals(v.min, Double.MaxValue)
  }

  test("Float argmax / argmin find ±MaxValue among ∓∞") {
    val hi = Array.fill(n)(Float.NegativeInfinity)
    hi(at) = Float.MinValue
    assertEquals(hi.argmax, at)
    val lo = Array.fill(n)(Float.PositiveInfinity)
    lo(at) = Float.MaxValue
    assertEquals(lo.argmin, at)
  }

  test("Double argmin / argmax find an extremum that shares its block with the opposite extreme") {
    // Every block must be reduced with the operator that matches the search: a block holding both the global
    // minimum and a value above the running minimum must still be scanned.
    val lo = Array.fill(n)(5.0)
    lo(at) = 1.0
    lo(at + 1) = 10.0
    assertEquals(lo.argmin, at)
    val hi = Array.fill(n)(5.0)
    hi(at) = 10.0
    hi(at + 1) = 1.0
    assertEquals(hi.argmax, at)
  }

  test("argmin / argmax agree with a scalar scan on varied data") {
    val rng = scala.util.Random(42)
    for len <- Seq(1, 7, 31, 32, 33, 64, 65, 200, 1000) do
      val v = Array.fill(len)(rng.nextGaussian())
      assertEquals(v.argmin, v.indices.minBy(v(_)), s"argmin len=$len")
      assertEquals(v.argmax, v.indices.maxBy(v(_)), s"argmax len=$len")
    end for
  }

  test("argmax / argmin of all-infinite arrays return the first index") {
    assertEquals(Array.fill(n)(Double.NegativeInfinity).argmax, 0)
    assertEquals(Array.fill(n)(Double.PositiveInfinity).argmin, 0)
  }

  test("Double matrix max / min along a dimension of all-infinite entries") {
    val ninf = Matrix[Double](Array.fill(6)(Double.NegativeInfinity), (2, 3))
    val pinf = Matrix[Double](Array.fill(6)(Double.PositiveInfinity), (2, 3))
    assertEquals(ninf.max(Rows).raw.toSeq, Seq.fill(2)(Double.NegativeInfinity))
    assertEquals(ninf.max(Cols).raw.toSeq, Seq.fill(3)(Double.NegativeInfinity))
    assertEquals(pinf.min(Rows).raw.toSeq, Seq.fill(2)(Double.PositiveInfinity))
    assertEquals(pinf.min(Cols).raw.toSeq, Seq.fill(3)(Double.PositiveInfinity))
  }

  test("Float matrix max / min along a dimension of all-infinite entries") {
    val ninf = Matrix[Float](Array.fill(6)(Float.NegativeInfinity), (2, 3))
    val pinf = Matrix[Float](Array.fill(6)(Float.PositiveInfinity), (2, 3))
    assertEquals(ninf.max(Rows).raw.toSeq, Seq.fill(2)(Float.NegativeInfinity))
    assertEquals(ninf.max(Cols).raw.toSeq, Seq.fill(3)(Float.NegativeInfinity))
    assertEquals(pinf.min(Rows).raw.toSeq, Seq.fill(2)(Float.PositiveInfinity))
    assertEquals(pinf.min(Cols).raw.toSeq, Seq.fill(3)(Float.PositiveInfinity))
  }

end ExtremaSeedsSuite
