package vecxt

import all.*

/** Comparisons and `&&` / `||` against one-at-a-time answers, at every length up to 40.
  *
  * The JVM and Native kernels work on several elements at once, so this covers the grouped loops, their leftovers and
  * the empty array.
  */
class MaskSizesSuite extends munit.FunSuite:

  private val special =
    Array(0.0, -0.0, 1.0, -1.0, 2.0, Double.NaN, Double.PositiveInfinity, Double.NegativeInfinity, 0.5, 1.5, 1.0)

  private def check(actual: Array[Boolean], n: Int, what: String)(expected: Int => Boolean): Unit =
    assertEquals(actual.toList, List.tabulate(n)(expected), s"$what, length $n")

  test("Double and Float comparisons at every length") {
    for n <- 0 to 40; num <- List(1.0, 0.0, Double.NaN) do
      val d = Array.tabulate(n)(i => special(i % special.length))
      val f = d.map(_.toFloat)
      val numF = num.toFloat
      check(d < num, n, s"Double < $num")(d(_) < num)
      check(d <= num, n, s"Double <= $num")(d(_) <= num)
      check(d > num, n, s"Double > $num")(d(_) > num)
      check(d >= num, n, s"Double >= $num")(d(_) >= num)
      check(f < numF, n, s"Float < $num")(f(_) < numF)
      check(f <= numF, n, s"Float <= $num")(f(_) <= numF)
      check(f > numF, n, s"Float > $num")(f(_) > numF)
      check(f >= numF, n, s"Float >= $num")(f(_) >= numF)
    end for
  }

  test("&& and || at every length") {
    for n <- 0 to 40 do
      // Periods 2 and 3 against a word of 8: all four input pairs reach every position within a word.
      val a = Array.tabulate(n)(_ % 2 == 0)
      val b = Array.tabulate(n)(_ % 3 == 0)
      check(a && b, n, "&&")(i => a(i) && b(i))
      check(a || b, n, "||")(i => a(i) || b(i))
    end for
  }

  test("&& and || throw when the lengths differ") {
    // Lengths around the word and vector sizes, so that a short operand can end inside a grouped loop or after it.
    val lengths = List(0, 1, 2, 7, 8, 9, 16, 33, 64, 65)
    for n <- lengths; m <- lengths if n != m; x <- List(true, false); y <- List(true, false) do
      val a = Array.fill(n)(x)
      val b = Array.fill(m)(y)
      intercept[VectorDimensionMismatch](a && b)
      intercept[VectorDimensionMismatch](a || b)
    end for
  }
end MaskSizesSuite
