package vecxt

import all.*

/** Edge cases of `linspace`, `productExceptSelf` and `logSumExp`, which must not depend on the platform.
  *
  * The lengths for `logSumExp` and `productExceptSelf` go past one SIMD vector, so that on the JVM both the vector loop
  * and the scalar tail are used.
  */
class ArrayEdgeCasesSuite extends munit.FunSuite:

  private val inf = Double.PositiveInfinity
  private val infF = Float.PositiveInfinity

  // `==` cannot be used to check for NaN.
  private def assertNaN(d: Double, clue: String)(implicit loc: munit.Location): Unit =
    assert(d.isNaN, s"$clue: expected NaN, got $d")

  test("linspace of length 0 is empty, and of length 1 is the start") {
    assertEquals(linspace(1.0, 5.0, 0).toList, Nil)
    assertEquals(linspace(1.0, 5.0, 1).toList, List(1.0))
  }

  test("linspace starts and ends exactly at its bounds") {
    for
      (a, b) <- List((0.0, 1.0), (1.0, 0.0), (-0.1, 0.3), (0.1, 0.7), (2.0, 2.0))
      n <- 2 to 200
    do
      val v = linspace(a, b, n)
      assertEquals(v.length, n)
      assertEquals(v.head, a, s"first of linspace($a, $b, $n)")
      assertEquals(v.last, b, s"last of linspace($a, $b, $n)")
    end for
  }

  test("productExceptSelf of an empty array is empty, and of one element is 1") {
    assertEquals(Array.empty[Double].productExceptSelf.toList, Nil)
    assertEquals(Array(7.0).productExceptSelf.toList, List(1.0))
    assertEquals(Array.empty[Float].productExceptSelf.toList, Nil)
    assertEquals(Array(7.0f).productExceptSelf.toList, List(1.0f))
  }

  test("logSumExp is infinite if any element is positive infinity") {
    assertEquals(Array(inf, 1.0).logSumExp, inf)
    assertEquals(Array(infF, 1.0f).logSumExp, infF)
    for n <- 1 to 35; at <- List(0, n / 2, n - 1) do
      assertEquals(Array.fill(n)(1.0).updated(at, inf).logSumExp, inf, s"length $n, at $at")
      assertEquals(Array.fill(n)(1.0f).updated(at, infF).logSumExp, infF, s"length $n, at $at")
    end for
    assertEquals(Array(inf, -inf).logSumExp, inf)
    assertEquals(Array(infF, -infF).logSumExp, infF)
  }

  test("logSumExp is negative infinity if every element is, or there are none") {
    for n <- 0 to 35 do
      assertEquals(Array.fill(n)(-inf).logSumExp, -inf, s"length $n")
      assertEquals(Array.fill(n)(-infF).logSumExp, -infF, s"length $n")
    end for
  }

  test("logSumExp ignores negative infinity among finite elements") {
    for n <- 2 to 35 do
      assertEqualsDouble(Array.fill(n)(-inf).updated(n / 2, 3.0).logSumExp, 3.0, 1e-12, s"length $n")
      assertEqualsDouble(Array.fill(n)(-infF).updated(n / 2, 3.0f).logSumExp.toDouble, 3.0, 1e-6, s"length $n")
    end for
  }

  test("logSumExp is NaN if any element is NaN, even next to an infinity") {
    for other <- List(1.0, inf, -inf); n <- 2 to 35; at <- List(0, n / 2, n - 1) do
      val clue = s"$other, length $n, at $at"
      assertNaN(Array.fill(n)(other).updated(at, Double.NaN).logSumExp, clue)
      assertNaN(Array.fill(n)(other.toFloat).updated(at, Float.NaN).logSumExp.toDouble, clue)
    end for
  }

  // It used to return the array on the JVM and JS, and nothing on Native.
  test("/= with a scalar divides in place and returns Unit, as the other in-place operators do") {
    def isUnit[A](result: A)(using A =:= Unit): Unit = ()
    for n <- 0 to 35 do
      val a = Array.tabulate(n)(_ + 0.1)
      val want = a.map(_ / 3.0).toList
      isUnit(a /= 3.0)
      assertEquals(a.toList, want, s"Double, length $n")
      val f = Array.tabulate(n)(_ + 0.1f)
      val wantF = f.map(x => (x / 3.0f).toFloat).toList
      isUnit(f /= 3.0f)
      assertEquals(f.toList, wantF, s"Float, length $n")
    end for
  }
end ArrayEdgeCasesSuite
