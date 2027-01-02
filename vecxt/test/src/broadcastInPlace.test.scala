package vecxt

import munit.FunSuite

import all.*

/** A matrix with a zero stride repeats elements, so changing it in place is rejected, on every platform. */
class BroadcastInPlaceSuite extends FunSuite:

  // 8 x 3 and 3 x 8, so that the repeated axis is longer than a SIMD vector.
  private def rejects[A](name: String, raw: Array[A])(change: Matrix[A] => Unit)(using munit.Location): Unit =
    val before = raw.toList
    for (layout, m) <- List(
        "rows" -> Matrix[A](raw, 8, 3, 0, 1, 0),
        "columns" -> Matrix[A](raw, 3, 8, 1, 0, 0),
        "rows, stepped" -> Matrix[A](raw, 8, 2, 0, 2, 0),
        "everything" -> Matrix[A](raw, 8, 8, 0, 0, 1)
      )
    do
      intercept[UnsupportedLayoutException](change(m))
      assertEquals(raw.toList, before, s"$name changed a matrix with repeated $layout")
    end for
  end rejects

  private def mask(m: Matrix[?]) = Matrix.zeros[Boolean](m.shape)

  test("Double") {
    def check(name: String)(f: Matrix[Double] => Unit)(using munit.Location) = rejects(name, Array(0.1, 0.2, 0.3))(f)
    check("+= scalar")(_ += 1.0)
    check("-= scalar")(_ -= 1.0)
    check("*= scalar")(_ *= 2.0)
    check("/= scalar")(_ /= 2.0)
    check("scalar +=")(m => 1.0 += m)
    check("scalar -=")(m => 1.0 -= m)
    check("scalar *=")(m => 2.0 *= m)
    check("scalar /=")(m => 2.0 /= m)
    check("+= array")(m => m += Array.fill(m.cols)(1.0))
    check("+= matrix")(m => m += m.deepCopy)
    check("-= matrix")(m => m -= m.deepCopy)
    check("*= matrix")(m => m *= m.deepCopy)
    check("/= matrix")(m => m /= m.deepCopy)
    check("*:*=")(m => m *:*= mask(m))
    check("exp!")(_.`exp!`)
    check("log!")(_.`log!`)
    check("sqrt!")(_.`sqrt!`)
    check("sin!")(_.`sin!`)
    check("cos!")(_.`cos!`)
    check("tan!")(_.`tan!`)
    check("abs!")(_.`abs!`)
    check("expm1!")(_.`expm1!`)
    check("log10!")(_.`log10!`)
    check("log1p!")(_.`log1p!`)
    check("cbrt!")(_.`cbrt!`)
    check("asin!")(_.`asin!`)
    check("acos!")(_.`acos!`)
    check("atan!")(_.`atan!`)
    check("sinh!")(_.`sinh!`)
    check("cosh!")(_.`cosh!`)
    check("tanh!")(_.`tanh!`)
    check("sigmoid!")(_.`sigmoid!`)
    check("clamp!")(_.`clamp!`(0.15, 0.25))
  }

  test("Float") {
    def check(name: String)(f: Matrix[Float] => Unit)(using munit.Location) = rejects(name, Array(0.1f, 0.2f, 0.3f))(f)
    check("+= scalar")(_ += 1.0f)
    check("-= scalar")(_ -= 1.0f)
    check("*= scalar")(_ *= 2.0f)
    check("/= scalar")(_ /= 2.0f)
    check("scalar +=")(m => 1.0f += m)
    check("scalar -=")(m => 1.0f -= m)
    check("scalar *=")(m => 2.0f *= m)
    check("scalar /=")(m => 2.0f /= m)
    check("+= array")(m => m += Array.fill(m.cols)(1.0f))
    check("-= array")(m => m -= Array.fill(m.cols)(1.0f))
    check("+= matrix")(m => m += m.deepCopy)
    check("-= matrix")(m => m -= m.deepCopy)
    check("*= matrix")(m => m *= m.deepCopy)
    check("/= matrix")(m => m /= m.deepCopy)
    check("*:*=")(m => m *:*= mask(m))
    check("exp!")(_.`exp!`)
    check("log!")(_.`log!`)
    check("sqrt!")(_.`sqrt!`)
    check("sin!")(_.`sin!`)
    check("cos!")(_.`cos!`)
    check("tan!")(_.`tan!`)
    check("abs!")(_.`abs!`)
    check("expm1!")(_.`expm1!`)
    check("log10!")(_.`log10!`)
    check("log1p!")(_.`log1p!`)
    check("cbrt!")(_.`cbrt!`)
    check("asin!")(_.`asin!`)
    check("acos!")(_.`acos!`)
    check("atan!")(_.`atan!`)
    check("sinh!")(_.`sinh!`)
    check("cosh!")(_.`cosh!`)
    check("tanh!")(_.`tanh!`)
    check("sigmoid!")(_.`sigmoid!`)
    check("clamp!")(_.`clamp!`(0.15f, 0.25f))
  }

  test("any element type") {
    def check(name: String)(f: Matrix[Int] => Unit)(using munit.Location) = rejects(name, Array(1, 2, 3))(f)
    check("+= number")(_ += 1)
    check("-= number")(_ -= 1)
    check("*= number")(_ *= 2)
    check("+= matrix")(m => m += m.deepCopy)
    check("-= matrix")(m => m -= m.deepCopy)
    check("*= matrix")(m => m *= m.deepCopy)
    check("update by mask")(m => m(mask(m)) = 5)
    check("update by function")(m => m((i: Int) => i > 1) = 5)
    check("updateInPlace, row")(m => m.updateInPlace(Array(0), ::, Array.fill(m.cols)(5)))
    check("updateInPlace, column")(m => m.updateInPlace(::, Array(0), Array.fill(m.rows)(5)))
    check("mapRowsInPlace")(_.mapRowsInPlace(_.map(_ + 1)))
    check("mapColsInPlace")(_.mapColsInPlace(_.map(_ + 1)))
    rejects("not!", Array(true, false, true))(_.`not!`)
  }

  test("a zero stride along an axis of length one repeats nothing, so it is allowed") {
    val row = Matrix(Array(1.0f, 2.0f), 1, 2, 0, 1, 0)
    row += 1.0f
    assertEquals(row.raw.toList, List(2.0f, 3.0f))
    val col = Matrix(Array(1.0, 2.0), 2, 1, 1, 0, 0)
    col += 1.0
    assertEquals(col.raw.toList, List(2.0, 3.0))
  }

  test("operations that return a new matrix still accept a broadcast, and so does setting one element") {
    val m = Matrix(Array(1.0f, 2.0f), 8, 2, 0, 1, 0)
    assertEquals((m + 1.0f).deepCopy.raw.toList, List.fill(8)(2.0f) ++ List.fill(8)(3.0f))
    assertEquals((m * 2.0f).deepCopy.raw.toList, List.fill(8)(2.0f) ++ List.fill(8)(4.0f))
    assertEquals(m.sum(Dimension.Cols).raw.toList, List(8.0f, 16.0f))
    m(0, 0) = 5.0f
    assertEquals(m(7, 0), 5.0f)
  }
end BroadcastInPlaceSuite
