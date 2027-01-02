package vecxt

import all.*
import matrix.*

/** `updateInPlace` needs exactly as many new values as the row or column has, and changes nothing if it throws. */
class UpdateInPlaceLengthSuite extends munit.FunSuite:

  private def base = Matrix[Double](Array.tabulate(20)(_.toDouble), 4, 5)

  // Each is 2 x 3, over the same kind of backing array.
  private val layouts = List[(String, Matrix[Double] => Matrix[Double])](
    "dense" -> (_ => Matrix[Double](Array.tabulate(6)(_.toDouble), 2, 3)),
    "row-major" -> (_ => Matrix[Double](Array.tabulate(6)(_.toDouble), 3, 2).T),
    "offset view" -> (m => m(1 to 2, 1 to 3)),
    "reversed view" -> (m => m(3 to 1 by -2, 4 to 0 by -2))
  )

  for (name, make) <- layouts do
    test(s"wrong lengths throw and write nothing: $name") {
      val m = make(base)
      val before = m.raw.toList
      for n <- List(0, 1, 2, 4, 6) do
        val e = intercept[MatrixDimensionMismatch](m.updateInPlace(Array(1), ::, Array.fill(n)(-1.0)))
        assertEquals(e, MatrixDimensionMismatch(1, 3, 1, n))
      end for
      for n <- List(0, 1, 3, 6) do
        val e = intercept[MatrixDimensionMismatch](m.updateInPlace(::, Array(1), Array.fill(n)(-1.0)))
        assertEquals(e, MatrixDimensionMismatch(2, 1, n, 1))
      end for
      assertEquals(m.raw.toList, before)
    }

    test(s"the right length writes the row or column: $name") {
      val m = make(base)
      m.updateInPlace(Array(1), ::, Array(-1.0, -2.0, -3.0))
      assertEquals(m.row(1).toList, List(-1.0, -2.0, -3.0))
      m.updateInPlace(::, 2 to 2, Array(-4.0, -5.0))
      assertEquals(m.col(2).toList, List(-4.0, -5.0))
      assertEquals(m.row(1).toList, List(-1.0, -2.0, -5.0))
    }
  end for

  test("a row or column of an empty matrix takes no values") {
    val m = Matrix.zeros[Double]((0, 3))
    m.updateInPlace(::, Array(1), Array.empty[Double])
    intercept[MatrixDimensionMismatch](m.updateInPlace(::, Array(1), Array(1.0)))
  }

  test("the error for an unsupported selection suggests code that compiles") {
    val m = base
    val e = intercept[UnsupportedOperationException](m.updateInPlace(0 to 1, 0 to 1, Array(1.0, 2.0)))
    assert(e.getMessage.contains("(Array(0), ::)"), e.getMessage)
    assert(compileErrors("m.updateInPlace(Array(0), ::, Array(1.0, 2.0, 3.0, 4.0, 5.0))").isEmpty)
  }
end UpdateInPlaceLengthSuite
