package vecxt

import scala.compiletime.testing.typeCheckErrors

import munit.FunSuite

import vecxt.matrix.Matrix
import vecxt.ndarray.NDArray

/** The guards come with the object which has the operation, without `import vecxt.all.*`. */
class SelectionGuardImportsSuite extends FunSuite:

  private inline def refused(inline code: String): Unit =
    assert(typeCheckErrors(code).exists(_.message.contains("may be a copy")), code)

  private def matrix = Matrix(Array.tabulate(9)(_.toDouble), 3, 3)
  private val m = matrix
  private val a = NDArray(Array.tabulate(9)(_.toDouble), Array(3, 3))

  test("one object at a time") {
    refused("import vecxt.DoubleMatrix.*; m(Array(0, 2), ::).`exp!`")
    refused("import vecxt.DoubleMatrixElementwise.*; m(Array(0, 2), ::).`abs!`")
    refused("import vecxt.NDArrayDoubleMath.*; a(Array(0, 2), ::).`exp!`")
    refused("import vecxt.matrixUtil.*; m(Array(0, 2), ::).mapRowsInPlace(identity)")
    refused("import vecxt.MatrixInstance.*; m(Array(0, 2), ::).updateInPlace(0 to 0, ::, Array(1.0, 2.0, 3.0))")
  }

  test("the operators are still rewritten") {
    import vecxt.DoubleMatrix.*
    import vecxt.MatrixInstance.*
    val x = matrix
    x(Array(0, 2), ::) -= 1.0
    assertEquals(x.raw.toList, List(-1.0, 1.0, 1.0, 2.0, 4.0, 4.0, 5.0, 7.0, 7.0))
    x(Array(0, 2), ::) *= 2.0
    assertEquals(x.raw.toList, List(-2.0, 1.0, 2.0, 4.0, 4.0, 8.0, 10.0, 7.0, 14.0))
    x(Array(0, 2), ::) /= 2.0
    assertEquals(x.raw.toList, List(-1.0, 1.0, 1.0, 2.0, 4.0, 4.0, 5.0, 7.0, 7.0))
  }

  test("the operators of Matrix[Int] are rewritten too") {
    import vecxt.IntMatrix.*
    import vecxt.MatrixInstance.*
    val x = Matrix(Array.tabulate(4)(identity), 2, 2)
    x(Array(1), ::) += 1
    x(Array(1), ::) -= Matrix(Array(5, 6), 1, 2)
    x(Array(1), ::) *= 2
    assertEquals(x.raw.toList, List(0, -6, 2, -4))
  }
end SelectionGuardImportsSuite
