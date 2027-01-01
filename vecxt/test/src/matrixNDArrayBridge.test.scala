package vecxt

import munit.FunSuite

import all.*

class MatrixNDArrayBridgeSuite extends FunSuite:

  /** Same shape, and the same element at every (row, col). */
  private def assertSame(m: Matrix[Double], a: NDArray[Double])(using munit.Location): Unit =
    assertEquals(a.shape.toSeq, Seq(m.rows, m.cols))
    for i <- 0 until m.rows; j <- 0 until m.cols do
      assertEquals(a(i, j), m.raw(m.offset + i * m.rowStride + j * m.colStride), s"at ($i, $j)")
    end for
  end assertSame

  private def data(n: Int): Array[Double] = Array.tabulate(n)(_.toDouble)

  private val matrices: List[(String, Matrix[Double])] = List(
    "column-major" -> Matrix(data(6), 2, 3),
    "row-major" -> Matrix(data(6), 2, 3, 3, 1, 0),
    "transposed" -> Matrix(data(6), 2, 3).transpose,
    "stepped with offset" -> Matrix(data(20), 2, 3, 2, 5, 1),
    "rows reversed" -> Matrix(data(6), 2, 3, -1, 2, 1),
    "broadcast rows" -> Matrix(data(3), 2, 3, 0, 1, 0),
    "1 x 1" -> Matrix(data(1), 1, 1),
    "no rows" -> Matrix(data(0), 0, 3)
  )

  matrices.foreach { (name, m) =>
    test(s"Matrix to NDArray and back: $name") {
      val a = m.toNDArray
      assertSame(m, a)
      assert(a.data eq m.raw)

      val back = a.toMatrix
      assert(back.raw eq m.raw)
      assertEquals(back.layout, m.layout)
    }
  }

  test("a sliced, transposed NDArray converts to a Matrix that calculates correctly") {
    // [[0, 3, 6, 9], [1, 4, 7, 10], [2, 5, 8, 11]] -> columns 1 and 2 -> transpose
    val view = NDArray(data(12), Array(3, 4)).slice(1, 1, 3).T
    val m = view.toMatrix
    assertSame(m, view)
    assertEquals(m.shape, (2, 3))
    assertEquals(m.sum, 33.0)

    // [[3, 4, 5], [6, 7, 8]] times its own transpose
    val product = m @@ m.transpose
    assertSame(product, NDArray(Array(50.0, 86.0, 86.0, 149.0), Array(2, 2)))
  }

  test("writes are visible through both types") {
    val m = Matrix(data(6), 2, 3)
    val a = m.toNDArray
    a(1, 2) = 42.0
    assertEquals(m(1, 2), 42.0)

    val back = a.toMatrix
    back((0, 1)) = -1.0
    assertEquals(a(0, 1), -1.0)
  }

  test("other element types keep their primitive backing array") {
    assertEquals(Matrix(Array(1, 2, 3, 4), 2, 2).toNDArray.toMatrix.raw.toSeq, Seq(1, 2, 3, 4))
    assertEquals(Matrix(Array(true, false), 1, 2).toNDArray.toMatrix.raw.toSeq, Seq(true, false))
    assertEquals(Matrix(Array(1.5f, 2.5f), 2, 1).toNDArray.toMatrix.raw.toSeq, Seq(1.5f, 2.5f))
  }

  test("toMatrix rejects anything that is not 2-D") {
    intercept[InvalidNDArray](NDArray.scalar(1.0).toMatrix)
    intercept[InvalidNDArray](NDArray.fromArray(data(3)).toMatrix)
    intercept[InvalidNDArray](NDArray(data(8), Array(2, 2, 2)).toMatrix)
  }

  test("unsqueeze picks a row or a column for a 1-D array") {
    val a = NDArray.fromArray(data(3))
    assertEquals(a.unsqueeze(0).toMatrix.shape, (1, 3))
    assertEquals(a.unsqueeze(1).toMatrix.shape, (3, 1))
  }

end MatrixNDArrayBridgeSuite
