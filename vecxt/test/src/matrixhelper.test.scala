package vecxt

import munit.FunSuite

import all.*

class MatrixHelperSuite extends FunSuite:

  private def assertDiagonalMatrix(diagonal: Array[Double], matrix: Matrix[Double])(using loc: munit.Location): Unit =
    val size = diagonal.length
    assertEquals(matrix.rows, size)
    assertEquals(matrix.cols, size)
    var row = 0
    while row < size do
      var col = 0
      while col < size do
        val expected = if row == col then diagonal(row) else 0.0
        assertEqualsDouble(matrix(row, col), expected, 1e-9, clue = s"entry ($row,$col)")
        col += 1
      end while
      row += 1
    end while
    assertEquals(matrix.raw.length, size * size)
  end assertDiagonalMatrix

  test("Matrix.diag size 1 populates 1x1 matrix"):
    val diagonal = Array[Double](42.0)
    val diagMatrix = Matrix.createDiagonal(diagonal)
    assertDiagonalMatrix(diagonal, diagMatrix)

  test("Matrix.diag size 3 builds zero off-diagonal entries"):
    val diagonal = Array[Double](1.0, -2.5, 7.75)
    val diagMatrix = Matrix.createDiagonal(diagonal)
    assertDiagonalMatrix(diagonal, diagMatrix)

  test("Matrix.diag size 7 handles longer vectors"):
    val diagonal = Array.tabulate[Double](7)(i => (i + 1) * 0.5)
    val diagMatrix = Matrix.createDiagonal(diagonal)
    assertDiagonalMatrix(diagonal, diagMatrix)

  for (rows, cols) <- List((1, 1), (3, 3), (2, 5), (5, 2), (3, 1), (1, 3), (0, 3), (3, 0)) do
    test(s"eye and eyeOf put the diagonal in the right place: $rows x $cols"):
      def expected(on: Double) =
        for j <- 0 until cols; i <- 0 until rows yield if i == j then on else 0.0

      val eye = Matrix.eye[Double]((rows, cols))
      assertEquals(eye.shape, (rows, cols))
      assertEquals(eye.raw.toSeq, expected(1.0))

      val eyeOf = Matrix.eyeOf(2.5, (rows, cols))(0.0)
      assertEquals(eyeOf.shape, (rows, cols))
      assertEquals(eyeOf.raw.toSeq, expected(2.5))
  end for
end MatrixHelperSuite
