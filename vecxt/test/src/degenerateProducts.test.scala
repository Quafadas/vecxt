package vecxt

import all.*

/** Products where BLAS would do no multiplying: an operand without elements, or `alpha == 0`.
  *
  * What is left is `beta * c`. Leading dimensions of 0 and pointers into empty arrays are not valid arguments for BLAS,
  * so these never reach it on the JVM and Native, and the answer must not depend on the layout or the platform.
  */
class DegenerateProductsSuite extends munit.FunSuite:

  // Every (rows, inner, cols) with at least one empty operand.
  private val emptyShapes =
    for
      rows <- List(0, 1, 2, 3)
      inner <- List(0, 1, 2)
      cols <- List(0, 1, 3)
      if rows * inner == 0 || inner * cols == 0
    yield (rows, inner, cols)

  /** A dense matrix of ones, as it is and as the transpose of its transpose's storage. */
  private def doubles(r: Int, c: Int) =
    List(Matrix(Array.fill(r * c)(1.0), r, c), Matrix(Array.fill(r * c)(1.0), c, r).T)
  private def floats(r: Int, c: Int) =
    List(Matrix(Array.fill(r * c)(1.0f), r, c), Matrix(Array.fill(r * c)(1.0f), c, r).T)

  test("a product with an empty operand is all zeros") {
    for
      (rows, inner, cols) <- emptyShapes
      clue = s"$rows x $inner x $cols"
    do
      for a <- doubles(rows, inner); b <- doubles(inner, cols) do
        val p = a @@ b
        assertEquals(p.shape, (rows, cols), clue)
        assertEquals(p.raw.toList, List.fill(rows * cols)(0.0), clue)
      end for
      for a <- floats(rows, inner); b <- floats(inner, cols) do
        val p = a @@ b
        assertEquals(p.shape, (rows, cols), clue)
        assertEquals(p.raw.toList, List.fill(rows * cols)(0.0f), clue)
      end for
      val p = Matrix(Array.fill(rows * inner)(1), rows, inner) @@ Matrix(Array.fill(inner * cols)(1), inner, cols)
      assertEquals(p.shape, (rows, cols), clue)
      assertEquals(p.raw.toList, List.fill(rows * cols)(0), clue)
    end for
  }

  test("matmulInPlace! with an empty operand scales the output by beta") {
    for (a, b) <- doubles(2, 0).zip(doubles(0, 3)) do
      for (beta, expected) <- List((0.0, 0.0), (1.0, 4.0), (0.5, 2.0)) do
        val c = Matrix(Array.fill(6)(4.0), 2, 3)
        a.`matmulInPlace!`(b, c, 1.0, beta)
        assertEquals(c.raw.toList, List.fill(6)(expected), s"beta $beta")
      end for
      val c = Matrix(Array.fill(6)(Double.NaN), 2, 3)
      a.`matmulInPlace!`(b, c, 1.0, 0.0)
      assertEquals(c.raw.toList, List.fill(6)(0.0), "beta = 0 must not read the output")
    end for
    for (a, b) <- floats(2, 0).zip(floats(0, 3)) do
      for (beta, expected) <- List((0.0f, 0.0f), (1.0f, 4.0f), (0.5f, 2.0f)) do
        val c = Matrix(Array.fill(6)(4.0f), 2, 3)
        a.`matmulInPlace!`(b, c, 1.0f, beta)
        assertEquals(c.raw.toList, List.fill(6)(expected), s"beta $beta")
      end for
      val c = Matrix(Array.fill(6)(Float.NaN), 2, 3)
      a.`matmulInPlace!`(b, c, 1.0f, 0.0f)
      assertEquals(c.raw.toList, List.fill(6)(0.0f), "beta = 0 must not read the output")
    end for
  }

  test("matmulInPlace! with an empty operand leaves the array beyond a view alone") {
    val whole = Matrix(Array.fill(8)(4.0), 2, 4)
    Matrix(Array.empty[Double], 2, 0).`matmulInPlace!`(Matrix(Array.empty[Double], 0, 3), whole(::, 0 to 2), 1.0, 0.5)
    assertEquals(whole.raw.toList, List(2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 4.0, 4.0))

    val wholeF = Matrix(Array.fill(8)(4.0f), 2, 4)
    Matrix(Array.empty[Float], 2, 0)
      .`matmulInPlace!`(Matrix(Array.empty[Float], 0, 3), wholeF(::, 0 to 2), 1.0f, 0.5f)
    assertEquals(wholeF.raw.toList, List(2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 4.0f, 4.0f))
  }

  test("an empty operand gives zeros even if alpha is infinite") {
    for (a, b) <- doubles(2, 0).zip(doubles(0, 3)) do
      assertEquals(a.matmul(b, Double.PositiveInfinity, 0.0).raw.toList, List.fill(6)(0.0))
      assertEquals(a.*(Array.empty[Double], Double.PositiveInfinity).toList, List(0.0, 0.0))
    end for
    for (a, b) <- floats(2, 0).zip(floats(0, 3)) do
      assertEquals(a.matmul(b, Float.PositiveInfinity, 0.0f).raw.toList, List.fill(6)(0.0f))
      assertEquals(a.*(Array.empty[Float], Float.PositiveInfinity).toList, List(0.0f, 0.0f))
    end for
  }

  // 2 x 2 in each kind of layout, with a NaN at (0, 0): column-major, row-major, padded, neither stride 1, broadcast.
  private val nanLayouts = List((1, 2), (2, 1), (1, 4), (4, 1), (2, 4), (1, 0), (0, 1))

  test("alpha = 0 does not read the matrix or the vector, in any layout") {
    for (rs, cs) <- nanLayouts do
      val clue = s"strides ($rs, $cs)"
      val length = rs + cs + 1

      val m = Matrix[Double](Double.NaN +: Array.fill(length - 1)(0.0), 2, 2, rs, cs, 0)
      assertEquals(m.*(Array(1.0, Double.PositiveInfinity), 0.0).toList, List(0.0, 0.0), clue)
      val y = Array(4.0, 6.0)
      m.*=(Array(1.0, 1.0), y, 0.0, 0.5)
      assertEquals(y.toList, List(2.0, 3.0), clue)
      assertEquals(m.matmul(m, 0.0, 0.0).raw.toList, List.fill(4)(0.0), clue)

      val mf = Matrix[Float](Float.NaN +: Array.fill(length - 1)(0.0f), 2, 2, rs, cs, 0)
      assertEquals(mf.*(Array(1.0f, Float.PositiveInfinity), 0.0f).toList, List(0.0f, 0.0f), clue)
      val yf = Array(4.0f, 6.0f)
      mf.*=(Array(1.0f, 1.0f), yf, 0.0f, 0.5f)
      assertEquals(yf.toList, List(2.0f, 3.0f), clue)
      assertEquals(mf.matmul(mf, 0.0f, 0.0f).raw.toList, List.fill(4)(0.0f), clue)
    end for
  }

  test("a matrix-vector product with an empty matrix scales the output by beta") {
    for m <- doubles(2, 0) do
      assertEquals((m * Array.empty[Double]).toList, List(0.0, 0.0))
      val y = Array(4.0, 6.0)
      m.*=(Array.empty[Double], y, 1.0, 0.5)
      assertEquals(y.toList, List(2.0, 3.0))
    end for
    for m <- floats(2, 0) do
      assertEquals((m * Array.empty[Float]).toList, List(0.0f, 0.0f))
      val y = Array(4.0f, 6.0f)
      m.*=(Array.empty[Float], y, 1.0f, 0.5f)
      assertEquals(y.toList, List(2.0f, 3.0f))
    end for
    for m <- doubles(0, 2) do assertEquals((m * Array(1.0, 2.0)).length, 0)
    end for
    for m <- floats(0, 2) do assertEquals((m * Array(1.0f, 2.0f)).length, 0)
    end for
  }

end DegenerateProductsSuite
