package vecxt

import all.*

/** `matmulInPlace!` against a triple loop, at every shape up to 9 and in every operand layout BLAS can express.
  *
  * The JS kernels work on four rows or columns at a time, so shapes either side of 4 and 8 reach both the grouped loop
  * and its leftovers.
  */
class MatmulSizesSuite extends munit.FunSuite:

  private val sizes = List(1, 2, 3, 4, 5, 7, 8, 9)

  /** Small distinct-ish integers, so every product is exact in both Double and Float. */
  private def entry(seed: Int)(i: Int, j: Int): Double = ((i * 7 + j * 13 + seed) % 11 - 5).toDouble

  /** The same logical matrix in four layouts: dense column-major, dense row-major, and an offset window of each. */
  private def layouts(rows: Int, cols: Int, f: (Int, Int) => Double): List[(Array[Double], Int, Int, Int)] =
    for (rowStride, colStride, offset) <- List(
        (1, rows, 0),
        (cols, 1, 0),
        (1, rows + 2, 3),
        (cols + 2, 1, 3)
      )
    yield
      val raw = Array.fill(offset + (rows - 1) * rowStride + (cols - 1) * colStride + 2)(1000.0)
      for i <- 0 until rows; j <- 0 until cols do raw(offset + i * rowStride + j * colStride) = f(i, j)
      end for
      (raw, rowStride, colStride, offset)

  private def check(alpha: Double, beta: Double): Unit =
    for rows <- sizes; inner <- sizes; cols <- sizes do
      val fa = entry(1)
      val fb = entry(4)
      val expected = Array.tabulate(rows * cols) { p =>
        val i = p % rows
        val j = p / rows
        alpha * (0 until inner).map(k => fa(i, k) * fb(k, j)).sum + beta * 2.0
      }
      for
        (ra, ars, acs, ao) <- layouts(rows, inner, fa)
        (rb, brs, bcs, bo) <- layouts(inner, cols, fb)
      do
        val clue = s"$rows x $inner x $cols, a strides ($ars, $acs) + $ao, b strides ($brs, $bcs) + $bo"

        val c = Matrix[Double](Array.fill(rows * cols)(2.0), rows, cols)
        Matrix[Double](ra, rows, inner, ars, acs, ao)
          .`matmulInPlace!`(Matrix[Double](rb, inner, cols, brs, bcs, bo), c, alpha, beta)
        assert(c.raw.sameElements(expected), s"Double, $clue")

        val cf = Matrix[Float](Array.fill(rows * cols)(2.0f), rows, cols)
        Matrix[Float](ra.map(_.toFloat), rows, inner, ars, acs, ao)
          .`matmulInPlace!`(
            Matrix[Float](rb.map(_.toFloat), inner, cols, brs, bcs, bo),
            cf,
            alpha.toFloat,
            beta.toFloat
          )
        assert(cf.raw.map(_.toDouble).sameElements(expected), s"Float, $clue")
      end for
    end for
  end check

  test("matmul matches a triple loop at every size and layout") {
    check(1.0, 0.0)
  }

  test("matmul applies alpha and beta at every size and layout") {
    check(2.0, 3.0)
  }

  test("matmul with beta = 0 does not read the destination") {
    val a = Matrix[Double](Array.fill(25)(1.0), 5, 5)
    val c = Matrix[Double](Array.fill(25)(Double.NaN), 5, 5)
    a.`matmulInPlace!`(a, c, 1.0, 0.0)
    assert(c.raw.forall(_ == 5.0))
  }
end MatmulSizesSuite
