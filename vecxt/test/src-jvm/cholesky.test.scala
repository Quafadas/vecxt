package vecxt

import munit.FunSuite

import all.*

class CholeskySuite extends FunSuite:
  private val tolerance = 1e-9

  test("cholesky of 1x1 positive scalar") {

    val a = Matrix.fromRows[Double](
      Array(4.0)
    )

    val L = cholesky(a)

    assertEquals(L.rows, 1)
    assertEquals(L.cols, 1)
    assertEqualsDouble(L(0, 0), 2.0, tolerance)
  }

  test("random SPD") {

    val M = Matrix.rand(10, 10)
    val A = M @@ M.T
    val L = cholesky(A)
    assertMatrixEquals(L @@ L.T, A)
  }

  test("cholesky of 2x2 SPD matrix: L * L^T ≈ A") {
    // A is symmetric positive definite
    // | 4  2 |
    // | 2  3 |

    val a = Matrix.fromRows[Double](
      Array(4.0, 2.0),
      Array(2.0, 3.0)
    )

    val L = cholesky(a)

    // L should be lower-triangular with positive diagonal
    assertEqualsDouble(L(0, 1), 0.0, tolerance)
    assert(L(0, 0) > 0.0)
    assert(L(1, 1) > 0.0)

    // Reconstruct A via L * L^T and compare element-wise
    val reconstructed = L @@ L.T

    for
      i <- 0 until a.rows
      j <- 0 until a.cols
    do assertEqualsDouble(reconstructed(i, j), a(i, j), tolerance, clue = s"at ($i,$j)")
    end for
  }

  test("cholesky of 3x3 SPD matrix: L * L^T ≈ A") {
    // Construct A = B * B^T where B is random-ish but small integers

    val B = Matrix.fromRows[Double](
      Array(1.0, 2.0, 3.0),
      Array(0.0, 1.0, 4.0),
      Array(5.0, 6.0, 0.0)
    )

    val A = B @@ B.T

    val L = cholesky(A)

    // A should be reconstructed (within tolerance) from L * L^T
    val reconstructed = L @@ L.T

    for
      i <- 0 until A.rows
      j <- 0 until A.cols
    do assertEqualsDouble(reconstructed(i, j), A(i, j), tolerance, clue = s"at ($i,$j)")
    end for
  }

  test("cholesky throws for non-symmetric matrix") {
    // Not symmetric: (0,1) != (1,0)

    val a = Matrix.fromRows[Double](
      Array(1.0, 2.0),
      Array(3.0, 4.0)
    )

    intercept[MatrixNotSymmetricException] {
      cholesky(a)
    }
  }

  test("cholesky throws for non-positive-definite matrix (singular)") {
    // Symmetric but not positive definite (determinant is zero)
    // | 1  2 |
    // | 2  4 |

    val a = Matrix.fromRows[Double](
      Array(1.0, 2.0),
      Array(2.0, 4.0)
    )

    intercept[ArithmeticException] {
      cholesky(a)
    }
  }

  test("cholesky is lower-triangular: upper entries are zero") {
    // A simple 3x3 SPD matrix

    val a = Matrix.fromRows[Double](
      Array(25.0, 15.0, -5.0),
      Array(15.0, 18.0, 0.0),
      Array(-5.0, 0.0, 11.0)
    )

    val L = cholesky(a)

    for
      i <- 0 until L.rows
      j <- 0 until L.cols
      if j > i
    do assertEqualsDouble(L(i, j), 0.0, tolerance, clue = s"upper entry at ($i,$j) should be zero")
    end for
  }

  test("large elements that differ only by rounding are symmetric") {
    val a = Matrix.fromRows(Array(1e10 / 3, 1e10 / 7), Array(1e10 / 7 + 1e-6, 1e10))
    assertNotEquals(a(0, 1), a(1, 0))
    val L = cholesky(a)
    val back = L @@ L.T
    for i <- 0 until 2; j <- 0 until 2 do assertEqualsDouble(back(i, j), a(i, j), 1e-4)
    end for
  }

  test("small elements of opposite sign are not symmetric") {
    intercept[MatrixNotSymmetricException](cholesky(Matrix.fromRows(Array(4e-8, 1e-8), Array(-1e-8, 1e-7))))
    intercept[MatrixNotSymmetricException](
      cholesky(Matrix.fromRows(Array(4e-8f, 1e-8f), Array(-1e-8f, 1e-7f)))
    )
  }

  for bad <- Seq(Double.NaN, Double.PositiveInfinity, Double.NegativeInfinity) do
    test(s"$bad is rejected wherever it is") {
      // mirrored, only above the diagonal, only below, and on the diagonal
      for (a, b, c, d) <- Seq((1.0, bad, bad, 1.0), (1.0, bad, 0.0, 1.0), (1.0, 0.0, bad, 1.0), (1.0, 0.0, 0.0, bad))
      do
        intercept[IllegalArgumentException](cholesky(Matrix.fromRows(Array(a, b), Array(c, d))))
        intercept[IllegalArgumentException](
          cholesky(Matrix.fromRows(Array(a.toFloat, b.toFloat), Array(c.toFloat, d.toFloat)))
        )
      end for
    }
  end for

  test("NaN outside a view does not affect cholesky") {
    val nan = Double.NaN
    val parent = Matrix[Double](Array(4.0, 0.0, nan, 0.0, 9.0, nan, nan, nan, nan), 3, 3)
    assertEquals(cholesky(parent(0 until 2, 0 until 2)).raw.toSeq, Seq(2.0, 0.0, 0.0, 3.0))
  }
end CholeskySuite
