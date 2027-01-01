package vecxt

import munit.FunSuite

import all.*

class DeterminantSuite extends FunSuite:

  private val tolerance = 1e-10

  test("determinant of 1x1 matrix") {
    val mat = Matrix.fromRows[Double](
      Array(5.0)
    )
    assertEqualsDouble(mat.det, 5.0, tolerance)
  }

  test("determinant of 2x2 matrix") {
    // | 3  8 |
    // | 4  6 |
    // det = 3*6 - 8*4 = 18 - 32 = -14
    val mat = Matrix.fromRows[Double](
      Array(3.0, 8.0),
      Array(4.0, 6.0)
    )
    assertEqualsDouble(mat.det, -14.0, tolerance)
  }

  test("determinant of 2x2 identity matrix") {
    val mat = Matrix.eye[Double](2)
    assertEqualsDouble(mat.det, 1.0, tolerance)
  }

  test("determinant of 3x3 identity matrix") {
    val mat = Matrix.eye[Double](3)
    assertEqualsDouble(mat.det, 1.0, tolerance)
  }

  test("determinant of 3x3 matrix") {
    // | 6  1  1 |
    // | 4 -2  5 |
    // | 2  8  7 |
    // det = 6*(-2*7 - 5*8) - 1*(4*7 - 5*2) + 1*(4*8 - (-2)*2)
    //     = 6*(-14 - 40) - 1*(28 - 10) + 1*(32 + 4)
    //     = 6*(-54) - 1*(18) + 1*(36)
    //     = -324 - 18 + 36
    //     = -306
    val mat = Matrix.fromRows[Double](
      Array(6.0, 1.0, 1.0),
      Array(4.0, -2.0, 5.0),
      Array(2.0, 8.0, 7.0)
    )
    assertEqualsDouble(mat.det, -306.0, tolerance)
  }

  test("determinant of 3x3 singular matrix (zero determinant)") {
    // | 1  2  3 |
    // | 4  5  6 |
    // | 7  8  9 |
    // This matrix is singular (rows are linearly dependent)
    val mat = Matrix.fromRows[Double](
      Array(1.0, 2.0, 3.0),
      Array(4.0, 5.0, 6.0),
      Array(7.0, 8.0, 9.0)
    )
    assertEqualsDouble(mat.det, 0.0, tolerance)
  }

  test("determinant of 4x4 identity matrix") {
    val mat = Matrix.eye[Double](4)
    assertEqualsDouble(mat.det, 1.0, tolerance)
  }

  test("determinant of 4x4 matrix") {
    // | 5  7  6  5 |
    // | 7  10 8  7 |
    // | 6  8  10 9 |
    // | 5  7  9  10|
    // Expected determinant: 1
    val mat = Matrix.fromRows[Double](
      Array(5.0, 7.0, 6.0, 5.0),
      Array(7.0, 10.0, 8.0, 7.0),
      Array(6.0, 8.0, 10.0, 9.0),
      Array(5.0, 7.0, 9.0, 10.0)
    )
    assertEqualsDouble(mat.det, 1.0, tolerance)
  }

  test("determinant of upper triangular matrix") {
    // | 3  6  9  |
    // | 0  2  4  |
    // | 0  0  5  |
    // det = 3 * 2 * 5 = 30
    val mat = Matrix.fromRows[Double](
      Array(3.0, 6.0, 9.0),
      Array(0.0, 2.0, 4.0),
      Array(0.0, 0.0, 5.0)
    )
    assertEqualsDouble(mat.det, 30.0, tolerance)
  }

  test("determinant of lower triangular matrix") {
    // | 4  0  0  |
    // | 2  3  0  |
    // | 1  5  6  |
    // det = 4 * 3 * 6 = 72
    val mat = Matrix.fromRows[Double](
      Array(4.0, 0.0, 0.0),
      Array(2.0, 3.0, 0.0),
      Array(1.0, 5.0, 6.0)
    )
    assertEqualsDouble(mat.det, 72.0, tolerance)
  }

  test("determinant of diagonal matrix") {
    // | 2  0  0  |
    // | 0  3  0  |
    // | 0  0  4  |
    // det = 2 * 3 * 4 = 24
    val mat = Matrix.fromRows[Double](
      Array(2.0, 0.0, 0.0),
      Array(0.0, 3.0, 0.0),
      Array(0.0, 0.0, 4.0)
    )
    assertEqualsDouble(mat.det, 24.0, tolerance)
  }

  test("determinant of matrix with row of zeros") {
    // | 1  2  3  |
    // | 0  0  0  |
    // | 4  5  6  |
    // det = 0 (row of zeros)
    val mat = Matrix.fromRows[Double](
      Array(1.0, 2.0, 3.0),
      Array(0.0, 0.0, 0.0),
      Array(4.0, 5.0, 6.0)
    )
    assertEqualsDouble(mat.det, 0.0, tolerance)
  }

  test("determinant throws exception for non-square matrix") {
    val mat = Matrix[Double](Array(1.0, 2.0, 3.0, 4.0, 5.0, 6.0), (2, 3))
    intercept[IllegalArgumentException] {
      mat.det
    }
  }

  test("determinant of negative values") {
    // | -2  1  |
    // |  3 -4  |
    // det = (-2)*(-4) - 1*3 = 8 - 3 = 5
    val mat = Matrix.fromRows[Double](
      Array(-2.0, 1.0),
      Array(3.0, -4.0)
    )
    assertEqualsDouble(mat.det, 5.0, tolerance)
  }

  test("determinant of 5x5 matrix") {
    // A more complex case
    val mat = Matrix.fromRows[Double](
      Array(1.0, 2.0, 3.0, 4.0, 5.0),
      Array(2.0, 3.0, 4.0, 5.0, 6.0),
      Array(3.0, 4.0, 5.0, 6.0, 7.0),
      Array(4.0, 5.0, 6.0, 7.0, 8.0),
      Array(5.0, 6.0, 7.0, 8.0, 9.0)
    )
    // This is a singular matrix with all rows linearly dependent
    assertEqualsDouble(mat.det, 0.0, tolerance)
  }

  // Adjugate matrix tests
  test("adjugate of 1x1 matrix") {
    val mat = Matrix.fromRows[Double](
      Array(5.0)
    )
    val adj = mat.adj
    assertEqualsDouble(adj(0, 0), 1.0, tolerance)
  }

  test("adjugate of 2x2 matrix") {
    // | 3  8 |        | 6  -8 |
    // | 4  6 |  adj = |-4   3 |
    val mat = Matrix.fromRows[Double](
      Array(3.0, 8.0),
      Array(4.0, 6.0)
    )
    val adj = mat.adj
    assertEqualsDouble(adj(0, 0), 6.0, tolerance)
    assertEqualsDouble(adj(0, 1), -8.0, tolerance)
    assertEqualsDouble(adj(1, 0), -4.0, tolerance)
    assertEqualsDouble(adj(1, 1), 3.0, tolerance)
  }

  test("adjugate of 2x2 identity matrix") {
    val mat = Matrix.eye[Double](2)
    val adj = mat.adj
    assertEqualsDouble(adj(0, 0), 1.0, tolerance)
    assertEqualsDouble(adj(0, 1), 0.0, tolerance)
    assertEqualsDouble(adj(1, 0), 0.0, tolerance)
    assertEqualsDouble(adj(1, 1), 1.0, tolerance)
  }

  test("adjugate of 3x3 matrix") {
    // | 1  2  3 |
    // | 0  4  5 |
    // | 1  0  6 |
    val mat = Matrix.fromRows[Double](
      Array(1.0, 2.0, 3.0),
      Array(0.0, 4.0, 5.0),
      Array(1.0, 0.0, 6.0)
    )
    val adj = mat.adj

    // Verify A * adj(A) = det(A) * I
    val det = mat.det
    val product = mat @@ adj
    val identity = Matrix.eye[Double](3)

    for
      i <- 0 until 3
      j <- 0 until 3
    do assertEqualsDouble(product(i, j), det * identity(i, j), 1e-9, s"Mismatch at ($i,$j)")
    end for
  }

  test("adjugate of 3x3 identity matrix") {
    val mat = Matrix.eye[Double](3)
    val adj = mat.adj
    // Adjugate of identity is identity
    for
      i <- 0 until 3
      j <- 0 until 3
    do assertEqualsDouble(adj(i, j), mat(i, j), tolerance)
    end for
  }

  test("adjugate satisfies A * adj(A) = det(A) * I for 4x4 matrix") {
    val mat = Matrix.fromRows[Double](
      Array(1.0, 2.0, 3.0, 4.0),
      Array(2.0, 1.0, 4.0, 3.0),
      Array(3.0, 4.0, 1.0, 2.0),
      Array(4.0, 3.0, 2.0, 1.0)
    )
    val adj = mat.adj
    val det = mat.det
    val product = mat @@ adj
    val identity = Matrix.eye[Double](4)

    for
      i <- 0 until 4
      j <- 0 until 4
    do assertEqualsDouble(product(i, j), det * identity(i, j), 1e-8, s"Mismatch at ($i,$j)")
    end for
  }

  test("adjugate of diagonal matrix") {
    val mat = Matrix.fromRows[Double](
      Array(2.0, 0.0, 0.0),
      Array(0.0, 3.0, 0.0),
      Array(0.0, 0.0, 4.0)
    )
    val adj = mat.adj
    // For diagonal matrix, adj is diagonal with reciprocal products
    assertEqualsDouble(adj(0, 0), 12.0, tolerance) // 3*4
    assertEqualsDouble(adj(1, 1), 8.0, tolerance) // 2*4
    assertEqualsDouble(adj(2, 2), 6.0, tolerance) // 2*3

    // Off-diagonal should be zero
    for
      i <- 0 until 3
      j <- 0 until 3
      if i != j
    do assertEqualsDouble(adj(i, j), 0.0, tolerance)
    end for
  }

  test("adjugate throws exception for non-square matrix") {
    val mat = Matrix.fromRows[Double](
      Array(1.0, 2.0, 3.0),
      Array(4.0, 5.0, 6.0)
    )
    intercept[IllegalArgumentException] {
      mat.adj
    }
  }

  test("adjugate of singular matrix") {
    // Singular matrix (det = 0)
    val mat = Matrix.fromRows[Double](
      Array(1.0, 2.0, 3.0),
      Array(2.0, 4.0, 6.0),
      Array(3.0, 6.0, 9.0)
    )
    val adj = mat.adj
    val det = mat.det
    assertEqualsDouble(det, 0.0, tolerance, "Determinant should be zero")

    // For singular matrix, A * adj(A) = 0 matrix (since det = 0)
    val product = mat @@ adj
    for
      i <- 0 until 3
      j <- 0 until 3
    do assertEqualsDouble(product(i, j), 0.0, 1e-9, s"Product should be zero at ($i,$j)")
    end for
  }

  // Matrix inverse tests
  test("inverse of 1x1 matrix") {
    val mat = Matrix.fromRows[Double](
      Array(5.0)
    )
    val inv = mat.inv
    assertEqualsDouble(inv(0, 0), 0.2, tolerance, "1/5 = 0.2")
  }

  test("inverse of 2x2 matrix") {
    // | 3  8 |        | -3/7   4/7 |
    // | 4  6 |  inv = | 2/7   -3/14|
    val mat = Matrix.fromRows[Double](
      Array(3.0, 8.0),
      Array(4.0, 6.0)
    )
    val inv = mat.inv
    assertEqualsDouble(inv(0, 0), -3.0 / 7.0, tolerance, "Element (0,0)")
    assertEqualsDouble(inv(0, 1), 4.0 / 7.0, tolerance, "Element (0,1)")
    assertEqualsDouble(inv(1, 0), 2.0 / 7.0, tolerance, "Element (1,0)")
    assertEqualsDouble(inv(1, 1), -3.0 / 14.0, tolerance, "Element (1,1)")
  }

  test("inverse of 2x2 identity matrix") {
    val mat = Matrix.eye[Double](2)
    val inv = mat.inv
    // Inverse of identity is identity
    for
      i <- 0 until 2
      j <- 0 until 2
    do assertEqualsDouble(inv(i, j), mat(i, j), tolerance, s"Identity inverse at ($i,$j)")
    end for
  }

  test("inverse satisfies A * A⁻¹ = I for 3x3 matrix") {
    val mat = Matrix.fromRows[Double](
      Array(1.0, 2.0, 3.0),
      Array(0.0, 4.0, 5.0),
      Array(1.0, 0.0, 6.0)
    )
    val inv = mat.inv
    val product = mat @@ inv
    val identity = Matrix.eye[Double](3)

    for
      i <- 0 until 3
      j <- 0 until 3
    do assertEqualsDouble(product(i, j), identity(i, j), 1e-9, s"A * A⁻¹ = I at ($i,$j)")
    end for
  }

  test("inverse satisfies A⁻¹ * A = I for 3x3 matrix") {
    val mat = Matrix.fromRows[Double](
      Array(1.0, 2.0, 3.0),
      Array(0.0, 4.0, 5.0),
      Array(1.0, 0.0, 6.0)
    )
    val inv = mat.inv
    val product = inv @@ mat
    val identity = Matrix.eye[Double](3)

    for
      i <- 0 until 3
      j <- 0 until 3
    do assertEqualsDouble(product(i, j), identity(i, j), 1e-9, s"A⁻¹ * A = I at ($i,$j)")
    end for
  }

  test("inverse of 4x4 matrix") {
    val mat = Matrix.fromRows[Double](
      Array(4.0, 7.0, 2.0, 3.0),
      Array(3.0, 6.0, 1.0, 2.0),
      Array(2.0, 5.0, 3.0, 1.0),
      Array(1.0, 4.0, 2.0, 4.0)
    )
    val inv = mat.inv
    val product = mat @@ inv
    val identity = Matrix.eye[Double](4)

    for
      i <- 0 until 4
      j <- 0 until 4
    do assertEqualsDouble(product(i, j), identity(i, j), 1e-8, s"Product at ($i,$j)")
    end for
  }

  test("inverse of diagonal matrix") {
    val mat = Matrix.fromRows[Double](
      Array(2.0, 0.0, 0.0),
      Array(0.0, 3.0, 0.0),
      Array(0.0, 0.0, 4.0)
    )
    val inv = mat.inv

    // Inverse of diagonal matrix has reciprocal diagonal elements
    assertEqualsDouble(inv(0, 0), 0.5, tolerance, "1/2")
    assertEqualsDouble(inv(1, 1), 1.0 / 3.0, tolerance, "1/3")
    assertEqualsDouble(inv(2, 2), 0.25, tolerance, "1/4")

    // Off-diagonal should be zero
    for
      i <- 0 until 3
      j <- 0 until 3
      if i != j
    do assertEqualsDouble(inv(i, j), 0.0, tolerance, s"Off-diagonal at ($i,$j)")
    end for
  }

  test("inverse throws exception for non-square matrix") {
    val mat = Matrix.fromRows[Double](
      Array(1.0, 2.0, 3.0),
      Array(4.0, 5.0, 6.0)
    )
    intercept[IllegalArgumentException] {
      mat.inv
    }
  }

  test("inverse throws exception for singular matrix") {
    // Singular matrix (det = 0)
    val mat = Matrix.fromRows[Double](
      Array(1.0, 2.0, 3.0),
      Array(2.0, 4.0, 6.0),
      Array(3.0, 6.0, 9.0)
    )
    intercept[ArithmeticException] {
      mat.inv
    }
  }

  private def assertInverse(a: Matrix[Double], tol: Double = 1e-9): Unit =
    for product <- List(a @@ a.inv, a.inv @@ a); i <- 0 until a.rows; j <- 0 until a.cols do
      assertEqualsDouble(product(i, j), if i == j then 1.0 else 0.0, tol, s"($i, $j)")
    end for
  end assertInverse

  test("LU: a matrix with small elements is not singular") {
    for n <- 1 to 5; scale <- List(1e-5, 1e-20, 1e20) do
      val mat = Matrix.eye[Double](n) * scale
      assertInverse(mat)
      assertEqualsDouble(mat.det / Math.pow(scale, n), 1.0, 1e-12, s"det, n = $n, scale = $scale")
    end for
  }

  test("LU: rows or columns of very different sizes do not make a matrix singular") {
    val diagonal = Matrix.createDiagonal(Array(1.0, 1e-20, 1e10))
    assertInverse(diagonal)
    assertEqualsDouble(diagonal.det / 1e-10, 1.0, 1e-12)
    val smallRow = Matrix.fromRows[Double](Array(1.0, 1.0, 0.0), Array(1e-20, 2e-20, 0.0), Array(0.0, 0.0, 1.0))
    assertEqualsDouble(smallRow.det / 1e-20, 1.0, 1e-12)
    val inverse = smallRow.inv
    assertEqualsDouble(inverse(0, 0), 2.0, 1e-12)
    assertEqualsDouble(inverse(1, 1) / 1e20, 1.0, 1e-12)
    val smallColumn = smallRow.T
    assertEqualsDouble(smallColumn.det / 1e-20, 1.0, 1e-12)
    assertEqualsDouble(smallColumn.inv(1, 1) / 1e20, 1.0, 1e-12)
  }

  test("LU: a matrix which is singular but for rounding is singular, at any scale") {
    for scale <- List(1e-20, 1.0, 1e20) do
      val mat =
        Matrix.fromRows[Double](Array(1.0, 2.0, 3.0), Array(4.0, 5.0, 6.0), Array(7.0, 8.0, 9.0)) * scale
      assertEquals(mat.det, 0.0, s"scale = $scale")
      intercept[ArithmeticException](mat.inv)
    end for
    intercept[ArithmeticException](Matrix.zeros[Double]((3, 3)).inv)
  }

  test("LU: NaN is not mistaken for singular") {
    val mat = Matrix.eye[Double](3)
    mat(1, 1) = Double.NaN
    assert(mat.det.isNaN)
  }

  private val Inf = Double.PositiveInfinity

  private def assertAllNaN(m: Matrix[Double], clue: String): Unit =
    for i <- 0 until m.rows; j <- 0 until m.cols do assert(m(i, j).isNaN, s"$clue: ($i, $j) is ${m(i, j)}")
    end for
  end assertAllNaN

  test("LU: an infinite element on the diagonal gives an infinite determinant, wherever it is") {
    for n <- 1 to 9; k <- 0 until n; value <- List(Inf, -Inf) do
      val diagonal = Array.fill(n)(2.0)
      diagonal(k) = value
      val mat = Matrix.createDiagonal(diagonal)
      assertEquals(mat.det, value, s"n = $n, k = $k")
      val inverse = mat.inv
      for i <- 0 until n; j <- 0 until n do
        assertEqualsDouble(inverse(i, j), if i == j && i != k then 0.5 else 0.0, 0.0, s"n = $n, k = $k, ($i, $j)")
      end for
    end for
  }

  test("LU: an infinite element never gives a finite determinant") {
    // Every 3 x 3 matrix of 0s and 1s, with one element replaced. Many of them are singular.
    for bits <- 0 until 512; at <- 0 until 9; value <- List(Inf, -Inf) do
      val raw = Array.tabulate(9)(i => ((bits >> i) & 1).toDouble)
      raw(at) = value
      val det = Matrix[Double](raw, 3, 3).det
      assert(det.isNaN || det.isInfinite, s"${raw.mkString(", ")}: $det")
    end for
  }

  test("LU: an infinite element does not hide that a matrix is singular") {
    val zeroColumn = Matrix.createDiagonal(Array(0.0, Inf, 1.0))
    assert(zeroColumn.det.isNaN)
    intercept[ArithmeticException](zeroColumn.inv)
  }

  test("LU: NaN anywhere gives NaN, even in a matrix which is singular without it") {
    val reported = Matrix.fromRows[Double](Array(0.0, 1.0, 2.0), Array(Double.NaN, 1.0, 2.0), Array(0.0, 3.0, 5.0))
    assert(reported.det.isNaN)
    assertAllNaN(reported.inv, "reported")
    for bits <- 0 until 512; at <- 0 until 9 do
      val raw = Array.tabulate(9)(i => ((bits >> i) & 1).toDouble)
      raw(at) = Double.NaN
      val mat = Matrix[Double](raw, 3, 3)
      assert(mat.det.isNaN, raw.mkString(", "))
      assertAllNaN(mat.inv, raw.mkString(", "))
    end for
    // Large enough for the JVM to use SIMD
    for
      n <- List(2, 5, 9); i <- 0 until n; j <- 0 until n;
      start <- List(Matrix.eye[Double](n), Matrix.zeros[Double](n, n))
    do
      start(i, j) = Double.NaN
      assert(start.det.isNaN, s"n = $n, ($i, $j)")
      assertAllNaN(start.inv, s"n = $n, ($i, $j)")
    end for
  }

  test("a 0x0 matrix has determinant 1, and is its own inverse") {
    val empty = Matrix.zeros[Double](0, 0)
    assertEquals(empty.det, 1.0)
    assertEquals((empty.inv.rows, empty.inv.cols), (0, 0))
    assertEquals((empty.adj.rows, empty.adj.cols), (0, 0))
    intercept[IllegalArgumentException](Matrix.zeros[Double](0, 3).det)
    intercept[IllegalArgumentException](Matrix.zeros[Double](0, 3).inv)
  }

  test("Float: infinite elements, NaN and 0x0 are as for Double") {
    val infinite = Matrix.fromRows[Float](
      Array(1.0f, 0.0f, 0.0f),
      Array(0.0f, Float.PositiveInfinity, 0.0f),
      Array(0.0f, 0.0f, 1.0f)
    )
    assertEquals(infinite.det, Float.PositiveInfinity)
    assertEquals(infinite.inv(1, 1), 0.0f)
    val nan = Matrix.fromRows[Float](Array(0.0f, 1.0f, 2.0f), Array(Float.NaN, 1.0f, 2.0f), Array(0.0f, 3.0f, 5.0f))
    assert(nan.det.isNaN)
    assert(nan.inv.raw.forall(_.isNaN))
    val empty = Matrix.zeros[Float](0, 0)
    assertEquals(empty.det, 1.0f)
    assertEquals((empty.inv.rows, empty.inv.cols), (0, 0))
  }

  test("inverse of a 150x150 matrix") {
    // By cofactors, O(n⁵), this took over a minute.
    val rng = new scala.util.Random(42)
    val n = 150
    val mat = Matrix[Double](Array.fill(n * n)(rng.nextDouble() - 0.5), n, n)
    assertInverse(mat)
    assertInverse(mat.T)
  }

  test("double inverse returns original matrix") {
    val mat = Matrix.fromRows[Double](
      Array(1.0, 2.0),
      Array(3.0, 4.0)
    )
    val inv = mat.inv
    val doubleInv = inv.inv

    for
      i <- 0 until 2
      j <- 0 until 2
    do assertEqualsDouble(doubleInv(i, j), mat(i, j), 1e-9, s"(A⁻¹)⁻¹ = A at ($i,$j)")
    end for
  }

  test("A * A.inv ≈ I for random invertible 5x5 matrix") {
    val mat = Matrix.rand(5, 5)
    if math.abs(mat.det) > 1e-8 then
      val inv = mat.inv
      val product = mat @@ inv
      val identity = Matrix.eye[Double](5)
      for i <- 0 until 5; j <- 0 until 5 do assertEqualsDouble(product(i, j), identity(i, j), 1e-6)
      end for
    end if
  }

  test("adjugate and inverse relationship") {
    val mat = Matrix.fromRows[Double](
      Array(1.0, 2.0, 3.0),
      Array(0.0, 4.0, 5.0),
      Array(1.0, 0.0, 6.0)
    )
    val det = mat.det
    val adj = mat.adj
    val inv = mat.inv

    val scaledAdj = adj / det
    for i <- 0 until 3; j <- 0 until 3 do assertEqualsDouble(scaledAdj(i, j), inv(i, j), 1e-9, s"Mismatch at ($i,$j)")
    end for
  }

end DeterminantSuite
