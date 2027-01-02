package vecxt

import all.*

/** The single precision versions of the LAPACK routines. */
class FloatLapackSuite extends munit.FunSuite:
  private val nan = Float.NaN
  private def a = Matrix.fromRows[Float](Array(4.0f, 1.0f, 2.0f), Array(1.0f, 3.0f, 0.5f), Array(2.0f, 0.5f, 5.0f))
  private def tall =
    Matrix.fromRows[Float](Array(1.0f, 2.0f), Array(3.0f, 4.0f), Array(5.0f, 7.0f), Array(0.5f, 1.0f))

  private def same(got: Matrix[Float], want: Matrix[Float], tol: Float = 2e-5f): Unit =
    assertEquals(got.shape, want.shape)
    for i <- 0 until want.rows; j <- 0 until want.cols do assertEqualsFloat(got(i, j), want(i, j), tol)
    end for
  end same

  /** `m` as a view into a larger matrix, which is NaN everywhere else. */
  private def surrounded(m: Matrix[Float]): Matrix[Float] =
    val parent = Matrix.fill(nan, (m.rows + 2, m.cols + 2))
    for i <- 0 until m.rows; j <- 0 until m.cols do parent(i + 1, j + 1) = m(i, j)
    end for
    parent(1 to m.rows, 1 to m.cols)
  end surrounded

  for (name, view) <- List[(String, Matrix[Float] => Matrix[Float])](
      ("dense", identity),
      ("row-major", _.deepCopy(asRowMajor = true)),
      ("view", surrounded)
    )
  do
    test(s"solve, $name") {
      val b = Matrix.fromRows[Float](Array(1.0f, 2.0f), Array(3.0f, 4.0f), Array(5.0f, 6.0f))
      same(a @@ solve(view(a), view(b)), b)
      val x = solve(view(a), Array(1.0f, 2.0f, 3.0f))
      same(a @@ Matrix(x, 3, 1), Matrix(Array(1.0f, 2.0f, 3.0f), 3, 1))
    }

    test(s"svd, rank and pinv, $name") {
      for mode <- List(Svd.SVDMode.CompleteSVD, Svd.SVDMode.ReducedSVD) do
        val (u, s, vt) = svd(view(tall), mode)
        assert(s(0) >= s(1))
        same(Matrix.tabulated(4, 2)((i, j) => u(i, 0) * s(0) * vt(0, j) + u(i, 1) * s(1) * vt(1, j)), tall)
      end for
      assertEquals(rank(view(tall)), 2)
      assertEquals(rank(Matrix.fromRows[Float](Array(1.0f, 2.0f), Array(2.0f, 4.0f))), 1)
      same(pinv(view(tall)) @@ tall, Matrix.eye[Float](2), 1e-4f)
    }

    test(s"qr, $name") {
      val (q, r) = qr(view(tall))
      same(q @@ r, tall)
      same(q.T @@ q, Matrix.eye[Float](4))
      assertEquals(r(1, 0), 0.0f)
    }

    test(s"lu, $name") {
      val (l, u, p) = lu(view(a))
      val permuted = a
      for i <- 0 until 3 if p(i) != i; j <- 0 until 3 do
        val t = permuted(i, j)
        permuted(i, j) = permuted(p(i), j)
        permuted(p(i), j) = t
      end for
      same(l @@ u, permuted)
    }

    test(s"cholesky, $name") {
      val l = cholesky(view(a))
      same(l @@ l.T, a)
      assertEquals(l(0, 1), 0.0f)
    }

    test(s"eig, $name") {
      val (values, imaginary, vectors) = eig(view(a))
      assert(imaginary.forall(_ == 0.0f))
      val av = a @@ vectors
      same(av, Matrix.tabulated(3, 3)((i, j) => vectors(i, j) * values(j)))
    }
  end for

  test("failures are as for Double") {
    val singular = Matrix.fromRows[Float](Array(1.0f, 2.0f), Array(2.0f, 4.0f))
    intercept[ArithmeticException](solve(singular, Array(1.0f, 1.0f)))
    intercept[IllegalArgumentException](solve(Matrix.fill(nan, (2, 2)), Array(1.0f, 1.0f)))
    intercept[IllegalArgumentException](eig(Matrix.fill(nan, (2, 2))))
    intercept[ArithmeticException](cholesky(Matrix.fromRows[Float](Array(1.0f, 2.0f), Array(2.0f, 1.0f))))
    intercept[MatrixNotSymmetricException](cholesky(Matrix.fromRows[Float](Array(1.0f, 2.0f), Array(0.0f, 1.0f))))
    intercept[MatrixNotSquareException](eig(tall))
  }

  test("a workspace size is never rounded down") {
    assert(workspaceSize(((1 << 24) + 1).toFloat) > (1 << 24))
    assertEquals(workspaceSize(0.0f), 1)
    assert(workspaceSize(100.0f) >= 100)
  }

  extension (m: Matrix.type)
    private def tabulated(rows: Int, cols: Int)(f: (Int, Int) => Float): Matrix[Float] =
      val out = Matrix.zeros[Float]((rows, cols))
      for i <- 0 until rows; j <- 0 until cols do out(i, j) = f(i, j)
      end for
      out
    end tabulated
  end extension
end FloatLapackSuite
