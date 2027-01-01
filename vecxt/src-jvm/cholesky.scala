package vecxt

import scala.annotation.targetName

import org.netlib.util.intW

import vecxt.MatrixHelper.zeros
import vecxt.MatrixInstance.apply
import vecxt.all.update
import vecxt.matrix.Matrix

import dev.ludovic.netlib.lapack.JavaLAPACK

/** Cholesky decomposition of a symmetric positive definite `Matrix[Double]` or `Matrix[Float]`, using LAPACK. Available
  * after `import vecxt.all.*`, on the JVM only: on JS and Native a call does not compile.
  *
  * Based on Breeze:
  * https://github.com/scalanlp/breeze/blob/fd73d09976a1a50d68b91a53e3896980502d335e/math/src/main/scala/breeze/linalg/functions/svd.scala#L13
  */
object Cholesky:

  /** The LAPACK implementation in Java that comes with netlib. No native library is needed.
    */
  private lazy val lapack = JavaLAPACK.getInstance()

  /** Copy the lower-triangular part of m into a new dense, column-major matrix, with zeros above the diagonal. LAPACK's
    * dpotrf("L", ...) expects the input in this form and overwrites it with L. `m` must be square.
    */
  private def lowerTriangular(m: Matrix[Double]): Matrix[Double] =
    val A = Matrix.zeros[Double](m.rows, m.cols)
    val N = m.rows
    var i = 0
    // TODO: Definitely SIMD optimisable under the right conditions
    while i < N do
      var j = 0
      while j <= i do
        A(i, j) = m(i, j)
        j += 1
      end while
      i += 1
    end while
    A
  end lowerTriangular

  /** The Cholesky factor of a symmetric positive definite matrix: the lower triangular matrix `L`, with a positive
    * diagonal, for which `m = L * L^T`.
    *
    * The result has zeros above the diagonal. For the upper triangular factor that some libraries return, use `L.T`.
    *
    * {{{
    * val m = Matrix.fromRows(Array(4.0, 2.0), Array(2.0, 10.0))
    * val l = cholesky(m)
    * l // => [[2.0, 0.0], [1.0, 3.0]]
    * l @@ l.T // => [[4.0, 2.0], [2.0, 10.0]]
    *
    * cholesky(Matrix.fromRows(Array(1.0, 2.0), Array(2.0, 1.0))) // throws ArithmeticException
    * cholesky(Matrix.fromRows(Array(1.0, 1.0), Array(0.0, 1.0))) // throws MatrixNotSymmetricException
    * }}}
    *
    * Caveats:
    *   - The matrix must be positive definite. One that is only positive semidefinite, such as the covariance of
    *     columns that depend on each other, has a pivot of zero and throws.
    *   - Mirrored elements may differ by rounding: by less than `1e-7` times the largest of `|m(i, j)|`, `|m(j, i)|`
    *     and `sqrt(|m(i, i) * m(j, j)|)`. This does not depend on the scale of the matrix. Only the lower triangle is
    *     then used.
    *
    * @param m
    *   the matrix to factor, of any layout. It is not changed.
    * @return
    *   a new dense matrix of the same shape as `m`
    * @throws vecxt.MatrixEmptyException
    *   if `m` is empty
    * @throws vecxt.MatrixNotSquareException
    *   if `m` is not square
    * @throws vecxt.MatrixNotSymmetricException
    *   if two mirrored elements differ by more than rounding
    * @throws java.lang.IllegalArgumentException
    *   if `m` contains NaN or an infinite element
    * @throws java.lang.ArithmeticException
    *   if `m` is not positive definite
    */
  def cholesky(m: Matrix[Double]): Matrix[Double] =
    nonEmptyMatCheck(m)
    squareMatCheck(m)
    // LAPACK does not report these: it can return a factor that contains NaN.
    finiteMatCheck(m)
    symmetricMatCheck(m)

    // Copy the lower triangular part of m. LAPACK will store the result in result
    val result = lowerTriangular(m)

    val N = m.rows
    val info = new intW(0)
    lapack.dpotrf(
      "L",
      N,
      result.raw,
      scala.math.max(1, N),
      info
    )
    // A value of info.`val` < 0 would tell us that the i-th argument
    // of the call to dpotrf was erroneous (where i == |info.`val`|).
    if info.`val` < 0 then
      throw new IllegalArgumentException(s"LAPACK dpotrf invalid parameter at position: ${info.`val`}")
    end if

    if info.`val` > 0 then
      throw new ArithmeticException(
        s"did not converge: the leading minor of order ${info.`val`} is not positive definite"
      )
    end if

    result
  end cholesky

  /** As `lowerTriangular` for `Double`.
    */
  @targetName("lowerTriangularFloat")
  private def lowerTriangular(m: Matrix[Float]): Matrix[Float] =
    val A = Matrix.zeros[Float](m.rows, m.cols)
    val N = m.rows
    var i = 0
    // TODO: Definitely SIMD optimisable under the right conditions
    while i < N do
      var j = 0
      while j <= i do
        A(i, j) = m(i, j)
        j += 1
      end while
      i += 1
    end while
    A
  end lowerTriangular

  /** The Cholesky factor of a symmetric positive definite `Matrix[Float]`, in single precision (`spotrf`): the lower
    * triangular matrix `L` for which `m = L * L^T`.
    *
    * The caveats are those of the version for `Double`, except that the tolerance in the test of symmetry is `1e-5`
    * rather than `1e-7`.
    *
    * {{{
    * val m = Matrix.fromRows(Array(4.0f, 2.0f), Array(2.0f, 10.0f))
    * val l = cholesky(m)
    * l // => [[2.0, 0.0], [1.0, 3.0]]
    * l @@ l.T // => [[4.0, 2.0], [2.0, 10.0]]
    * cholesky(Matrix.fromRows(Array(1.0f, 1.0f), Array(0.0f, 1.0f))) // throws MatrixNotSymmetricException
    * }}}
    *
    * @throws vecxt.MatrixEmptyException
    *   if `m` is empty
    * @throws vecxt.MatrixNotSquareException
    *   if `m` is not square
    * @throws vecxt.MatrixNotSymmetricException
    *   if two mirrored elements differ by more than rounding
    * @throws java.lang.IllegalArgumentException
    *   if `m` contains NaN or an infinite element
    * @throws java.lang.ArithmeticException
    *   if `m` is not positive definite
    */
  @targetName("choleskyFloat")
  def cholesky(m: Matrix[Float]): Matrix[Float] =
    nonEmptyMatCheck(m)
    squareMatCheck(m)
    // LAPACK does not report these: it can return a factor that contains NaN.
    finiteMatCheck(m)
    symmetricMatCheck(m)

    // Copy the lower triangular part of m. LAPACK will store the result in result
    val result = lowerTriangular(m)

    val N = m.rows
    val info = new intW(0)
    lapack.spotrf(
      "L",
      N,
      result.raw,
      scala.math.max(1, N),
      info
    )
    // A value of info.`val` < 0 would tell us that the i-th argument
    // of the call to spotrf was erroneous (where i == |info.`val`|).
    if info.`val` < 0 then
      throw new IllegalArgumentException(s"LAPACK spotrf invalid parameter at position: ${info.`val`}")
    end if

    if info.`val` > 0 then
      throw new ArithmeticException(
        s"did not converge: the leading minor of order ${info.`val`} is not positive definite"
      )
    end if

    result
  end cholesky

end Cholesky
