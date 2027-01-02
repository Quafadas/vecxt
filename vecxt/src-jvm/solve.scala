package vecxt

import scala.annotation.targetName

import org.netlib.util.intW

import vecxt.MatrixInstance.*
import vecxt.matrix.Matrix

import dev.ludovic.netlib.lapack.JavaLAPACK

/** Linear system solver for `Double` and `Float`, using LAPACK. Available after `import vecxt.all.*`, on the JVM only:
  * on JS and Native a call does not compile.
  *
  * Provides methods to solve systems of linear equations Ax = b using LAPACK's dgesv routine.
  */
object Solve:
  /** The LAPACK implementation in Java that comes with netlib. No native library is needed.
    */
  private lazy final val lapack = JavaLAPACK.getInstance()

  /** Solves a system of linear equations A*x = b using LU decomposition.
    *
    * This function uses LAPACK's dgesv routine to solve the linear system Ax = b where:
    *   - A is an n×n square matrix
    *   - b is an n×m matrix representing m right-hand side vectors, one in each column
    *   - x is the n×m solution matrix
    *
    * The matrix A is factored using LU decomposition with partial pivoting and row interchanges. It is factored once
    * for all of the right-hand sides, so this is much cheaper than a call for each column.
    *
    * {{{
    * val a = Matrix.fromRows(Array(0.0, 2.0), Array(4.0, 1.0))
    * val b = Matrix.fromRows(Array(2.0, 4.0, 0.0), Array(9.0, 2.0, 8.0))
    * val x = solve(a, b)
    * x // => [[2.0, 0.0, 2.0], [1.0, 2.0, 0.0]]
    * a @@ x // => [[2.0, 4.0, 0.0], [9.0, 2.0, 8.0]]
    *
    * solve(Matrix.fromRows(Array(1.0, 2.0), Array(2.0, 4.0)), b) // throws ArithmeticException
    * }}}
    *
    * Caveats:
    *   - The matrix is called singular only if a pivot is exactly zero. Because of rounding, a singular matrix often
    *     gives an answer that means nothing instead of an exception. If that is possible, check `rank(A)` first, or use
    *     `pinv(A)`.
    *   - NaN is rejected, but an infinite element is not. It can give NaN.
    *
    * @param A
    *   The coefficient matrix (n×n). Must be square and non-empty. It is not changed.
    * @param b
    *   The right-hand side matrix (n×m). The number of rows must equal the number of rows in A. It is not changed.
    * @return
    *   The solution matrix x (n×m) such that A*x = b.
    * @throws vecxt.MatrixNotSquareException
    *   if A is not square
    * @throws vecxt.MatrixDimensionMismatch
    *   if A and b differ in their number of rows
    * @throws vecxt.MatrixEmptyException
    *   if A or b is empty
    * @throws java.lang.IllegalArgumentException
    *   if A or b contains NaN
    * @throws java.lang.ArithmeticException
    *   if a pivot is exactly zero, so that A is singular (not invertible)
    */
  def solve(A: Matrix[Double], b: Matrix[Double]): Matrix[Double] =
    nonEmptyMatCheck(A)
    nonEmptyMatCheck(b)
    squareMatCheck(A)
    if A.rows != b.rows then throw MatrixDimensionMismatch(A.rows, A.cols, b.rows, b.cols)
    end if

    val n = A.rows
    val nrhs = b.cols

    // LAPACK will overwrite A with LU factorization and b with solution
    // So we need to make copies
    val ACopy = A.deepCopy
    val x = b.deepCopy

    // Check the dense copies: `raw` of a view also holds elements that are not part of the view.
    require(!LuFactors.hasNaN(ACopy.raw), "Input matrix A contains NaN values")
    require(!LuFactors.hasNaN(x.raw), "Input matrix b contains NaN values")

    // Array for pivot indices
    val ipiv = Array.ofDim[Int](n)
    val info = new intW(0)

    lapack.dgesv(
      n,
      nrhs,
      ACopy.raw,
      scala.math.max(1, n),
      ipiv,
      x.raw,
      scala.math.max(1, n),
      info
    )

    if info.`val` < 0 then
      throw new IllegalArgumentException(s"LAPACK dgesv invalid parameter at position: ${-info.`val`}")
    else if info.`val` > 0 then
      throw new ArithmeticException(
        s"Matrix A is singular: U(${info.`val`},${info.`val`}) is exactly zero. The factorization has been completed, but the factor U is exactly singular, so the solution could not be computed."
      )
    end if

    x
  end solve

  /** Solves a system of linear equations A*x = b for a single right-hand side vector.
    *
    * Convenience method for solving Ax = b where b is a vector (n×1). The caveats of the version for a matrix apply
    * here too.
    *
    * {{{
    * val a = Matrix.fromRows(Array(0.0, 2.0), Array(4.0, 1.0))
    * val x = solve(a, Array(2.0, 9.0))
    * x // => [2.0, 1.0]
    * a * x // => [2.0, 9.0]
    * }}}
    *
    * @param A
    *   The coefficient matrix (n×n). Must be square and non-empty. It is not changed.
    * @param b
    *   The right-hand side vector as an Array[Double] of length n. It is not changed.
    * @return
    *   The solution vector x as a new Array[Double] of length n such that A*x = b.
    * @throws vecxt.MatrixNotSquareException
    *   if A is not square
    * @throws vecxt.MatrixDimensionMismatch
    *   if A and b differ in their number of rows
    * @throws vecxt.MatrixEmptyException
    *   if A or b is empty
    * @throws java.lang.IllegalArgumentException
    *   if A or b contains NaN
    * @throws java.lang.ArithmeticException
    *   if a pivot is exactly zero, so that A is singular (not invertible)
    */
  def solve(A: Matrix[Double], b: Array[Double]): Array[Double] =
    // Convert array to column matrix
    val bMatrix = Matrix(b, b.length, 1)
    val xMatrix = solve(A, bMatrix)

    // Extract solution from matrix (no copy needed as solve already makes a copy)
    xMatrix.raw
  end solve

  /** Solves a system of linear equations A*x = b for a `Matrix[Float]`, in single precision (`sgesv`). Each column of
    * `b` is one right-hand side.
    *
    * The caveats are those of the version for `Double`. Rounding errors are much larger here, so a matrix that is
    * nearly singular gives a poor answer sooner.
    *
    * {{{
    * val a = Matrix.fromRows(Array(0.0f, 2.0f), Array(4.0f, 1.0f))
    * val b = Matrix.fromRows(Array(2.0f, 4.0f, 0.0f), Array(9.0f, 2.0f, 8.0f))
    * solve(a, b) // => [[2.0, 0.0, 2.0], [1.0, 2.0, 0.0]]
    * }}}
    *
    * @throws vecxt.MatrixNotSquareException
    *   if A is not square
    * @throws vecxt.MatrixDimensionMismatch
    *   if A and b differ in their number of rows
    * @throws vecxt.MatrixEmptyException
    *   if A or b is empty
    * @throws java.lang.IllegalArgumentException
    *   if A or b contains NaN
    * @throws java.lang.ArithmeticException
    *   if a pivot is exactly zero, so that A is singular (not invertible)
    */
  @targetName("solveFloat")
  def solve(A: Matrix[Float], b: Matrix[Float]): Matrix[Float] =
    nonEmptyMatCheck(A)
    nonEmptyMatCheck(b)
    squareMatCheck(A)
    if A.rows != b.rows then throw MatrixDimensionMismatch(A.rows, A.cols, b.rows, b.cols)
    end if

    val n = A.rows
    val nrhs = b.cols

    // LAPACK will overwrite A with LU factorization and b with solution
    // So we need to make copies
    val ACopy = A.deepCopy
    val x = b.deepCopy

    // Check the dense copies: `raw` of a view also holds elements that are not part of the view.
    require(!LuFactors.hasNaN(ACopy.raw), "Input matrix A contains NaN values")
    require(!LuFactors.hasNaN(x.raw), "Input matrix b contains NaN values")

    // Array for pivot indices
    val ipiv = Array.ofDim[Int](n)
    val info = new intW(0)

    lapack.sgesv(
      n,
      nrhs,
      ACopy.raw,
      scala.math.max(1, n),
      ipiv,
      x.raw,
      scala.math.max(1, n),
      info
    )

    if info.`val` < 0 then
      throw new IllegalArgumentException(s"LAPACK sgesv invalid parameter at position: ${-info.`val`}")
    else if info.`val` > 0 then
      throw new ArithmeticException(
        s"Matrix A is singular: U(${info.`val`},${info.`val`}) is exactly zero. The factorization has been completed, but the factor U is exactly singular, so the solution could not be computed."
      )
    end if

    x
  end solve

  /** Solves a system of linear equations A*x = b for a `Matrix[Float]` and one right-hand side, in single precision
    * (`sgesv`).
    *
    * {{{
    * val a = Matrix.fromRows(Array(0.0f, 2.0f), Array(4.0f, 1.0f))
    * solve(a, Array(2.0f, 9.0f)) // => [2.0, 1.0]
    * solve(Matrix.fromRows(Array(1.0f, 2.0f), Array(2.0f, 4.0f)), Array(2.0f, 9.0f)) // throws ArithmeticException
    * }}}
    *
    * @throws vecxt.MatrixNotSquareException
    *   if A is not square
    * @throws vecxt.MatrixDimensionMismatch
    *   if A and b differ in their number of rows
    * @throws vecxt.MatrixEmptyException
    *   if A or b is empty
    * @throws java.lang.IllegalArgumentException
    *   if A or b contains NaN
    * @throws java.lang.ArithmeticException
    *   if a pivot is exactly zero, so that A is singular (not invertible)
    */
  @targetName("solveFloatVector")
  def solve(A: Matrix[Float], b: Array[Float]): Array[Float] =
    // Convert array to column matrix
    val bMatrix = Matrix(b, b.length, 1)
    val xMatrix = solve(A, bMatrix)

    // Extract solution from matrix (no copy needed as solve already makes a copy)
    xMatrix.raw
  end solve

end Solve
