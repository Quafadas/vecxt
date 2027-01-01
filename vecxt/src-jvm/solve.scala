package vecxt

import scala.annotation.targetName

import org.netlib.util.intW

import vecxt.MatrixInstance.*
import vecxt.matrix.Matrix

import dev.ludovic.netlib.lapack.JavaLAPACK

/** Linear system solver using LAPACK.
  *
  * Provides methods to solve systems of linear equations Ax = b using LAPACK's dgesv routine.
  */
object Solve:
  private lazy final val lapack = JavaLAPACK.getInstance()

  /** Solves a system of linear equations A*x = b using LU decomposition.
    *
    * This function uses LAPACK's dgesv routine to solve the linear system Ax = b where:
    *   - A is an n×n square matrix
    *   - b is an n×m matrix representing m right-hand side vectors
    *   - x is the n×m solution matrix
    *
    * The matrix A is factored using LU decomposition with partial pivoting and row interchanges.
    *
    * @param A
    *   The coefficient matrix (n×n). Must be square and non-empty.
    * @param b
    *   The right-hand side matrix (n×m). The number of rows must equal the number of rows in A.
    * @return
    *   The solution matrix x (n×m) such that A*x = b.
    * @throws IllegalArgumentException
    *   if matrix dimensions are incompatible or if an argument to LAPACK is invalid
    * @throws ArithmeticException
    *   if the matrix A is singular (not invertible)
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
    require(!ACopy.raw.exists(_.isNaN), "Input matrix A contains NaN values")
    require(!x.raw.exists(_.isNaN), "Input matrix b contains NaN values")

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
    * Convenience method for solving Ax = b where b is a vector (n×1).
    *
    * @param A
    *   The coefficient matrix (n×n). Must be square and non-empty.
    * @param b
    *   The right-hand side vector as an Array[Double] of length n.
    * @return
    *   The solution vector x as an Array[Double] of length n such that A*x = b.
    * @throws IllegalArgumentException
    *   if matrix dimensions are incompatible or if an argument to LAPACK is invalid
    * @throws ArithmeticException
    *   if the matrix A is singular (not invertible)
    */
  def solve(A: Matrix[Double], b: Array[Double]): Array[Double] =
    // Convert array to column matrix
    val bMatrix = Matrix(b, b.length, 1)
    val xMatrix = solve(A, bMatrix)

    // Extract solution from matrix (no copy needed as solve already makes a copy)
    xMatrix.raw
  end solve

  /** As `solve` for `Double`, in single precision (`sgesv`). */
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
    require(!ACopy.raw.exists(_.isNaN), "Input matrix A contains NaN values")
    require(!x.raw.exists(_.isNaN), "Input matrix b contains NaN values")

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

  /** As `solve` for `Double`, in single precision (`sgesv`). */
  @targetName("solveFloatVector")
  def solve(A: Matrix[Float], b: Array[Float]): Array[Float] =
    // Convert array to column matrix
    val bMatrix = Matrix(b, b.length, 1)
    val xMatrix = solve(A, bMatrix)

    // Extract solution from matrix (no copy needed as solve already makes a copy)
    xMatrix.raw
  end solve

end Solve
