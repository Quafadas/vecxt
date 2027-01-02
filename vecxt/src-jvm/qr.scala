package vecxt

import scala.annotation.targetName

import org.netlib.util.intW

import vecxt.MatrixHelper.zeros
import vecxt.MatrixInstance.*
import vecxt.matrix.Matrix

import dev.ludovic.netlib.lapack.JavaLAPACK

/** QR decomposition of a `Matrix[Double]` or a `Matrix[Float]`, using LAPACK. Available after `import vecxt.all.*`, on
  * the JVM only: on JS and Native a call does not compile.
  */
object QR:
  /** The LAPACK implementation in Java that comes with netlib. No native library is needed.
    */
  private lazy final val lapack = JavaLAPACK.getInstance()

  /** Computes the QR decomposition of a matrix using LAPACK's dgeqrf and dorgqr routines.
    *
    * The QR decomposition factorizes a matrix A into the product Q * R, where:
    *   - Q is an orthogonal matrix (Q^T * Q = I)
    *   - R is an upper triangular matrix
    *
    * For an m×n matrix A:
    *   - Q is m×m (orthogonal)
    *   - R is m×n (upper triangular)
    *
    * This is useful for solving least squares problems, computing matrix rank, and other numerical linear algebra
    * tasks.
    *
    * {{{
    * val a = Matrix.fromRows(Array(3.0, 1.0), Array(4.0, 2.0), Array(0.0, 2.0))
    * val (q, r) = qr(a)
    * q.shape // => (3, 3)
    * r.shape // => (3, 2)
    * (q @@ r - a).norm < 1e-12 // => true
    * (q.T @@ q - Matrix.eye[Double](3)).norm < 1e-12 // => true
    * }}}
    *
    * There is no reduced mode, so a tall matrix needs room for m×m elements. The first n columns of Q and the first n
    * rows of R are enough to rebuild it:
    *
    * {{{
    * val a = Matrix.fromRows(Array(3.0, 1.0), Array(4.0, 2.0), Array(0.0, 2.0))
    * val (q, r) = qr(a)
    * val q1 = q(::, 0 until 2)
    * val r1 = r(0 until 2, ::)
    * (q1 @@ r1 - a).norm < 1e-12 // => true
    * }}}
    *
    * Caveats:
    *   - The signs are those of LAPACK: the diagonal of R can be negative. For the convention with a positive diagonal,
    *     change the sign of a row of R together with the same column of Q.
    *   - There is no column pivoting. A matrix without full rank is not reported. It gives a zero, or a tiny number, on
    *     the diagonal of R.
    *   - NaN or an infinite element is not reported, and gives NaN in the result.
    *
    * @param matrix
    *   The input matrix to decompose, of any layout. Must have positive dimensions. It is not changed.
    * @return
    *   A named tuple containing:
    *   - Q: The orthogonal matrix (m×m)
    *   - R: The upper triangular matrix (m×n)
    * @throws vecxt.MatrixEmptyException
    *   if the matrix has no rows or no columns
    */
  def qr(matrix: Matrix[Double]): (Q: Matrix[Double], R: Matrix[Double]) =
    val (m, n) = matrix.shape

    nonEmptyMatCheck(matrix)

    val minmn = math.min(m, n)

    // Make a copy of the input matrix (LAPACK overwrites it)
    val aCopy = matrix.deepCopy

    // Array to store the scalar factors of the elementary reflectors
    val tau = Array.ofDim[Double](minmn)

    // Query for optimal workspace size
    val workQuery = Array.ofDim[Double](1)
    val info = new intW(0)

    lapack.dgeqrf(
      m,
      n,
      Array.empty[Double],
      scala.math.max(1, m),
      Array.empty[Double],
      workQuery,
      -1,
      info
    )

    if info.`val` != 0 then throw IllegalStateException(s"QR workspace query failed. INFO=${info.`val`}")
    end if

    // Allocate workspace
    val lwork = math.max(1, workQuery(0).toInt)
    val work = Array.ofDim[Double](lwork)
    info.`val` = 0

    // Compute QR factorization
    lapack.dgeqrf(
      m,
      n,
      aCopy.raw,
      scala.math.max(1, m),
      tau,
      work,
      lwork,
      info
    )

    if info.`val` < 0 then
      throw IllegalArgumentException(s"QR factorization failed: the ${-info.`val`}th argument had an illegal value")
    else if info.`val` > 0 then throw ArithmeticException(s"QR factorization failed. INFO=${info.`val`}")
    end if

    // Extract R (upper triangular part of aCopy)
    val rMatrix = Matrix.zeros[Double](m, n)
    var i = 0
    while i < m do
      var j = i
      while j < n do
        rMatrix(i, j) = aCopy(i, j)
        j += 1
      end while
      i += 1
    end while

    // Generate Q from the elementary reflectors stored in aCopy
    // For generating the full Q matrix (m x m), we need to work with the first minmn columns
    // and then extend to a full orthogonal matrix

    // Create a new matrix to store Q (m x m)
    val qData = Array.ofDim[Double](m * m)

    // Copy the first minmn columns from aCopy to qData
    var col = 0
    while col < minmn do
      var row = 0
      while row < m do
        qData(row + col * m) = aCopy(row, col)
        row += 1
      end while
      col += 1
    end while

    // Query workspace for dorgqr
    info.`val` = 0
    lapack.dorgqr(
      m,
      m,
      minmn,
      Array.empty[Double],
      scala.math.max(1, m),
      Array.empty[Double],
      workQuery,
      -1,
      info
    )

    if info.`val` != 0 then throw IllegalStateException(s"Q generation workspace query failed. INFO=${info.`val`}")
    end if

    val lworkQ = math.max(1, workQuery(0).toInt)
    val workQ = Array.ofDim[Double](lworkQ)
    info.`val` = 0

    // Generate the orthogonal matrix Q
    lapack.dorgqr(
      m,
      m,
      minmn,
      qData,
      scala.math.max(1, m),
      tau,
      workQ,
      lworkQ,
      info
    )

    if info.`val` < 0 then
      throw IllegalArgumentException(s"Q generation failed: the ${-info.`val`}th argument had an illegal value")
    else if info.`val` > 0 then throw ArithmeticException(s"Q generation failed. INFO=${info.`val`}")
    end if

    val qMatrix = Matrix(qData, m, m)

    (Q = qMatrix, R = rMatrix)
  end qr

  /** The QR decomposition of a `Matrix[Float]`, in single precision (`sgeqrf` and `sorgqr`).
    *
    * The shapes, the signs and the caveats are those of the version for `Double`.
    *
    * {{{
    * val a = Matrix.fromRows(Array(3.0f, 1.0f), Array(4.0f, 2.0f), Array(0.0f, 2.0f))
    * val (q, r) = qr(a)
    * q.shape // => (3, 3)
    * r.shape // => (3, 2)
    * (q @@ r - a).norm < 1e-5f // => true
    * }}}
    *
    * @throws vecxt.MatrixEmptyException
    *   if the matrix has no rows or no columns
    */
  @targetName("qrFloat")
  def qr(matrix: Matrix[Float]): (Q: Matrix[Float], R: Matrix[Float]) =
    val (m, n) = matrix.shape

    nonEmptyMatCheck(matrix)

    val minmn = math.min(m, n)

    // Make a copy of the input matrix (LAPACK overwrites it)
    val aCopy = matrix.deepCopy

    // Array to store the scalar factors of the elementary reflectors
    val tau = Array.ofDim[Float](minmn)

    // Query for optimal workspace size
    val workQuery = Array.ofDim[Float](1)
    val info = new intW(0)

    lapack.sgeqrf(
      m,
      n,
      Array.empty[Float],
      scala.math.max(1, m),
      Array.empty[Float],
      workQuery,
      -1,
      info
    )

    if info.`val` != 0 then throw IllegalStateException(s"QR workspace query failed. INFO=${info.`val`}")
    end if

    // Allocate workspace
    val lwork = workspaceSize(workQuery(0))
    val work = Array.ofDim[Float](lwork)
    info.`val` = 0

    // Compute QR factorization
    lapack.sgeqrf(
      m,
      n,
      aCopy.raw,
      scala.math.max(1, m),
      tau,
      work,
      lwork,
      info
    )

    if info.`val` < 0 then
      throw IllegalArgumentException(s"QR factorization failed: the ${-info.`val`}th argument had an illegal value")
    else if info.`val` > 0 then throw ArithmeticException(s"QR factorization failed. INFO=${info.`val`}")
    end if

    // Extract R (upper triangular part of aCopy)
    val rMatrix = Matrix.zeros[Float](m, n)
    var i = 0
    while i < m do
      var j = i
      while j < n do
        rMatrix(i, j) = aCopy(i, j)
        j += 1
      end while
      i += 1
    end while

    // Generate Q from the elementary reflectors stored in aCopy
    // For generating the full Q matrix (m x m), we need to work with the first minmn columns
    // and then extend to a full orthogonal matrix

    // Create a new matrix to store Q (m x m)
    val qData = Array.ofDim[Float](m * m)

    // Copy the first minmn columns from aCopy to qData
    var col = 0
    while col < minmn do
      var row = 0
      while row < m do
        qData(row + col * m) = aCopy(row, col)
        row += 1
      end while
      col += 1
    end while

    // Query workspace for sorgqr
    info.`val` = 0
    lapack.sorgqr(
      m,
      m,
      minmn,
      Array.empty[Float],
      scala.math.max(1, m),
      Array.empty[Float],
      workQuery,
      -1,
      info
    )

    if info.`val` != 0 then throw IllegalStateException(s"Q generation workspace query failed. INFO=${info.`val`}")
    end if

    val lworkQ = workspaceSize(workQuery(0))
    val workQ = Array.ofDim[Float](lworkQ)
    info.`val` = 0

    // Generate the orthogonal matrix Q
    lapack.sorgqr(
      m,
      m,
      minmn,
      qData,
      scala.math.max(1, m),
      tau,
      workQ,
      lworkQ,
      info
    )

    if info.`val` < 0 then
      throw IllegalArgumentException(s"Q generation failed: the ${-info.`val`}th argument had an illegal value")
    else if info.`val` > 0 then throw ArithmeticException(s"Q generation failed. INFO=${info.`val`}")
    end if

    val qMatrix = Matrix(qData, m, m)

    (Q = qMatrix, R = rMatrix)
  end qr

end QR
