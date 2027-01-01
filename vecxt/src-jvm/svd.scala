package vecxt

import scala.annotation.targetName

import org.netlib.util.intW

import vecxt.BooleanArrays.trues
import vecxt.DoubleMatrix.matmul
import vecxt.MatrixHelper.zeros
import vecxt.MatrixInstance.*
import vecxt.doublearrays.>
import vecxt.doublearrays.maxSIMD
import vecxt.matrix.Matrix
import vecxt.matrixUtil.transpose

import dev.ludovic.netlib.lapack.JavaLAPACK

/** Singular value decomposition of a `Matrix[Double]` or a `Matrix[Float]`, and the pseudo-inverse and rank that follow
  * from it. Available after `import vecxt.all.*`, on the JVM only: on JS and Native a call does not compile.
  *
  * The methods for `Float` work in single precision. Convert to `Double` first if accuracy matters more than memory.
  *
  * Based on Breeze:
  * https://github.com/scalanlp/breeze/blob/fd73d09976a1a50d68b91a53e3896980502d335e/math/src/main/scala/breeze/linalg/functions/svd.scala#L13
  */
object Svd:
  /** The LAPACK implementation in Java that comes with netlib. No native library is needed.
    */
  private lazy final val lapack = JavaLAPACK.getInstance()

  /** Options for the singular value decomposition (SVD) of a real M-by-N matrix: how much of U and V**T [[svd]]
    * returns. The singular values are the same in both.
    */
  enum SVDMode:
    /** All M columns of U and all N rows of V**T are returned in the arrays U and VT. */
    case CompleteSVD

    /** The first min(M,N) columns of U and the first min(M,N) rows of V**T are returned in the arrays U and VT. */
    case ReducedSVD
  end SVDMode

  /** Computes the Moore-Penrose pseudo-inverse of a matrix using Singular Value Decomposition (SVD).
    *
    * For an invertible matrix this is the inverse. Otherwise, `pinv(a) * b` is the least-squares solution of
    * `a * x = b`, and the smallest one if there are several.
    *
    * The pseudo-inverse is computed as: A⁺ = V * Σ⁺ * Uᵀ where:
    *   - V and U come from the SVD: A = U * Σ * Vᵀ
    *   - Σ⁺ is the pseudo-inverse of the diagonal matrix Σ, with reciprocals of non-zero singular values
    *
    * Singular values below the tolerance threshold are treated as zero and their reciprocals are set to zero.
    *
    * {{{
    * pinv(Matrix.fromRows(Array(2.0, 0.0), Array(0.0, 4.0), Array(0.0, 0.0))) // => [[0.5, 0.0, 0.0], [0.0, 0.25, 0.0]]
    *
    * // Fit a line through the points (0, 1), (1, 3) and (2, 5)
    * val a = Matrix.fromRows(Array(1.0, 0.0), Array(1.0, 1.0), Array(1.0, 2.0))
    * val fit = pinv(a) * Array(1.0, 3.0, 5.0)
    * fit.map(v => math.round(v)) // => [1, 2]
    * }}}
    *
    * @param matrix
    *   The input matrix to pseudo-invert, of any shape and layout. It is not changed.
    * @param toleranceFactor
    *   A multiplier for the tolerance threshold (default: 1.0). Singular values below `tol = maxSV * max(m, n) * eps *
    *   toleranceFactor` are treated as zero.
    * @return
    *   The pseudo-inverse matrix with dimensions n×m (transposed from input)
    * @throws vecxt.MatrixEmptyException
    *   if the matrix has no rows or no columns
    * @throws java.lang.IllegalArgumentException
    *   if the matrix contains NaN or an infinite element
    */
  def pinv(matrix: Matrix[Double], toleranceFactor: Double = 1.0): Matrix[Double] =
    val (u, singularValues, vt) = svd(matrix, SVDMode.ReducedSVD)

    // Machine epsilon for Double
    val eps = 2.220446049250313e-16

    // Largest singular value
    val maxSv = if singularValues.nonEmpty then singularValues.maxSIMD else 0.0

    // SVD-based tolerance
    val tol = maxSv * math.max(matrix.rows, matrix.cols) * eps * toleranceFactor

    // Compute reciprocals of singular values above tolerance
    val sInv = singularValues.map(s => if s > tol then 1.0 / s else 0.0)

    // Compute A⁺ = V * Σ⁺ * Uᵀ
    // Since we have Vᵀ from SVD, we need V = Vᵀᵀ
    val v = vt.transpose
    val ut = u.transpose

    // Scale columns of V by reciprocal singular values
    val vScaled = Matrix.zeros[Double](v.rows, v.cols)
    var col = 0
    while col < v.cols do
      var row = 0
      while row < v.rows do
        vScaled(row, col) = v(row, col) * sInv(col)
        row += 1
      end while
      col += 1
    end while

    // Multiply: vScaled * Uᵀ
    vScaled.matmul(ut)
  end pinv

  /** Computes the rank of a matrix using Singular Value Decomposition (SVD).
    *
    * The rank is determined by counting the number of singular values that exceed a computed tolerance threshold. The
    * tolerance is calculated using the same formula as LAPACK and NumPy:
    * `tol = maxSV * max(m, n) * eps * toleranceFactor`, where `maxSV` is the largest singular value, `m` and `n` are
    * the matrix dimensions, and `eps` is the machine epsilon for Double precision.
    *
    * {{{
    * rank(Matrix.fromRows(Array(1.0, 2.0), Array(2.0, 4.0), Array(3.0, 7.0))) // => 2
    * rank(Matrix.fromRows(Array(1.0, 2.0), Array(2.0, 4.0), Array(3.0, 6.0))) // => 1
    *
    * val nearly = Matrix.createDiagonal(Array(1.0, 1e-3))
    * rank(nearly) // => 2
    * rank(nearly, toleranceFactor = 1e13) // => 1
    * }}}
    *
    * @param matrix
    *   the input matrix for which to compute the rank, of any shape and layout. It is not changed.
    * @param toleranceFactor
    *   a multiplier for the tolerance threshold (default: 1.0). Increasing this value makes the rank calculation more
    *   conservative by requiring singular values to be larger to be counted.
    * @return
    *   the numerical rank of the matrix, i.e., the number of singular values above the tolerance threshold
    * @throws vecxt.MatrixEmptyException
    *   if the matrix has no rows or no columns
    * @throws java.lang.IllegalArgumentException
    *   if the matrix contains NaN or an infinite element
    */
  def rank(matrix: Matrix[Double], toleranceFactor: Double = 1.0): Int =
    val (_, singularValues, _) = svd(matrix)

    // Machine epsilon for Double
    val eps = 2.220446049250313e-16

    // Largest singular value
    val maxSv = if singularValues.nonEmpty then singularValues.maxSIMD else 0.0

    // SVD-based tolerance (same formula used by LAPACK / NumPy)
    val tol = maxSv * math.max(matrix.rows, matrix.cols) * eps * toleranceFactor

    // Count singular values above tolerance
    (singularValues > tol).trues
  end rank

  /** Computes the Singular Value Decomposition (SVD) of a matrix using LAPACK's dgesdd routine.
    *
    * The SVD decomposes a matrix A into the product U * Σ * Vt, where:
    *   - U is an orthogonal matrix containing the left singular vectors, in its columns
    *   - Σ is a diagonal matrix containing the singular values (returned as an array s)
    *   - Vt is an orthogonal matrix containing the right singular vectors, in its rows. It is V already transposed.
    *
    * {{{
    * val a = Matrix.fromRows(Array(0.0, 3.0), Array(2.0, 0.0), Array(0.0, 0.0))
    * val (u, s, vt) = svd(a, SVDMode.ReducedSVD)
    * s // => [3.0, 2.0]
    * u.shape // => (3, 2)
    * vt.shape // => (2, 2)
    *
    * val rebuilt = u @@ Matrix.createDiagonal(s) @@ vt
    * (rebuilt - a).norm < 1e-12 // => true
    *
    * val full = svd(a) // CompleteSVD
    * full.U.shape // => (3, 3)
    * }}}
    *
    * With `CompleteSVD`, U does not fit `createDiagonal(s)` unless the matrix is square, so the product above needs
    * `ReducedSVD`. `CompleteSVD` also stores an m×m and an n×n matrix, which is a lot for a long or wide input.
    *
    * The singular vectors are not unique: a column of U and the same row of Vt can both change sign. Do not rely on the
    * signs, or on the vectors that belong to equal singular values.
    *
    * @param matrix
    *   The input matrix to decompose, of any layout. Must have positive dimensions. It is not changed.
    * @param mode
    *   The SVD computation mode. Defaults to CompleteSVD.
    *   - CompleteSVD: computes full-sized U (m×m) and Vt (n×n) matrices
    *   - ReducedSVD: computes reduced U (m×min(m,n)) and Vt (min(m,n)×n) matrices
    * @return
    *   A named tuple containing:
    *   - U: The left singular vectors matrix
    *   - s: Array of singular values in descending order, of length min(m,n)
    *   - Vt: The right singular vectors matrix (transposed)
    * @throws vecxt.MatrixEmptyException
    *   if the matrix has no rows or no columns
    * @throws java.lang.IllegalArgumentException
    *   if the matrix contains NaN or an infinite element
    * @throws java.lang.IllegalStateException
    *   if the SVD computation fails to converge
    */
  def svd(
      matrix: Matrix[Double],
      mode: SVDMode = SVDMode.CompleteSVD
  ): (U: Matrix[Double], s: Array[Double], Vt: Matrix[Double]) =
    val (m, n) = matrix.shape

    nonEmptyMatCheck(matrix)

    val minmn = math.min(m, n)
    val jobz = mode match
      case SVDMode.CompleteSVD => "A"
      case SVDMode.ReducedSVD  => "S"

    val aCopy = matrix.deepCopy
    // LAPACK loops for ever on an infinite element, and NaN would give a rank of 0. Check the dense copy: `raw` of a view
    // also holds elements that are not part of the view.
    require(aCopy.raw.forall(java.lang.Double.isFinite(_)), "Input matrix contains NaN or infinite values")
    val singularValues = Array.ofDim[Double](minmn)

    val uCols = mode match
      case SVDMode.CompleteSVD => m
      case SVDMode.ReducedSVD  => minmn

    val vtRows = mode match
      case SVDMode.CompleteSVD => n
      case SVDMode.ReducedSVD  => minmn

    val lda = math.max(1, m)
    val ldu = math.max(1, m)
    val ldvt = math.max(1, vtRows)

    // Allocate ldu * m (not ldu * uCols) because netlib validates u.length >= ldu * m
    // regardless of ReducedSVD mode (changed in netlib 3.2.0). Only the first uCols
    // columns contain meaningful data; the Matrix wrapper uses uCols as the column count.
    val uArr = Array.ofDim[Double](ldu * m)
    val vtArr = Array.ofDim[Double](ldvt * n)

    val workQuery = Array.ofDim[Double](1)
    val iwork = Array.ofDim[Int](8 * minmn)
    val info = new intW(0)

    lapack.dgesdd(
      jobz,
      m,
      n,
      aCopy.raw,
      0,
      lda,
      singularValues,
      0,
      uArr,
      0,
      ldu,
      vtArr,
      0,
      ldvt,
      workQuery,
      0,
      -1,
      iwork,
      0,
      info
    )

    if info.`val` != 0 then throw IllegalStateException(s"SVD workspace query failed. INFO=${info.`val`}")
    end if

    val optimalWork = math.max(1, workQuery(0).toInt)
    val work = Array.ofDim[Double](optimalWork)
    info.`val` = 0

    lapack.dgesdd(
      jobz,
      m,
      n,
      aCopy.raw,
      0,
      lda,
      singularValues,
      0,
      uArr,
      0,
      ldu,
      vtArr,
      0,
      ldvt,
      work,
      0,
      optimalWork,
      iwork,
      0,
      info
    )

    if info.`val` < 0 then
      throw IllegalArgumentException(s"SVD failed: the ${-info.`val`}th argument had an illegal value")
    else if info.`val` > 0 then throw IllegalStateException(s"SVD failed to converge. INFO=${info.`val`}")
    end if

    val uMatrix =
      if uArr.length == m * uCols then Matrix(uArr, m, uCols)
      else Matrix(java.util.Arrays.copyOf(uArr, m * uCols), m, uCols)
    val vtMatrix = Matrix(vtArr, vtRows, n)
    (U = uMatrix, s = singularValues, Vt = vtMatrix)
  end svd

  /** The Moore-Penrose pseudo-inverse of a `Matrix[Float]`, in single precision.
    *
    * The conventions are those of the version for `Double`.
    *
    * {{{
    * val a = Matrix.fromRows(Array(2.0f, 0.0f), Array(0.0f, 0.5f), Array(0.0f, 0.0f))
    * pinv(a, 1.0f) // => [[0.5, 0.0, 0.0], [0.0, 2.0, 0.0]]
    * pinv(a, 1e7f) // => [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    * }}}
    *
    * @param toleranceFactor
    *   a multiplier for the tolerance. Singular values up to `maxSV * max(m, n) * eps * toleranceFactor` are treated as
    *   zero, where `eps` is that of `Float`, about `1.2e-7`.
    * @throws vecxt.MatrixEmptyException
    *   if the matrix has no rows or no columns
    * @throws java.lang.IllegalArgumentException
    *   if the matrix contains NaN or an infinite element
    */
  @targetName("pinvFloat")
  def pinv(matrix: Matrix[Float], toleranceFactor: Float): Matrix[Float] =
    val (u, singularValues, vt) = svd(matrix, SVDMode.ReducedSVD)

    // Machine epsilon for Float
    val eps = 1.1920929e-7f

    // Largest singular value
    val maxSv = if singularValues.nonEmpty then vecxt.floatarrays.maxSIMD(singularValues) else 0.0f

    // SVD-based tolerance
    val tol = maxSv * math.max(matrix.rows, matrix.cols) * eps * toleranceFactor

    // Compute reciprocals of singular values above tolerance
    val sInv = singularValues.map(s => if s > tol then 1.0f / s else 0.0f)

    // Compute A⁺ = V * Σ⁺ * Uᵀ
    // Since we have Vᵀ from SVD, we need V = Vᵀᵀ
    val v = vt.transpose
    val ut = u.transpose

    // Scale columns of V by reciprocal singular values
    val vScaled = Matrix.zeros[Float](v.rows, v.cols)
    var col = 0
    while col < v.cols do
      var row = 0
      while row < v.rows do
        vScaled(row, col) = v(row, col) * sInv(col)
        row += 1
      end while
      col += 1
    end while

    // Multiply: vScaled * Uᵀ
    JvmFloatMatrix.@@(vScaled)(ut)
  end pinv

  /** The numerical rank of a `Matrix[Float]`.
    *
    * Single precision has a much larger `eps`, so this can give a lower rank than the version for `Double`.
    *
    * The conventions are those of the version for `Double`.
    *
    * {{{
    * val a = Matrix.fromRows(Array(1.0f, 0.0f), Array(0.0f, 1e-7f))
    * rank(a, 1.0f) // => 1
    * rank(a, 0.1f) // => 2
    * rank(Matrix.fromRows(Array(1.0, 0.0), Array(0.0, 1e-7))) // => 2
    * }}}
    *
    * @param toleranceFactor
    *   a multiplier for the tolerance. Singular values up to `maxSV * max(m, n) * eps * toleranceFactor` are not
    *   counted, where `eps` is that of `Float`, about `1.2e-7`.
    * @throws vecxt.MatrixEmptyException
    *   if the matrix has no rows or no columns
    * @throws java.lang.IllegalArgumentException
    *   if the matrix contains NaN or an infinite element
    */
  @targetName("rankFloat")
  def rank(matrix: Matrix[Float], toleranceFactor: Float): Int =
    val (_, singularValues, _) = svd(matrix, SVDMode.CompleteSVD)

    // Machine epsilon for Float
    val eps = 1.1920929e-7f

    // Largest singular value
    val maxSv = if singularValues.nonEmpty then vecxt.floatarrays.maxSIMD(singularValues) else 0.0f

    // SVD-based tolerance (same formula used by LAPACK / NumPy)
    val tol = maxSv * math.max(matrix.rows, matrix.cols) * eps * toleranceFactor

    // Count singular values above tolerance
    vecxt.floatarrays.>(singularValues)(tol).trues
  end rank

  /** Computes the Singular Value Decomposition (SVD) of a `Matrix[Float]`, in single precision (`sgesdd`).
    *
    * The conventions are those of the version for `Double`.
    *
    * {{{
    * val a = Matrix.fromRows(Array(0.0f, 3.0f), Array(2.0f, 0.0f), Array(0.0f, 0.0f))
    * val (u, s, vt) = svd(a, SVDMode.ReducedSVD)
    * s // => [3.0, 2.0]
    * u.shape // => (3, 2)
    *
    * val sigma = Matrix.zeros[Float]((2, 2))
    * for i <- s.indices do sigma(i, i) = s(i)
    * (u @@ sigma @@ vt - a).norm < 1e-5f // => true
    * }}}
    *
    * @param mode
    *   how much of U and Vt to return. See [[SVDMode]].
    * @return
    *   U, the singular values in descending order, and V already transposed
    * @throws vecxt.MatrixEmptyException
    *   if the matrix has no rows or no columns
    * @throws java.lang.IllegalArgumentException
    *   if the matrix contains NaN or an infinite element
    * @throws java.lang.IllegalStateException
    *   if the SVD computation fails to converge
    */
  @targetName("svdFloat")
  def svd(
      matrix: Matrix[Float],
      mode: SVDMode
  ): (U: Matrix[Float], s: Array[Float], Vt: Matrix[Float]) =
    val (m, n) = matrix.shape

    nonEmptyMatCheck(matrix)

    val minmn = math.min(m, n)
    val jobz = mode match
      case SVDMode.CompleteSVD => "A"
      case SVDMode.ReducedSVD  => "S"

    val aCopy = matrix.deepCopy
    // LAPACK loops for ever on an infinite element, and NaN would give a rank of 0. Check the dense copy: `raw` of a view
    // also holds elements that are not part of the view.
    require(aCopy.raw.forall(java.lang.Float.isFinite(_)), "Input matrix contains NaN or infinite values")
    val singularValues = Array.ofDim[Float](minmn)

    val uCols = mode match
      case SVDMode.CompleteSVD => m
      case SVDMode.ReducedSVD  => minmn

    val vtRows = mode match
      case SVDMode.CompleteSVD => n
      case SVDMode.ReducedSVD  => minmn

    val lda = math.max(1, m)
    val ldu = math.max(1, m)
    val ldvt = math.max(1, vtRows)

    // Allocate ldu * m (not ldu * uCols) because netlib validates u.length >= ldu * m
    // regardless of ReducedSVD mode (changed in netlib 3.2.0). Only the first uCols
    // columns contain meaningful data; the Matrix wrapper uses uCols as the column count.
    val uArr = Array.ofDim[Float](ldu * m)
    val vtArr = Array.ofDim[Float](ldvt * n)

    val workQuery = Array.ofDim[Float](1)
    val iwork = Array.ofDim[Int](8 * minmn)
    val info = new intW(0)

    lapack.sgesdd(
      jobz,
      m,
      n,
      aCopy.raw,
      0,
      lda,
      singularValues,
      0,
      uArr,
      0,
      ldu,
      vtArr,
      0,
      ldvt,
      workQuery,
      0,
      -1,
      iwork,
      0,
      info
    )

    if info.`val` != 0 then throw IllegalStateException(s"SVD workspace query failed. INFO=${info.`val`}")
    end if

    val optimalWork = workspaceSize(workQuery(0))
    val work = Array.ofDim[Float](optimalWork)
    info.`val` = 0

    lapack.sgesdd(
      jobz,
      m,
      n,
      aCopy.raw,
      0,
      lda,
      singularValues,
      0,
      uArr,
      0,
      ldu,
      vtArr,
      0,
      ldvt,
      work,
      0,
      optimalWork,
      iwork,
      0,
      info
    )

    if info.`val` < 0 then
      throw IllegalArgumentException(s"SVD failed: the ${-info.`val`}th argument had an illegal value")
    else if info.`val` > 0 then throw IllegalStateException(s"SVD failed to converge. INFO=${info.`val`}")
    end if

    val uMatrix =
      if uArr.length == m * uCols then Matrix(uArr, m, uCols)
      else Matrix(java.util.Arrays.copyOf(uArr, m * uCols), m, uCols)
    val vtMatrix = Matrix(vtArr, vtRows, n)
    (U = uMatrix, s = singularValues, Vt = vtMatrix)
  end svd

  // Only one overload of a method can have default arguments, and the `Double` ones do.

  /** The Moore-Penrose pseudo-inverse of a `Matrix[Float]`, with a tolerance factor of 1.
    *
    * {{{
    * val a = Matrix.fromRows(Array(2.0f, 0.0f), Array(0.0f, 4.0f), Array(0.0f, 0.0f))
    * pinv(a) // => [[0.5, 0.0, 0.0], [0.0, 0.25, 0.0]]
    * }}}
    */
  @targetName("pinvFloatDefault")
  def pinv(matrix: Matrix[Float]): Matrix[Float] = pinv(matrix, 1.0f)

  /** The numerical rank of a `Matrix[Float]`, with a tolerance factor of 1.
    *
    * {{{
    * rank(Matrix.fromRows(Array(1.0f, 2.0f), Array(2.0f, 4.0f), Array(3.0f, 6.0f))) // => 1
    * }}}
    */
  @targetName("rankFloatDefault")
  def rank(matrix: Matrix[Float]): Int = rank(matrix, 1.0f)

  /** The complete Singular Value Decomposition (SVD) of a `Matrix[Float]`, with square U and Vt.
    *
    * {{{
    * val full = svd(Matrix.fromRows(Array(0.0f, 3.0f), Array(2.0f, 0.0f), Array(0.0f, 0.0f)))
    * full.U.shape // => (3, 3)
    * full.s // => [3.0, 2.0]
    * }}}
    */
  @targetName("svdFloatDefault")
  def svd(matrix: Matrix[Float]): (U: Matrix[Float], s: Array[Float], Vt: Matrix[Float]) =
    svd(matrix, SVDMode.CompleteSVD)

end Svd
