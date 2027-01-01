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

// https://github.com/scalanlp/breeze/blob/fd73d09976a1a50d68b91a53e3896980502d335e/math/src/main/scala/breeze/linalg/functions/svd.scala#L13
object Svd:
  private lazy final val lapack = JavaLAPACK.getInstance()
  //  Options fot the singular value decomposition (SVD) of a real M-by-N matrix
  enum SVDMode:
    case CompleteSVD // all M columns of U and all N rows of V**T are returned in the arrays U and VT
    case ReducedSVD // the first min(M,N) columns of U and the first min(M,N) rows of V**T are returned in the arrays U and VT
  end SVDMode

  /** Computes the Moore-Penrose pseudo-inverse of a matrix using Singular Value Decomposition (SVD).
    *
    * The pseudo-inverse is computed as: A⁺ = V * Σ⁺ * Uᵀ where:
    *   - V and U come from the SVD: A = U * Σ * Vᵀ
    *   - Σ⁺ is the pseudo-inverse of the diagonal matrix Σ, with reciprocals of non-zero singular values
    *
    * Singular values below the tolerance threshold are treated as zero and their reciprocals are set to zero.
    *
    * @param matrix
    *   The input matrix to pseudo-invert
    * @param toleranceFactor
    *   A multiplier for the tolerance threshold (default: 1.0). Singular values below `tol = maxSV * max(m, n) * eps *
    *   toleranceFactor` are treated as zero.
    * @return
    *   The pseudo-inverse matrix with dimensions n×m (transposed from input)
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
    * @param matrix
    *   the input matrix for which to compute the rank
    * @param toleranceFactor
    *   a multiplier for the tolerance threshold (default: 1.0). Increasing this value makes the rank calculation more
    *   conservative by requiring singular values to be larger to be counted.
    * @return
    *   the numerical rank of the matrix, i.e., the number of singular values above the tolerance threshold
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
    *   - U is an orthogonal matrix containing the left singular vectors
    *   - Σ is a diagonal matrix containing the singular values (returned as an array s)
    *   - Vt is an orthogonal matrix containing the right singular vectors (transposed)
    *
    * @param matrix
    *   The input matrix to decompose. Must have positive dimensions.
    * @param mode
    *   The SVD computation mode. Defaults to CompleteSVD.
    *   - CompleteSVD: computes full-sized U (m×m) and Vt (n×n) matrices
    *   - ReducedSVD: computes reduced U (m×min(m,n)) and Vt (min(m,n)×n) matrices
    * @return
    *   A named tuple containing:
    *   - U: The left singular vectors matrix
    *   - s: Array of singular values in descending order
    *   - Vt: The right singular vectors matrix (transposed)
    * @throws IllegalArgumentException
    *   if matrix dimensions are not positive or if an argument to LAPACK is invalid
    * @throws IllegalStateException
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

  /** As `pinv` for `Double`, in single precision. */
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

  /** As `rank` for `Double`. Single precision has a much larger `eps`, so this can give a lower rank. */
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

  /** As `svd` for `Double`, in single precision (`sgesdd`). */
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

  @targetName("pinvFloatDefault")
  def pinv(matrix: Matrix[Float]): Matrix[Float] = pinv(matrix, 1.0f)

  @targetName("rankFloatDefault")
  def rank(matrix: Matrix[Float]): Int = rank(matrix, 1.0f)

  @targetName("svdFloatDefault")
  def svd(matrix: Matrix[Float]): (U: Matrix[Float], s: Array[Float], Vt: Matrix[Float]) =
    svd(matrix, SVDMode.CompleteSVD)

end Svd
