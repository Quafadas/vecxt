package vecxt

import vecxt.matrix.Matrix

/** Placeholders for the singular value decomposition on JS and Native. The methods exist so that `vecxt.all` exports
  * the same names on every platform, but they are implemented on the JVM only, and a call here does not compile.
  */
object Svd:
  /** Options for the singular value decomposition (SVD) of a real M-by-N matrix: how much of U and V**T [[svd]]
    * returns. The singular values are the same in both.
    */
  enum SVDMode:
    /** All M columns of U and all N rows of V**T are returned in the arrays U and VT. */
    case CompleteSVD

    /** The first min(M,N) columns of U and the first min(M,N) rows of V**T are returned in the arrays U and VT. */
    case ReducedSVD
  end SVDMode

  /** The Moore-Penrose pseudo-inverse, on the JVM. Not implemented on JS and Native: a call does not compile. For a
    * square matrix that is not singular, `matrix.inv` gives the same result here.
    *
    * {{{
    * // not run: does not compile on JS or Native
    * pinv(Matrix.fromRows(Array(2.0, 0.0), Array(0.0, 4.0), Array(0.0, 0.0)))
    * }}}
    */
  inline def pinv(matrix: Matrix[Double], toleranceFactor: Double = 1.0): Matrix[Double] =
    scala.compiletime.error(
      "Unimplemented on JS / Native at the moment"
    )

  /** The number of singular values that are not negligible, on the JVM. Not implemented on JS and Native: a call does
    * not compile.
    *
    * {{{
    * // not run: does not compile on JS or Native
    * rank(Matrix.fromRows(Array(1.0, 2.0), Array(2.0, 4.0)))
    * }}}
    */
  inline def rank(matrix: Matrix[Double], toleranceFactor: Double = 1.0): Int =
    scala.compiletime.error(
      "Unimplemented on JS / Native at the moment"
    )

  /** The Singular Value Decomposition (SVD) of a matrix, on the JVM. Not implemented on JS and Native: a call does not
    * compile.
    *
    * The SVD decomposes a matrix A into the product U * Σ * Vt, where:
    *   - U is an orthogonal matrix containing the left singular vectors
    *   - Σ is a diagonal matrix containing the singular values (returned as an array s)
    *   - Vt is an orthogonal matrix containing the right singular vectors (transposed)
    *
    * {{{
    * // not run: does not compile on JS or Native
    * val (u, s, vt) = svd(Matrix.fromRows(Array(0.0, 3.0), Array(2.0, 0.0)), SVDMode.ReducedSVD)
    * }}}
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
    */
  inline def svd(
      matrix: Matrix[Double],
      mode: SVDMode = SVDMode.CompleteSVD
  ): (U: Matrix[Double], s: Array[Double], Vt: Matrix[Double]) =
    scala.compiletime.error(
      "Unimplemented on JS / Native at the moment"
    )

  /** The Moore-Penrose pseudo-inverse of a `Matrix[Float]`, on the JVM. Not implemented on JS and Native: a call does
    * not compile.
    *
    * {{{
    * // not run: does not compile on JS or Native
    * pinv(Matrix.fromRows(Array(0.0f, 3.0f), Array(2.0f, 0.0f)))
    * }}}
    */
  @scala.annotation.targetName("pinvFloat")
  inline def pinv(matrix: Matrix[Float]): Matrix[Float] =
    scala.compiletime.error("Unimplemented on JS / Native at the moment")

  /** The numerical rank of a `Matrix[Float]`, on the JVM. Not implemented on JS and Native: a call does not compile.
    *
    * {{{
    * // not run: does not compile on JS or Native
    * rank(Matrix.fromRows(Array(0.0f, 3.0f), Array(2.0f, 0.0f)))
    * }}}
    */
  @scala.annotation.targetName("rankFloat")
  inline def rank(matrix: Matrix[Float]): Int =
    scala.compiletime.error("Unimplemented on JS / Native at the moment")

  /** The complete SVD of a `Matrix[Float]`, on the JVM. Not implemented on JS and Native: a call does not compile.
    *
    * {{{
    * // not run: does not compile on JS or Native
    * val (u, s, vt) = svd(Matrix.fromRows(Array(0.0f, 3.0f), Array(2.0f, 0.0f)))
    * }}}
    */
  @scala.annotation.targetName("svdFloat")
  inline def svd(matrix: Matrix[Float]): (U: Matrix[Float], s: Array[Float], Vt: Matrix[Float]) =
    scala.compiletime.error("Unimplemented on JS / Native at the moment")

  /** The pseudo-inverse of a `Matrix[Float]` with a multiplier for the tolerance, on the JVM. Not implemented on JS and
    * Native: a call does not compile.
    *
    * {{{
    * // not run: does not compile on JS or Native
    * pinv(Matrix.fromRows(Array(0.0f, 3.0f), Array(2.0f, 0.0f)), 10.0f)
    * }}}
    */
  @scala.annotation.targetName("pinvFloatTolerance")
  inline def pinv(matrix: Matrix[Float], toleranceFactor: Float): Matrix[Float] =
    scala.compiletime.error("Unimplemented on JS / Native at the moment")

  /** The rank of a `Matrix[Float]` with a multiplier for the tolerance, on the JVM. Not implemented on JS and Native: a
    * call does not compile.
    *
    * {{{
    * // not run: does not compile on JS or Native
    * rank(Matrix.fromRows(Array(0.0f, 3.0f), Array(2.0f, 0.0f)), 10.0f)
    * }}}
    */
  @scala.annotation.targetName("rankFloatTolerance")
  inline def rank(matrix: Matrix[Float], toleranceFactor: Float): Int =
    scala.compiletime.error("Unimplemented on JS / Native at the moment")

  /** The SVD of a `Matrix[Float]` with a choice of [[SVDMode]], on the JVM. Not implemented on JS and Native: a call
    * does not compile.
    *
    * {{{
    * // not run: does not compile on JS or Native
    * val (u, s, vt) = svd(Matrix.fromRows(Array(0.0f, 3.0f), Array(2.0f, 0.0f)), SVDMode.ReducedSVD)
    * }}}
    */
  @scala.annotation.targetName("svdFloatMode")
  inline def svd(matrix: Matrix[Float], mode: SVDMode): (U: Matrix[Float], s: Array[Float], Vt: Matrix[Float]) =
    scala.compiletime.error("Unimplemented on JS / Native at the moment")

end Svd
