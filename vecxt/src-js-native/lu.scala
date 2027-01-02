package vecxt

import vecxt.matrix.Matrix

/** LU decomposition placeholder for JS and Native platforms. [[lu]] exists so that `vecxt.all` exports the same names
  * on every platform, but it is implemented on the JVM only.
  *
  * Decomposes a matrix A into the product P*A = L*U where:
  *   - P is a permutation matrix
  *   - L is a lower triangular matrix with unit diagonal
  *   - U is an upper triangular matrix
  */
object LU:

  /** The LU decomposition with partial pivoting of a matrix, on the JVM. Not implemented on JS and Native: a call does
    * not compile. For a determinant or an inverse, `m.det` and `m.inv` work on every platform.
    *
    * {{{
    * // not run: does not compile on JS or Native
    * val (l, u, p) = lu(Matrix.fromRows(Array(1.0, 2.0), Array(4.0, 4.0), Array(2.0, 6.0)))
    * }}}
    *
    * @param m
    *   The input matrix to decompose, which need not be square.
    * @return
    *   A named tuple containing:
    *   - L: Lower triangular matrix with unit diagonal
    *   - U: Upper triangular matrix
    *   - P: Array of successive row swaps: at step i, row i was swapped with row P(i)
    */
  inline def lu(m: Matrix[Double]): (L: Matrix[Double], U: Matrix[Double], P: Array[Int]) = scala.compiletime.error(
    "Unimplemented on JS / Native at the moment"
  )

  /** The LU decomposition of a `Matrix[Float]`, on the JVM. Not implemented on JS and Native: a call does not compile.
    *
    * {{{
    * // not run: does not compile on JS or Native
    * val (l, u, p) = lu(Matrix.fromRows(Array(0.0f, 3.0f), Array(2.0f, 0.0f)))
    * }}}
    */
  @scala.annotation.targetName("luFloat")
  inline def lu(m: Matrix[Float]): (L: Matrix[Float], U: Matrix[Float], P: Array[Int]) =
    scala.compiletime.error("Unimplemented on JS / Native at the moment")

end LU
