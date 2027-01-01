package vecxt

import vecxt.matrix.Matrix

/** LU decomposition placeholder for JS and Native platforms.
  *
  * Decomposes a matrix A into the product P*A = L*U where:
  *   - P is a permutation matrix
  *   - L is a lower triangular matrix with unit diagonal
  *   - U is an upper triangular matrix
  */
object LU:

  /** Computes the LU decomposition with partial pivoting of a matrix.
    *
    * @param m
    *   The input matrix to decompose.
    * @return
    *   A named tuple containing:
    *   - L: Lower triangular matrix with unit diagonal
    *   - U: Upper triangular matrix
    *   - P: Permutation array
    */
  inline def lu(m: Matrix[Double]): (L: Matrix[Double], U: Matrix[Double], P: Array[Int]) = scala.compiletime.error(
    "Unimplemented on JS / Native at the moment"
  )

  @scala.annotation.targetName("luFloat")
  inline def lu(m: Matrix[Float]): (L: Matrix[Float], U: Matrix[Float], P: Array[Int]) =
    scala.compiletime.error("Unimplemented on JS / Native at the moment")

end LU
