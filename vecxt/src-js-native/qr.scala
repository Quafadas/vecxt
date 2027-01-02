package vecxt

import vecxt.matrix.Matrix

/** Placeholder for the QR decomposition on JS and Native. [[qr]] exists so that `vecxt.all` exports the same names on
  * every platform, but it is implemented on the JVM only.
  */
object QR:
  /** The QR decomposition of a matrix, on the JVM. Not implemented on JS and Native: a call does not compile.
    *
    * The QR decomposition factorizes a matrix A into the product Q * R, where:
    *   - Q is an orthogonal matrix (Q^T * Q = I)
    *   - R is an upper triangular matrix
    *
    * {{{
    * // not run: does not compile on JS or Native
    * val (q, r) = qr(Matrix.fromRows(Array(3.0, 1.0), Array(4.0, 2.0), Array(0.0, 2.0)))
    * }}}
    *
    * @param matrix
    *   The input matrix to decompose, m×n. Must have positive dimensions.
    * @return
    *   A named tuple containing:
    *   - Q: The orthogonal matrix (m×m)
    *   - R: The upper triangular matrix (m×n)
    */
  inline def qr(matrix: Matrix[Double]): (Q: Matrix[Double], R: Matrix[Double]) = scala.compiletime.error(
    "Unimplemented on JS / Native at the moment"
  )

  /** The QR decomposition of a `Matrix[Float]`, on the JVM. Not implemented on JS and Native: a call does not compile.
    *
    * {{{
    * // not run: does not compile on JS or Native
    * val (q, r) = qr(Matrix.fromRows(Array(0.0f, 3.0f), Array(2.0f, 0.0f)))
    * }}}
    */
  @scala.annotation.targetName("qrFloat")
  inline def qr(matrix: Matrix[Float]): (Q: Matrix[Float], R: Matrix[Float]) =
    scala.compiletime.error("Unimplemented on JS / Native at the moment")

end QR
