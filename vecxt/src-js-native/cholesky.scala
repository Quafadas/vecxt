package vecxt

import vecxt.matrix.Matrix

/** Placeholder for the Cholesky decomposition on JS and Native. [[cholesky]] exists so that `vecxt.all` exports the
  * same names on every platform, but it is implemented on the JVM only.
  */
object Cholesky:
  /** The Cholesky factor of a symmetric positive definite matrix, on the JVM. Not implemented on JS and Native: a call
    * does not compile.
    *
    * The signature is the one on the JVM, where the result is the lower triangular matrix `L` for which `m = L * L^T`.
    *
    * {{{
    * // not run: does not compile on JS or Native
    * cholesky(Matrix.fromRows(Array(4.0, 2.0), Array(2.0, 10.0)))
    * }}}
    */
  inline def cholesky(m: Matrix[Double]): Matrix[Double] =
    scala.compiletime.error("Unimplemented on JS / Native at the moment")

  /** The Cholesky factor of a symmetric positive definite `Matrix[Float]`, on the JVM: the lower triangular matrix `L`
    * for which `m = L * L^T`. Not implemented on JS and Native: a call does not compile.
    *
    * {{{
    * // not run: does not compile on JS or Native
    * cholesky(Matrix.fromRows(Array(4.0f, 2.0f), Array(2.0f, 10.0f)))
    * }}}
    */
  @scala.annotation.targetName("choleskyFloat")
  inline def cholesky(m: Matrix[Float]): Matrix[Float] =
    scala.compiletime.error("Unimplemented on JS / Native at the moment")

end Cholesky
