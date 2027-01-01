package vecxt

import vecxt.matrix.Matrix

/** Placeholder for the Cholesky decomposition on JS and Native. [[cholesky]] exists so that `vecxt.all` exports the
  * same names on every platform, but it is implemented on the JVM only.
  */
object Cholesky:
  /** The Cholesky factor of a symmetric positive definite matrix, on the JVM. Not implemented on JS and Native: a call
    * does not compile.
    *
    * On the JVM the signature for `Double` is `cholesky(m: Matrix[Double]): Matrix[Double]`, and the result is the
    * lower triangular matrix `L` for which `m = L * L^T`. The `toleranceFactor` and the `Int` result here do not match
    * it, and have no meaning.
    *
    * {{{
    * // not run: does not compile on JS or Native
    * cholesky(Matrix.fromRows(Array(4.0, 2.0), Array(2.0, 10.0)))
    * }}}
    */
  inline def cholesky(matrix: Matrix[Double], toleranceFactor: Double = 1.0): Int = scala.compiletime.error(
    "Unimplemented on JS / Native at the moment"
  )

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
