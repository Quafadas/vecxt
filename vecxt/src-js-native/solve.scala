package vecxt

import vecxt.matrix.Matrix

/** Linear system solver placeholder for JS and Native platforms. The methods exist so that `vecxt.all` exports the same
  * names on every platform, but a call here does not compile.
  *
  * Full implementation is available on JVM platform using LAPACK. For a small system, `A.inv @@ b` or `A.inv * b` works
  * on every platform.
  *
  * {{{
  * val a = Matrix.fromRows(Array(0.0, 2.0), Array(4.0, 1.0))
  * a.inv * Array(2.0, 9.0) // => [2.0, 1.0]
  * }}}
  */
object Solve:
  /** Solves a system of linear equations A*x = b using LU decomposition, on the JVM. Not implemented on JS and Native:
    * a call does not compile.
    *
    * {{{
    * // not run: does not compile on JS or Native
    * solve(Matrix.fromRows(Array(0.0, 2.0), Array(4.0, 1.0)), Matrix.fromRows(Array(2.0), Array(9.0)))
    * }}}
    *
    * @param A
    *   The coefficient matrix (n×n). Must be square and non-empty.
    * @param b
    *   The right-hand side matrix (n×m). The number of rows must equal the number of rows in A.
    * @return
    *   The solution matrix x (n×m) such that A*x = b.
    */
  inline def solve(A: Matrix[Double], b: Matrix[Double]): Matrix[Double] = scala.compiletime.error(
    "Unimplemented on JS / Native at the moment"
  )

  /** Solves a system of linear equations A*x = b for a single right-hand side vector, on the JVM. Not implemented on JS
    * and Native: a call does not compile.
    *
    * {{{
    * // not run: does not compile on JS or Native
    * solve(Matrix.fromRows(Array(0.0, 2.0), Array(4.0, 1.0)), Array(2.0, 9.0))
    * }}}
    *
    * @param A
    *   The coefficient matrix (n×n). Must be square and non-empty.
    * @param b
    *   The right-hand side vector as an Array[Double] of length n.
    * @return
    *   The solution vector x as an Array[Double] of length n such that A*x = b.
    */
  inline def solve(A: Matrix[Double], b: Array[Double]): Array[Double] = scala.compiletime.error(
    "Unimplemented on JS / Native at the moment"
  )

  /** Solves A*x = b for a `Matrix[Float]`, on the JVM. Not implemented on JS and Native: a call does not compile.
    *
    * {{{
    * // not run: does not compile on JS or Native
    * solve(Matrix.fromRows(Array(0.0f, 3.0f), Array(2.0f, 0.0f)), Matrix.fromRows(Array(2.0f), Array(9.0f)))
    * }}}
    */
  @scala.annotation.targetName("solveFloat")
  inline def solve(A: Matrix[Float], b: Matrix[Float]): Matrix[Float] =
    scala.compiletime.error("Unimplemented on JS / Native at the moment")

  /** Solves A*x = b for a `Matrix[Float]` and one right-hand side, on the JVM. Not implemented on JS and Native: a call
    * does not compile.
    *
    * {{{
    * // not run: does not compile on JS or Native
    * solve(Matrix.fromRows(Array(0.0f, 3.0f), Array(2.0f, 0.0f)), Array(2.0f, 9.0f))
    * }}}
    */
  @scala.annotation.targetName("solveFloatVector")
  inline def solve(A: Matrix[Float], b: Array[Float]): Array[Float] =
    scala.compiletime.error("Unimplemented on JS / Native at the moment")

end Solve
