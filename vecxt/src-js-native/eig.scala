package vecxt

import vecxt.all.*

/** Placeholder for the eigenvalue decomposition on JS and Native. [[eig]] exists so that `vecxt.all` exports the same
  * names on every platform, but it is implemented on the JVM only.
  */
object Eigenvalues:
  /** The eigenvalues and the right eigenvectors of a square matrix, on the JVM. Not implemented on JS and Native: a
    * call does not compile.
    *
    * {{{
    * // not run: does not compile on JS or Native
    * val (values, imaginary, vectors) = eig(Matrix.fromRows(Array(2.0, 1.0), Array(0.0, 3.0)))
    * }}}
    *
    * @return
    *   A named tuple containing:
    *   - eigenvalues: the real parts of the eigenvalues, of length n
    *   - complexEigenValues: the imaginary parts, in the same order. All zero if the eigenvalues are real.
    *   - eigenVectors: an n×n matrix with the right eigenvectors in its columns
    */
  inline def eig(
      m: Matrix[Double]
  ): (eigenvalues: Array[Double], complexEigenValues: Array[Double], eigenVectors: Matrix[Double]) =
    scala.compiletime.error(
      "Unimplemented on JS / Native at the moment"
    )

  /** The eigenvalues and the right eigenvectors of a square `Matrix[Float]`, on the JVM. Not implemented on JS and
    * Native: a call does not compile.
    *
    * {{{
    * // not run: does not compile on JS or Native
    * val (values, imaginary, vectors) = eig(Matrix.fromRows(Array(0.0f, 3.0f), Array(2.0f, 0.0f)))
    * }}}
    */
  @scala.annotation.targetName("eigFloat")
  inline def eig(
      m: Matrix[Float]
  ): (eigenvalues: Array[Float], complexEigenValues: Array[Float], eigenVectors: Matrix[Float]) =
    scala.compiletime.error("Unimplemented on JS / Native at the moment")

end Eigenvalues
