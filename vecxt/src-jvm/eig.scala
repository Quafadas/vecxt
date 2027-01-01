package vecxt

import scala.annotation.targetName

import org.netlib.util.intW

import vecxt.MatrixHelper.zeros
import vecxt.MatrixInstance.*
import vecxt.matrix.Matrix

import dev.ludovic.netlib.lapack.JavaLAPACK

/** Eigenvalues and eigenvectors of a `Matrix[Double]` or a `Matrix[Float]`, using LAPACK. Available after
  * `import vecxt.all.*`, on the JVM only: on JS and Native a call does not compile.
  *
  * Based on Breeze:
  * https://github.com/scalanlp/breeze/blob/fd73d09976a1a50d68b91a53e3896980502d335e/math/src/main/scala/breeze/linalg/functions/eig.scala#L25
  */
object Eigenvalues:
  /** The LAPACK implementation in Java that comes with netlib. No native library is needed.
    */
  private lazy final val lapack = JavaLAPACK.getInstance()

  /** Computes the eigenvalues and the right eigenvectors of a square matrix using LAPACK's dgeev routine. The matrix
    * need not be symmetric.
    *
    * Column `j` of `eigenVectors` belongs to `eigenvalues(j)`, and has length (2-norm) 1.
    *
    * {{{
    * val a = Matrix.fromRows(Array(2.0, 1.0), Array(0.0, 3.0))
    * val (values, imaginary, vectors) = eig(a)
    * values // => [2.0, 3.0]
    * imaginary // => [0.0, 0.0]
    * // A * V = V * Λ
    * (a @@ vectors - vectors @@ Matrix.createDiagonal(values)).norm < 1e-12 // => true
    * }}}
    *
    * Complex eigenvalues of a real matrix come in conjugate pairs, next to each other, the one with the positive
    * imaginary part first. Despite its name, `complexEigenValues` holds only the imaginary parts. The eigenvectors of a
    * pair in positions `j` and `j + 1` are `v ± i * w`, where `v` is column `j` and `w` is column `j + 1`. Neither
    * column is an eigenvector itself.
    *
    * {{{
    * val rotation = Matrix.fromRows(Array(0.0, -1.0), Array(1.0, 0.0))
    * val e = eig(rotation) // the eigenvalues are i and -i
    * e.eigenvalues // => [0.0, 0.0]
    * e.complexEigenValues // => [1.0, -1.0]
    * }}}
    *
    * Caveats:
    *   - The eigenvalues are not sorted. To sort them, move the imaginary parts and the columns along with them.
    *   - The signs of the eigenvectors are arbitrary.
    *   - A symmetric matrix is not treated specially, so the eigenvectors of equal eigenvalues need not be orthogonal.
    *   - Some matrices do not have n independent eigenvectors, such as `[[1, 1], [0, 1]]`. This is not reported, and
    *     `eigenVectors` is then singular, or nearly so.
    *
    * {{{
    * eig(Matrix.createDiagonal(Array(1.0, 5.0, -3.0))).eigenvalues // => [1.0, 5.0, -3.0]
    * }}}
    *
    * @param m
    *   the matrix, of any layout. It is not changed.
    * @return
    *   A named tuple containing:
    *   - eigenvalues: the real parts of the eigenvalues, of length n
    *   - complexEigenValues: the imaginary parts, in the same order. All zero if the eigenvalues are real.
    *   - eigenVectors: an n×n matrix with the right eigenvectors in its columns
    * @throws vecxt.MatrixEmptyException
    *   if `m` is empty
    * @throws vecxt.MatrixNotSquareException
    *   if `m` is not square
    * @throws java.lang.IllegalArgumentException
    *   if `m` contains NaN or an infinite element
    * @throws java.lang.ArithmeticException
    *   if the computation does not converge
    */
  def eig(
      m: Matrix[Double]
  ): (eigenvalues: Array[Double], complexEigenValues: Array[Double], eigenVectors: Matrix[Double]) =
    nonEmptyMatCheck(m)
    squareMatCheck(m)

    // dgeev overwrites its input. Check the dense copy: `raw` of a view also holds elements that are not part of the view.
    val A = m.deepCopy
    // LAPACK loops for ever on an infinite element.
    require(A.raw.forall(java.lang.Double.isFinite(_)), "Input matrix contains NaN or infinite values")

    val n = m.rows

    // Allocate space for the decomposition
    val Wr = new Array[Double](n)
    val Wi = new Array[Double](n)

    val Vr = Matrix.zeros[Double](n, n)
    val Vl = Matrix.zeros[Double](n, n)
    // Find the needed workspace
    val worksize = Array.ofDim[Double](1)
    val info = new intW(0)

    lapack.dgeev(
      "N",
      "V",
      n,
      Array.empty[Double],
      scala.math.max(1, n),
      Array.empty[Double],
      Array.empty[Double],
      Array.empty[Double],
      scala.math.max(1, n),
      Array.empty[Double],
      scala.math.max(1, n),
      worksize,
      -1,
      info
    )

    // Allocate the workspace
    val lwork: Int =
      if info.`val` != 0 then scala.math.max(1, 4 * n)
      else scala.math.max(1, worksize(0).toInt)

    val work = Array.ofDim[Double](lwork)

    // Factor it!

    lapack.dgeev(
      "N",
      "V",
      n,
      A.raw,
      scala.math.max(1, n),
      Wr,
      Wi,
      Vl.raw,
      scala.math.max(1, n),
      Vr.raw,
      scala.math.max(1, n),
      work,
      work.length,
      info
    )

    if info.`val` > 0 then throw new ArithmeticException("Eigenvalue computation did not converge")
    else if info.`val` < 0 then throw new IllegalArgumentException()
    end if

    (eigenvalues = Wr, complexEigenValues = Wi, eigenVectors = Vr)
  end eig

  /** The eigenvalues and the right eigenvectors of a square `Matrix[Float]`, in single precision (`sgeev`).
    *
    * The layout of the results and the caveats are those of the version for `Double`.
    *
    * {{{
    * val a = Matrix.fromRows(Array(2.0f, 1.0f), Array(0.0f, 3.0f))
    * val (values, imaginary, vectors) = eig(a)
    * values // => [2.0, 3.0]
    * imaginary // => [0.0, 0.0]
    * // The second eigenvector is a multiple of (1, 1)
    * vectors(0, 1) / vectors(1, 1) // => 1.0
    * }}}
    *
    * @return
    *   A named tuple containing:
    *   - eigenvalues: the real parts of the eigenvalues, of length n
    *   - complexEigenValues: the imaginary parts, in the same order. All zero if the eigenvalues are real.
    *   - eigenVectors: an n×n matrix with the right eigenvectors in its columns
    * @throws vecxt.MatrixEmptyException
    *   if `m` is empty
    * @throws vecxt.MatrixNotSquareException
    *   if `m` is not square
    * @throws java.lang.IllegalArgumentException
    *   if `m` contains NaN or an infinite element
    * @throws java.lang.ArithmeticException
    *   if the computation does not converge
    */
  @targetName("eigFloat")
  def eig(
      m: Matrix[Float]
  ): (eigenvalues: Array[Float], complexEigenValues: Array[Float], eigenVectors: Matrix[Float]) =
    nonEmptyMatCheck(m)
    squareMatCheck(m)

    // sgeev overwrites its input. Check the dense copy: `raw` of a view also holds elements that are not part of the view.
    val A = m.deepCopy
    // LAPACK loops for ever on an infinite element.
    require(A.raw.forall(java.lang.Float.isFinite(_)), "Input matrix contains NaN or infinite values")

    val n = m.rows

    // Allocate space for the decomposition
    val Wr = new Array[Float](n)
    val Wi = new Array[Float](n)

    val Vr = Matrix.zeros[Float](n, n)
    val Vl = Matrix.zeros[Float](n, n)
    // Find the needed workspace
    val worksize = Array.ofDim[Float](1)
    val info = new intW(0)

    lapack.sgeev(
      "N",
      "V",
      n,
      Array.empty[Float],
      scala.math.max(1, n),
      Array.empty[Float],
      Array.empty[Float],
      Array.empty[Float],
      scala.math.max(1, n),
      Array.empty[Float],
      scala.math.max(1, n),
      worksize,
      -1,
      info
    )

    // Allocate the workspace
    val lwork: Int =
      if info.`val` != 0 then scala.math.max(1, 4 * n)
      else workspaceSize(worksize(0))

    val work = Array.ofDim[Float](lwork)

    // Factor it!

    lapack.sgeev(
      "N",
      "V",
      n,
      A.raw,
      scala.math.max(1, n),
      Wr,
      Wi,
      Vl.raw,
      scala.math.max(1, n),
      Vr.raw,
      scala.math.max(1, n),
      work,
      work.length,
      info
    )

    if info.`val` > 0 then throw new ArithmeticException("Eigenvalue computation did not converge")
    else if info.`val` < 0 then throw new IllegalArgumentException()
    end if

    (eigenvalues = Wr, complexEigenValues = Wi, eigenVectors = Vr)
  end eig

end Eigenvalues
