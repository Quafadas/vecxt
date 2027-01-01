package vecxt

import scala.annotation.targetName

import org.netlib.util.intW

import vecxt.MatrixHelper.zeros
import vecxt.MatrixInstance.*
import vecxt.matrix.Matrix

import dev.ludovic.netlib.lapack.JavaLAPACK

// https://github.com/scalanlp/breeze/blob/fd73d09976a1a50d68b91a53e3896980502d335e/math/src/main/scala/breeze/linalg/functions/eig.scala#L25
object Eigenvalues:
  private lazy final val lapack = JavaLAPACK.getInstance()

  def eig(
      m: Matrix[Double]
  ): (eigenvalues: Array[Double], complexEigenValues: Array[Double], eigenVectors: Matrix[Double]) =
    nonEmptyMatCheck(m)
    squareMatCheck(m)

    // dgeev overwrites its input. Check the dense copy: `raw` of a view also holds elements that are not part of the view.
    val A = m.deepCopy
    require(!A.raw.exists(_.isNaN), "Input matrix contains NaN values")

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

  /** As `eig` for `Double`, in single precision (`sgeev`). */
  @targetName("eigFloat")
  def eig(
      m: Matrix[Float]
  ): (eigenvalues: Array[Float], complexEigenValues: Array[Float], eigenVectors: Matrix[Float]) =
    nonEmptyMatCheck(m)
    squareMatCheck(m)

    // sgeev overwrites its input. Check the dense copy: `raw` of a view also holds elements that are not part of the view.
    val A = m.deepCopy
    require(!A.raw.exists(_.isNaN), "Input matrix contains NaN values")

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
