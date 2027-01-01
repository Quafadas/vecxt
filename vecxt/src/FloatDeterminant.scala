package vecxt

import scala.annotation.targetName

import vecxt.MatrixInstance.*
import vecxt.matrix.Matrix

/** Determinant and inverse of a `Matrix[Float]`. Worked out in `Double`, and rounded to `Float` once at the end. */
object FloatDeterminant:

  extension (m: Matrix[Float])

    private def widened: Matrix[Double] =
      // `deepCopy` refuses an empty matrix
      val raw = if m.numel == 0 then Array.empty[Float] else m.deepCopy.raw
      val out = new Array[Double](raw.length)
      var i = 0
      while i < out.length do
        out(i) = raw(i).toDouble
        i += 1
      end while
      Matrix[Double](out, m.rows, m.cols)
    end widened

    /** Determinant of a square matrix. */
    @targetName("floatMatrixDet")
    def det: Float = Determinant.det(m.widened).toFloat

    /** Inverse of a square matrix.
      *
      * @throws ArithmeticException
      *   if the matrix is singular
      */
    @targetName("floatMatrixInv")
    def inv: Matrix[Float] =
      val inverse = Determinant.inv(m.widened)
      val out = new Array[Float](inverse.raw.length)
      var i = 0
      while i < out.length do
        out(i) = inverse.raw(i).toFloat
        i += 1
      end while
      Matrix[Float](out, m.rows, m.cols)
    end inv
  end extension
end FloatDeterminant
