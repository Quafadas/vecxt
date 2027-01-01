package vecxt

import scala.annotation.targetName

import vecxt.MatrixInstance.*
import vecxt.matrix.Matrix

/** Determinant and inverse of a `Matrix[Float]`, available after `import vecxt.all.*` on every platform.
  *
  * They are worked out in `Double`, and rounded to `Float` once at the end. That makes them more accurate than the same
  * steps in `Float`, at the cost of a copy of the matrix with twice the size. [[Determinant]] holds the methods for
  * `Matrix[Double]`, and `adj`, which there is no version of for `Float`.
  */
object FloatDeterminant:

  extension (m: Matrix[Float])

    /** A dense column-major copy of `m` in `Double`. Exact, because every `Float` is also a `Double`.
      */
    private def widened: Matrix[Double] =
      val raw = m.deepCopy.raw
      val out = new Array[Double](raw.length)
      var i = 0
      while i < out.length do
        out(i) = raw(i).toDouble
        i += 1
      end while
      Matrix[Double](out, m.rows, m.cols)
    end widened

    /** The determinant of a square matrix.
      *
      * {{{
      * Matrix.fromRows(Array(1.0f, 2.0f), Array(3.0f, 4.0f)).det // => -2.0
      * Matrix.fromRows(Array(1.0f, 2.0f), Array(2.0f, 4.0f)).det // => 0.0
      * }}}
      *
      * Caveats:
      *   - The result has to fit in a `Float`. The determinant of a large matrix, or of one with very large or very
      *     small elements, easily does not, and becomes infinity or zero.
      *   - From 3 x 3 upwards, NaN or an infinite element can currently give zero, as for `Double`.
      *
      * {{{
      * (Matrix.eye[Float](3) * 1e20f).det // => Infinity
      * }}}
      *
      * @throws java.lang.IllegalArgumentException
      *   if the matrix is not square
      * @throws vecxt.InvalidMatrix
      *   if the matrix is 0 x 0
      */
    @targetName("floatMatrixDet")
    def det: Float = Determinant.det(m.widened).toFloat

    /** The inverse of a square matrix, as a new matrix.
      *
      * To solve linear equations on the JVM, `solve(a, b)` is simpler and faster.
      *
      * {{{
      * val a = Matrix.fromRows(Array(0.0f, 2.0f), Array(4.0f, 1.0f))
      * a.inv // => [[-0.125, 0.25], [0.5, 0.0]]
      * a @@ a.inv // => [[1.0, 0.0], [0.0, 1.0]]
      *
      * Matrix.fromRows(Array(1.0f, 2.0f), Array(2.0f, 4.0f)).inv // throws ArithmeticException
      * }}}
      *
      * Caveat: the test for a singular matrix is done in `Double`, and is relative to the elements. A matrix that is
      * singular on paper, but whose elements were rounded to `Float`, can pass it and give an inverse with very large
      * elements.
      *
      * {{{
      * val thirds = Matrix.fromRows(Array(1.0f / 3, 1.0f), Array(1.0f, 3.0f)) // singular, if 1/3 were exact
      * thirds.inv.max > 1e6f // => true
      * }}}
      *
      * @throws java.lang.IllegalArgumentException
      *   if the matrix is not square
      * @throws java.lang.ArithmeticException
      *   if the matrix is singular
      * @throws vecxt.InvalidMatrix
      *   if the matrix is 0 x 0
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
