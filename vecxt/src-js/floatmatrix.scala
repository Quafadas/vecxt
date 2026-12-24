package vecxt

import scala.annotation.targetName

import vecxt.matrix.*

object JsFloatMatrix:

  extension (m: Matrix[Float])

    @targetName("matmulFloat")
    def @@(b: Matrix[Float]): Matrix[Float] =
      m.matmul(b, 1.0f, 0.0f)

    @targetName("matmulFloatNonDefault")
    def matmul(b: Matrix[Float], alpha: Float, beta: Float): Matrix[Float] =
      dimMatCheck(m, b)
      val newArr: Array[Float] = Array.ofDim[Float](m.rows * b.cols)
      val newmat = Matrix[Float](newArr, m.rows, b.cols)
      m.`matmulInPlace!`(b, newmat, alpha, beta)
      newmat
    end matmul

    /** Writes `alpha * (m @@ b) + beta * c` into `c` in place, using the plain loops in [[JsGemmF]]. Float counterpart
      * of `JsDoubleMatrix.matmulInPlace!`; see there for the reasoning behind the layout choices, which carries over
      * unchanged aside from element type.
      *
      * `c` must already be shaped `(m.rows, b.cols)` and dense column-major — `JsGemmF` assumes it, and also
      * reads `c` when `beta != 0`, so any other shape or layout would be silently written to (or read from) incorrectly
      * rather than rejected. Use `matmul`/`@@` instead if you don't already have a conforming `c` to write into; they
      * allocate one for you.
      */
    @targetName("matmulFloatInPlace")
    def `matmulInPlace!`(b: Matrix[Float], c: Matrix[Float], alpha: Float, beta: Float): Unit =
      dimMatCheck(m, b)
      matmulOutputCheck(m, b, c)

      val bothDense = m.hasSimpleContiguousMemoryLayout && b.hasSimpleContiguousMemoryLayout
      if !bothDense && !(blasLeadingDimensionCheck(m) && blasLeadingDimensionCheck(b)) then
        throw UnsupportedLayoutException(
          s"matmulInPlace! does not support this combination of matrix layouts. m: ${m.layoutString}, b: ${b.layoutString}"
        )
      end if

      JsGemmF(
        m.rows,
        b.cols,
        m.cols,
        alpha,
        m.raw,
        m.offset,
        m.rowStride,
        m.colStride,
        b.raw,
        b.offset,
        b.rowStride,
        b.colStride,
        beta,
        c.raw,
        c.offset
      )
    end `matmulInPlace!`

    /** Writes `alpha * (m @@ vec) + beta * y` into `y` in place, for any layout. JS counterpart of `JvmFloatMatrix.*=`,
      * using the plain loops in [[JsGemv]].
      *
      * @param vec
      *   the vector to multiply by; must have length `m.cols`
      * @param y
      *   the destination, accumulated onto per `beta`; must have length `m.rows`
      */
    def *=(vec: Array[Float], y: Array[Float], alpha: Float, beta: Float): Unit =
      if vec.length != m.cols then
        throw new IllegalArgumentException(s"Vector length ${vec.length} != expected ${m.cols}")
      end if
      if y.length != m.rows then
        throw new IllegalArgumentException(s"Destination length ${y.length} != expected ${m.rows}")
      end if
      JsGemv(m.rows, m.cols, alpha, m.raw, m.offset, m.rowStride, m.colStride, vec, beta, y)
    end *=

    /** Matrix-vector product: returns `m @@ vec` as a fresh array. Wrapper over [[*=]] with `beta = 0`. Two arities
      * rather than a defaulted `alpha`, because `all` permits only one overload of `*` to carry defaults and the
      * `Double` one already does.
      */
    @targetName("matmulFloatVector")
    def *(vec: Array[Float]): Array[Float] = m.*(vec, 1.0f)

    @targetName("matmulFloatVectorScaled")
    def *(vec: Array[Float], alpha: Float): Array[Float] =
      val out = Array.ofDim[Float](m.rows)
      m.*=(vec, out, alpha, 0.0f)
      out
    end *

  end extension
end JsFloatMatrix

/** Cross-compilation stub — the Native implementation lives in `src-native/floatmatrix.scala`. `all` exports this name
  * on every platform, so it has to exist on all of them.
  */
object NativeFloatMatrix
