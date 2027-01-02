package vecxt

import scala.annotation.targetName

import vecxt.matrix.*

/** The matrix and matrix-vector products of `Matrix[Float]` on JS. They are available after `import vecxt.all.*`.
  *
  * Masks, comparisons, arithmetic with a number and reductions along a dimension are in [[JvmFloatMatrix]], which also
  * exists on JS despite its name. Elementwise functions are in [[FloatMatrix]].
  */
object JsFloatMatrix:
  export vecxt.FloatMatmulGuards.*

  extension (m: Matrix[Float])

    /** The matrix product of `m` and `b`, as a new matrix.
      *
      * `m * b` is the elementwise product, not this one. `@@` binds tighter than `*` and `+`, so `a + b @@ c` is
      * `a + (b @@ c)`, but it also binds tighter than `**`, so `a @@ b ** 2.0f` squares the whole product.
      *
      * {{{
      * val a = Matrix.fromRows(Array(1.0f, 2.0f, 3.0f), Array(4.0f, 5.0f, 6.0f))
      * val b = Matrix.fromRows(Array(1.0f, 0.0f), Array(0.0f, 1.0f), Array(2.0f, 0.0f))
      * a @@ b // => [[7.0, 2.0], [16.0, 5.0]]
      * a @@ a // throws MatrixDimensionMismatch
      * }}}
      *
      * @param b
      *   a matrix with `m.cols` rows
      * @throws vecxt.MatrixDimensionMismatch
      *   if `m.cols` and `b.rows` differ
      */
    @targetName("matmulFloat")
    def @@(b: Matrix[Float]): Matrix[Float] =
      m.matmul(b, 1.0f, 0.0f)

    /** The matrix product scaled by `alpha`, `alpha * (m @@ b)`, as a new matrix.
      *
      * `beta` has no useful effect here, because it multiplies a destination that starts as zeros. Pass `0.0f`. It
      * matters in `matmulInPlace!`, which adds to a matrix that you supply.
      *
      * {{{
      * val a = Matrix.fromRows(Array(1.0f, 2.0f, 3.0f), Array(4.0f, 5.0f, 6.0f))
      * val b = Matrix.fromRows(Array(1.0f), Array(0.0f), Array(1.0f))
      * a.matmul(b, 0.5f, 0.0f) // => [[2.0], [5.0]]
      * }}}
      *
      * @param b
      *   a matrix with `m.cols` rows
      * @throws vecxt.MatrixDimensionMismatch
      *   if `m.cols` and `b.rows` differ
      */
    @targetName("matmulFloatNonDefault")
    def matmul(b: Matrix[Float], alpha: Float, beta: Float): Matrix[Float] =
      dimMatCheck(m, b)
      val newArr: Array[Float] = Array.ofDim[Float](m.rows * b.cols)
      val newmat = Matrix[Float](newArr, m.rows, b.cols)
      m.`matmulInPlace!`(b, newmat, alpha, beta)
      newmat
    end matmul

    /** Writes `alpha * (m @@ b) + beta * c` into `c` in place, using the plain loops in `JsGemmF`. Float counterpart of
      * `JsDoubleMatrix.matmulInPlace!`; see there for the reasoning behind the layout choices, which carries over
      * unchanged aside from element type.
      *
      * `c` must already be shaped `(m.rows, b.cols)` and dense column-major, because `JsGemmF` assumes it. This is
      * checked. Use `matmul`/`@@` instead if you don't already have a conforming `c` to write into; they allocate one
      * for you. `m` and `b` can have any layout, but one that has no unit stride is copied first.
      *
      * {{{
      * val a = Matrix.fromRows(Array(1.0f, 2.0f), Array(3.0f, 4.0f))
      * val b = Matrix.fromRows(Array(1.0f), Array(1.0f))
      * val c = Matrix.fromRows(Array(10.0f), Array(20.0f))
      * a.`matmulInPlace!`(b, c, 2.0f, 0.5f)
      * c // => [[11.0], [24.0]]
      * }}}
      *
      * `c` must not share its array with `m` or `b`: the result is then wrong, and differs between platforms. With
      * `beta == 0.0f`, the old values of `c` are not read, so they may be NaN.
      *
      * @param c
      *   the destination, which must be `m.rows` by `b.cols` and dense column-major. A matrix from `Matrix.zeros` is.
      * @throws vecxt.MatrixDimensionMismatch
      *   if `m.cols` and `b.rows` differ, or `c` has the wrong shape
      * @throws vecxt.UnsupportedLayoutException
      *   if `c` is not dense column-major, for example because it is a transpose
      */
    @targetName("matmulFloatInPlace")
    def `matmulInPlace!`(b: Matrix[Float], c: Matrix[Float], alpha: Float, beta: Float): Unit =
      dimMatCheck(m, b)
      matmulOutputCheck(m, b, c)

      // The loops have a fast form for each layout BLAS could address; anything else is copied first.
      val x = blasAddressable(m)
      val y = blasAddressable(b)
      JsGemmF(
        m.rows,
        b.cols,
        m.cols,
        alpha,
        x.raw,
        x.offset,
        x.rowStride,
        x.colStride,
        y.raw,
        y.offset,
        y.rowStride,
        y.colStride,
        beta,
        c.raw,
        c.offset
      )
    end `matmulInPlace!`

    /** Writes `alpha * (m @@ vec) + beta * y` into `y` in place, for any layout. JS counterpart of `JvmFloatMatrix.*=`,
      * using the plain loops in `JsGemv`.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0f, 2.0f, 3.0f), Array(4.0f, 5.0f, 6.0f))
      * val y = Array(10.0f, 20.0f)
      * m.*=(Array(1.0f, 0.0f, 1.0f), y, 1.0f, 0.5f)
      * y // => [9.0, 20.0]
      * }}}
      *
      * Despite the name, this changes `y` and not `m`. `y` must not be the same array as `vec` or `m.raw`. With
      * `beta == 0.0f`, the old values of `y` are not read, so they may be NaN.
      *
      * @param vec
      *   the vector to multiply by; must have length `m.cols`
      * @param y
      *   the destination, accumulated onto per `beta`; must have length `m.rows`
      * @throws java.lang.IllegalArgumentException
      *   if either length is wrong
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

    /** The matrix-vector product, as a new array of length `m.rows`. Wrapper over [[*=]] with `beta = 0`.
      *
      * There are two arities rather than a defaulted `alpha`, because `all` permits only one overload of `*` to carry
      * defaults and the `Double` one already does.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0f, 2.0f, 3.0f), Array(4.0f, 5.0f, 6.0f))
      * m * Array(1.0f, 0.0f, 1.0f) // => [4.0, 10.0]
      * m * Array(1.0f, 1.0f) // throws IllegalArgumentException
      * }}}
      *
      * @param vec
      *   a vector of length `m.cols`
      * @throws java.lang.IllegalArgumentException
      *   if `vec.length` is not `m.cols`
      */
    @targetName("matmulFloatVector")
    def *(vec: Array[Float]): Array[Float] = m.*(vec, 1.0f)

    /** The matrix-vector product scaled by `alpha`, as a new array of length `m.rows`.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0f, 2.0f, 3.0f), Array(4.0f, 5.0f, 6.0f))
      * m.*(Array(1.0f, 0.0f, 1.0f), 0.5f) // => [2.0, 5.0]
      * }}}
      *
      * @throws java.lang.IllegalArgumentException
      *   if `vec.length` is not `m.cols`
      */
    @targetName("matmulFloatVectorScaled")
    def *(vec: Array[Float], alpha: Float): Array[Float] =
      val out = Array.ofDim[Float](m.rows)
      m.*=(vec, out, alpha, 0.0f)
      out
    end *

  end extension
end JsFloatMatrix

/** Cross-compilation stub, empty on JS — the Native implementation lives in `src-native/floatmatrix.scala`. `all`
  * exports this name on every platform, so it has to exist on all of them.
  */
object NativeFloatMatrix
