package vecxt
import scala.annotation.targetName
import scala.scalanative.unsafe.*

import org.ekrich.blas.unsafe.blas
import org.ekrich.blas.unsafe.blasEnums

import vecxt.matrix.*

/** The matrix and matrix-vector products of `Matrix[Float]` on Native. They are available after `import vecxt.all.*`.
  *
  * Masks, comparisons, arithmetic with a number and reductions along a dimension are in [[JvmFloatMatrix]], which also
  * exists on Native despite its name. Elementwise functions are in [[FloatMatrix]]. The products call CBLAS, so a BLAS
  * library must be linked.
  */
object NativeFloatMatrix:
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
      * If `m.cols` is 0, there is nothing to add up, and the result is `m.rows` by `b.cols` zeros.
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

    /** Writes `alpha * (m @@ b) + beta * c` into `c` in place, via `cblas_sgemm`. Float counterpart of
      * `NativeDoubleMatrix.matmulInPlace!`; see there for the reasoning behind the `trans`/`order` choices, which
      * carries over unchanged aside from element type.
      *
      * `c` must already be shaped `(m.rows, b.cols)` and dense column-major, because `ldc` is hardcoded to `m.rows`
      * below. This is checked. Use `matmul`/`@@` instead if you don't already have a conforming `c` to write into; they
      * allocate one for you. `m` and `b` can have any layout, but BLAS gets a dense copy of one that has no unit
      * stride.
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
      * `beta == 0.0f`, the old values of `c` are not read, so they may be NaN. If `m` or `b` has no elements, or
      * `alpha == 0.0f`, only `beta * c` is left. A NaN in `m` or `b` then does not reach `c`.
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

      if m.numel == 0 || b.numel == 0 || alpha == 0.0f then
        // Nothing to add up, and an empty array has no element for BLAS to point at.
        // Not every BLAS skips the operands if `alpha` is zero: OpenBLAS can let a NaN in them through.
        ScaleOutput(c.raw, c.numel, beta)
      else if m.hasSimpleContiguousMemoryLayout && b.hasSimpleContiguousMemoryLayout then
        val lda = if m.isDenseColMajor then m.rows else m.cols
        val ldb = if b.isDenseColMajor then b.rows else b.cols
        val transB = if b.isDenseColMajor then blasEnums.CblasNoTrans else blasEnums.CblasTrans
        val transA = if m.isDenseColMajor then blasEnums.CblasNoTrans else blasEnums.CblasTrans

        // See NativeDoubleMatrix.matmulInPlace! for why `order` is always CblasColMajor here.
        blas.cblas_sgemm(
          blasEnums.CblasColMajor,
          transA,
          transB,
          m.rows,
          b.cols,
          m.cols,
          alpha,
          m.raw.at(0),
          lda,
          b.raw.at(0),
          ldb,
          beta,
          c.raw.at(0),
          m.rows
        )
      else if blasLeadingDimensionCheck(m) && blasLeadingDimensionCheck(b) then
        val transB = if blasIsColumnMajor(b) then blasEnums.CblasNoTrans else blasEnums.CblasTrans
        val transA = if blasIsColumnMajor(m) then blasEnums.CblasNoTrans else blasEnums.CblasTrans
        // See the fully-dense branch above: order stays CblasColMajor regardless of m/b's own orientation.
        blas.cblas_sgemm(
          blasEnums.CblasColMajor,
          transA,
          transB,
          m.rows,
          b.cols,
          m.cols,
          alpha,
          m.raw.at(m.offset),
          if blasIsColumnMajor(m) then m.colStride else m.rowStride,
          b.raw.at(b.offset),
          if blasIsColumnMajor(b) then b.colStride else b.rowStride,
          beta,
          c.raw.at(c.offset),
          m.rows
        )
      else
        // No leading dimension describes one of them, so BLAS gets a dense copy of it.
        blasAddressable(m).`matmulInPlace!`(blasAddressable(b), c, alpha, beta)
      end if
    end `matmulInPlace!`

    /** Writes `alpha * (m @@ vec) + beta * y` into `y` in place, via CBLAS `cblas_sgemv`. Native counterpart of
      * `JvmFloatMatrix.*=`; see `JvmDoubleMatrix.*=` for the reasoning behind the guards.
      *
      * Mirrors `NativeDoubleMatrix.*=` exactly: CBLAS takes an `order` argument, so a `colStride == 1` layout is
      * described directly as `CblasRowMajor` with `lda = rowStride` and a `rowStride == 1` one as `CblasColMajor` with
      * `lda = colStride`, both keeping `CblasNoTrans` and the natural `(rows, cols)`. Offsets need no fallback, because
      * `raw.at(offset)` is a pointer into the middle of the array, which is what CBLAS wants.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0f, 2.0f, 3.0f), Array(4.0f, 5.0f, 6.0f))
      * val y = Array(10.0f, 20.0f)
      * m.*=(Array(1.0f, 0.0f, 1.0f), y, 1.0f, 0.5f)
      * y // => [9.0, 20.0]
      * }}}
      *
      * Despite the name, this changes `y` and not `m`. `y` must not be the same array as `vec` or `m.raw`. With
      * `beta == 0.0f`, the old values of `y` are not read, so they may be NaN. With `alpha == 0.0f`, `m` and `vec` are
      * not read, whatever the layout, so a NaN in them does not reach `y`.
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

      if m.numel == 0 || alpha == 0.0f then
        // `m` and `vec` must not be read if `alpha` is zero, whether BLAS or the loop below would do it.
        ScaleOutput(y, m.rows, beta)
      else if m.rowStride == 1 && m.colStride >= m.rows then
        blas.cblas_sgemv(
          blasEnums.CblasColMajor,
          blasEnums.CblasNoTrans,
          m.rows,
          m.cols,
          alpha,
          m.raw.at(m.offset),
          m.colStride,
          vec.at(0),
          1,
          beta,
          y.at(0),
          1
        )
      else if m.colStride == 1 && m.rowStride >= m.cols then
        blas.cblas_sgemv(
          blasEnums.CblasRowMajor,
          blasEnums.CblasNoTrans,
          m.rows,
          m.cols,
          alpha,
          m.raw.at(m.offset),
          m.rowStride,
          vec.at(0),
          1,
          beta,
          y.at(0),
          1
        )
      else
        var i = 0
        while i < m.rows do
          var acc = 0.0f
          var j = 0
          while j < m.cols do
            acc += m.raw(m.layout.linearIndex(i, j)) * vec(j)
            j += 1
          end while
          y(i) = if beta == 0.0f then alpha * acc else alpha * acc + beta * y(i)
          i += 1
        end while
      end if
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
      * With `alpha == 0.0f` the result is all zeros, even if `m` or `vec` contains NaN.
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
end NativeFloatMatrix

/** Cross-compilation stub, empty on Native — the JS implementation lives in `src-js/floatmatrix.scala`. `all` exports
  * this name on every platform, so it has to exist on all of them.
  */
object JsFloatMatrix
