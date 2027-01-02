package vecxt

import scala.annotation.targetName

import vecxt.MatrixInstance.*
import vecxt.matrix.*
import vecxt.matrixUtil.*

/** Elementwise operations and whole-matrix reductions on `Matrix[Float]`, with the same source on every platform. They
  * are available after `import vecxt.all.*`.
  *
  * This is the `Float` counterpart of [[DoubleMatrix]]. More functions are in [[FloatMatrixElementwise]], such as
  * `abs`, `tanh`, `clamp`, `a / b`, `a += b`, comparisons of two matrices, and `max` and `variance` of the whole
  * matrix. `det` and `inv` are in [[FloatDeterminant]]. The operations with a separate implementation for each platform
  * (`@@`, `matmul`, `m * 2.0f`, `m + 2.0f`, `m - m2`, comparisons, `max(dim)` and so on) are in [[JvmFloatMatrix]],
  * [[JsFloatMatrix]] and [[NativeFloatMatrix]] instead. This file only adds what none of those three define, to avoid
  * ambiguous extension method clashes on the JVM target.
  *
  * These rules hold for all the methods:
  *   - A method that returns a matrix allocates a new dense one, and does not change its operands. The result can be
  *     column-major or row-major, depending on the operands, so read it as `m(i, j)` and not through `raw`.
  *   - A name that ends in `!`, and an operator that ends in `=`, changes `m` in place. If `m` is a view, such as `m.T`
  *     or `m(0, ::)`, that changes the matrix it came from, and nothing outside the view.
  *   - A view that repeats elements (a stride of 0 along an axis longer than 1) cannot be changed in place: that throws
  *     [[UnsupportedLayoutException]]. Take a `deepCopy` first.
  *   - Two matrices must have the same shape, or the method throws `MatrixDimensionMismatch`. Nothing is broadcast.
  *   - Elements are `Float`, so a result has about 7 significant digits.
  *
  * Caveats:
  *   - `*` is elementwise. The matrix product is `@@`.
  *   - Operators follow Scala's precedence, which is set by their first character. `**` is no stronger than `*`, so
  *     `a * b ** 2.0f` is `(a * b) ** 2.0f`, and `-a ** 2.0f` is `(-a) ** 2.0f`.
  */
object FloatMatrix:
  export vecxt.FloatMatrixGuards.*

  extension (m: Matrix[Float])

    /** The larger of each pair of elements, as a new matrix. If either is NaN, so is the result.
      *
      * For the largest element of each row or column, use `m.max(dim)`, and for the smaller of each pair, `minimum`.
      *
      * {{{
      * val a = Matrix.fromRows(Array(1.0f, 5.0f), Array(3.0f, Float.NaN))
      * val b = Matrix.fromRows(Array(4.0f, 2.0f), Array(3.0f, 0.0f))
      * a.maximum(b) // => [[4.0, 5.0], [3.0, NaN]]
      * }}}
      *
      * @throws vecxt.MatrixDimensionMismatch
      *   if the shapes differ
      */
    @targetName("floatMatrixMaximum")
    def maximum(other: Matrix[Float]): Matrix[Float] =
      sameDimMatCheck(m, other)

      // TODO: SIMD optimization
      if sameDenseElementWiseMemoryLayoutCheck(m, other) then
        val newArr = Array.ofDim[Float](m.numel)
        var i = 0
        val bound = m.numel
        while i < bound do
          newArr(i) = math.max(m.raw(i), other.raw(i))
          i += 1
        end while
        Matrix(newArr, m.layout)
      else
        val newArr = Array.ofDim[Float](m.numel)
        m.layout.foreach2D { (i, j) =>
          val idx = m.layout.linearIndex(i, j)
          val idxOther = other.layout.linearIndex(i, j)
          newArr(i + j * m.rows) = math.max(m.raw(idx), other.raw(idxOther))
        }
        Matrix[Float](newArr, m.rows, m.cols)
      end if
    end maximum

    /** Divides every element of `m` by `n`, in place.
      *
      * {{{
      * val m = Matrix.fromRows(Array(2.0f, 4.0f), Array(6.0f, 8.0f))
      * m(::, 1) /= 2.0f // a view of the second column
      * m // => [[2.0, 2.0], [6.0, 4.0]]
      * }}}
      */
    def /=(n: Float): Unit =
      inPlaceMatCheck(m)
      if m.hasSimpleContiguousMemoryLayout then vecxt.floatarrays./=(m.raw)(n)
      else
        m.layout.foreach2D { (i, j) =>
          val idx = m.layout.linearIndex(i, j)
          m.raw(idx) = m.raw(idx) / n
        }
      end if
    end /=

    /** Elementwise scalar divide, as a new matrix. Dividing by zero gives infinities and NaN, not an exception. Layout
      * policy: see `Matrix[Double]#*(n: Double)`.
      *
      * {{{
      * Matrix.fromRows(Array(2.0f, 4.0f), Array(6.0f, 8.0f)) / 2.0f // => [[1.0, 2.0], [3.0, 4.0]]
      * Matrix.fromRows(Array(1.0f, 0.0f, -1.0f)) / 0.0f // => [[Infinity, NaN, -Infinity]]
      * }}}
      */
    def /(n: Float): Matrix[Float] =
      if m.hasSimpleContiguousMemoryLayout then Matrix(vecxt.floatarrays./(m.raw)(n), m.layout)
      else
        val newArr = Array.ofDim[Float](m.numel)
        val asRowMajor = m.layout.unitStrideAxis == 1
        m.layout.foreach2D { (i, j) =>
          val srcIdx = m.layout.linearIndex(i, j)
          newArr(if asRowMajor then i * m.cols + j else i + j * m.rows) = m.raw(srcIdx) / n
        }
        if asRowMajor then Matrix[Float](newArr, m.rows, m.cols, m.cols, 1, 0)
        else Matrix[Float](newArr, m.rows, m.cols, 1, m.rows, 0)
        end if
      end if
    end /

    /** Elementwise scalar subtract, as a new matrix. Layout policy: see `Matrix[Double]#*(n: Double)`.
      *
      * {{{
      * Matrix.fromRows(Array(2.0f, 4.0f), Array(6.0f, 8.0f)) - 1.0f // => [[1.0, 3.0], [5.0, 7.0]]
      * }}}
      */
    def -(n: Float): Matrix[Float] =
      if m.hasSimpleContiguousMemoryLayout then Matrix(vecxt.floatarrays.-(m.raw)(n), m.layout)
      else
        val newArr = Array.ofDim[Float](m.numel)
        val asRowMajor = m.layout.unitStrideAxis == 1
        m.layout.foreach2D { (i, j) =>
          val srcIdx = m.layout.linearIndex(i, j)
          newArr(if asRowMajor then i * m.cols + j else i + j * m.rows) = m.raw(srcIdx) - n
        }
        if asRowMajor then Matrix[Float](newArr, m.rows, m.cols, m.cols, 1, 0)
        else Matrix[Float](newArr, m.rows, m.cols, 1, m.rows, 0)
        end if
    end -

    // TODO: +:+=
    // TODO: SIMD on JVM
    /** Elementwise sum, as a new matrix. The same as `m + m2`.
      *
      * {{{
      * val a = Matrix.fromRows(Array(1.0f, 2.0f), Array(3.0f, 4.0f))
      * a +:+ a.T // => [[2.0, 5.0], [5.0, 8.0]]
      * }}}
      *
      * @throws vecxt.MatrixDimensionMismatch
      *   if the shapes differ
      */
    @targetName("floatMatrixPlusPlus")
    def +:+(m2: Matrix[Float]): Matrix[Float] =
      sameDimMatCheck(m, m2)
      if sameDenseElementWiseMemoryLayoutCheck(m, m2) then
        val newArr = vecxt.floatarrays.+(m.raw)(m2.raw)
        Matrix(newArr, m.layout)
      else
        val newArr = Array.ofDim[Float](m.numel)
        m.layout.foreach2D { (i, j) =>
          val mIdx = m.layout.linearIndex(i, j)
          val m2Idx = m2.layout.linearIndex(i, j)
          newArr(i + j * m.rows) = m.raw(mIdx) + m2.raw(m2Idx)
        }
        Matrix[Float](newArr, m.rows, m.cols)
      end if
    end +:+

    /** Elementwise sum, as a new matrix.
      *
      * {{{
      * val a = Matrix.fromRows(Array(1.0f, 2.0f, 3.0f), Array(4.0f, 5.0f, 6.0f))
      * a + a // => [[2.0, 4.0, 6.0], [8.0, 10.0, 12.0]]
      * a + a.T // throws MatrixDimensionMismatch
      * }}}
      *
      * @throws vecxt.MatrixDimensionMismatch
      *   if the shapes differ
      */
    @targetName("floatMatrixPlusMatrix")
    def +(m2: Matrix[Float]): Matrix[Float] = m +:+ m2

    /** Elementwise (Hadamard) product, as a new matrix. This is not the matrix product, which is `a @@ b`.
      *
      * {{{
      * val a = Matrix.fromRows(Array(1.0f, 2.0f), Array(3.0f, 4.0f))
      * val b = Matrix.fromRows(Array(0.0f, 1.0f), Array(1.0f, 0.0f))
      * a * b // => [[0.0, 2.0], [3.0, 0.0]]
      * a @@ b // => [[2.0, 1.0], [4.0, 3.0]]
      * }}}
      *
      * @throws vecxt.MatrixDimensionMismatch
      *   if the shapes differ
      */
    @targetName("floatMatrixHadamardOperator")
    def *(m2: Matrix[Float]): Matrix[Float] = m.hadamard(m2)

    /** The Kronecker product. Not implemented on any platform yet: a call does not compile.
      *
      * {{{
      * // not run: does not compile
      * val a = Matrix.eye[Float](2)
      * a.kronecker(a)
      * }}}
      */
    @targetName("floatMatrixKronecker")
    inline def kronecker(other: Matrix[Float]): Matrix[Float] =
      scala.compiletime.error("kronecker is not implemented yet")

    /** Elementwise multiply, as a new matrix. The same as `m * m2`.
      *
      * Unlike `-:-`, this has no platform-specific `Matrix[Float] * Matrix[Float]` beside it. If the layouts differ,
      * the result takes the layout of a dense operand, and is column-major if neither is dense.
      *
      * {{{
      * val a = Matrix.fromRows(Array(1.0f, 2.0f), Array(3.0f, 4.0f))
      * a.hadamard(a.T) // => [[1.0, 6.0], [6.0, 16.0]]
      * }}}
      *
      * @throws vecxt.MatrixDimensionMismatch
      *   if the shapes differ
      */
    @targetName("floatMatrixHadamard")
    def hadamard(m2: Matrix[Float]): Matrix[Float] =
      sameDimMatCheck(m, m2)

      if sameDenseElementWiseMemoryLayoutCheck(m, m2) then
        // Fast path: use SIMD-optimized array multiplication
        val newArr = vecxt.floatarrays.*(m.raw)(m2.raw)
        Matrix(newArr, m.layout)
      else
        // Different memory layouts: materialize one matrix to match the other's layout - see
        // `DoubleMatrix#hadamard` for the reasoning behind each branch below.
        if m.hasSimpleContiguousMemoryLayout && m.isDenseColMajor then
          val m2Dense = m2.deepCopy(asRowMajor = false)
          vecxt.floatarrays.*=(m2Dense.raw)(m.raw)
          m2Dense
        else if m.hasSimpleContiguousMemoryLayout && m.isDenseRowMajor then
          val m2Dense = m2.deepCopy(asRowMajor = true)
          vecxt.floatarrays.*=(m2Dense.raw)(m.raw)
          m2Dense
        else if m2.hasSimpleContiguousMemoryLayout && m2.isDenseColMajor then
          val mDense = m.deepCopy(asRowMajor = false)
          vecxt.floatarrays.*=(mDense.raw)(m2.raw)
          mDense
        else if m2.hasSimpleContiguousMemoryLayout && m2.isDenseRowMajor then
          val mDense = m.deepCopy(asRowMajor = true)
          vecxt.floatarrays.*=(mDense.raw)(m2.raw)
          mDense
        else
          val mDense = m.deepCopy(asRowMajor = false)
          val m2Dense = m2.deepCopy(asRowMajor = false)
          val newArr = vecxt.floatarrays.*(mDense.raw)(m2Dense.raw)
          Matrix[Float](newArr, m.rows, m.cols)
        end if
      end if
    end hadamard

    /** Elementwise quotient, as a new matrix. The same as `a / b`. This does not solve linear equations.
      *
      * {{{
      * val a = Matrix.fromRows(Array(2.0f, 9.0f), Array(8.0f, 1.0f))
      * val b = Matrix.fromRows(Array(1.0f, 3.0f), Array(4.0f, 0.0f))
      * a /:/ b // => [[2.0, 3.0], [2.0, Infinity]]
      * }}}
      *
      * @throws vecxt.MatrixDimensionMismatch
      *   if the shapes differ
      */
    @targetName("floatMatrixDivDiv")
    def /:/(m2: Matrix[Float]): Matrix[Float] =
      sameDimMatCheck(m, m2)
      if sameDenseElementWiseMemoryLayoutCheck(m, m2) then
        val newArr = vecxt.floatarrays./(m.raw)(m2.raw)
        Matrix(newArr, m.layout)
      else
        val newArr = Array.ofDim[Float](m.numel)
        m.layout.foreach2D { (i, j) =>
          val mIdx = m.layout.linearIndex(i, j)
          val m2Idx = m2.layout.linearIndex(i, j)
          newArr(i + j * m.rows) = m.raw(mIdx) / m2.raw(m2Idx)
        }
        Matrix[Float](newArr, m.rows, m.cols)
      end if
    end /:/

    /** Elementwise matrix subtract, as a new matrix. It gives the same values as `m - m2`.
      *
      * It is not a delegate to `Matrix[Float]#-`, which is implemented in `JvmFloatMatrix` and is not visible from this
      * cross-platform file. If the layouts of the operands differ, this result is column-major and that one is
      * row-major.
      *
      * {{{
      * val a = Matrix.fromRows(Array(1.0f, 2.0f), Array(3.0f, 4.0f))
      * a -:- a.T // => [[0.0, -1.0], [1.0, 0.0]]
      * }}}
      *
      * @throws vecxt.MatrixDimensionMismatch
      *   if the shapes differ
      */
    @targetName("floatMatrixMinusMinus")
    def -:-(m2: Matrix[Float]): Matrix[Float] =
      sameDimMatCheck(m, m2)
      if sameDenseElementWiseMemoryLayoutCheck(m, m2) then
        val newArr = vecxt.floatarrays.-(m.raw)(m2.raw)
        Matrix(newArr, m.layout)
      else
        val newArr = Array.ofDim[Float](m.numel)
        m.layout.foreach2D { (i, j) =>
          val mIdx = m.layout.linearIndex(i, j)
          val m2Idx = m2.layout.linearIndex(i, j)
          newArr(i + j * m.rows) = m.raw(mIdx) - m2.raw(m2Idx)
        }
        Matrix[Float](newArr, m.rows, m.cols)
      end if
    end -:-

    /** A new matrix with the sign of every element changed.
      *
      * {{{
      * val a = Matrix.fromRows(Array(1.0f, -2.0f), Array(3.0f, 4.0f))
      * -a // => [[-1.0, 2.0], [-3.0, -4.0]]
      * -a ** 2.0f // => [[1.0, 4.0], [9.0, 16.0]]
      * -(a ** 2.0f) // => [[-1.0, -4.0], [-9.0, -16.0]]
      * }}}
      */
    @targetName("floatMatrixUnaryMinus")
    def unary_- : Matrix[Float] =
      if m.hasSimpleContiguousMemoryLayout then Matrix[Float](vecxt.floatarrays.unary_-(m.raw), m.layout)
      else
        val newArr = Array.ofDim[Float](m.numel)
        m.layout.foreach2D { (i, j) =>
          val srcIdx = m.layout.linearIndex(i, j)
          newArr(i + j * m.rows) = -m.raw(srcIdx)
        }
        Matrix[Float](newArr, m.rows, m.cols)

    /** Replaces every element `x` with `e` to the power `x`, in place.
      *
      * {{{
      * val m = Matrix.fromRows(Array(0.0f, Float.NegativeInfinity))
      * m.`exp!`
      * m // => [[1.0, 0.0]]
      * }}}
      */
    @targetName("floatMatrixExpInPlace")
    def `exp!`: Unit =
      inPlaceMatCheck(m)
      if m.hasSimpleContiguousMemoryLayout then vecxt.floatarrays.`exp!`(m.raw)
      else
        m.layout.foreach2D { (i, j) =>
          val idx = m.layout.linearIndex(i, j)
          m.raw(idx) = Math.exp(m.raw(idx)).toFloat
        }
      end if
    end `exp!`

    /** Replaces every element with its natural logarithm, in place. See [[log]] for zero and negative elements.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0f, 0.0f))
      * m.`log!`
      * m // => [[0.0, -Infinity]]
      * }}}
      */
    @targetName("floatMatrixLogInPlace")
    def `log!`: Unit =
      inPlaceMatCheck(m)
      if m.hasSimpleContiguousMemoryLayout then vecxt.floatarrays.`log!`(m.raw)
      else
        m.layout.foreach2D { (i, j) =>
          val idx = m.layout.linearIndex(i, j)
          m.raw(idx) = Math.log(m.raw(idx)).toFloat
        }
      end if
    end `log!`

    /** `e` to the power of each element, as a new matrix. This is not the matrix exponential. It overflows to infinity
      * above about 88.7.
      *
      * {{{
      * Matrix.fromRows(Array(0.0f, Float.NegativeInfinity)).exp // => [[1.0, 0.0]]
      * }}}
      */
    @targetName("floatMatrixExp")
    def exp: Matrix[Float] =
      if m.hasSimpleContiguousMemoryLayout then Matrix[Float](vecxt.all.exp(m.raw), m.layout)
      else
        val newArr = Array.ofDim[Float](m.numel)
        m.layout.foreach2D { (i, j) =>
          val srcIdx = m.layout.linearIndex(i, j)
          newArr(i + j * m.rows) = Math.exp(m.raw(srcIdx)).toFloat
        }
        Matrix[Float](newArr, m.rows, m.cols)

    /** The natural logarithm of each element, as a new matrix. Zero gives negative infinity, and a negative number NaN.
      *
      * {{{
      * Matrix.fromRows(Array(1.0f, 0.0f, -1.0f)).log // => [[0.0, -Infinity, NaN]]
      * }}}
      */
    @targetName("floatMatrixLog")
    def log: Matrix[Float] =
      if m.hasSimpleContiguousMemoryLayout then Matrix[Float](vecxt.all.log(m.raw), m.layout)
      else
        val newArr = Array.ofDim[Float](m.numel)
        m.layout.foreach2D { (i, j) =>
          val srcIdx = m.layout.linearIndex(i, j)
          newArr(i + j * m.rows) = Math.log(m.raw(srcIdx)).toFloat
        }
        Matrix[Float](newArr, m.rows, m.cols)

    /** Replaces every element with its square root, in place. A negative element becomes NaN.
      *
      * {{{
      * val m = Matrix.fromRows(Array(4.0f, 9.0f), Array(16.0f, -1.0f))
      * m.`sqrt!`
      * m // => [[2.0, 3.0], [4.0, NaN]]
      * }}}
      */
    @targetName("floatMatrixSqrtInPlace")
    def `sqrt!`: Unit =
      inPlaceMatCheck(m)
      if m.hasSimpleContiguousMemoryLayout then vecxt.floatarrays.`sqrt!`(m.raw)
      else
        m.layout.foreach2D { (i, j) =>
          val idx = m.layout.linearIndex(i, j)
          m.raw(idx) = Math.sqrt(m.raw(idx).toDouble).toFloat
        }
      end if
    end `sqrt!`

    /** The square root of each element, as a new matrix. A negative element gives NaN. This is not the matrix square
      * root.
      *
      * {{{
      * Matrix.fromRows(Array(4.0f, 9.0f), Array(16.0f, -1.0f)).sqrt // => [[2.0, 3.0], [4.0, NaN]]
      * }}}
      */
    @targetName("floatMatrixSqrt")
    def sqrt: Matrix[Float] =
      if m.hasSimpleContiguousMemoryLayout then Matrix[Float](vecxt.all.sqrt(m.raw), m.layout)
      else
        val newArr = Array.ofDim[Float](m.numel)
        m.layout.foreach2D { (i, j) =>
          val srcIdx = m.layout.linearIndex(i, j)
          newArr(i + j * m.rows) = Math.sqrt(m.raw(srcIdx).toDouble).toFloat
        }
        Matrix[Float](newArr, m.rows, m.cols)

    /** The sine of each element, in radians, as a new matrix.
      *
      * {{{
      * val m = Matrix.fromRows(Array(0.0f, (math.Pi / 2).toFloat))
      * m.sin // => [[0.0, 1.0]]
      * }}}
      */
    @targetName("floatMatrixSin")
    def sin: Matrix[Float] =
      if m.hasSimpleContiguousMemoryLayout then Matrix[Float](vecxt.all.sin(m.raw), m.layout)
      else
        val newArr = Array.ofDim[Float](m.numel)
        m.layout.foreach2D { (i, j) =>
          val srcIdx = m.layout.linearIndex(i, j)
          newArr(i + j * m.rows) = Math.sin(m.raw(srcIdx).toDouble).toFloat
        }
        Matrix[Float](newArr, m.rows, m.cols)

    /** Replaces every element with its sine, in place. The elements are in radians.
      *
      * {{{
      * val m = Matrix.fromRows(Array(0.0f, (math.Pi / 2).toFloat))
      * m.`sin!`
      * m // => [[0.0, 1.0]]
      * }}}
      */
    @targetName("floatMatrixSinInPlace")
    def `sin!`: Unit =
      inPlaceMatCheck(m)
      if m.hasSimpleContiguousMemoryLayout then vecxt.floatarrays.`sin!`(m.raw)
      else
        m.layout.foreach2D { (i, j) =>
          val idx = m.layout.linearIndex(i, j)
          m.raw(idx) = Math.sin(m.raw(idx).toDouble).toFloat
        }
      end if
    end `sin!`

    /** The cosine of each element, in radians, as a new matrix.
      *
      * {{{
      * val m = Matrix.fromRows(Array(0.0f, math.Pi.toFloat))
      * m.cos // => [[1.0, -1.0]]
      * }}}
      */
    @targetName("floatMatrixCos")
    def cos: Matrix[Float] =
      if m.hasSimpleContiguousMemoryLayout then Matrix[Float](vecxt.all.cos(m.raw), m.layout)
      else
        val newArr = Array.ofDim[Float](m.numel)
        m.layout.foreach2D { (i, j) =>
          val srcIdx = m.layout.linearIndex(i, j)
          newArr(i + j * m.rows) = Math.cos(m.raw(srcIdx).toDouble).toFloat
        }
        Matrix[Float](newArr, m.rows, m.cols)

    /** Replaces every element with its cosine, in place. The elements are in radians.
      *
      * {{{
      * val m = Matrix.fromRows(Array(0.0f, math.Pi.toFloat))
      * m.`cos!`
      * m // => [[1.0, -1.0]]
      * }}}
      */
    @targetName("floatMatrixCosInPlace")
    def `cos!`: Unit =
      inPlaceMatCheck(m)
      if m.hasSimpleContiguousMemoryLayout then vecxt.floatarrays.`cos!`(m.raw)
      else
        m.layout.foreach2D { (i, j) =>
          val idx = m.layout.linearIndex(i, j)
          m.raw(idx) = Math.cos(m.raw(idx).toDouble).toFloat
        }
      end if
    end `cos!`

    /** The tangent of each element, in radians, as a new matrix.
      *
      * {{{
      * val m = Matrix.fromRows(Array(0.0f, (math.Pi / 4).toFloat))
      * m.tan // => [[0.0, 1.0]]
      * }}}
      */
    @targetName("floatMatrixTan")
    def tan: Matrix[Float] =
      if m.hasSimpleContiguousMemoryLayout then Matrix[Float](vecxt.all.tan(m.raw), m.layout)
      else
        val newArr = Array.ofDim[Float](m.numel)
        m.layout.foreach2D { (i, j) =>
          val srcIdx = m.layout.linearIndex(i, j)
          newArr(i + j * m.rows) = Math.tan(m.raw(srcIdx).toDouble).toFloat
        }
        Matrix[Float](newArr, m.rows, m.cols)

    /** Replaces every element with its tangent, in place. The elements are in radians.
      *
      * {{{
      * val m = Matrix.fromRows(Array(0.0f, (math.Pi / 4).toFloat))
      * m.`tan!`
      * m // => [[0.0, 1.0]]
      * }}}
      */
    @targetName("floatMatrixTanInPlace")
    def `tan!`: Unit =
      inPlaceMatCheck(m)
      if m.hasSimpleContiguousMemoryLayout then vecxt.floatarrays.`tan!`(m.raw)
      else
        m.layout.foreach2D { (i, j) =>
          val idx = m.layout.linearIndex(i, j)
          m.raw(idx) = Math.tan(m.raw(idx).toDouble).toFloat
        }
      end if
    end `tan!`

    /** The arithmetic mean of all the elements. NaN for a matrix without elements. The note on rounding in [[sumSIMD]]
      * applies.
      *
      * For the mean of each row or column, use `m.mean(dim)`.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0f, 2.0f, 3.0f), Array(4.0f, 5.0f, 6.0f))
      * m.mean // => 3.5
      * m.mean(Dimension.Cols) // => [[2.5, 3.5, 4.5]]
      * }}}
      */
    def mean: Float =
      if m.hasSimpleContiguousMemoryLayout then m.sumSIMD / (m.rows * m.cols)
      else
        var acc = 0.0 // a `Float` stops growing at 2^24 when the elements are about 1
        m.layout.foreach2D { (i, j) =>
          val idx = m.layout.linearIndex(i, j)
          acc += m.raw(idx)
        }
        (acc / (m.rows * m.cols)).toFloat
      end if
    end mean

    /** Each element to the power `power`, as a new matrix. This is not the matrix power `m @@ m`.
      *
      * A negative element with a `power` that is not an integer gives NaN, and a `power` of zero gives 1 for every
      * element, NaN included. `**` has the same precedence as `*`, so it needs parentheses in `a * (b ** 2.0f)`.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0f, 2.0f), Array(3.0f, 4.0f))
      * m ** 2.0f // => [[1.0, 4.0], [9.0, 16.0]]
      * m * m ** 2.0f // => [[1.0, 16.0], [81.0, 256.0]]
      * m * (m ** 2.0f) // => [[1.0, 8.0], [27.0, 64.0]]
      * }}}
      */
    def **(power: Float): Matrix[Float] =
      if m.hasSimpleContiguousMemoryLayout then Matrix[Float](vecxt.floatarrays.**(m.raw)(power), m.layout)
      else
        val out = m.deepCopy(asRowMajor = false)
        vecxt.floatarrays.`**!`(out.raw)(power)
        out
      end if
    end **

    /** The sum of the elements on the main diagonal of a square matrix.
      *
      * {{{
      * Matrix.fromRows(Array(1.0f, 2.0f), Array(3.0f, 4.0f)).trace // => 5.0
      * Matrix.fromRows(Array(1.0f, 2.0f)).trace // throws IllegalArgumentException
      * }}}
      *
      * @throws java.lang.IllegalArgumentException
      *   if `m` is not square
      */
    def trace: Float =
      if m.shape(0) != m.shape(1) then throw new IllegalArgumentException("Matrix must be square")
      end if
      vecxt.floatarrays.sum(m.diag) // not `m.diag.sum`: shadowed here, so it boxes via `Numeric`
    end trace

    /** The sum of all the elements. Use `m.sum(Dimension.Rows)` or `m.sum(Dimension.Cols)` to add up each row or
      * column.
      *
      * {{{
      * Matrix.fromRows(Array(1.0f, 2.0f), Array(3.0f, 4.0f)).sum // => 10.0
      * }}}
      */
    def sum: Float = sumSIMD

    /** The sum of all the elements. The same as [[sum]]. Zero for a matrix without elements.
      *
      * The elements are added up in `Double`, and the sum is rounded to `Float` at the end. The exception is a dense
      * matrix on the JVM, which is added up in `Float` with SIMD, so the sum of many elements is less exact there.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0f, 2.0f, 3.0f), Array(4.0f, 5.0f, 6.0f))
      * m.sumSIMD // => 21.0
      * m(::, 1).sumSIMD // => 7.0
      * }}}
      */
    def sumSIMD: Float =
      if m.hasSimpleContiguousMemoryLayout then vecxt.floatarrays.sum(m.raw)
      else
        var acc = 0.0 // a `Float` stops growing at 2^24 when the elements are about 1
        m.layout.foreach2D { (i, j) =>
          val idx = m.layout.linearIndex(i, j)
          acc += m.raw(idx)
        }
        acc.toFloat
      end if
    end sumSIMD

    /** The Frobenius norm, which is the square root of the sum of the squares of all the elements.
      *
      * Caveat: for a dense matrix on the JVM, the squares are added up as `Float`. The result is then infinity if an
      * element is above about `1.8e19` in size, and zero if all of them are below about `1e-23`, although the norm
      * itself fits in a `Float`. There, `m.toNDArray.norm` gives the norm. Views, and every matrix on JS and Native, do
      * not have this problem.
      *
      * {{{
      * Matrix.fromRows(Array(1.0f, 1.0f), Array(1.0f, 1.0f)).norm // => 2.0
      * Matrix.fromRows(Array(3.0f, 0.0f), Array(0.0f, 4.0f)).norm // => 5.0
      * }}}
      */
    def norm: Float =
      if m.hasSimpleContiguousMemoryLayout then vecxt.all.norm(m.raw)
      else
        var acc = 0.0 // a `Float` stops growing at 2^24 when the elements are about 1
        m.layout.foreach2D { (i, j) =>
          val idx = m.layout.linearIndex(i, j)
          val x = m.raw(idx).toDouble
          acc += x * x
        }
        Math.sqrt(acc).toFloat
      end if
    end norm

    // Note: det and inv are in vecxt.FloatDeterminant

  end extension
end FloatMatrix
