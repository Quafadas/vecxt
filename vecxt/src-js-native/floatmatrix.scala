package vecxt

import scala.annotation.targetName

import vecxt.all.*
import vecxt.dimensionExtender.DimensionExtender.*
import vecxt.matrix.Matrix

/** Operations on `Matrix[Float]` for JS and Native: masks, comparisons, arithmetic with a number, and reductions along
  * a dimension. They are available after `import vecxt.all.*`.
  *
  * The name says JVM because [[vecxt.all]] exports the same object names on every platform. Here the methods are plain
  * loops, or call `vecxt.floatarrays`. The matrix product is in `JsFloatMatrix` and `NativeFloatMatrix`, and the
  * elementwise functions are in [[FloatMatrix]] and [[FloatMatrixElementwise]]. The notes of the first on results,
  * views and empty matrices apply here too.
  */
object JvmFloatMatrix:
  export vecxt.FloatMatrixPlatformGuards.*

  extension (m: Matrix[Float])
    /** `Boolean`-masked elementwise multiply: a new matrix that keeps `m(i, j)` where `bmat(i, j)` is `true` and has
      * zero elsewhere. NaN and infinite elements where the mask is false also become zero.
      *
      * It is the counterpart of the JVM version, minus the SIMD fast path in `*:*=` below (no `jdk.incubator.vector` on
      * JS/Native) — both branches here are plain `foreach2D`/array loops instead.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0f, 2.0f, 3.0f), Array(4.0f, 5.0f, Float.NaN))
      * m *:* (m >= 3.0f) // => [[0.0, 0.0, 3.0], [4.0, 5.0, 0.0]]
      * }}}
      *
      * @throws vecxt.MatrixDimensionMismatch
      *   if the shapes differ
      */
    @targetName("matmulFloatElementWise")
    def *:*(bmat: Matrix[Boolean]): Matrix[Float] =
      sameDimMatCheck(m, bmat)
      if sameDenseElementWiseMemoryLayoutCheck(m, bmat) then
        val copy = m.deepCopy(asRowMajor = m.isDenseRowMajor)
        copy *:*= bmat
        copy
      else
        val newArr = Array.ofDim[Float](m.numel)
        m.layout.foreach2D { (i, j) =>
          val mIdx = m.layout.linearIndex(i, j)
          val bIdx = bmat.layout.linearIndex(i, j)
          newArr(i + j * m.rows) = if bmat.raw(bIdx) then m.raw(mIdx) else 0.0f
        }
        Matrix[Float](newArr, m.rows, m.cols)
      end if
    end *:*

    /** Sets the elements of `m` to zero where `bmat` is false, in place.
      *
      * It writes `0.0f` instead of multiplying, so it also clears NaN and infinite elements.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0f, 2.0f), Array(3.0f, 4.0f))
      * m *:*= (m > 1.0f)
      * m // => [[0.0, 2.0], [3.0, 4.0]]
      * }}}
      *
      * @throws vecxt.MatrixDimensionMismatch
      *   if the shapes differ
      */
    @targetName("matmulFloatElementWiseInPlace")
    def *:*=(bmat: Matrix[Boolean]): Unit =
      inPlaceMatCheck(m)
      sameDimMatCheck(m, bmat)
      if sameDenseElementWiseMemoryLayoutCheck(m, bmat) then
        var i = 0
        while i < m.raw.length do
          if !bmat.raw(i) then m.raw.update(i, 0.0f)
          end if
          i += 1
        end while
      else
        m.layout.foreach2D { (i, j) =>
          val mIdx = m.layout.linearIndex(i, j)
          val bIdx = bmat.layout.linearIndex(i, j)
          if !bmat.raw(bIdx) then m.raw(mIdx) = 0.0f
          end if
        }
      end if
    end *:*=

    /** A Boolean matrix that is true where an element is greater than or equal to `d`. Comparing NaN always gives
      * false.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0f, 2.0f), Array(3.0f, Float.NaN))
      * m >= 2.0f // => [[false, true], [true, false]]
      * }}}
      */
    def >=(d: Float): Matrix[Boolean] =
      if m.hasSimpleContiguousMemoryLayout then Matrix[Boolean](vecxt.floatarrays.>=(m.raw)(d), m.layout)
      else
        val newArr = Array.ofDim[Boolean](m.numel)
        m.layout.foreach2D { (i, j) =>
          val srcIdx = m.layout.linearIndex(i, j)
          newArr(i + j * m.rows) = m.raw(srcIdx) >= d
        }
        Matrix[Boolean](newArr, m.rows, m.cols)

    /** A Boolean matrix that is true where an element is greater than `d`. Comparing NaN always gives false.
      *
      * The result can be used as a mask in `*:*`. There it needs parentheses, because `*:*` binds tighter than `>`.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0f, 2.0f), Array(3.0f, Float.NaN))
      * m > 2.0f // => [[false, false], [true, false]]
      * m *:* (m > 2.0f) // => [[0.0, 0.0], [3.0, 0.0]]
      * }}}
      */
    @targetName("floatmatrixGT")
    def >(d: Float): Matrix[Boolean] =
      if m.hasSimpleContiguousMemoryLayout then Matrix[Boolean](vecxt.floatarrays.>(m.raw)(d), m.layout)
      else
        val newArr = Array.ofDim[Boolean](m.numel)
        m.layout.foreach2D { (i, j) =>
          val srcIdx = m.layout.linearIndex(i, j)
          newArr(i + j * m.rows) = m.raw(srcIdx) > d
        }
        Matrix[Boolean](newArr, m.rows, m.cols)

    /** A Boolean matrix that is true where an element is less than or equal to `d`. Comparing NaN always gives false,
      * so this is not the opposite of `>`.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0f, 2.0f), Array(3.0f, Float.NaN))
      * m <= 2.0f // => [[true, true], [false, false]]
      * }}}
      */
    @targetName("floatmatrixLE")
    def <=(d: Float): Matrix[Boolean] =
      if m.hasSimpleContiguousMemoryLayout then Matrix[Boolean](vecxt.floatarrays.<=(m.raw)(d), m.layout)
      else
        val newArr = Array.ofDim[Boolean](m.numel)
        m.layout.foreach2D { (i, j) =>
          val srcIdx = m.layout.linearIndex(i, j)
          newArr(i + j * m.rows) = m.raw(srcIdx) <= d
        }
        Matrix[Boolean](newArr, m.rows, m.cols)

    /** A Boolean matrix that is true where an element is less than `d`. Comparing NaN always gives false, so this is
      * not the opposite of `>=`.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0f, 2.0f), Array(3.0f, Float.NaN))
      * m < 2.0f // => [[true, false], [false, false]]
      * }}}
      */
    @targetName("floatmatrixLT")
    def <(d: Float): Matrix[Boolean] =
      if m.hasSimpleContiguousMemoryLayout then Matrix[Boolean](vecxt.floatarrays.<(m.raw)(d), m.layout)
      else
        val newArr = Array.ofDim[Boolean](m.numel)
        m.layout.foreach2D { (i, j) =>
          val srcIdx = m.layout.linearIndex(i, j)
          newArr(i + j * m.rows) = m.raw(srcIdx) < d
        }
        Matrix[Boolean](newArr, m.rows, m.cols)

    /** Adds `arr(j)` to every element of column `j`, in place, so `arr` is treated as a row that is added to each row.
      *
      * It walks down each column if `rowStride == 1`, across each row if `colStride == 1`, and uses `foreach2D`
      * otherwise. No SIMD stride tricks here (unlike the JVM version) — plain loops throughout, since there's no Vector
      * API on JS/Native.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0f, 2.0f, 3.0f), Array(4.0f, 5.0f, 6.0f))
      * m += Array(10.0f, 20.0f, 30.0f)
      * m // => [[11.0, 22.0, 33.0], [14.0, 25.0, 36.0]]
      * m += Array(1.0f, 2.0f) // throws AssertionError
      * }}}
      *
      * @param arr
      *   one value for each column. To add one value for each row instead, update the transpose, which shares storage:
      *   `m.T += values`.
      * @throws java.lang.AssertionError
      *   if `arr.length` is not `m.cols`
      */
    @targetName("floatmatrixAddVectorInPlace")
    def +=(arr: Array[Float]): Unit =
      inPlaceMatCheck(m)
      assert(arr.length == m.cols, s"Array length ${arr.length} != expected ${m.cols}")
      if m.rowStride == 1 then
        var i = 0
        while i < m.cols do
          var j = 0
          val offsetI = m.offset + i * m.colStride
          while j < m.rows do
            val idx = offsetI + j
            m.raw(idx) = m.raw(idx) + arr(i)
            j += 1
          end while
          i += 1
        end while
      else if m.colStride == 1 then
        var j = 0
        while j < m.rows do
          var i = 0
          val offsetJ = m.offset + j * m.rowStride
          while i < m.cols do
            val idx = offsetJ + i
            m.raw(idx) = m.raw(idx) + arr(i)
            i += 1
          end while
          j += 1
        end while
      else
        m.layout.foreach2D { (i, j) =>
          m(i, j) = m(i, j) + arr(j)
        }
      end if
    end +=

    /** Elementwise `m - mat1`, as a new matrix.
      *
      * The dense fast path delegates to `vecxt.floatarrays.-`, which is cross-platform. If the layouts differ, the
      * result is dense row-major, matching the JVM version's layout policy.
      *
      * {{{
      * val a = Matrix.fromRows(Array(5.0f, 6.0f), Array(7.0f, 8.0f))
      * val b = Matrix.fromRows(Array(1.0f, 2.0f), Array(3.0f, 5.0f))
      * a - b // => [[4.0, 4.0], [4.0, 3.0]]
      * }}}
      *
      * @throws vecxt.MatrixDimensionMismatch
      *   if the shapes differ
      */
    @targetName("floatmatrixSubVector")
    def -(mat1: Matrix[Float]): Matrix[Float] =
      sameDimMatCheck(m, mat1)
      if sameDenseElementWiseMemoryLayoutCheck(m, mat1) then
        val newArr = vecxt.floatarrays.-(m.raw)(mat1.raw)
        Matrix(newArr, m.layout)
      else
        val newArr = Array.ofDim[Float](m.numel)
        val newMat = Matrix[Float](newArr, m.rows, m.cols, m.cols, 1, 0)
        m.layout.foreach2D { (i, j) =>
          newMat(i, j) = m(i, j) - mat1(i, j)
        }
        newMat
      end if
    end -

    /** Subtracts `arr(j)` from every element of column `j`, in place, with the same broadcasting behavior as [[+=]].
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0f, 2.0f, 3.0f), Array(3.0f, 4.0f, 5.0f))
      * m -= m.mean(Dimension.Cols).raw // subtract the mean of each column
      * m // => [[-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]]
      * }}}
      *
      * @param arr
      *   one value for each column
      * @throws java.lang.AssertionError
      *   if `arr.length` is not `m.cols`
      */
    @targetName("floatmatrixSubVectorInPlace")
    def -=(arr: Array[Float]): Unit =
      inPlaceMatCheck(m)
      assert(arr.length == m.cols, s"Array length ${arr.length} != expected ${m.cols}")
      if m.rowStride == 1 then
        var i = 0
        while i < m.cols do
          var j = 0
          val offsetI = m.offset + i * m.colStride
          while j < m.rows do
            val idx = offsetI + j
            m.raw(idx) = m.raw(idx) - arr(i)
            j += 1
          end while
          i += 1
        end while
      else if m.colStride == 1 then
        var j = 0
        while j < m.rows do
          var i = 0
          val offsetJ = m.offset + j * m.rowStride
          while i < m.cols do
            val idx = offsetJ + i
            m.raw(idx) = m.raw(idx) - arr(i)
            i += 1
          end while
          j += 1
        end while
      else
        m.layout.foreach2D { (i, j) =>
          m(i, j) = m(i, j) - arr(j)
        }
      end if
    end -=

    /** Adds `n` to every element of `m`, in place. Elements of the backing array outside a view are not changed.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0f, 2.0f), Array(3.0f, 4.0f))
      * m += 1.0f
      * m // => [[2.0, 3.0], [4.0, 5.0]]
      * m(0, ::) += 10.0f // a view, so m changes
      * m // => [[12.0, 13.0], [4.0, 5.0]]
      * }}}
      *
      * The JVM has a SIMD path for a layout that is not contiguous. There's no Vector API here, so that case is plain
      * `foreach2D`.
      *
      * @throws vecxt.UnsupportedLayoutException
      *   if several elements of `m` are the same storage (a broadcast, with a stride of zero). Use `m + n`, or
      *   `deepCopy` first.
      */
    @targetName("floatmatrixAddScalarInPlace")
    def +=(n: Float): Unit =
      inPlaceMatCheck(m)
      if m.hasSimpleContiguousMemoryLayout then vecxt.floatarrays.+=(m.raw)(n)
      else
        m.layout.foreach2D { (i, j) =>
          val idx = m.layout.linearIndex(i, j)
          m.raw(idx) = m.raw(idx) + n
        }
      end if
    end +=

    /** Subtracts `n` from every element of `m`, in place. Like `+=`, it rejects a broadcast matrix.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0f, 2.0f), Array(3.0f, 4.0f))
      * m -= 1.0f
      * m // => [[0.0, 1.0], [2.0, 3.0]]
      * }}}
      */
    @targetName("floatmatrixSubScalarInPlace")
    def -=(n: Float): Unit =
      inPlaceMatCheck(m)
      if m.hasSimpleContiguousMemoryLayout then vecxt.floatarrays.-=(m.raw)(n)
      else
        m.layout.foreach2D { (i, j) =>
          val idx = m.layout.linearIndex(i, j)
          m.raw(idx) = m.raw(idx) - n
        }
      end if
    end -=

    /** Multiplies every element of `m` by `d`, in place.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0f, 2.0f), Array(3.0f, 4.0f))
      * m *= 2.0f
      * m // => [[2.0, 4.0], [6.0, 8.0]]
      * }}}
      */
    def *=(d: Float): Unit =
      inPlaceMatCheck(m)
      if m.hasSimpleContiguousMemoryLayout then floatarrays.*=(m.raw)(d)
      else
        m.layout.foreach2D { (i, j) =>
          val idx = m.layout.linearIndex(i, j)
          m.raw(idx) = m.raw(idx) * d
        }
      end if
    end *=

    /** A new matrix with every element multiplied by `d`. The result is always dense column-major.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0f, 2.0f), Array(3.0f, 4.0f))
      * m * 0.5f // => [[0.5, 1.0], [1.5, 2.0]]
      * }}}
      */
    def *(d: Float): Matrix[Float] =
      val out = m.deepCopy
      out.*=(d)
      out
    end *

    /** A new matrix with `d` added to every element. The result is always dense column-major.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0f, 2.0f), Array(3.0f, 4.0f))
      * m + 0.5f // => [[1.5, 2.5], [3.5, 4.5]]
      * }}}
      */
    def +(d: Float): Matrix[Float] =
      val out = m.deepCopy
      out.+=(d)
      out
    end +

    /** Reduces each column (`dim` 0) or each row (`dim` 1) to one value with `op`, for [[max]], [[min]], [[sum]] and
      * [[product]].
      *
      * Both loops below read through the offset and strides, so they are valid for any layout, dense or strided,
      * row-major or column-major, and need no `hasSimpleContiguousMemoryLayout` guard. They combine elements in
      * different orders, which is correct because `op` is commutative and associative, apart from rounding in `+` and
      * `*`.
      *
      * @param initial
      *   the identity of `op`, which is also the result for a row or column without elements
      * @throws vecxt.InvalidDimensionException
      *   if `dim` is not 0 or 1
      */
    private inline def reduceAlongDimension(
        dim: DimensionExtender,
        inline op: (Float, Float) => Float,
        inline initial: Float
    ): Matrix[Float] =
      val whichDim = dim.asInt
      val newShape = m.shape match
        case (r, c) if whichDim == 1 => (r, 1)
        case (r, c) if whichDim == 0 => (1, c)
        case _                       => throw InvalidDimensionException(whichDim)

      val newArr = new Array[Float](newShape._1 * newShape._2)

      java.util.Arrays.fill(newArr, initial)
      val l = m.layout
      // Each output slot reduces along one axis. When that axis is the one `foreach2D` walks innermost, every element
      // would read-modify-write the same `newArr` slot: one dependency chain, carried through memory. Reduce each slot
      // locally instead, stepping along the reduced axis by its stride, with four independent accumulators. In the
      // other direction consecutive elements already update different slots, so `foreach2D` is kept.
      val chained = if whichDim == 1 then l.unitStrideAxis == 1 else l.unitStrideAxis != 1
      if chained then
        val raw = m.raw
        val nRed: Int = if whichDim == 1 then l.cols else l.rows
        val outStride = if whichDim == 1 then l.rowStride else l.colStride
        val s = if whichDim == 1 then l.colStride else l.rowStride
        val bound4 = nRed - (nRed % 4)
        var k = 0
        while k < newArr.length do
          var p = l.offset + k * outStride
          var a0 = initial
          var a1 = initial
          var a2 = initial
          var a3 = initial
          var t = 0
          while t < bound4 do
            a0 = op(a0, raw(p))
            a1 = op(a1, raw(p + s))
            a2 = op(a2, raw(p + 2 * s))
            a3 = op(a3, raw(p + 3 * s))
            p += 4 * s
            t += 4
          end while
          var r = op(op(a0, a1), op(a2, a3))
          while t < nRed do
            r = op(r, raw(p))
            p += s
            t += 1
          end while
          newArr(k) = r
          k += 1
        end while
      else
        l.foreach2D { (i, j) =>
          val idx = l.linearIndex(i, j)
          if whichDim == 1 then newArr(i) = op(newArr(i), m.raw(idx))
          end if
          if whichDim == 0 then newArr(j) = op(newArr(j), m.raw(idx))
          end if
        }
      end if

      Matrix[Float](newArr, newShape)
    end reduceAlongDimension

    /** The largest element of each row or of each column, as a matrix with one column or one row.
      *
      * `dim` is a name or a number:
      *   - `Dimension.Rows` gives one value for each row, as an `m.rows` by 1 matrix, and `Dimension.Cols` gives one
      *     value for each column, as a 1 by `m.cols` matrix.
      *   - A number is NumPy's `axis`, which is the one that disappears. So 0 is the same as `Dimension.Cols`, and 1 is
      *     the same as `Dimension.Rows`.
      *
      * A NaN makes the result for its row or column NaN. Without any elements, the result is negative infinity. `m.max`
      * without an argument is the largest element of the whole matrix.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0f, 5.0f, 3.0f), Array(4.0f, 2.0f, -6.0f))
      * m.max(Dimension.Rows) // => [[5.0], [4.0]]
      * m.max(Dimension.Cols) // => [[4.0, 5.0, 3.0]]
      * m.max(0) // => [[4.0, 5.0, 3.0]]
      * m.max(2) // throws InvalidDimensionException
      * }}}
      *
      * @throws vecxt.InvalidDimensionException
      *   if `dim` is not 0 or 1
      */
    @targetName("floatMatrixMax")
    def max(dim: DimensionExtender): Matrix[Float] =
      reduceAlongDimension(dim, math.max, Float.NegativeInfinity)
    end max

    /** The smallest element of each row (`Dimension.Rows` or 1) or of each column (`Dimension.Cols` or 0). See [[max]]
      * for the shape of the result.
      *
      * A NaN makes the result for its row or column NaN. Without any elements, the result is positive infinity.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0f, 5.0f, 3.0f), Array(4.0f, 2.0f, -6.0f))
      * m.min(Dimension.Rows) // => [[1.0], [-6.0]]
      * m.min(Dimension.Cols) // => [[1.0, 2.0, -6.0]]
      * }}}
      *
      * @throws vecxt.InvalidDimensionException
      *   if `dim` is not 0 or 1
      */
    @targetName("floatMatrixMin")
    def min(dim: DimensionExtender): Matrix[Float] =
      reduceAlongDimension(dim, math.min, Float.PositiveInfinity)
    end min

    /** The sum of each row (`Dimension.Rows` or 1) or of each column (`Dimension.Cols` or 0). See [[max]] for the shape
      * of the result. `m.sum` without an argument adds up the whole matrix.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0f, 2.0f, 3.0f), Array(4.0f, 5.0f, 6.0f))
      * m.sum(Dimension.Rows) // => [[6.0], [15.0]]
      * m.sum(Dimension.Cols) // => [[5.0, 7.0, 9.0]]
      * }}}
      *
      * @throws vecxt.InvalidDimensionException
      *   if `dim` is not 0 or 1
      */
    @targetName("floatMatrixSum")
    def sum(dim: DimensionExtender): Matrix[Float] =
      reduceAlongDimension(dim, _ + _, 0.0f)
    end sum

    /** The product of each row (`Dimension.Rows` or 1) or of each column (`Dimension.Cols` or 0). See [[max]] for the
      * shape of the result. A long product easily overflows a `Float` to infinity, or underflows to zero.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0f, 2.0f, 3.0f), Array(4.0f, 5.0f, 6.0f))
      * m.product(Dimension.Rows) // => [[6.0], [120.0]]
      * m.product(Dimension.Cols) // => [[4.0, 10.0, 18.0]]
      * }}}
      *
      * @throws vecxt.InvalidDimensionException
      *   if `dim` is not 0 or 1
      */
    @targetName("floatMatrixProduct")
    def product(dim: DimensionExtender): Matrix[Float] =
      reduceAlongDimension(dim, _ * _, 1.0f)
    end product

  end extension

  /** Scalar-left operators, the `Float` counterpart of `DoubleMatrix`'s `extension (d: Double)`. `*` / `+` / `*=` /
    * `+=` are commutative, so they delegate to the scalar-right forms on `Matrix[Float]` above; `-` / `/` / `-=` / `/=`
    * are not, so each needs its own body computing `d op m(i, j)` rather than `m(i, j) op d`.
    *
    * Layout policy for the allocating `-` / `/`: identical to `Matrix[Float]#*(d: Float)` and to the `Double`
    * equivalents — the dense-contiguous fast path wraps the transformed array with `m.layout`, so the result keeps
    * `m`'s own orientation, and the general path materialises row-major when `m`'s unit-stride axis is columns and
    * column-major otherwise (including when `m` has no unit-stride axis at all).
    */
  extension (d: Float)
    /** A new matrix with every element multiplied by `d`. The same as `m * d`.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0f, 2.0f), Array(4.0f, 8.0f))
      * 2.0f * m // => [[2.0, 4.0], [8.0, 16.0]]
      * }}}
      */
    def *(m: Matrix[Float]): Matrix[Float] = m * d

    /** A new matrix with `d` added to every element. The same as `m + d`.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0f, 2.0f), Array(4.0f, 8.0f))
      * 2.0f + m // => [[3.0, 4.0], [6.0, 10.0]]
      * }}}
      */
    def +(m: Matrix[Float]): Matrix[Float] = m + d

    /** Elementwise `d - m(i, j)`. Not `m - d`: subtraction isn't commutative, so this can't delegate like `*` / `+`.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0f, 2.0f), Array(4.0f, 8.0f))
      * 2.0f - m // => [[1.0, 0.0], [-2.0, -6.0]]
      * }}}
      */
    def -(m: Matrix[Float]): Matrix[Float] =
      if m.hasSimpleContiguousMemoryLayout then Matrix(vecxt.floatarrays.-(d)(m.raw), m.layout)
      else
        val newArr = Array.ofDim[Float](m.numel)
        val asRowMajor = m.layout.unitStrideAxis == 1
        m.layout.foreach2D { (i, j) =>
          val srcIdx = m.layout.linearIndex(i, j)
          newArr(if asRowMajor then i * m.cols + j else i + j * m.rows) = d - m.raw(srcIdx)
        }
        if asRowMajor then Matrix[Float](newArr, m.rows, m.cols, m.cols, 1, 0)
        else Matrix[Float](newArr, m.rows, m.cols, 1, m.rows, 0)
        end if
      end if
    end -

    /** Elementwise `d / m(i, j)`. Not `m / d`: division isn't commutative either. This is not a matrix inverse. Zeros
      * in `m` give infinities, or NaN if `d` is also zero.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0f, 2.0f), Array(4.0f, 8.0f))
      * 2.0f / m // => [[2.0, 1.0], [0.5, 0.25]]
      * }}}
      */
    def /(m: Matrix[Float]): Matrix[Float] =
      if m.hasSimpleContiguousMemoryLayout then Matrix(vecxt.floatarrays./(d)(m.raw), m.layout)
      else
        val newArr = Array.ofDim[Float](m.numel)
        val asRowMajor = m.layout.unitStrideAxis == 1
        m.layout.foreach2D { (i, j) =>
          val srcIdx = m.layout.linearIndex(i, j)
          newArr(if asRowMajor then i * m.cols + j else i + j * m.rows) = d / m.raw(srcIdx)
        }
        if asRowMajor then Matrix[Float](newArr, m.rows, m.cols, m.cols, 1, 0)
        else Matrix[Float](newArr, m.rows, m.cols, 1, m.rows, 0)
        end if
      end if
    end /

    /** Multiplies every element of `m` by `d`, in place. The matrix on the right is what changes, not `d`.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0f, 2.0f), Array(4.0f, 8.0f))
      * 2.0f *= m
      * m // => [[2.0, 4.0], [8.0, 16.0]]
      * }}}
      */
    def *=(m: Matrix[Float]): Unit = m *= d

    /** Adds `d` to every element of `m`, in place. The matrix on the right is what changes, not `d`.
      *
      * It delegates: `Matrix[Float]#+=(n: Float)` above is already the broadcast-in-place implementation, and addition
      * is commutative, so there is nothing scalar-left-specific to do.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0f, 2.0f), Array(4.0f, 8.0f))
      * 2.0f += m
      * m // => [[3.0, 4.0], [6.0, 10.0]]
      * }}}
      */
    def +=(m: Matrix[Float]): Unit = m += d

    /** Replaces every element of `m` with `d - m(i, j)`, in place. The matrix on the right is what changes, not `d`.
      *
      * `d -= m` and `d /= m` cannot delegate to `m -= d` and `m /= d`, which have the operands the other way round.
      * Dense contiguous layouts walk `m.raw` straight through; anything else goes element-by-element via `linearIndex`,
      * which skips padding and honours arbitrary strides and offsets.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0f, 2.0f), Array(4.0f, 8.0f))
      * 2.0f -= m
      * m // => [[1.0, 0.0], [-2.0, -6.0]]
      * }}}
      */
    def -=(m: Matrix[Float]): Unit =
      inPlaceMatCheck(m)
      if m.hasSimpleContiguousMemoryLayout then
        var i = 0
        while i < m.raw.length do
          m.raw(i) = d - m.raw(i)
          i += 1
        end while
      else
        m.layout.foreach2D { (i, j) =>
          val idx = m.layout.linearIndex(i, j)
          m.raw(idx) = d - m.raw(idx)
        }
      end if
    end -=

    /** Replaces every element of `m` with `d / m(i, j)`, in place. The matrix on the right is what changes, not `d`.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0f, 2.0f), Array(4.0f, 8.0f))
      * 2.0f /= m
      * m // => [[2.0, 1.0], [0.5, 0.25]]
      * }}}
      */
    def /=(m: Matrix[Float]): Unit =
      inPlaceMatCheck(m)
      if m.hasSimpleContiguousMemoryLayout then
        var i = 0
        while i < m.raw.length do
          m.raw(i) = d / m.raw(i)
          i += 1
        end while
      else
        m.layout.foreach2D { (i, j) =>
          val idx = m.layout.linearIndex(i, j)
          m.raw(idx) = d / m.raw(idx)
        }
      end if
    end /=

  end extension
end JvmFloatMatrix
