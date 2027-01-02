package vecxt

import vecxt.MatrixInstance.*
import vecxt.all.`matmulInPlace!`
import vecxt.annotations.HotPath
import vecxt.dimensionExtender.DimensionExtender.*
import vecxt.doublearrays.*
import vecxt.matrix.*
import vecxt.matrixUtil.*

/** Operations on `Matrix[Double]` that are written once for every platform: arithmetic, matrix product, element-wise
  * functions and reductions. More functions, the comparisons of two matrices and more reductions are in
  * [[DoubleMatrixElementwise]]. The comparisons with a number, masks and matrix-vector products are in
  * `JvmDoubleMatrix`, `JsDoubleMatrix` and `NativeDoubleMatrix`. All of them are available from `vecxt.all`.
  *
  * These rules apply to the operations here:
  *
  *   - Every operation accepts a view: transposed, offset or stepped. One without `!` or `=` in its name returns a new
  *     matrix and never shares memory with its arguments.
  *   - One that ends in `!` or `=` changes the matrix in place. On a view it writes to the matrix that the view came
  *     from, and to nothing outside the view.
  *   - A view that repeats elements (a stride of 0 along an axis longer than 1) cannot be changed in place: that throws
  *     an `UnsupportedLayoutException`. Take a `deepCopy` first.
  *   - Only the order of `raw` depends on the layout of the input. A dense row-major matrix usually gives a row-major
  *     result.
  *   - A number on the left may be an `Int` for `*`, `+` and `-`, so `2 * m` is `2.0 * m`. For `/` it must be a
  *     `Double`: write `2.0 / m`, because `2 / m` does not compile. `m / 2` does.
  *   - Operators bind by their first character. `@@` binds tighter than `*`, and `**` binds exactly as tightly as `*`,
  *     so `2.0 * m ** 2.0` is `(2.0 * m) ** 2.0`.
  *   - An element-wise operation on a matrix with no elements returns one of the same shape, and an in-place one does
  *     nothing.
  *
  * {{{
  * val m = Matrix.fromRows(Array(1.0, 2.0), Array(3.0, 4.0))
  * 2.0 * m ** 2.0 // => [[4.0, 16.0], [36.0, 64.0]]
  * 2.0 * (m ** 2.0) // => [[2.0, 8.0], [18.0, 32.0]]
  * m * m @@ m // => [[7.0, 20.0], [45.0, 88.0]]
  *
  * val corner = m(0 to 0, 0 to 0)
  * corner += 10.0
  * m // => [[11.0, 2.0], [3.0, 4.0]]
  *
  * Matrix(Array.empty[Double], 0, 3).exp.shape // => (0, 3)
  * }}}
  */
object DoubleMatrix:
  export vecxt.DoubleMatrixGuards.*

  extension (d: Double)
    /** Every element multiplied by `d`, as a new matrix. The same as `m * d`.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0, 2.0, 3.0), Array(4.0, 5.0, 6.0))
      * 2.0 * m // => [[2.0, 4.0, 6.0], [8.0, 10.0, 12.0]]
      * }}}
      */
    def *(m: Matrix[Double]): Matrix[Double] = m * d

    /** Every element plus `d`, as a new matrix. The same as `m + d`.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0, 2.0, 3.0), Array(4.0, 5.0, 6.0))
      * 10.0 + m // => [[11.0, 12.0, 13.0], [14.0, 15.0, 16.0]]
      * }}}
      */
    def +(m: Matrix[Double]): Matrix[Double] = m + d

    /** Elementwise `d - m(i, j)`, as a new matrix. This is not `m - d`, because subtraction is not commutative. Layout
      * policy: see `*(n: Double)` on `Matrix[Double]`.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0, 2.0, 3.0), Array(4.0, 5.0, 6.0))
      * 10.0 - m // => [[9.0, 8.0, 7.0], [6.0, 5.0, 4.0]]
      * m - 10.0 // => [[-9.0, -8.0, -7.0], [-6.0, -5.0, -4.0]]
      * }}}
      */
    def -(m: Matrix[Double]): Matrix[Double] =
      if m.hasSimpleContiguousMemoryLayout then Matrix(vecxt.doublearrays.-(d)(m.raw), m.layout)
      else
        val newArr = Array.ofDim[Double](m.numel)
        val asRowMajor = m.layout.unitStrideAxis == 1
        m.layout.foreach2D { (i, j) =>
          val srcIdx = m.layout.linearIndex(i, j)
          newArr(if asRowMajor then i * m.cols + j else i + j * m.rows) = d - m.raw(srcIdx)
        }
        if asRowMajor then Matrix[Double](newArr, m.rows, m.cols, m.cols, 1, 0)
        else Matrix[Double](newArr, m.rows, m.cols, 1, m.rows, 0)
        end if
      end if
    end -

    /** Elementwise `d / m(i, j)`, as a new matrix. This is the reciprocal of each element scaled by `d`, not a matrix
      * inverse. Dividing by zero gives an infinity or NaN. Layout policy: see `*(n: Double)` on `Matrix[Double]`.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0, 2.0), Array(4.0, 0.0))
      * 8.0 / m // => [[8.0, 4.0], [2.0, Infinity]]
      * }}}
      */
    def /(m: Matrix[Double]): Matrix[Double] =
      if m.hasSimpleContiguousMemoryLayout then Matrix(vecxt.doublearrays./(d)(m.raw), m.layout)
      else
        val newArr = Array.ofDim[Double](m.numel)
        val asRowMajor = m.layout.unitStrideAxis == 1
        m.layout.foreach2D { (i, j) =>
          val srcIdx = m.layout.linearIndex(i, j)
          newArr(if asRowMajor then i * m.cols + j else i + j * m.rows) = d / m.raw(srcIdx)
        }
        if asRowMajor then Matrix[Double](newArr, m.rows, m.cols, m.cols, 1, 0)
        else Matrix[Double](newArr, m.rows, m.cols, 1, m.rows, 0)
        end if
      end if
    end /

    // `d *= m` and `d += m` can delegate (commutative scalar-left forms). `d -= m` and `d /= m` cannot:
    // they must apply true scalar-left semantics elementwise because subtraction/division are non-commutative.
    /** Multiplies every element of `m` by `d`, in place. Although `d` is on the left, it is `m` that changes: the same
      * as `m *= d`.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0, 2.0, 3.0), Array(4.0, 5.0, 6.0))
      * 2.0 *= m
      * m // => [[2.0, 4.0, 6.0], [8.0, 10.0, 12.0]]
      * }}}
      */
    def *=(m: Matrix[Double]): Unit = m *= d

    /** Adds `d` to every element of `m`, in place. Although `d` is on the left, it is `m` that changes: the same as
      * `m += d`.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0, 2.0, 3.0), Array(4.0, 5.0, 6.0))
      * 10.0 += m
      * m // => [[11.0, 12.0, 13.0], [14.0, 15.0, 16.0]]
      * }}}
      */
    @HotPath
    def +=(m: Matrix[Double]): Unit =
      inPlaceMatCheck(m)
      if m.hasSimpleContiguousMemoryLayout then vecxt.doublearrays.+=(m.raw)(d)
      else
        m.layout.foreach2D { (i, j) =>
          val idx = m.layout.linearIndex(i, j)
          m.raw(idx) = m.raw(idx) + d
        }
      end if
    end +=
    // `d += m` is implemented directly above because the scalar-right `m += d` lives in platform files. In contrast,
    // `d -= m` / `d /= m` are non-commutative, so they must implement scalar-left semantics in place.
    /** Replaces every element of `m` with `d - m(i, j)`, in place. This is not `m -= d`, which computes `m(i, j) - d`.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0, 2.0, 3.0), Array(4.0, 5.0, 6.0))
      * 10.0 -= m
      * m // => [[9.0, 8.0, 7.0], [6.0, 5.0, 4.0]]
      * }}}
      */
    @HotPath
    def -=(m: Matrix[Double]): Unit =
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

    /** Replaces every element of `m` with `d / m(i, j)`, in place. This is not `m /= d`, which computes `m(i, j) / d`.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0, 2.0), Array(4.0, 8.0))
      * 8.0 /= m
      * m // => [[8.0, 4.0], [2.0, 1.0]]
      * }}}
      */
    @HotPath
    def /=(m: Matrix[Double]): Unit =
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

  extension (m: Matrix[Double])

    /** Matrix product, as a new dense column-major matrix. The same as [[matmul]] with its default arguments. For the
      * element-wise product, use `*`.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0, 2.0, 3.0), Array(4.0, 5.0, 6.0))
      * m @@ m.T // => [[14.0, 32.0], [32.0, 77.0]]
      * m @@ m // throws MatrixDimensionMismatch
      * }}}
      *
      * @throws MatrixDimensionMismatch
      *   if `m.cols != b.rows`
      */
    def @@(b: Matrix[Double]): Matrix[Double] =
      m.matmul(b)

    /** Matrix product `alpha * (m @@ b)`, as a new dense column-major matrix of shape `(m.rows, b.cols)`.
      *
      * Either operand may be a view of any layout. One that BLAS cannot describe, such as every second row, is copied
      * first.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0, 2.0, 3.0), Array(4.0, 5.0, 6.0))
      * val b = Matrix.fromRows(Array(1.0, 0.0), Array(0.0, 1.0), Array(1.0, 1.0))
      * m.matmul(b) // => [[4.0, 5.0], [10.0, 11.0]]
      * m.matmul(b, alpha = 2.0) // => [[8.0, 10.0], [20.0, 22.0]]
      * }}}
      *
      * If an operand has no elements, the product is empty or all zeros: a 2 x 0 matrix times a 0 x 3 one is a 2 x 3
      * matrix of zeros.
      *
      * @param alpha
      *   a factor applied to the product
      * @param beta
      *   has no effect here if it is finite, because it scales the new matrix while that is still zero. To add to an
      *   existing matrix, use `matmulInPlace!`.
      * @throws MatrixDimensionMismatch
      *   if `m.cols != b.rows`
      */
    def matmul(b: Matrix[Double], alpha: Double = 1.0, beta: Double = 0.0): Matrix[Double] =
      dimMatCheck(m, b)
      val newArr: Array[Double] = Array.ofDim[Double](m.rows * b.cols)
      val newmat = Matrix[Double](newArr, m.rows, b.cols)
      m.`matmulInPlace!`(b, newmat, alpha, beta)
      newmat
    end matmul

    /** Multiplies every element by `d`, in place.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0, 2.0, 3.0), Array(4.0, 5.0, 6.0))
      * m *= 2.0
      * m // => [[2.0, 4.0, 6.0], [8.0, 10.0, 12.0]]
      * }}}
      */
    @HotPath
    def *=(d: Double): Unit =
      inPlaceMatCheck(m)
      if m.hasSimpleContiguousMemoryLayout then m.raw.multInPlace(d)
      else
        m.layout.foreach2D { (i, j) =>
          val idx = m.layout.linearIndex(i, j)
          m.raw(idx) = m.raw(idx) * d
        }
      end if
    end *=

    /** Subtracts `d` from every element, in place.
      *
      * The same shape as `*=` above: a SIMD fast path over the whole backing array when `m` is dense and contiguous,
      * and element by element through `linearIndex` otherwise. There is no result layout to pick here (unlike `-` and
      * `/`), since `m` keeps its own. `+=(d: Double)` is not defined here: each platform has its own, more specialised,
      * stride-aware implementation. See e.g. `src-jvm/doublematrix.scala`.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0, 2.0, 3.0), Array(4.0, 5.0, 6.0))
      * m -= 1.0
      * m // => [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]]
      * }}}
      */
    @HotPath
    def -=(d: Double): Unit =
      inPlaceMatCheck(m)
      if m.hasSimpleContiguousMemoryLayout then vecxt.doublearrays.-=(m.raw)(d)
      else
        m.layout.foreach2D { (i, j) =>
          val idx = m.layout.linearIndex(i, j)
          m.raw(idx) = m.raw(idx) - d
        }
      end if
    end -=

    /** Divides every element by `d`, in place. Dividing by zero gives infinities and NaN, and does not throw.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0, 2.0, 3.0), Array(4.0, 5.0, 6.0))
      * m /= 2.0
      * m // => [[0.5, 1.0, 1.5], [2.0, 2.5, 3.0]]
      * }}}
      */
    @HotPath
    def /=(d: Double): Unit =
      inPlaceMatCheck(m)
      if m.hasSimpleContiguousMemoryLayout then vecxt.doublearrays./=(m.raw)(d)
      else
        m.layout.foreach2D { (i, j) =>
          val idx = m.layout.linearIndex(i, j)
          m.raw(idx) = m.raw(idx) / d
        }
      end if
    end /=

    /** Every element multiplied by `n`, as a new matrix.
      *
      * Layout policy (applies to `*`, `/`, `+` and `-` with a number alike; see
      * `site/docs/vectors-and-matrices/matrix.md`): the result is row-major whenever `m`'s unit-stride axis is columns.
      * That holds not only for a dense row-major `m`, but for any view or padded layout that is still effectively
      * row-major (`m.layout.unitStrideAxis == 1`). Otherwise the result is column-major, including whenever `m` has no
      * unit-stride axis at all. So the result's layout depends on `m`'s own orientation, and not on whether `m` happens
      * to be exactly dense.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0, 2.0, 3.0), Array(4.0, 5.0, 6.0))
      * m * 2.0 // => [[2.0, 4.0, 6.0], [8.0, 10.0, 12.0]]
      * (m * 2.0).raw // => [2.0, 8.0, 4.0, 10.0, 6.0, 12.0]
      * (m.T * 2.0).isDenseRowMajor // => true
      * }}}
      */
    def *(n: Double): Matrix[Double] =
      if m.hasSimpleContiguousMemoryLayout then Matrix(vecxt.doublearrays.*(m.raw)(n), m.layout)
      else
        val newArr = Array.ofDim[Double](m.numel)
        val asRowMajor = m.layout.unitStrideAxis == 1
        m.layout.foreach2D { (i, j) =>
          val srcIdx = m.layout.linearIndex(i, j)
          newArr(if asRowMajor then i * m.cols + j else i + j * m.rows) = m.raw(srcIdx) * n
        }
        if asRowMajor then Matrix[Double](newArr, m.rows, m.cols, m.cols, 1, 0)
        else Matrix[Double](newArr, m.rows, m.cols, 1, m.rows, 0)
        end if
    end *

    /** Every element divided by `n`, as a new matrix. Dividing by zero gives infinities and NaN, and does not throw.
      * Layout policy: see `*`.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0, 2.0, 3.0), Array(4.0, 5.0, 6.0))
      * m / 2.0 // => [[0.5, 1.0, 1.5], [2.0, 2.5, 3.0]]
      * }}}
      */
    def /(n: Double): Matrix[Double] =
      if m.hasSimpleContiguousMemoryLayout then Matrix(vecxt.doublearrays./(m.raw)(n), m.layout)
      else
        val newArr = Array.ofDim[Double](m.numel)
        val asRowMajor = m.layout.unitStrideAxis == 1
        m.layout.foreach2D { (i, j) =>
          val srcIdx = m.layout.linearIndex(i, j)
          newArr(if asRowMajor then i * m.cols + j else i + j * m.rows) = m.raw(srcIdx) / n
        }
        if asRowMajor then Matrix[Double](newArr, m.rows, m.cols, m.cols, 1, 0)
        else Matrix[Double](newArr, m.rows, m.cols, 1, m.rows, 0)
        end if
    end /

    /** Every element plus `n`, as a new matrix. Layout policy: see `*`.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0, 2.0, 3.0), Array(4.0, 5.0, 6.0))
      * m + 0.5 // => [[1.5, 2.5, 3.5], [4.5, 5.5, 6.5]]
      * }}}
      */
    def +(n: Double): Matrix[Double] =
      if m.hasSimpleContiguousMemoryLayout then Matrix(vecxt.doublearrays.+(m.raw)(n), m.layout)
      else
        val newArr = Array.ofDim[Double](m.numel)
        val asRowMajor = m.layout.unitStrideAxis == 1
        m.layout.foreach2D { (i, j) =>
          val srcIdx = m.layout.linearIndex(i, j)
          newArr(if asRowMajor then i * m.cols + j else i + j * m.rows) = m.raw(srcIdx) + n
        }
        if asRowMajor then Matrix[Double](newArr, m.rows, m.cols, m.cols, 1, 0)
        else Matrix[Double](newArr, m.rows, m.cols, 1, m.rows, 0)
        end if
      end if

    end +

    /** The larger of the two elements at each position, as a new matrix. If either is NaN, so is the result. For the
      * smaller one, use `minimum`, and for the largest element of one matrix, [[max]].
      *
      * {{{
      * val a = Matrix.fromRows(Array(1.0, 5.0), Array(Double.NaN, 2.0))
      * val b = Matrix.fromRows(Array(4.0, 3.0), Array(0.0, 2.0))
      * a.maximum(b) // => [[4.0, 5.0], [NaN, 2.0]]
      * }}}
      *
      * @throws MatrixDimensionMismatch
      *   if the shapes differ. A single row or column is not broadcast.
      */
    def maximum(other: Matrix[Double]) =
      sameDimMatCheck(m, other)

      // TODO: SIMD optimization
      if sameDenseElementWiseMemoryLayoutCheck(m, other) then
        val newArr = Array.ofDim[Double](m.numel)
        var i = 0
        val bound = m.numel
        while i < bound do
          newArr(i) = math.max(m.raw(i), other.raw(i))
          i += 1
        end while
        // newArr is filled in m's own element order (row- or col-major), so it must be wrapped with m's
        // layout, not always assumed column-major — see `+:+` for the same pattern.
        Matrix(newArr, m.layout)
      else
        val newArr = Array.ofDim[Double](m.numel)
        m.layout.foreach2D { (i, j) =>
          val idx = m.layout.linearIndex(i, j)
          val idxOther = other.layout.linearIndex(i, j)
          newArr(i + j * m.rows) = math.max(m.raw(idx), other.raw(idxOther))
        }
        Matrix[Double](newArr, m.rows, m.cols)
      end if
    end maximum

    /** Every element minus `n`, as a new matrix. Layout policy: see `*`.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0, 2.0, 3.0), Array(4.0, 5.0, 6.0))
      * m - 1.0 // => [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]]
      * }}}
      */
    def -(n: Double): Matrix[Double] =
      if m.hasSimpleContiguousMemoryLayout then Matrix(vecxt.doublearrays.-(m.raw)(n), m.layout)
      else
        val newArr = Array.ofDim[Double](m.numel)
        val asRowMajor = m.layout.unitStrideAxis == 1
        m.layout.foreach2D { (i, j) =>
          val srcIdx = m.layout.linearIndex(i, j)
          newArr(if asRowMajor then i * m.cols + j else i + j * m.rows) = m.raw(srcIdx) - n
        }
        if asRowMajor then Matrix[Double](newArr, m.rows, m.cols, m.cols, 1, 0)
        else Matrix[Double](newArr, m.rows, m.cols, 1, m.rows, 0)
        end if
    end -

    // TODO: +:+=
    // TODO: SIMD on JVM
    /** Element-wise sum, as a new matrix.
      *
      * The result keeps the layout of `m` if both are dense and in the same order, and is column-major otherwise. To
      * add a vector to every row, use `m += arr`.
      *
      * {{{
      * val a = Matrix.fromRows(Array(1.0, 2.0), Array(3.0, 4.0))
      * val b = Matrix.fromRows(Array(10.0, 20.0), Array(30.0, 40.0))
      * a +:+ b // => [[11.0, 22.0], [33.0, 44.0]]
      * a +:+ b.T // => [[11.0, 32.0], [23.0, 44.0]]
      * }}}
      *
      * @throws MatrixDimensionMismatch
      *   if the shapes differ. A single row or column is not broadcast.
      */
    def +:+(m2: Matrix[Double]): Matrix[Double] =
      sameDimMatCheck(m, m2)
      if sameDenseElementWiseMemoryLayoutCheck(m, m2) then
        val newArr = vecxt.doublearrays.+(m.raw)(m2.raw)
        Matrix(newArr, m.layout)
      else
        val newArr = Array.ofDim[Double](m.numel)
        m.layout.foreach2D { (i, j) =>
          val mIdx = m.layout.linearIndex(i, j)
          val m2Idx = m2.layout.linearIndex(i, j)
          newArr(i + j * m.rows) = m.raw(mIdx) + m2.raw(m2Idx)
        }
        Matrix[Double](newArr, m.rows, m.cols)
      end if
    end +:+

    /** Element-wise sum, as a new matrix. The same as `+:+`.
      *
      * {{{
      * val a = Matrix.fromRows(Array(1.0, 2.0), Array(3.0, 4.0))
      * val b = Matrix.fromRows(Array(10.0, 20.0), Array(30.0, 40.0))
      * a + b // => [[11.0, 22.0], [33.0, 44.0]]
      * a + Matrix.ones[Double]((1, 2)) // throws MatrixDimensionMismatch
      * }}}
      */
    def +(m2: Matrix[Double]): Matrix[Double] = m +:+ m2

    /** Element-wise (Hadamard) product, as a new matrix. This is '''not''' the matrix product, which is `@@`. The same
      * as [[hadamard]].
      *
      * {{{
      * val a = Matrix.fromRows(Array(1.0, 2.0), Array(3.0, 4.0))
      * val b = Matrix.fromRows(Array(10.0, 20.0), Array(30.0, 40.0))
      * a * b // => [[10.0, 40.0], [90.0, 160.0]]
      * a @@ b // => [[70.0, 100.0], [150.0, 220.0]]
      * }}}
      */
    def *(m2: Matrix[Double]): Matrix[Double] = m.hadamard(m2)

    /** The Kronecker product. It is not implemented yet on any platform, and calling it is a compile error that says
      * so.
      */
    inline def kronecker(other: Matrix[Double]): Matrix[Double] =
      scala.compiletime.error("kronecker is not implemented yet")

    /** Element-wise (Hadamard) product, as a new matrix. `*` between two matrices is the same.
      *
      * If the operands differ in layout, the result takes the order of the first one that is dense, and is column-major
      * if neither is.
      *
      * {{{
      * val a = Matrix.fromRows(Array(1.0, 2.0), Array(3.0, 4.0))
      * val b = Matrix.fromRows(Array(10.0, 20.0), Array(30.0, 40.0))
      * a.hadamard(b) // => [[10.0, 40.0], [90.0, 160.0]]
      * }}}
      *
      * @throws MatrixDimensionMismatch
      *   if the shapes differ. A single row or column is not broadcast.
      */
    def hadamard(m2: Matrix[Double]): Matrix[Double] =
      sameDimMatCheck(m, m2)

      if sameDenseElementWiseMemoryLayoutCheck(m, m2) then
        // Fast path: use SIMD-optimized array multiplication
        val newArr = vecxt.doublearrays.*(m.raw)(m2.raw)
        Matrix(newArr, m.layout)
      else
        // Different memory layouts: materialize one matrix to match the other's layout.
        //
        // Each branch below multiplies the "already dense" side's `.raw` directly (via `dimCheck`, which requires
        // exact array-length equality), against a fresh `numel`-sized deepCopy of the other side. `isDenseColMajor`
        // / `isDenseRowMajor` alone do not guarantee `raw.length == numel` — a `submatrix` view of the leading
        // columns/rows of a wider/taller parent (`layoutCorpus.test.scala`'s `ColMajorLeadingCols` /
        // `RowMajorLeadingRows`) is dense by that narrower definition but keeps the parent's full backing array. So
        // each guard here additionally requires `hasSimpleContiguousMemoryLayout`, which folds in
        // `dataLength == numel`; a dense-but-padded operand instead falls through to the fully-general last branch
        // below, which deep-copies both sides and therefore never has a length mismatch.
        if m.hasSimpleContiguousMemoryLayout && m.isDenseColMajor then
          val m2Dense = m2.deepCopy(asRowMajor = false)
          vecxt.doublearrays.*:*=(m2Dense.raw)(m.raw)
          m2Dense
        else if m.hasSimpleContiguousMemoryLayout && m.isDenseRowMajor then
          // m is dense row-major, materialize m2 to row-major and multiply in-place
          val m2Dense = m2.deepCopy(asRowMajor = true)
          vecxt.doublearrays.*=(m2Dense.raw)(m.raw)
          m2Dense
        else if m2.hasSimpleContiguousMemoryLayout && m2.isDenseColMajor then
          // m2 is dense column-major, materialize m to column-major and multiply in-place
          val mDense = m.deepCopy(asRowMajor = false)
          vecxt.doublearrays.*=(mDense.raw)(m2.raw)
          mDense
        else if m2.hasSimpleContiguousMemoryLayout && m2.isDenseRowMajor then
          // m2 is dense row-major, materialize m to row-major and multiply in-place
          val mDense = m.deepCopy(asRowMajor = true)
          vecxt.doublearrays.*=(mDense.raw)(m2.raw)
          mDense
        else
          // Neither is dense, materialize both to column-major and use SIMD multiplication
          val mDense = m.deepCopy(asRowMajor = false)
          val m2Dense = m2.deepCopy(asRowMajor = false)
          val newArr = vecxt.doublearrays.*(mDense.raw)(m2Dense.raw)
          Matrix[Double](newArr, m.rows, m.cols)
        end if
      end if
    end hadamard

    /** Element-wise quotient, as a new matrix. `/` between two matrices is the same.
      *
      * Dividing by zero gives an infinity, or NaN for `0.0 / 0.0`, and does not throw. To solve a linear system, use
      * `solve`.
      *
      * {{{
      * val a = Matrix.fromRows(Array(1.0, 2.0), Array(3.0, 4.0))
      * val b = Matrix.fromRows(Array(10.0, 20.0), Array(30.0, 40.0))
      * b /:/ a // => [[10.0, 10.0], [10.0, 10.0]]
      * a /:/ Matrix.fromRows(Array(2.0, 0.0), Array(4.0, 8.0)) // => [[0.5, Infinity], [0.75, 0.5]]
      * }}}
      *
      * @throws MatrixDimensionMismatch
      *   if the shapes differ. A single row or column is not broadcast.
      */
    def /:/(m2: Matrix[Double]): Matrix[Double] =
      sameDimMatCheck(m, m2)
      if sameDenseElementWiseMemoryLayoutCheck(m, m2) then
        val newArr = vecxt.doublearrays./(m.raw)(m2.raw)
        Matrix(newArr, m.layout)
      else
        val newArr = Array.ofDim[Double](m.numel)
        m.layout.foreach2D { (i, j) =>
          val mIdx = m.layout.linearIndex(i, j)
          val m2Idx = m2.layout.linearIndex(i, j)
          newArr(i + j * m.rows) = m.raw(mIdx) / m2.raw(m2Idx)
        }
        Matrix[Double](newArr, m.rows, m.cols)
      end if
    end /:/

    // TODO: SIMD on JVM
    /** Element-wise difference `m - m2`, as a new matrix.
      *
      * {{{
      * val a = Matrix.fromRows(Array(1.0, 2.0), Array(3.0, 4.0))
      * val b = Matrix.fromRows(Array(10.0, 20.0), Array(30.0, 40.0))
      * b -:- a // => [[9.0, 18.0], [27.0, 36.0]]
      * }}}
      *
      * @throws MatrixDimensionMismatch
      *   if the shapes differ. A single row or column is not broadcast.
      */
    def -:-(m2: Matrix[Double]): Matrix[Double] =
      sameDimMatCheck(m, m2)
      if sameDenseElementWiseMemoryLayoutCheck(m, m2) then
        val newArr = vecxt.doublearrays.-(m.raw)(m2.raw)
        Matrix(newArr, m.layout)
      else
        val newArr = Array.ofDim[Double](m.numel)
        m.layout.foreach2D { (i, j) =>
          val mIdx = m.layout.linearIndex(i, j)
          val m2Idx = m2.layout.linearIndex(i, j)
          newArr(i + j * m.rows) = m.raw(mIdx) - m2.raw(m2Idx)
        }
        Matrix[Double](newArr, m.rows, m.cols)
      end if
    end -:-

    /** Element-wise difference `m - m2`, as a new matrix. The same as `-:-`.
      *
      * {{{
      * val a = Matrix.fromRows(Array(1.0, 2.0), Array(3.0, 4.0))
      * val b = Matrix.fromRows(Array(10.0, 20.0), Array(30.0, 40.0))
      * b - a // => [[9.0, 18.0], [27.0, 36.0]]
      * }}}
      */
    def -(m2: Matrix[Double]): Matrix[Double] = m -:- m2

    /** Every element negated, as a new matrix. The minus sign binds tighter than any operator, so `-m ** 2.0` is
      * `(-m) ** 2.0`.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0, -2.0), Array(3.0, 4.0))
      * -m // => [[-1.0, 2.0], [-3.0, -4.0]]
      * -m ** 2.0 // => [[1.0, 4.0], [9.0, 16.0]]
      * }}}
      */
    @HotPath
    def unary_- : Matrix[Double] =
      if m.hasSimpleContiguousMemoryLayout then Matrix[Double](vecxt.doublearrays.unary_-(m.raw), m.layout)
      else
        val newArr = Array.ofDim[Double](m.numel)
        m.layout.foreach2D { (i, j) =>
          val srcIdx = m.layout.linearIndex(i, j)
          newArr(i + j * m.rows) = -m.raw(srcIdx)
        }
        Matrix[Double](newArr, m.rows, m.cols)

    /** Replaces every element `x` with `e^x`, in place.
      *
      * {{{
      * val m = Matrix.zeros[Double]((1, 2))
      * m.`exp!`
      * m // => [[1.0, 1.0]]
      * }}}
      */
    @HotPath
    def `exp!`: Unit =
      inPlaceMatCheck(m)
      if m.hasSimpleContiguousMemoryLayout then vecxt.doublearrays.`exp!`(m.raw)
      else
        m.layout.foreach2D { (i, j) =>
          val idx = m.layout.linearIndex(i, j)
          m.raw(idx) = Math.exp(m.raw(idx))
        }
      end if
    end `exp!`

    /** Replaces every element with its natural logarithm, in place. Zero becomes `-Infinity`, and a negative number
      * NaN.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0, 0.0))
      * m.`log!`
      * m // => [[0.0, -Infinity]]
      * }}}
      */
    @HotPath
    def `log!`: Unit =
      inPlaceMatCheck(m)
      if m.hasSimpleContiguousMemoryLayout then vecxt.doublearrays.`log!`(m.raw)
      else
        m.layout.foreach2D { (i, j) =>
          val idx = m.layout.linearIndex(i, j)
          m.raw(idx) = Math.log(m.raw(idx))
        }
      end if
    end `log!`

    /** `e^x` for every element `x`, as a new matrix. This is not the matrix exponential. Above about 709.78 the result
      * is `Infinity`. For `e^x - 1` with small `x`, use `expm1`.
      *
      * {{{
      * Matrix.fromRows(Array(0.0, 1000.0)).exp // => [[1.0, Infinity]]
      * }}}
      */
    @HotPath
    def exp: Matrix[Double] =
      if m.hasSimpleContiguousMemoryLayout then Matrix[Double](vecxt.all.exp(m.raw), m.layout)
      else
        val newArr = Array.ofDim[Double](m.numel)
        m.layout.foreach2D { (i, j) =>
          val srcIdx = m.layout.linearIndex(i, j)
          newArr(i + j * m.rows) = Math.exp(m.raw(srcIdx))
        }
        Matrix[Double](newArr, m.rows, m.cols)

    /** The natural logarithm of every element, as a new matrix. Zero gives `-Infinity`, and a negative number NaN. For
      * base 10, use `log10`.
      *
      * {{{
      * Matrix.fromRows(Array(1.0, 0.0, -1.0)).log // => [[0.0, -Infinity, NaN]]
      * }}}
      */
    @HotPath
    def log: Matrix[Double] =
      if m.hasSimpleContiguousMemoryLayout then Matrix[Double](vecxt.all.log(m.raw), m.layout)
      else
        // allocate a fresh column-major matrix (rowStride=1, colStride=rows)
        val newArr = Array.ofDim[Double](m.numel)
        m.layout.foreach2D { (i, j) =>
          val srcIdx = m.layout.linearIndex(i, j)
          newArr(i + j * m.rows) = Math.log(m.raw(srcIdx))
        }
        Matrix[Double](newArr, m.rows, m.cols)

    /** Replaces every element with its square root, in place. A negative number becomes NaN.
      *
      * {{{
      * val m = Matrix.fromRows(Array(4.0, 9.0))
      * m.`sqrt!`
      * m // => [[2.0, 3.0]]
      * }}}
      */
    @HotPath
    def `sqrt!`: Unit =
      inPlaceMatCheck(m)
      if m.hasSimpleContiguousMemoryLayout then vecxt.doublearrays.`sqrt!`(m.raw)
      else
        m.layout.foreach2D { (i, j) =>
          val idx = m.layout.linearIndex(i, j)
          m.raw(idx) = Math.sqrt(m.raw(idx))
        }
      end if
    end `sqrt!`

    /** The square root of every element, as a new matrix. This is not the matrix square root. A negative number gives
      * NaN.
      *
      * {{{
      * Matrix.fromRows(Array(4.0, 9.0, -1.0)).sqrt // => [[2.0, 3.0, NaN]]
      * }}}
      */
    @HotPath
    def sqrt: Matrix[Double] =
      if m.hasSimpleContiguousMemoryLayout then Matrix[Double](vecxt.all.sqrt(m.raw), m.layout)
      else
        val newArr = Array.ofDim[Double](m.numel)
        m.layout.foreach2D { (i, j) =>
          val srcIdx = m.layout.linearIndex(i, j)
          newArr(i + j * m.rows) = Math.sqrt(m.raw(srcIdx))
        }
        Matrix[Double](newArr, m.rows, m.cols)

    /** The sine of every element, in radians, as a new matrix.
      *
      * {{{
      * Matrix.fromRows(Array(0.0, math.Pi / 2)).sin // => [[0.0, 1.0]]
      * }}}
      */
    @HotPath
    def sin =
      if m.hasSimpleContiguousMemoryLayout then Matrix[Double](vecxt.all.sin(m.raw), m.layout)
      else
        val newArr = Array.ofDim[Double](m.numel)
        m.layout.foreach2D { (i, j) =>
          val srcIdx = m.layout.linearIndex(i, j)
          newArr(i + j * m.rows) = Math.sin(m.raw(srcIdx))
        }
        Matrix[Double](newArr, m.rows, m.cols)

    /** Replaces every element with its sine, in place. Angles are in radians.
      *
      * {{{
      * val m = Matrix.fromRows(Array(0.0, math.Pi / 2))
      * m.`sin!`
      * m // => [[0.0, 1.0]]
      * }}}
      */
    @HotPath
    def `sin!` =
      inPlaceMatCheck(m)
      if m.hasSimpleContiguousMemoryLayout then vecxt.doublearrays.`sin!`(m.raw)
      else
        m.layout.foreach2D { (i, j) =>
          val idx = m.layout.linearIndex(i, j)
          m.raw(idx) = Math.sin(m.raw(idx))
        }
      end if
    end `sin!`

    /** The cosine of every element, in radians, as a new matrix.
      *
      * {{{
      * Matrix.fromRows(Array(0.0, math.Pi)).cos // => [[1.0, -1.0]]
      * }}}
      */
    @HotPath
    def cos =
      if m.hasSimpleContiguousMemoryLayout then Matrix[Double](vecxt.all.cos(m.raw), m.layout)
      else
        val newArr = Array.ofDim[Double](m.numel)
        m.layout.foreach2D { (i, j) =>
          val srcIdx = m.layout.linearIndex(i, j)
          newArr(i + j * m.rows) = Math.cos(m.raw(srcIdx))
        }
        Matrix[Double](newArr, m.rows, m.cols)

    /** Replaces every element with its cosine, in place. Angles are in radians.
      *
      * {{{
      * val m = Matrix.fromRows(Array(0.0, math.Pi))
      * m.`cos!`
      * m // => [[1.0, -1.0]]
      * }}}
      */
    @HotPath
    def `cos!`: Unit =
      inPlaceMatCheck(m)
      if m.hasSimpleContiguousMemoryLayout then vecxt.doublearrays.`cos!`(m.raw)
      else
        m.layout.foreach2D { (i, j) =>
          val idx = m.layout.linearIndex(i, j)
          m.raw(idx) = Math.cos(m.raw(idx))
        }
      end if
    end `cos!`

    /** The tangent of every element, in radians, as a new matrix. Near an odd multiple of `Pi / 2` the result is very
      * large, but finite.
      *
      * {{{
      * val t = Matrix.fromRows(Array(0.0, math.Pi / 4)).tan
      * t(0, 0) // => 0.0
      * math.abs(t(0, 1) - 1.0) < 1e-12 // => true
      * }}}
      */
    @HotPath
    def tan =
      if m.hasSimpleContiguousMemoryLayout then Matrix[Double](vecxt.all.tan(m.raw), m.layout)
      else
        val newArr = Array.ofDim[Double](m.numel)
        m.layout.foreach2D { (i, j) =>
          val srcIdx = m.layout.linearIndex(i, j)
          newArr(i + j * m.rows) = Math.tan(m.raw(srcIdx))
        }
        Matrix[Double](newArr, m.rows, m.cols)

    /** Replaces every element with its tangent, in place. Angles are in radians.
      *
      * {{{
      * val m = Matrix.fromRows(Array(0.0, math.Pi / 4))
      * m.`tan!`
      * math.abs(m(0, 1) - 1.0) < 1e-12 // => true
      * }}}
      */
    @HotPath
    def `tan!` =
      inPlaceMatCheck(m)
      if m.hasSimpleContiguousMemoryLayout then vecxt.doublearrays.`tan!`(m.raw)
      else
        m.layout.foreach2D { (i, j) =>
          val idx = m.layout.linearIndex(i, j)
          m.raw(idx) = Math.tan(m.raw(idx))
        }
      end if
    end `tan!`

    /** The mean of all elements. NaN if there are none.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0, 2.0, 3.0), Array(4.0, 5.0, 6.0))
      * m.mean // => 3.5
      * m(::, 0 to 1).mean // => 3.0
      * }}}
      */
    @HotPath
    def mean: Double =
      if m.hasSimpleContiguousMemoryLayout then m.sumSIMD / (m.rows * m.cols)
      else
        var acc = 0.0
        m.layout.foreach2D { (i, j) =>
          val idx = m.layout.linearIndex(i, j)
          acc += m.raw(idx)
        }
        acc / (m.rows * m.cols)
      end if
    end mean

    /** Every element raised to `power`, as a new matrix. This is not a matrix power: use `m @@ m` for that.
      *
      * `**` has the same precedence as `*`, so put it in brackets when multiplying. A negative element with a
      * fractional power gives NaN, and a power of 0 gives 1 for every element, even NaN. Powers 1, 2 and 3 are as cheap
      * as multiplying.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0, 2.0), Array(3.0, -4.0))
      * m ** 2.0 // => [[1.0, 4.0], [9.0, 16.0]]
      * m ** -1.0 // => [[1.0, 0.5], [0.3333333333333333, -0.25]]
      * 3.0 * (m ** 2.0) // => [[3.0, 12.0], [27.0, 48.0]]
      * }}}
      */
    def **(power: Double): Matrix[Double] =
      if m.hasSimpleContiguousMemoryLayout then Matrix[Double](vecxt.doublearrays.**(m.raw)(power), m.layout)
      else
        val out = m.deepCopy(asRowMajor = false)
        vecxt.doublearrays.`**!`(out.raw)(power)
        out
      end if
    end **

    /** Reduces every row (`dim` 1) or every column (`dim` 0) with `op`, starting from `initial`.
      *
      * Reads every element through the offset and strides, so it is valid for any layout, dense or strided, row-major
      * or column-major. Unlike the element-wise SIMD ops in this file (which need a simple contiguous layout to hand
      * `m.raw` to a vectorized loop), it needs no `hasSimpleContiguousMemoryLayout` guard.
      *
      * `op` must be commutative and associative, as max, min, sum and product are, because elements are combined in
      * whichever order suits `m`'s layout. Floating-point sums and products are so only up to rounding, so two layouts
      * of the same matrix can differ in the last bits.
      */
    private inline def reduceAlongDimension(
        dim: DimensionExtender,
        inline op: (Double, Double) => Double,
        inline initial: Double
    ): Matrix[Double] =
      val whichDim = dim.asInt
      val newShape = m.shape match
        case (r, _) if whichDim == 1 => (r, 1)
        case (_, c) if whichDim == 0 => (1, c)
        case _                       => throw InvalidDimensionException(whichDim)

      val newArr = new Array[Double](newShape._1 * newShape._2)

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

      Matrix[Double](newArr, newShape)
    end reduceAlongDimension

    /** The largest element of each row or of each column. NaN wherever there is one in that row or column, and
      * `-Infinity` for an empty one. `m.max` without a dimension is the largest of all.
      *
      * For the largest element of each position in two matrices, use [[maximum]].
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0, 2.0, 3.0), Array(4.0, 5.0, 6.0))
      * m.max(Dimension.Rows) // => [[3.0], [6.0]]
      * m.max(Dimension.Cols) // => [[4.0, 5.0, 6.0]]
      * }}}
      *
      * @param dim
      *   `Dimension.Rows` (or 1) for one result per row, as a `rows x 1` matrix, or `Dimension.Cols` (or 0) for one per
      *   column, as a `1 x cols` matrix
      * @throws InvalidDimensionException
      *   for any other number
      */
    def max(dim: DimensionExtender): Matrix[Double] =
      reduceAlongDimension(dim, math.max, Double.NegativeInfinity)
    end max

    /** The smallest element of each row or of each column. NaN wherever there is one in that row or column, and
      * `Infinity` for an empty one.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0, 2.0, 3.0), Array(4.0, 5.0, 6.0))
      * m.min(Dimension.Rows) // => [[1.0], [4.0]]
      * m.min(Dimension.Cols) // => [[1.0, 2.0, 3.0]]
      * }}}
      *
      * @param dim
      *   `Dimension.Rows` (or 1) for one result per row, as a `rows x 1` matrix, or `Dimension.Cols` (or 0) for one per
      *   column, as a `1 x cols` matrix
      * @throws InvalidDimensionException
      *   for any other number
      */
    def min(dim: DimensionExtender): Matrix[Double] =
      reduceAlongDimension(dim, math.min, Double.PositiveInfinity)
    end min

    /** The sum of each row or of each column, as a matrix.
      *
      * `Dimension.Rows` and `Dimension.Cols` name what there is a result for. A plain number is instead the axis that
      * the sum removes, as in NumPy and for `NDArray`, so `m.sum(0)` adds up each column. Unlike them, the result is
      * still a matrix, as with `keepdims=True` in NumPy.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0, 2.0, 3.0), Array(4.0, 5.0, 6.0))
      * m.sum(Dimension.Rows) // => [[6.0], [15.0]]
      * m.sum(Dimension.Cols) // => [[5.0, 7.0, 9.0]]
      * m.sum(0) // => [[5.0, 7.0, 9.0]]
      * m.sum(2) // throws InvalidDimensionException
      * }}}
      *
      * @param dim
      *   `Dimension.Rows` (or 1) for one result per row, as a `rows x 1` matrix, or `Dimension.Cols` (or 0) for one per
      *   column, as a `1 x cols` matrix
      * @throws InvalidDimensionException
      *   for any other number
      */
    def sum(dim: DimensionExtender): Matrix[Double] =
      reduceAlongDimension(dim, _ + _, 0.0)
    end sum

    /** The product of each row or of each column, as a matrix. 1 for an empty one.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0, 2.0, 3.0), Array(4.0, 5.0, 6.0))
      * m.product(Dimension.Rows) // => [[6.0], [120.0]]
      * m.product(Dimension.Cols) // => [[4.0, 10.0, 18.0]]
      * }}}
      *
      * @param dim
      *   `Dimension.Rows` (or 1) for one result per row, as a `rows x 1` matrix, or `Dimension.Cols` (or 0) for one per
      *   column, as a `1 x cols` matrix
      * @throws InvalidDimensionException
      *   for any other number
      */
    def product(dim: DimensionExtender): Matrix[Double] =
      reduceAlongDimension(dim, _ * _, 1.0)
    end product

    /** The mean of each row or of each column, as a matrix. NaN for an empty one.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0, 2.0, 3.0), Array(4.0, 5.0, 6.0))
      * m.mean(Dimension.Rows) // => [[2.0], [5.0]]
      * m.mean(Dimension.Cols) // => [[2.5, 3.5, 4.5]]
      *
      * val noRows = Matrix(Array.empty[Double], 0, 3)
      * noRows.mean(Dimension.Rows).shape // => (0, 1)
      * noRows.mean(Dimension.Cols) // => [[NaN, NaN, NaN]]
      * }}}
      *
      * @param dim
      *   `Dimension.Rows` (or 1) for one result per row, as a `rows x 1` matrix, or `Dimension.Cols` (or 0) for one per
      *   column, as a `1 x cols` matrix
      * @throws InvalidDimensionException
      *   for any other number
      */
    def mean(dim: DimensionExtender): Matrix[Double] =
      val s = sum(dim) // rejects any other dimension
      // The length of the collapsed axis. Not `m.numel / s.numel`: both are 0 if there are no results.
      val n = if dim.asInt == 1 then m.cols else m.rows
      s / n.toDouble
    end mean

    // inline def - : Matrix[Double] =
    //   Matrix(vecxt.doublearrays.*(m.raw)(-1), m.shape)

    /** The sum of the main diagonal of a square matrix.
      *
      * {{{
      * Matrix.fromRows(Array(1.0, 2.0), Array(3.0, 4.0)).trace // => 5.0
      * Matrix.ones[Double]((2, 3)).trace // throws IllegalArgumentException
      * }}}
      *
      * @throws java.lang.IllegalArgumentException
      *   if the matrix is not square
      */
    @HotPath
    def trace =
      if m.shape(0) != m.shape(1) then throw new IllegalArgumentException("Matrix must be square")
      end if
      vecxt.doublearrays.sum(m.diag) // not `m.diag.sum`: shadowed here, so it boxes via `Numeric`
    end trace

    /** The sum of all elements. 0 if there are none.
      *
      * The order of addition depends on the layout, so a view and a copy of it can differ in the last bits.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0, 2.0, 3.0), Array(4.0, 5.0, 6.0))
      * m.sum // => 21.0
      * m(0, ::).sum // => 6.0
      * }}}
      */
    def sum: Double = sumSIMD

    /** The same as [[sum]], which is the one to use. It is vectorised only for a dense matrix on the JVM.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0, 2.0, 3.0), Array(4.0, 5.0, 6.0))
      * m.sumSIMD // => 21.0
      * }}}
      */
    @HotPath
    def sumSIMD: Double =
      if m.hasSimpleContiguousMemoryLayout then vecxt.doublearrays.sum(m.raw)
      else
        var acc = 0.0
        m.layout.foreach2D { (i, j) =>
          val idx = m.layout.linearIndex(i, j)
          acc += m.raw(idx)
        }
        acc
      end if
    end sumSIMD

    /** The Frobenius norm: the square root of the sum of the squares of all elements. This is not the spectral norm,
      * which is the largest singular value. `m.norm(Dimension.Rows)` gives the norm of each row.
      *
      * Caveat: the squares can overflow or underflow. With elements above about 1e154 in size the result can be
      * `Infinity`, even if the norm itself would fit in a `Double`.
      *
      * {{{
      * Matrix.fromRows(Array(1.0, 2.0), Array(2.0, 4.0)).norm // => 5.0
      * }}}
      */
    @HotPath
    def norm: Double =
      if m.hasSimpleContiguousMemoryLayout then vecxt.all.norm(m.raw)
      else
        var acc = 0.0
        m.layout.foreach2D { (i, j) =>
          val idx = m.layout.linearIndex(i, j)
          acc += m.raw(idx) * m.raw(idx)
        }
        Math.sqrt(acc)
      end if
    end norm

    // Note: det method is provided by platform-specific implementations
    // See: vecxt.JvmDeterminant (JVM with SIMD) and vecxt.JsNativeDeterminant (JS/Native)

    // inline def >=(d: Double): Matrix[Boolean] =

    // inline def >=(d: Double): Matrix[Boolean] =
    //   Matrix[Boolean](m.raw >= d, m.shape)

    // inline def >(d: Double): Matrix[Boolean] =
    //   Matrix(m.raw.gt(d), m.shape)
  // inline def <=(d: Double): Matrix[Boolean] =
  //   Matrix(m.raw.lte(d), m.shape)
  // inline def <(d: Double): Matrix[Boolean] =
  //   Matrix(m.raw.lt(d), m.shape)
  end extension
end DoubleMatrix
