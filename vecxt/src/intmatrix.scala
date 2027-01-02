package vecxt

import vecxt.annotations.HotPath

import scala.annotation.targetName

import vecxt.JvmIntMatrix.*
import vecxt.MatrixInstance.*
import vecxt.MatrixNDArrayBridge.*
import vecxt.matrix.*
import vecxt.matrixUtil.*
import vecxt.ndarray.*

/** Operations on `Matrix[Int]` which are the same on every platform: the matrix product, element-wise arithmetic,
  * division by a number, comparisons with a number, masking, and reductions to one number. They are available after
  * `import vecxt.all.*`.
  *
  * The matrix product runs on `IntGemm`, which each platform supplies. Reductions along a dimension, and the in-place
  * mask `*:*=`, are in [[JvmIntMatrix]]. Despite its name, that exists on every platform too.
  *
  * `+`, `-` and `*` work element by element, on two matrices of the same shape or on a matrix and a number. Nothing is
  * broadcast, and '''overflow wraps silently'''. `*` is not the matrix product: that is `@@`.
  *
  * Every operation here accepts a view. One that changes a matrix in place, such as `+=`, writes through a view to the
  * matrix it came from.
  *
  * {{{
  * val m = Matrix.fromRows(Array(1, 2, 3), Array(4, 5, 6))
  * m @@ m.T // => [[14, 32], [32, 77]]
  * m.sum // => 21
  * m >= 3 // => [[false, false, true], [true, true, true]]
  * m *:* (m >= 3) // => [[0, 0, 3], [4, 5, 6]]
  * m / 2.0 // => [[0.5, 1.0, 1.5], [2.0, 2.5, 3.0]]
  * m + m // => [[2, 4, 6], [8, 10, 12]]
  * 10 - m // => [[9, 8, 7], [6, 5, 4]]
  * }}}
  */
object IntMatrix:
  export vecxt.IntMatmulGuards.*
  export vecxt.IntMatrixGuards.*

  /** Runs `f` on `m` as an `NDArray`, so that the result has the orientation of `m`. An `NDArray` result is always
    * column-major, so a row-major matrix goes through its transpose, as must any other operand in `f`.
    */
  private inline def oriented(m: Matrix[Int])(inline f: (Matrix[Int] => NDArray[Int]) => NDArray[Int]): Matrix[Int] =
    if m.layout.unitStrideAxis == 1 then f(_.T.toNDArray).toMatrix.T
    else f(_.toNDArray).toMatrix

  extension (d: Int)

    /** Adds `d` to every element, as a new matrix. The same as `m + d`. */
    @targetName("intPlusIntMatrix")
    def +(m: Matrix[Int]): Matrix[Int] = m + d

    /** Subtracts every element from `d`, as a new matrix.
      *
      * {{{
      * 10 - Matrix.fromRows(Array(1, 2), Array(3, 4)) // => [[9, 8], [7, 6]]
      * }}}
      */
    @targetName("intMinusIntMatrix")
    def -(m: Matrix[Int]): Matrix[Int] = oriented(m)(nd => NDArrayIntOps.-(d)(nd(m)))

    /** Multiplies every element by `d`, as a new matrix. The same as `m * d`. */
    @targetName("intTimesIntMatrix")
    def *(m: Matrix[Int]): Matrix[Int] = m * d
  end extension

  extension (m: Matrix[Int])

    /** Matrix product, as a new dense column-major matrix. The same as [[matmul]]. An entry that leaves the `Int` range
      * wraps silently.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1, 2, 3), Array(4, 5, 6))
      * m @@ m.T // => [[14, 32], [32, 77]]
      * m @@ m // throws MatrixDimensionMismatch
      * Matrix(Array(Int.MaxValue), 1, 1) @@ Matrix(Array(2), 1, 1) // => [[-2]]
      * }}}
      *
      * @throws MatrixDimensionMismatch
      *   if `m.cols != b.rows`
      */
    @targetName("matmulIntOperator")
    def @@(b: Matrix[Int]): Matrix[Int] = m.matmul(b)

    /** Matrix product, as a new dense column-major matrix of shape `(m.rows, b.cols)`. See `matmulInPlace!` for how
      * overflow behaves.
      *
      * Either operand may be a view of any layout, and may be empty.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1, 2, 3), Array(4, 5, 6))
      * val b = Matrix.fromRows(Array(1, 0), Array(0, 1), Array(1, 1))
      * m.matmul(b) // => [[4, 5], [10, 11]]
      * m(::, Array(2, 0)).matmul(m) // => [[7, 11, 15], [22, 32, 42]]
      * }}}
      *
      * @throws MatrixDimensionMismatch
      *   if `m.cols != b.rows`
      */
    @targetName("matmulInt")
    def matmul(b: Matrix[Int]): Matrix[Int] =
      dimMatCheck(m, b)
      val out = Matrix[Int](new Array[Int](m.rows * b.cols), m.rows, b.cols)
      m.`matmulInPlace!`(b, out, 1, 1) // `out` is already zero, so accumulate rather than clear it again
      out
    end matmul

    /** Writes `alpha * (m @@ b) + beta * c` into `c` in place. Unlike the `Double` version, `alpha` and `beta` have no
      * defaults.
      *
      * '''Overflow wraps silently''', as it does everywhere else for `Int`: every entry is the exact answer modulo
      * 2^32, on every platform. If an entry may leave the `Int` range, multiply as `Matrix[Double]`, which is exact up
      * to 2^53.
      *
      * `m` and `b` may have any layout. `c` must be shaped `(m.rows, b.cols)` and be dense column-major. It must not
      * share storage with `m` or `b`, which is not checked.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1, 2, 3), Array(4, 5, 6))
      * val c = Matrix.fill(100, (2, 2))
      * m.`matmulInPlace!`(m.T, c, 1, 1)
      * c // => [[114, 132], [132, 177]]
      * m.`matmulInPlace!`(m.T, c, -1, 0)
      * c // => [[-14, -32], [-32, -77]]
      * }}}
      *
      * @param alpha
      *   the factor for the product
      * @param beta
      *   the factor for the old contents of `c`: 0 overwrites them, and 1 adds to them
      * @throws MatrixDimensionMismatch
      *   if `m.cols != b.rows`, or `c` has the wrong shape
      * @throws UnsupportedLayoutException
      *   if `c` is not dense column-major
      */
    @HotPath
    @targetName("matmulIntInPlace")
    def `matmulInPlace!`(b: Matrix[Int], c: Matrix[Int], alpha: Int, beta: Int): Unit =
      dimMatCheck(m, b)
      matmulOutputCheck(m, b, c)

      if beta != 1 then
        var i = 0
        while i < c.numel do
          c.raw(i) *= beta
          i += 1
        end while
      end if

      IntGemm(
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
        c.raw,
        c.offset
      )
    end `matmulInPlace!`

    /** Adds `other`, element by element, as a new matrix.
      *
      * {{{
      * val a = Matrix.fromRows(Array(1, 5), Array(3, 4))
      * val b = Matrix.fromRows(Array(2, 5), Array(1, 8))
      * a + b // => [[3, 10], [4, 12]]
      * }}}
      *
      * @throws MatrixDimensionMismatch
      *   if the shapes differ. A single row or column is not broadcast.
      */
    @targetName("intMatrixPlusMatrix")
    def +(other: Matrix[Int]): Matrix[Int] =
      sameDimMatCheck(m, other)
      oriented(m)(nd => NDArrayIntOps.+(nd(m))(nd(other)))
    end +

    /** The same as `+` with a matrix. */
    @targetName("intMatrixPlusMatrixAlias")
    def +:+(other: Matrix[Int]): Matrix[Int] = m + other

    /** Adds `d` to every element, as a new matrix.
      *
      * {{{
      * Matrix.fromRows(Array(1, 2), Array(3, 4)) + 2 // => [[3, 4], [5, 6]]
      * }}}
      */
    @targetName("intMatrixPlusNumber")
    def +(d: Int): Matrix[Int] = oriented(m)(nd => NDArrayIntOps.+(nd(m))(d))

    /** Subtracts `other`, element by element, as a new matrix.
      *
      * {{{
      * val a = Matrix.fromRows(Array(1, 5), Array(3, 4))
      * val b = Matrix.fromRows(Array(2, 5), Array(1, 8))
      * a - b // => [[-1, 0], [2, -4]]
      * }}}
      *
      * @throws MatrixDimensionMismatch
      *   if the shapes differ. A single row or column is not broadcast.
      */
    @targetName("intMatrixMinusMatrix")
    def -(other: Matrix[Int]): Matrix[Int] =
      sameDimMatCheck(m, other)
      oriented(m)(nd => NDArrayIntOps.-(nd(m))(nd(other)))
    end -

    /** The same as `-` with a matrix. */
    @targetName("intMatrixMinusMatrixAlias")
    def -:-(other: Matrix[Int]): Matrix[Int] = m - other

    /** Subtracts `d` from every element, as a new matrix.
      *
      * {{{
      * Matrix.fromRows(Array(1, 2), Array(3, 4)) - 2 // => [[-1, 0], [1, 2]]
      * }}}
      */
    @targetName("intMatrixMinusNumber")
    def -(d: Int): Matrix[Int] = oriented(m)(nd => NDArrayIntOps.-(nd(m))(d))

    /** Multiplies by `other`, element by element, as a new matrix. This is not the matrix product: for that, use `@@`.
      *
      * {{{
      * val a = Matrix.fromRows(Array(1, 5), Array(3, 4))
      * val b = Matrix.fromRows(Array(2, 5), Array(1, 8))
      * a * b // => [[2, 25], [3, 32]]
      * }}}
      *
      * @throws MatrixDimensionMismatch
      *   if the shapes differ. A single row or column is not broadcast.
      */
    @targetName("intMatrixTimesMatrix")
    def *(other: Matrix[Int]): Matrix[Int] =
      sameDimMatCheck(m, other)
      oriented(m)(nd => NDArrayIntOps.*(nd(m))(nd(other)))
    end *

    /** The same as `*` with a matrix. */
    @targetName("intMatrixTimesMatrixAlias")
    def hadamard(other: Matrix[Int]): Matrix[Int] = m * other

    /** Multiplies every element by `d`, as a new matrix.
      *
      * {{{
      * Matrix.fromRows(Array(1, 2), Array(3, 4)) * 2 // => [[2, 4], [6, 8]]
      * }}}
      */
    @targetName("intMatrixTimesNumber")
    def *(d: Int): Matrix[Int] = oriented(m)(nd => NDArrayIntOps.*(nd(m))(d))

    /** The negative of every element, as a new matrix. `Int.MinValue` stays as it is, because its negative is not an
      * `Int`.
      *
      * {{{
      * -Matrix.fromRows(Array(1, -2)) // => [[-1, 2]]
      * }}}
      */
    @targetName("intMatrixNegate")
    def unary_- : Matrix[Int] = oriented(m)(nd => NDArrayIntOps.neg(nd(m)))

    /** Adds `other` to this matrix, element by element, in place. The two may share storage, as in `m += m.T`.
      *
      * {{{
      * val a = Matrix.fromRows(Array(1, 5), Array(3, 4))
      * a += Matrix.fromRows(Array(2, 5), Array(1, 8))
      * a // => [[3, 10], [4, 12]]
      * }}}
      *
      * @throws MatrixDimensionMismatch
      *   if the shapes differ. A single row or column is not broadcast.
      * @throws UnsupportedLayoutException
      *   if this matrix repeats a row or a column
      */
    @targetName("intMatrixPlusMatrixInPlace")
    def +=(other: Matrix[Int]): Unit =
      inPlaceMatCheck(m)
      sameDimMatCheck(m, other)
      if m.hasSimpleContiguousMemoryLayout && sameDenseElementWiseMemoryLayoutCheck(m, other) then
        if m.numel > 0 then ElementwiseRuns.add(m.raw, 0, 1, other.raw, 0, 1, m.raw, 0, m.numel)
        end if
      else MatrixForwarding.assign(m, m + other) // the operands may overlap, so work out the result first
      end if
    end +=

    /** Adds `d` to every element, in place.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1, 2), Array(3, 4))
      * m += 2
      * m // => [[3, 4], [5, 6]]
      * }}}
      *
      * @throws UnsupportedLayoutException
      *   if this matrix repeats a row or a column
      */
    @HotPath
    @targetName("intMatrixPlusNumberInPlace")
    def +=(d: Int): Unit =
      inPlaceMatCheck(m)
      if m.hasSimpleContiguousMemoryLayout then
        if m.numel > 0 then ElementwiseRuns.add(m.raw, 0, 1, Array(d), 0, 0, m.raw, 0, m.numel)
        end if
      else
        m.layout.foreach2D { (i, j) =>
          m.raw(m.layout.linearIndex(i, j)) += d
        }
      end if
    end +=

    /** Subtracts `other` from this matrix, element by element, in place. The two may share storage, as in `m -= m.T`.
      *
      * {{{
      * val a = Matrix.fromRows(Array(1, 5), Array(3, 4))
      * a -= Matrix.fromRows(Array(2, 5), Array(1, 8))
      * a // => [[-1, 0], [2, -4]]
      * }}}
      *
      * @throws MatrixDimensionMismatch
      *   if the shapes differ. A single row or column is not broadcast.
      * @throws UnsupportedLayoutException
      *   if this matrix repeats a row or a column
      */
    @targetName("intMatrixMinusMatrixInPlace")
    def -=(other: Matrix[Int]): Unit =
      inPlaceMatCheck(m)
      sameDimMatCheck(m, other)
      if m.hasSimpleContiguousMemoryLayout && sameDenseElementWiseMemoryLayoutCheck(m, other) then
        if m.numel > 0 then ElementwiseRuns.subtract(m.raw, 0, 1, other.raw, 0, 1, m.raw, 0, m.numel)
        end if
      else MatrixForwarding.assign(m, m - other) // the operands may overlap, so work out the result first
      end if
    end -=

    /** Subtracts `d` from every element, in place.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1, 2), Array(3, 4))
      * m -= 2
      * m // => [[-1, 0], [1, 2]]
      * }}}
      *
      * @throws UnsupportedLayoutException
      *   if this matrix repeats a row or a column
      */
    @HotPath
    @targetName("intMatrixMinusNumberInPlace")
    def -=(d: Int): Unit =
      inPlaceMatCheck(m)
      if m.hasSimpleContiguousMemoryLayout then
        if m.numel > 0 then ElementwiseRuns.subtract(m.raw, 0, 1, Array(d), 0, 0, m.raw, 0, m.numel)
        end if
      else
        m.layout.foreach2D { (i, j) =>
          m.raw(m.layout.linearIndex(i, j)) -= d
        }
      end if
    end -=

    /** Multiplies this matrix by `other`, element by element, in place. This is not the matrix product. The two may
      * share storage, as in `m *= m.T`.
      *
      * {{{
      * val a = Matrix.fromRows(Array(1, 5), Array(3, 4))
      * a *= Matrix.fromRows(Array(2, 5), Array(1, 8))
      * a // => [[2, 25], [3, 32]]
      * }}}
      *
      * @throws MatrixDimensionMismatch
      *   if the shapes differ. A single row or column is not broadcast.
      * @throws UnsupportedLayoutException
      *   if this matrix repeats a row or a column
      */
    @targetName("intMatrixTimesMatrixInPlace")
    def *=(other: Matrix[Int]): Unit =
      inPlaceMatCheck(m)
      sameDimMatCheck(m, other)
      if m.hasSimpleContiguousMemoryLayout && sameDenseElementWiseMemoryLayoutCheck(m, other) then
        if m.numel > 0 then ElementwiseRuns.multiply(m.raw, 0, 1, other.raw, 0, 1, m.raw, 0, m.numel)
        end if
      else MatrixForwarding.assign(m, m * other) // the operands may overlap, so work out the result first
      end if
    end *=

    /** Multiplies every element by `d`, in place.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1, 2), Array(3, 4))
      * m *= 2
      * m // => [[2, 4], [6, 8]]
      * }}}
      *
      * @throws UnsupportedLayoutException
      *   if this matrix repeats a row or a column
      */
    @HotPath
    @targetName("intMatrixTimesNumberInPlace")
    def *=(d: Int): Unit =
      inPlaceMatCheck(m)
      if m.hasSimpleContiguousMemoryLayout then
        if m.numel > 0 then ElementwiseRuns.multiply(m.raw, 0, 1, Array(d), 0, 0, m.raw, 0, m.numel)
        end if
      else
        m.layout.foreach2D { (i, j) =>
          m.raw(m.layout.linearIndex(i, j)) *= d
        }
      end if
    end *=

    /** Divides every element by `d`, as a new `Matrix[Double]`. The elements are converted first, so nothing is
      * truncated.
      *
      * {{{
      * Matrix.fromRows(Array(1, 2), Array(3, 4)) / 2.0 // => [[0.5, 1.0], [1.5, 2.0]]
      * }}}
      */
    @HotPath
    @targetName("intMatrixDivDouble")
    def /(d: Double): Matrix[Double] =
      if m.hasSimpleContiguousMemoryLayout then Matrix[Double](vecxt.intarrays./(m.raw)(d), m.layout)
      else
        val newArr = new Array[Double](m.numel)
        m.layout.foreach2D { (i, j) =>
          newArr(i + j * m.rows) = m.raw(m.layout.linearIndex(i, j)) / d
        }
        Matrix[Double](newArr, m.rows, m.cols)
    end /

    /** Divides every element by `d`, as a new `Matrix[Float]`. The elements are converted first, so nothing is
      * truncated.
      *
      * {{{
      * Matrix.fromRows(Array(1, 2), Array(3, 4)) / 2.0f // => [[0.5, 1.0], [1.5, 2.0]]
      * }}}
      */
    @HotPath
    @targetName("intMatrixDivFloat")
    def /(d: Float): Matrix[Float] =
      if m.hasSimpleContiguousMemoryLayout then Matrix[Float](vecxt.intarrays./(m.raw)(d), m.layout)
      else
        val newArr = new Array[Float](m.numel)
        m.layout.foreach2D { (i, j) =>
          newArr(i + j * m.rows) = m.raw(m.layout.linearIndex(i, j)) / d
        }
        Matrix[Float](newArr, m.rows, m.cols)
    end /

    /** A Boolean matrix that is true where an element is greater than or equal to `d`.
      *
      * {{{
      * Matrix.fromRows(Array(1, 2), Array(3, 4)) >= 3 // => [[false, false], [true, true]]
      * }}}
      */
    def >=(d: Int): Matrix[Boolean] =
      if m.hasSimpleContiguousMemoryLayout then Matrix[Boolean](vecxt.intarrays.>=(m.raw)(d), m.layout)
      else NDArrayIntOps.>=(m.toNDArray)(d).toMatrix

    /** A Boolean matrix that is true where an element is greater than `d`.
      *
      * {{{
      * Matrix.fromRows(Array(1, 2), Array(3, 4)) > 3 // => [[false, false], [false, true]]
      * }}}
      */
    def >(d: Int): Matrix[Boolean] =
      if m.hasSimpleContiguousMemoryLayout then Matrix[Boolean](vecxt.intarrays.>(m.raw)(d), m.layout)
      else NDArrayIntOps.>(m.toNDArray)(d).toMatrix

    /** A Boolean matrix that is true where an element is less than or equal to `d`.
      *
      * {{{
      * Matrix.fromRows(Array(1, 2), Array(3, 4)) <= 3 // => [[true, true], [true, false]]
      * }}}
      */
    def <=(d: Int): Matrix[Boolean] =
      if m.hasSimpleContiguousMemoryLayout then Matrix[Boolean](vecxt.intarrays.<=(m.raw)(d), m.layout)
      else NDArrayIntOps.<=(m.toNDArray)(d).toMatrix

    /** A Boolean matrix that is true where an element is less than `d`.
      *
      * {{{
      * Matrix.fromRows(Array(1, 2), Array(3, 4)) < 3 // => [[true, true], [false, false]]
      * }}}
      */
    def <(d: Int): Matrix[Boolean] =
      if m.hasSimpleContiguousMemoryLayout then Matrix[Boolean](vecxt.intarrays.<(m.raw)(d), m.layout)
      else NDArrayIntOps.<(m.toNDArray)(d).toMatrix

    /** A new matrix that keeps `m(i, j)` where `bmat(i, j)` is true, and is zero elsewhere.
      *
      * A comparison needs parentheses here, because `*:*` binds tighter than `>`.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1, 2), Array(3, 4))
      * m *:* (m > 1) // => [[0, 2], [3, 4]]
      * }}}
      *
      * @throws vecxt.MatrixDimensionMismatch
      *   if the shapes differ
      */
    @targetName("intMatrixMask")
    def *:*(bmat: Matrix[Boolean]): Matrix[Int] =
      sameDimMatCheck(m, bmat)
      // Keep the orientation of `m`: if `bmat` has the same one, `*:*=` can then take its fast path.
      val copy = m.deepCopy(asRowMajor = m.isDenseRowMajor)
      copy *:*= bmat
      copy
    end *:*

    /** The sum of all elements. 0 if there are none. A sum that leaves the `Int` range wraps silently.
      *
      * {{{
      * Matrix.fromRows(Array(1, 2), Array(3, 4)).sum // => 10
      * }}}
      */
    @targetName("intMatrixSumAll")
    def sum: Int = NDArrayIntReductions.sum(m.toNDArray)

    /** The largest element. `Int.MinValue` if there are none.
      *
      * {{{
      * Matrix.fromRows(Array(1, 2), Array(3, 4)).max // => 4
      * }}}
      */
    @targetName("intMatrixMaxAll")
    def max: Int = NDArrayIntReductions.max(m.toNDArray)

    /** The smallest element. `Int.MaxValue` if there are none.
      *
      * {{{
      * Matrix.fromRows(Array(1, 2), Array(3, 4)).min // => 1
      * }}}
      */
    @targetName("intMatrixMinAll")
    def min: Int = NDArrayIntReductions.min(m.toNDArray)

    /** The product of all elements. 1 if there are none. A product that leaves the `Int` range wraps silently.
      *
      * {{{
      * Matrix.fromRows(Array(1, 2), Array(3, 4)).product // => 24
      * }}}
      */
    @targetName("intMatrixProductAll")
    def product: Int = NDArrayIntReductions.product(m.toNDArray)

  end extension
end IntMatrix
