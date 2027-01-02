package vecxt

import scala.annotation.targetName

import vecxt.JvmIntMatrix.*
import vecxt.MatrixHelper.*
import vecxt.MatrixInstance.*
import vecxt.MatrixNDArrayBridge.*
import vecxt.matrix.*

/** Operations on `Matrix[Int]` which are the same on every platform: the matrix product, division by a number,
  * comparisons with a number, masking, and reductions to one number. They are available after `import vecxt.all.*`.
  *
  * The matrix product runs on `IntGemm`, which each platform supplies. Reductions along a dimension, and the in-place
  * mask `*:*=`, are in [[JvmIntMatrix]]. Despite its name, that exists on every platform too.
  *
  * Every operation here accepts a view.
  *
  * {{{
  * val m = Matrix.fromRows(Array(1, 2, 3), Array(4, 5, 6))
  * m.sum // => 21
  * m >= 3 // => [[false, false, true], [true, true, true]]
  * m *:* (m >= 3) // => [[0, 0, 3], [4, 5, 6]]
  * m / 2.0 // => [[0.5, 1.0, 1.5], [2.0, 2.5, 3.0]]
  * }}}
  */
object IntMatrix:
  export vecxt.IntMatmulGuards.*

  extension (m: Matrix[Int])

    /** Matrix product. See [[matmulInPlace!]] for how overflow behaves. */
    @targetName("matmulIntOperator")
    def @@(b: Matrix[Int]): Matrix[Int] = m.matmul(b)

    /** Matrix product, as a new dense column-major matrix. See [[matmulInPlace!]] for how overflow behaves. */
    @targetName("matmulInt")
    def matmul(b: Matrix[Int]): Matrix[Int] =
      dimMatCheck(m, b)
      val out = Matrix[Int](new Array[Int](m.rows * b.cols), m.rows, b.cols)
      m.`matmulInPlace!`(b, out, 1, 1) // `out` is already zero, so accumulate rather than clear it again
      out
    end matmul

    /** Writes `alpha * (m @@ b) + beta * c` into `c` in place.
      *
      * '''Overflow wraps silently''', as it does everywhere else for `Int`: every entry is the exact answer modulo
      * 2^32, on every platform. If an entry may leave the `Int` range, multiply as `Matrix[Double]`, which is exact up
      * to 2^53.
      *
      * Unlike the `Double` and `Float` versions, which are limited to what BLAS can address, `m` and `b` may have any
      * layout. `c` must be shaped `(m.rows, b.cols)`, be dense column-major, and not share storage with `m` or `b`.
      * `beta == 0` overwrites `c`.
      */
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

    /** Divides every element by `d`, as a new `Matrix[Double]`. The elements are converted first, so nothing is
      * truncated.
      *
      * {{{
      * Matrix.fromRows(Array(1, 2), Array(3, 4)) / 2.0 // => [[0.5, 1.0], [1.5, 2.0]]
      * }}}
      */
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
