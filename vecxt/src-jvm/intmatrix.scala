package vecxt

import scala.annotation.targetName

import vecxt.MatrixInstance.*
import vecxt.dimensionExtender.DimensionExtender.*
import vecxt.intarrays.*
import vecxt.matrix.*

import jdk.incubator.vector.IntVector
import jdk.incubator.vector.VectorMask

/** Operations on `Matrix[Int]`: division, comparisons, masks, and reductions along a dimension. Use them through
  * `vecxt.all`. The matrix product is in [[IntMatrix]].
  *
  * '''Only the reductions exist on JS and Native.''' In code for all platforms, go through `toNDArray`, which has the
  * comparisons everywhere.
  *
  * Every operation accepts a view. Like the `Double` ones, those that return a new element-wise result currently throw
  * [[InvalidMatrix]] for a matrix with no elements.
  *
  * {{{
  * val m = Matrix.fromRows(Array(1, 2, 3), Array(4, 5, 6))
  * m >= 3 // => [[false, false, true], [true, true, true]]
  * (m.toNDArray >= 3).toMatrix // => [[false, false, true], [true, true, true]]
  * m.T.sum(Dimension.Rows) // => [[5], [7], [9]]
  * }}}
  */
object JvmIntMatrix:
  extension (m: Matrix[Int])

    // The six scalar ops below share one shape, mirroring `JvmFloatMatrix`'s equivalents: a whole-array SIMD fast path
    // when the backing array already holds exactly the elements in order, and otherwise an elementwise `foreach2D`
    // read through `linearIndex`, which is valid for any offset/stride.
    //
    // Note the two branches disagree on the result's storage order, exactly as the Float versions do: the fast path
    // reuses `m.layout` (so a dense row-major input yields a row-major result), while the elementwise branch
    // normalises to column-major. Both describe the same logical matrix — `foreach2D` visits every (i, j) once and
    // the destination index is computed explicitly — so this is a storage difference, not a correctness one.

    /** Every element divided by `d`, as a new `Matrix[Double]`. '''JVM only.''' This is never integer division.
      * Dividing by zero gives an infinity, or NaN for `0 / 0.0`, and does not throw.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1, 2, 3), Array(4, 5, 6))
      * m / 2.0 // => [[0.5, 1.0, 1.5], [2.0, 2.5, 3.0]]
      * }}}
      */
    @scala.annotation.targetName("intMatrixDivDouble")
    def /(d: Double): Matrix[Double] =
      if m.hasSimpleContiguousMemoryLayout then
        val i: Array[Int] = m.raw
        Matrix[Double](vecxt.intarrays./(i)(d), m.layout)
      else
        val newArr = Array.ofDim[Double](m.numel)
        m.layout.foreach2D { (i, j) =>
          val srcIdx = m.layout.linearIndex(i, j)
          newArr(i + j * m.rows) = m.raw(srcIdx) / d
        }
        Matrix[Double](newArr, m.rows, m.cols)
    end /

    /** Every element divided by `d`, as a new `Matrix[Float]`. '''JVM only.''' An element above 2^24 in size may be
      * rounded, because not every such `Int` is a `Float`.
      *
      * An `Int` divisor also picks this form, and not the `Double` one.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1, 2, 3), Array(4, 5, 6))
      * m / 2.0f // => [[0.5, 1.0, 1.5], [2.0, 2.5, 3.0]]
      * (m / 2).elementClass // => float
      * }}}
      */
    @scala.annotation.targetName("intMatrixDivFloat")
    def /(d: Float): Matrix[Float] =
      if m.hasSimpleContiguousMemoryLayout then
        val i: Array[Int] = m.raw
        Matrix[Float](vecxt.intarrays./(i)(d), m.layout)
      else
        val newArr = Array.ofDim[Float](m.numel)
        m.layout.foreach2D { (i, j) =>
          val srcIdx = m.layout.linearIndex(i, j)
          newArr(i + j * m.rows) = m.raw(srcIdx) / d
        }
        Matrix[Float](newArr, m.rows, m.cols)
    end /

    /** True where the element is greater than or equal to `d`, as a new matrix of the same shape. '''JVM only.'''
      *
      * {{{
      * val m = Matrix.fromRows(Array(1, 2, 3), Array(4, 5, 6))
      * m >= 3 // => [[false, false, true], [true, true, true]]
      * (m >= 3).trues // => 4
      * }}}
      */
    def >=(d: Int): Matrix[Boolean] =
      if m.hasSimpleContiguousMemoryLayout then
        val i: Array[Int] = m.raw
        Matrix[Boolean](m.raw.gte(d), m.layout)
      else
        val newArr = Array.ofDim[Boolean](m.numel)
        m.layout.foreach2D { (i, j) =>
          val srcIdx = m.layout.linearIndex(i, j)
          newArr(i + j * m.rows) = m.raw(srcIdx) >= d
        }
        Matrix[Boolean](newArr, m.rows, m.cols)
    end >=

    /** True where the element is greater than `d`, as a new matrix of the same shape. '''JVM only.'''
      *
      * {{{
      * val m = Matrix.fromRows(Array(1, 2, 3), Array(4, 5, 6))
      * m > 3 // => [[false, false, false], [true, true, true]]
      * }}}
      */
    def >(d: Int): Matrix[Boolean] =
      if m.hasSimpleContiguousMemoryLayout then
        val i: Array[Int] = m.raw
        Matrix[Boolean](m.raw.gt(d), m.layout)
      else
        val newArr = Array.ofDim[Boolean](m.numel)
        m.layout.foreach2D { (i, j) =>
          val srcIdx = m.layout.linearIndex(i, j)
          newArr(i + j * m.rows) = m.raw(srcIdx) > d
        }
        Matrix[Boolean](newArr, m.rows, m.cols)
    end >

    /** True where the element is less than or equal to `d`, as a new matrix of the same shape. '''JVM only.'''
      *
      * {{{
      * val m = Matrix.fromRows(Array(1, 2, 3), Array(4, 5, 6))
      * m <= 3 // => [[true, true, true], [false, false, false]]
      * }}}
      */
    def <=(d: Int): Matrix[Boolean] =
      if m.hasSimpleContiguousMemoryLayout then
        val i: Array[Int] = m.raw
        Matrix[Boolean](m.raw.lte(d), m.layout)
      else
        val newArr = Array.ofDim[Boolean](m.numel)
        m.layout.foreach2D { (i, j) =>
          val srcIdx = m.layout.linearIndex(i, j)
          newArr(i + j * m.rows) = m.raw(srcIdx) <= d
        }
        Matrix[Boolean](newArr, m.rows, m.cols)
    end <=

    /** True where the element is less than `d`, as a new matrix of the same shape. '''JVM only.'''
      *
      * {{{
      * val m = Matrix.fromRows(Array(1, 2, 3), Array(4, 5, 6))
      * m < 3 // => [[true, true, false], [false, false, false]]
      * }}}
      */
    def <(d: Int): Matrix[Boolean] =
      if m.hasSimpleContiguousMemoryLayout then
        val i: Array[Int] = m.raw
        Matrix[Boolean](m.raw.lt(d), m.layout)
      else
        val newArr = Array.ofDim[Boolean](m.numel)
        m.layout.foreach2D { (i, j) =>
          val srcIdx = m.layout.linearIndex(i, j)
          newArr(i + j * m.rows) = m.raw(srcIdx) < d
        }
        Matrix[Boolean](newArr, m.rows, m.cols)
    end <

    /** Sets every element to `0` where `bmat` is false, in place. '''JVM only.''' The others are left as they are.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1, 2, 3), Array(4, 5, 6))
      * m *:*= (m > 2)
      * m // => [[0, 0, 3], [4, 5, 6]]
      * }}}
      *
      * @throws MatrixDimensionMismatch
      *   if the shapes differ
      */
    @scala.annotation.targetName("intMatrixMaskInPlace")
    def *:*=(bmat: Matrix[Boolean]): Unit =
      sameDimMatCheck(m, bmat)
      if sameDenseElementWiseMemoryLayoutCheck(m, bmat) then
        val spi = IntVector.SPECIES_PREFERRED
        val spil = spi.length()
        val zero = IntVector.zero(spi)
        var i = 0
        while i < spi.loopBound(m.raw.length) do
          val mask = VectorMask.fromArray(spi, bmat.raw, i)
          zero.blend(IntVector.fromArray(spi, m.raw, i), mask).intoArray(m.raw, i)
          i += spil
        end while
        while i < m.raw.length do
          if !bmat.raw(i) then m.raw.update(i, 0)
          end if
          i += 1
        end while
      else
        m.layout.foreach2D { (i, j) =>
          val mIdx = m.layout.linearIndex(i, j)
          val bIdx = bmat.layout.linearIndex(i, j)
          if !bmat.raw(bIdx) then m.raw(mIdx) = 0
          end if
        }
      end if
    end *:*=

    /** Keeps the elements where `bmat` is true and replaces the others with `0`, as a new matrix. '''JVM only.'''
      *
      * {{{
      * val m = Matrix.fromRows(Array(1, 2, 3), Array(4, 5, 6))
      * m *:* (m > 2) // => [[0, 0, 3], [4, 5, 6]]
      * }}}
      *
      * @throws MatrixDimensionMismatch
      *   if the shapes differ
      */
    @scala.annotation.targetName("intMatrixMask")
    def *:*(bmat: Matrix[Boolean]): Matrix[Int] =
      sameDimMatCheck(m, bmat)
      if sameDenseElementWiseMemoryLayoutCheck(m, bmat) then
        // Preserve m's own orientation: deepCopy defaults to column-major, which would mismatch bmat's
        // orientation whenever m (and hence bmat, per the check above) is dense row-major, sending the
        // `*:*=` below into its slower foreach2D fallback instead of the fast path both were just confirmed to share.
        val copy = m.deepCopy(asRowMajor = m.isDenseRowMajor)
        copy *:*= bmat
        copy
      else
        val newArr = Array.ofDim[Int](m.numel)
        m.layout.foreach2D { (i, j) =>
          val mIdx = m.layout.linearIndex(i, j)
          val bIdx = bmat.layout.linearIndex(i, j)
          newArr(i + j * m.rows) = if bmat.raw(bIdx) then m.raw(mIdx) else 0
        }
        Matrix[Int](newArr, m.rows, m.cols)
      end if
    end *:*

    /** Reduces every row (`dim` 1) or every column (`dim` 0) with `op`, starting from `initial`.
      *
      * Reads every element through `m.layout.linearIndex`, which is just `offset + row * rowStride + col * colStride`,
      * so it is valid for any layout, dense or strided, row-major or column-major. There is no fast path to guard, just
      * this one loop. `foreach2D` picks whichever of row-major/column-major traversal order is cache-friendly for `m`'s
      * own layout. Which order it picks doesn't matter for correctness here, since `op` (max/min/sum/product) is always
      * commutative and associative.
      */
    private inline def reduceAlongDimension(
        dim: DimensionExtender,
        inline op: (Int, Int) => Int,
        inline initial: Int
    ): Matrix[Int] =
      val whichDim = dim.asInt
      val newShape = m.shape match
        case (r, c) if whichDim == 1 => (r, 1)
        case (r, c) if whichDim == 0 => (1, c)
        case _                       => throw InvalidDimensionException(whichDim)

      val newArr = new Array[Int](newShape._1 * newShape._2)

      java.util.Arrays.fill(newArr, initial)
      m.layout.foreach2D { (i, j) =>
        val idx = m.layout.linearIndex(i, j)
        if whichDim == 1 then newArr(i) = op(newArr(i), m.raw(idx))
        end if
        if whichDim == 0 then newArr(j) = op(newArr(j), m.raw(idx))
        end if
      }

      Matrix[Int](newArr, newShape)
    end reduceAlongDimension

    /** The largest element of each row or of each column. `Int.MinValue` for an empty one.
      *
      * Caveat: always give a dimension. There is no whole-matrix form for `Matrix[Int]`, and `m.max` alone compiles to
      * a function rather than a number. `m.toNDArray.max` gives the number.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1, 2, 3), Array(4, 5, 6))
      * m.max(Dimension.Rows) // => [[3], [6]]
      * m.max(Dimension.Cols) // => [[4, 5, 6]]
      * }}}
      *
      * @param dim
      *   `Dimension.Rows` (or 1) for one result per row, as a `rows x 1` matrix, or `Dimension.Cols` (or 0) for one per
      *   column, as a `1 x cols` matrix
      * @throws InvalidDimensionException
      *   for any other number
      */
    @targetName("intMatrixMax")
    def max(dim: DimensionExtender): Matrix[Int] =
      reduceAlongDimension(dim, math.max, Int.MinValue)
    end max

    /** The smallest element of each row or of each column. `Int.MaxValue` for an empty one. As with [[max]], always
      * give a dimension.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1, 2, 3), Array(4, 5, 6))
      * m.min(Dimension.Rows) // => [[1], [4]]
      * m.min(Dimension.Cols) // => [[1, 2, 3]]
      * }}}
      *
      * @param dim
      *   `Dimension.Rows` (or 1) for one result per row, as a `rows x 1` matrix, or `Dimension.Cols` (or 0) for one per
      *   column, as a `1 x cols` matrix
      * @throws InvalidDimensionException
      *   for any other number
      */
    @targetName("intMatrixMin")
    def min(dim: DimensionExtender): Matrix[Int] =
      reduceAlongDimension(dim, math.min, Int.MaxValue)
    end min

    /** The sum of each row or of each column. A sum that leaves the `Int` range wraps silently.
      *
      * `Dimension.Rows` and `Dimension.Cols` name what there is a result for. A plain number is instead the axis that
      * the sum removes, as in NumPy and for `NDArray`, so `m.sum(0)` adds up each column.
      *
      * Caveat: always give a dimension. There is no whole-matrix form for `Matrix[Int]`, and `m.sum` alone compiles to
      * a function rather than a number. `m.toNDArray.sum` gives the number.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1, 2, 3), Array(4, 5, 6))
      * m.sum(Dimension.Rows) // => [[6], [15]]
      * m.sum(Dimension.Cols) // => [[5, 7, 9]]
      * m.sum(0) // => [[5, 7, 9]]
      * m.sum(2) // throws InvalidDimensionException
      * Matrix(Array(Int.MaxValue, 1), 1, 2).sum(Dimension.Rows) // => [[-2147483648]]
      * }}}
      *
      * @param dim
      *   `Dimension.Rows` (or 1) for one result per row, as a `rows x 1` matrix, or `Dimension.Cols` (or 0) for one per
      *   column, as a `1 x cols` matrix
      * @throws InvalidDimensionException
      *   for any other number
      */
    @targetName("intMatrixSum")
    def sum(dim: DimensionExtender): Matrix[Int] =
      reduceAlongDimension(dim, _ + _, 0)
    end sum

    /** The product of each row or of each column. 1 for an empty one. A product that leaves the `Int` range wraps
      * silently. As with [[sum]], always give a dimension.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1, 2, 3), Array(4, 5, 6))
      * m.product(Dimension.Rows) // => [[6], [120]]
      * m.product(Dimension.Cols) // => [[4, 10, 18]]
      * }}}
      *
      * @param dim
      *   `Dimension.Rows` (or 1) for one result per row, as a `rows x 1` matrix, or `Dimension.Cols` (or 0) for one per
      *   column, as a `1 x cols` matrix
      * @throws InvalidDimensionException
      *   for any other number
      */
    @targetName("intMatrixProduct")
    def product(dim: DimensionExtender): Matrix[Int] =
      reduceAlongDimension(dim, _ * _, 1)
    end product

  end extension
end JvmIntMatrix

/** Empty. The operations are in [[JvmIntMatrix]]. */
object NativeIntMatrix:

end NativeIntMatrix
