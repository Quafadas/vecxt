package vecxt

import scala.annotation.targetName

import vecxt.dimensionExtender.DimensionExtender.*
import vecxt.matrix.*

import jdk.incubator.vector.IntVector
import jdk.incubator.vector.VectorMask

/** Reductions of `Matrix[Int]` along a dimension, and the in-place mask. Use them through `vecxt.all`. The matrix
  * product, division, comparisons, `*:*` and reductions to one number are in [[IntMatrix]].
  *
  * This is the JVM version, where the mask uses SIMD. The JS and Native version has the same name and the same methods.
  *
  * {{{
  * val m = Matrix.fromRows(Array(1, 2, 3), Array(4, 5, 6))
  * m.T.sum(Dimension.Rows) // => [[5], [7], [9]]
  * m *:*= (m >= 3)
  * m // => [[0, 0, 3], [4, 5, 6]]
  * }}}
  */
object JvmIntMatrix:
  export vecxt.IntMatrixPlatformGuards.*

  extension (m: Matrix[Int])

    /** Sets the elements of `m` to zero where `bmat` is false, in place.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1, 2), Array(3, 4))
      * m *:*= (m > 1)
      * m // => [[0, 2], [3, 4]]
      * }}}
      *
      * @throws vecxt.MatrixDimensionMismatch
      *   if the shapes differ
      * @throws vecxt.UnsupportedLayoutException
      *   if `m` is a view that repeats elements. Take a `deepCopy` first.
      */
    @targetName("intMatrixMaskInPlace")
    def *:*=(bmat: Matrix[Boolean]): Unit =
      inPlaceMatCheck(m)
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
      * Without a dimension, `m.max` is the largest element of the whole matrix.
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

    /** The smallest element of each row or of each column. `Int.MaxValue` for an empty one.
      *
      * Without a dimension, `m.min` is the smallest element of the whole matrix.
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
      * Without a dimension, `m.sum` is the sum of the whole matrix.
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
      * silently. Without a dimension, `m.product` is the product of the whole matrix.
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

/** Empty. The operations are in [[JvmIntMatrix]] and [[IntMatrix]]. */
object NativeIntMatrix:

end NativeIntMatrix
