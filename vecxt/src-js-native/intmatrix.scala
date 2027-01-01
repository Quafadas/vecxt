package vecxt

import scala.annotation.targetName

import vecxt.dimensionExtender.DimensionExtender.*
import vecxt.matrix.Matrix

/** Reductions of `Matrix[Int]` along a dimension. Use them through `vecxt.all`. The matrix product is in [[IntMatrix]].
  *
  * Despite the name, this is the JS and Native version. The JVM version also has division, comparisons and masks for
  * `Matrix[Int]`, which JS and Native do not have yet. An `NDArray[Int]` does have comparisons here.
  *
  * {{{
  * val m = Matrix.fromRows(Array(1, 2, 3), Array(4, 5, 6))
  * m.T.sum(Dimension.Rows) // => [[5], [7], [9]]
  * m.toNDArray.sum // => 21
  * (m.toNDArray >= 3).toMatrix // => [[false, false, true], [true, true, true]]
  * }}}
  */
object JvmIntMatrix:
  extension (m: Matrix[Int])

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
