package vecxt.dimensionExtender

/** Names for what a reduction of a matrix gives a result for, as in `m.sum(Dimension.Rows)`. All of it is part of
  * `vecxt.all`.
  */
object DimensionExtender:

  /** What a reduction of a `Matrix` runs over: a [[Dimension]], or the number 0 or 1.
    *
    * A number is numpy's `axis`, the one which the reduction removes, as for `NDArray`: `m.sum(0)` adds up each column,
    * and `m.sum(1)` each row. A [[Dimension]] instead names what there is a result for, which is easier to read.
    *
    * {{{
    * val m = Matrix.fromRows(Array(1.0, 2.0, 3.0), Array(4.0, 5.0, 6.0))
    * m.sum(Dimension.Rows) // => [[6.0], [15.0]]
    * m.sum(1) // => [[6.0], [15.0]]
    * m.sum(Dimension.Cols) // => [[5.0, 7.0, 9.0]]
    * m.sum(0) // => [[5.0, 7.0, 9.0]]
    * m.toNDArray.sum(0) // => [5.0, 7.0, 9.0]
    * m.sum(2) // throws InvalidDimensionException
    * }}}
    *
    * The result for a matrix is a matrix with one row or one column. An `NDArray` loses the axis.
    */
  type DimensionExtender = Int | Dimension

  extension (d: DimensionExtender)
    /** The axis that the reduction removes: 0 for one result per column, and 1 for one per row. An `Int` is returned as
      * it is, without checking that it is one of those.
      *
      * {{{
      * (Dimension.Rows: DimensionExtender).asInt // => 1
      * (Dimension.Cols: DimensionExtender).asInt // => 0
      * (5: DimensionExtender).asInt // => 5
      * }}}
      */
    def asInt: Int = d match
      case d: Dimension => d.dim
      case i: Int       => i
  end extension

  /** What a reduction gives a result for: `m.sum(Dimension.Rows)` is the sum of each row, which is `m.sum(1)`. `X` is
    * another name for `Rows`, and `Y` for `Cols`.
    *
    * {{{
    * val m = Matrix.fromRows(Array(1.0, 2.0, 3.0), Array(4.0, 5.0, 6.0))
    * m.max(Dimension.X) // => [[3.0], [6.0]]
    * m.max(Dimension.Y) // => [[4.0, 5.0, 6.0]]
    * Dimension.Rows.dim // => 1
    * }}}
    *
    * Caveats: `dim` is the axis that is removed, so `Rows` is 1 and not 0. The two names for an axis are separate
    * values, so `Dimension.X == Dimension.Rows` is false. Compare `dim` instead.
    *
    * @param dim
    *   the axis which the reduction removes, as in numpy
    */
  enum Dimension(val dim: Int):
    /** One result for each row. This removes axis 1, the columns. */
    case Rows extends Dimension(1)

    /** One result for each column. This removes axis 0, the rows. */
    case Cols extends Dimension(0)

    /** The same as [[Rows]]. */
    case X extends Dimension(1)

    /** The same as [[Cols]]. */
    case Y extends Dimension(0)

  end Dimension

end DimensionExtender
