package vecxt.dimensionExtender

object DimensionExtender:

  /** What a reduction of a `Matrix` runs over.
    *
    * A number is numpy's `axis`, the one which the reduction removes, as for `NDArray`: `m.sum(0)` adds up each column,
    * and `m.sum(1)` each row. A [[Dimension]] instead names what there is a result for.
    */
  type DimensionExtender = Int | Dimension

  extension (d: DimensionExtender)
    def asInt: Int = d match
      case d: Dimension => d.dim
      case i: Int       => i
  end extension

  /** What a reduction gives a result for: `m.sum(Dimension.Rows)` is the sum of each row, which is `m.sum(1)`.
    *
    * @param dim
    *   the axis which the reduction removes, as in numpy
    */
  enum Dimension(val dim: Int):
    case Rows extends Dimension(1)
    case Cols extends Dimension(0)
    case X extends Dimension(1)
    case Y extends Dimension(0)

  end Dimension

end DimensionExtender
