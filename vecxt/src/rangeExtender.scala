package vecxt.rangeExtender

export MatrixRange.*

/** The ways to select positions along one axis of a matrix, as in `m(0 to 2, ::)`, and the helpers that interpret them.
  *
  * The names are also available directly from the package `vecxt.rangeExtender`. They are not part of `vecxt.all`, and
  * are not needed for indexing. Import them to write a method that takes a selection as a parameter.
  */
object MatrixRange:
  import vecxt.IntArraysX.contiguous

  /** A selection of positions along one axis, counting from 0: a `Range` with any step, an array of positions in any
    * order, or `::` for all of them.
    *
    * {{{
    * import vecxt.rangeExtender.RangeExtender
    *
    * val m = Matrix.fromRows(Array(1, 2, 3), Array(4, 5, 6), Array(7, 8, 9))
    * def rowsOf(selection: RangeExtender) = m(selection, ::)
    *
    * rowsOf(1 to 2) // => [[4, 5, 6], [7, 8, 9]]
    * rowsOf(2 to 0 by -2) // => [[7, 8, 9], [1, 2, 3]]
    * rowsOf(Array(1, 1)) // => [[4, 5, 6], [4, 5, 6]]
    * rowsOf(::) // => [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
    * }}}
    */
  type RangeExtender = Range | Array[Int] | ::.type

  /** The selections which are evenly spaced whatever their values, so that selecting with them gives a view and never a
    * copy, unless it is empty. An `Array[Int]` gives a view only if its indices happen to be consecutive.
    */
  type SliceExtender = Range | ::.type

  /** The positions that `r` selects, as an array.
    *
    * Caveats: the positions are not checked against `max`, which is used only for `::`. If `r` is an array it is
    * returned itself, not copied.
    *
    * {{{
    * import vecxt.rangeExtender.range
    *
    * range(::, 4) // => [0, 1, 2, 3]
    * range(1 to 5 by 2, 4) // => [1, 3, 5]
    * range(Array(2, 0), 4) // => [2, 0]
    * }}}
    *
    * @param max
    *   the size of the axis
    */
  def range(r: RangeExtender, max: Int): Array[Int] = r match
    case _: ::.type    => Array.range(0, max)
    case r: Range      => r.toArray
    case l: Array[Int] => l

  /** How many positions `r` selects from an axis of size `max`. */
  private[vecxt] def selectedCount(r: RangeExtender, max: Int): Int = r match
    case _: ::.type    => max
    case r: Range      => r.length
    case l: Array[Int] => l.length

  /** Throws unless every position `r` selects is on an axis of size `max`. Without this, a `Matrix` view reaching past
    * its last row would read the next column instead of failing.
    */
  private[vecxt] def selectionCheck(r: RangeExtender, max: Int): Unit =
    def check(i: Int): Unit =
      if i < 0 || i >= max then
        throw new java.lang.IndexOutOfBoundsException(s"Index $i out of bounds for an axis of size $max")
    r match
      case _: ::.type => ()
      case r: Range   =>
        if r.length > 0 then
          check(r.start)
          check(r.last)
        end if
      case l: Array[Int] =>
        var i = 0
        while i < l.length do
          check(l(i))
          i += 1
        end while
    end match
  end selectionCheck

  /** The first position if `r` selects evenly spaced ones, so that a view can represent it, else -1. An empty selection
    * also gives -1: a `Matrix` view cannot be empty. Builds no index array.
    */
  private[vecxt] def runStart(r: RangeExtender, max: Int): Int = r match
    case _: ::.type    => if max > 0 then 0 else -1
    case r: Range      => if r.length > 0 then r.start else -1
    case l: Array[Int] => if l.length > 0 && l.contiguous then l(0) else -1

  /** The distance between the positions `r` selects, when [[runStart]] finds a start. */
  private[vecxt] def runStep(r: RangeExtender): Int = r match
    case r: Range if r.length > 1 => r.step
    case _                        => 1

end MatrixRange
