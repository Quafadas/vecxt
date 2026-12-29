package vecxt.rangeExtender

export MatrixRange.*

object MatrixRange:
  import vecxt.IntArraysX.contiguous

  type RangeExtender = Range | Array[Int] | ::.type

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

  /** The first position if `r` selects a non-empty ascending run without gaps, else -1. Builds no index array. */
  private[vecxt] def runStart(r: RangeExtender, max: Int): Int = r match
    case _: ::.type    => if max > 0 then 0 else -1
    case r: Range      => if r.length == 1 || (r.length > 1 && r.step == 1) then r.start else -1
    case l: Array[Int] => if l.length > 0 && l.contiguous then l(0) else -1

end MatrixRange
