package vecxt

import scala.util.control.Breaks.break
import scala.util.control.Breaks.breakable

import jdk.incubator.vector.ByteVector
import jdk.incubator.vector.VectorMask

/** Logic on masks, which are `Array[Boolean]`, as extension methods. Import `vecxt.all.*` to use them.
  *
  * A mask usually comes from comparing an array with a number, and goes to `mask`, which selects elements by it.
  *
  * {{{
  * val a = Array(4, 7, 1, 9)
  * val m = a > 3 && (a =:= 7).not
  * m // => [true, false, false, true]
  * a.mask(m) // => [4, 9]
  * }}}
  */
object BooleanArrays:

  private final val spb = ByteVector.SPECIES_PREFERRED
  private final val spbl = spb.length()

  extension (vec: Array[Boolean])
    // TODO, benchmark
    /** Whether every element is true. An empty array gives `true`.
      *
      * {{{
      * Array(true, true).allTrue // => true
      * Array(true, false).allTrue // => false
      * Array.empty[Boolean].allTrue // => true
      * }}}
      */
    def allTrue: Boolean =
      var out = true
      var i = 0
      breakable {
        val bound = spb.loopBound(vec.length)
        while i < bound do
          if !VectorMask.fromArray(spb, vec, i).allTrue then
            out = false
            break()
          end if
          i += spbl
        end while
      }

      if out then
        while i < vec.length do
          if !vec(i) then out = false
          end if
          i += 1
        end while

      end if
      out
    end allTrue

    /** Whether at least one element is true. An empty array gives `false`.
      *
      * {{{
      * Array(false, true).any // => true
      * Array(false, false).any // => false
      * Array.empty[Boolean].any // => false
      * }}}
      */
    def any: Boolean =
      var out = false
      var i = 0
      breakable {
        val bound = spb.loopBound(vec.length)
        while i < bound do
          if VectorMask.fromArray(spb, vec, i).anyTrue() then
            out = true
            break()
          end if
          i += spbl
        end while
      }

      if !out then
        while i < vec.length do
          if vec(i) then out = true
          end if
          i += 1
        end while

      end if
      out
    end any

    /** The number of elements which are true.
      *
      * {{{
      * Array(true, false, true).trues // => 2
      * }}}
      */
    def trues: Int =
      var i = 0
      var sum = 0

      while i < spb.loopBound(vec.length) do
        sum += VectorMask.fromArray(spb, vec, i).trueCount()
        i += spbl
      end while

      while i < vec.length do
        if vec(i) then sum += 1
        end if
        i += 1
      end while
      sum
    end trues

    /** Whether both elements are true, for each pair of matching elements, as a new array.
      *
      * Caveat: the lengths are not checked. Extra elements of a longer `thatIdx` are ignored. A shorter one usually
      * throws an `IndexOutOfBoundsException`, but not if the elements it lacks are not needed, because this array is
      * false there. `Array(1, 2) + Array(1)`, in contrast, always throws.
      *
      * {{{
      * Array(true, true, false, false) && Array(true, false, true, false) // => [true, false, false, false]
      * Array(false, false) && Array(true) // => [false, false]
      * Array(true, true) && Array(true) // throws ArrayIndexOutOfBoundsException
      * }}}
      */
    def &&(thatIdx: Array[Boolean]): Array[Boolean] =
      val result: Array[Boolean] = new Array[Boolean](vec.length)
      var i = 0

      val bound = spb.loopBound(vec.length)
      while i < bound do
        ByteVector
          .fromBooleanArray(spb, vec, i)
          .and(ByteVector.fromBooleanArray(spb, thatIdx, i))
          .intoBooleanArray(result, i)
        i += spbl
      end while

      while i < vec.length do
        result(i) = vec(i) && thatIdx(i)
        i += 1
      end while
      result
    end &&

    /** Negates every element, into a new array.
      *
      * {{{
      * Array(true, false, true).not // => [false, true, false]
      * }}}
      */
    def not: Array[Boolean] =
      val dup = vec.clone()
      dup.`not!`
      dup
    end not

    /** Negates every element, in place.
      *
      * {{{
      * val m = Array(true, false, true)
      * m.`not!`
      * m // => [false, true, false]
      * }}}
      */
    def `not!`: Unit =
      var i = 0

      val bound = spb.loopBound(vec.length)
      while i < bound do
        ByteVector
          .fromBooleanArray(spb, vec, i)
          .not()
          .intoBooleanArray(vec, i)
        i += spbl
      end while

      while i < vec.length do
        vec(i) = !vec(i)
        i += 1
      end while
    end `not!`

    /** Whether at least one element is true, for each pair of matching elements, as a new array.
      *
      * Caveat: the lengths are not checked. Extra elements of a longer `thatIdx` are ignored. A shorter one usually
      * throws an `IndexOutOfBoundsException`, but not if the elements it lacks are not needed, because this array is
      * true there. `Array(1, 2) + Array(1)`, in contrast, always throws.
      *
      * {{{
      * Array(true, true, false, false) || Array(true, false, true, false) // => [true, true, true, false]
      * Array(true, true) || Array(true) // => [true, true]
      * Array(false, false) || Array(false) // throws ArrayIndexOutOfBoundsException
      * }}}
      */
    def ||(thatIdx: Array[Boolean]): Array[Boolean] =

      val result: Array[Boolean] = new Array[Boolean](vec.length)
      var i = 0

      val bound = spb.loopBound(vec.length)
      while i < bound do
        ByteVector
          .fromBooleanArray(spb, vec, i)
          .or(ByteVector.fromBooleanArray(spb, thatIdx, i))
          .intoBooleanArray(result, i)
        i += spbl
      end while

      while i < vec.length do
        result(i) = vec(i) || thatIdx(i)
        i += 1
      end while
      result
    end ||
  end extension
end BooleanArrays
