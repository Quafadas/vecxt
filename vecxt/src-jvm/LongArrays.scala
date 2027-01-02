package vecxt

import vecxt.annotations.AllocFree
import vecxt.annotations.HotPath

import jdk.incubator.vector.LongVector

/** Selection and sum for `Array[Long]`, as extension methods. Import `vecxt.all.*` to use them. */
object LongArrays:
  private final val spl = LongVector.SPECIES_PREFERRED

  extension (arr: Array[Long])
    /** Gathers the elements at the given positions: element `i` of the result is `arr(indicies(i))`.
      *
      * The positions may be in any order and may repeat, and the result has one element for each of them. They are not
      * checked first. On the JVM and Native a position out of range, which includes a negative one, throws an
      * `ArrayIndexOutOfBoundsException`. On JS it is undefined behaviour.
      *
      * {{{
      * Array(10L, 20L, 30L).gather(Array(2, 0, 0)) // => [30, 10, 10]
      * }}}
      *
      * @param indicies
      *   the positions to read, in the order of the result
      */
    @HotPath
    def gather(indicies: Array[Int]): Array[Long] =
      val len = indicies.length
      val out = Array.ofDim[Long](len)
      var i = 0
      while i < len do
        out(i) = arr(indicies(i))
        i += 1
      end while
      out
    end gather

    /** The sum of the elements, as a `Long`. Zero for an empty array.
      *
      * Caveat: a total too large for a `Long` wraps, without an error.
      *
      * {{{
      * Array(1L, 2L, 3L).sumSIMD // => 6
      * Array(Int.MaxValue.toLong, 1L).sumSIMD // => 2147483648
      * Array(Long.MaxValue, 1L).sumSIMD == Long.MinValue // => true
      * }}}
      *
      * Adds whole SIMD vectors, then the remaining elements one at a time.
      */
    @AllocFree
    @HotPath
    def sumSIMD: Long =
      val len = arr.length
      var i = 0
      var acc = LongVector.zero(spl)
      val upperBound = spl.loopBound(len)
      while i < upperBound do
        val vec = LongVector.fromArray(spl, arr, i)
        acc = acc.add(vec)
        i += spl.length()
      end while
      var total = acc.reduceLanes(jdk.incubator.vector.VectorOperators.ADD)
      while i < len do
        total += arr(i)
        i += 1
      end while
      total
    end sumSIMD
  end extension

end LongArrays
