package vecxt

import jdk.incubator.vector.LongVector

/** Selection and sum for `Array[Long]`, as extension methods. Import `vecxt.all.*` to use them. */
object LongArrays:
  /** The SIMD vector type these methods use: the widest the machine prefers for `Long`. On the JVM only. */
  final val spl = LongVector.SPECIES_PREFERRED

  /** How many `Long` values fit in one SIMD vector, which depends on the machine. On the JVM only.
    *
    * Caveat: `vecxt.all` exports this, so after `import vecxt.all.*` the name `length` on its own compiles, and means
    * this.
    *
    * {{{
    * length == spl.length() // => true
    * }}}
    */
  final val length = spl.length()

  extension (arr: Array[Long])
    /** Gathers the elements at the given positions: element `i` of the result is `arr(indicies(i))`.
      *
      * The positions may be in any order and may repeat, and the result has one element for each of them. They are not
      * checked first. On the JVM and Native a position out of range, which includes a negative one, throws an
      * `ArrayIndexOutOfBoundsException`. On JS it is undefined behaviour.
      *
      * {{{
      * Array(10L, 20L, 30L).select(Array(2, 0, 0)) // => [30, 10, 10]
      * }}}
      *
      * @param indicies
      *   the positions to read, in the order of the result
      */
    def select(indicies: Array[Int]): Array[Long] =
      val len = indicies.length
      val out = Array.ofDim[Long](len)
      var i = 0
      while i < len do
        out(i) = arr(indicies(i))
        i += 1
      end while
      out
    end select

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
