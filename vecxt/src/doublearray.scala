package vecxt

/** Selecting, sorting and de-duplicating `Array[Double]`, used through `import vecxt.all.*`.
  *
  * These are the operations with one implementation for every platform. Arithmetic, comparisons and statistics are in
  * `doublearrays`, which each platform implements separately.
  */
object DoubleArraysX:
  extension (vec: Array[Double])
    // TODO bnenchmark.
    /** The elements at the given positions, in the order of the positions, as a new array.
      *
      * {{{
      * val a = Array(10.0, 20.0, 30.0)
      * a.select(Array(2, 0, 2)) // => [30.0, 10.0, 30.0]
      * a.select(Array.empty[Int]) // => []
      * }}}
      *
      * A position may be repeated. Positions are not checked, beyond the check that the platform makes on any array:
      * one that is out of bounds throws an `ArrayIndexOutOfBoundsException` on the JVM and Native, and is undefined
      * behaviour on JS.
      *
      * @param indicies
      *   the positions to read, counting from 0. To select with a mask, use `mask`.
      */
    def select(indicies: Array[Int]): Array[Double] =
      val len = indicies.length
      val out = Array.ofDim[Double](len)
      var i = 0
      while i < len do
        out(i) = vec(indicies(i))
        i += 1
      end while
      out
    end select

    /** The distinct elements, in ascending order rather than in order of appearance. This array is not changed.
      *
      * {{{
      * Array(3.0, 1.0, 3.0, 2.0).unique // => [1.0, 2.0, 3.0]
      * Array(-0.0, 0.0).unique.length // => 1
      * }}}
      *
      * Elements are compared exactly, so values that differ by rounding stay separate. 0.0 and -0.0 count as equal. The
      * cost is that of a sort.
      *
      * Caveat: NaN is not equal to itself, so every NaN is currently kept, at the end. If all the elements are NaN, the
      * result even has one more element than the input.
      *
      * {{{
      * Array(1.0, Double.NaN, Double.NaN).unique.length // => 3
      * Array(Double.NaN).unique.length // => 2
      * }}}
      */
    def unique: Array[Double] =
      if vec.length == 0 then Array.empty[Double]
      else

        val data = vec.clone()
        data.sortInPlace()
        var elementCount = 1
        var lastElement = data(0)

        var i = 0
        while i < data.length do
          val di = data(i)
          if di != lastElement then
            elementCount += 1
            lastElement = di
          end if
          i += 1
        end while

        val result = Array.ofDim[Double](elementCount)
        result(0) = data(0)
        lastElement = data(0)
        var idx = 1
        i = 0
        while i < data.length do
          val di = data(i)
          if di != lastElement then
            result(idx) = di
            lastElement = di
            idx += 1
          end if
          i += 1
        end while

        result

    /** The positions that would sort this array in ascending order. This array is not changed.
      *
      * {{{
      * val a = Array(3.0, 1.0, 2.0)
      * val order = a.argsort // => [1, 2, 0]
      * a.select(order) // => [1.0, 2.0, 3.0]
      * }}}
      *
      * The same positions can put a second array into the order of this one. Equal elements keep their original order.
      *
      * {{{
      * val price = Array(3.0, 1.0, 2.0)
      * val volume = Array(30.0, 10.0, 20.0)
      * volume.select(price.argsort) // => [10.0, 20.0, 30.0]
      *
      * Array(2.0, 1.0, 2.0, 1.0).argsort // => [1, 3, 0, 2]
      * }}}
      *
      * Elements are compared with `java.lang.Double.compare`. So NaNs come last, after positive infinity, and -0.0
      * comes before 0.0.
      *
      * {{{
      * Array(Double.NaN, 0.0, -0.0, Double.PositiveInfinity).argsort // => [2, 1, 3, 0]
      * }}}
      */
    def argsort: Array[Int] =
      val n = vec.length
      if n == 0 then Array.empty[Int]
      else
        val idx = Array.tabulate(n)(identity)
        val scratch = new Array[Int](n)

        val InsertionCutoff = 32

        // ----- insertion sort for small slices -----
        def insertion(lo: Int, hi: Int): Unit =
          var i = lo + 1
          while i < hi do
            val key = idx(i)
            val keyValue = vec(key)
            var j = i - 1
            while j >= lo && java.lang.Double.compare(vec(idx(j)), keyValue) > 0 do
              idx(j + 1) = idx(j)
              j -= 1
            end while
            idx(j + 1) = key
            i += 1
          end while
        end insertion

        // ----- merge two sorted halves -----
        def merge(lo: Int, mid: Int, hi: Int): Unit =
          // copy left half to scratch buffer
          val leftLen = mid - lo
          var i = 0
          while i < leftLen do
            scratch(i) = idx(lo + i)
            i += 1
          end while

          var left = 0
          var right = mid
          var out = lo

          // merge based on vec values
          while left < leftLen && right < hi do
            val leftIdx = scratch(left)
            val rightIdx = idx(right)
            if java.lang.Double.compare(vec(leftIdx), vec(rightIdx)) <= 0 then
              idx(out) = leftIdx
              left += 1
            else
              idx(out) = rightIdx
              right += 1
            end if
            out += 1
          end while

          // copy remaining left side
          while left < leftLen do
            idx(out) = scratch(left)
            left += 1
            out += 1
          end while
        end merge

        // ----- recursive merge sort, with insertion cutoff -----
        def sort(lo: Int, hi: Int): Unit =
          if hi - lo <= InsertionCutoff then insertion(lo, hi)
          else
            val mid = (lo + hi) >>> 1
            sort(lo, mid)
            sort(mid, hi)
            merge(lo, mid, hi)

        // start sorting
        sort(0, n)
        idx
      end if
    end argsort
  end extension

  // inline def lt(num: Double): Array[Boolean] = vec < num

  // inline def gt(num: Double): Array[Boolean] = vec > num

  // inline def lte(num: Double): Array[Boolean] = vec <= num

  // inline def gte(num: Double): Array[Boolean] = vec >= num
  // end extension

end DoubleArraysX
