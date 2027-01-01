package vecxt

/** Selecting, sorting and removing duplicates for `Array[Float]`, as extension methods. The code is the same on every
  * platform, and `import vecxt.all.*` brings it into scope. Every method returns a new array.
  */
object FloatArraysX:
  extension (vec: Array[Float])
    /** The elements at the given positions, in the order the positions are given. A position may be repeated.
      *
      * With the result of [[argsort]], it sorts an array, or puts a second array in the same order as the first.
      *
      * A position outside the array throws an `ArrayIndexOutOfBoundsException` on the JVM and Native. On JS it is
      * undefined behaviour.
      *
      * {{{
      * val v = Array[Float](30, 10, 20)
      * v.select(Array(2, 0, 0)) // => [20.0, 30.0, 30.0]
      * v.select(v.argsort) // => [10.0, 20.0, 30.0]
      * }}}
      *
      * @param indices
      *   positions in this array, counted from 0
      */
    def select(indices: Array[Int]): Array[Float] =
      val len = indices.length
      val out = Array.ofDim[Float](len)
      var i = 0
      while i < len do
        out(i) = vec(indices(i))
        i += 1
      end while
      out
    end select

    /** The distinct elements, in ascending order. It sorts a copy, so this array is not changed.
      *
      * Values are compared exactly, so results that differ only by rounding are all kept. -0.0 and 0.0 count as one
      * value.
      *
      * NaN is not handled well. No NaN equals another, so each one is kept, at the end. Currently an array that holds
      * only NaNs also gains one: the result has one NaN more than the array. Remove NaNs first.
      *
      * {{{
      * val v = Array[Float](3, 1, 3, 2, 1)
      * v.unique // => [1.0, 2.0, 3.0]
      * v // => [3.0, 1.0, 3.0, 2.0, 1.0]
      * Array[Float](Float.NaN, 1, Float.NaN).unique // => [1.0, NaN, NaN]
      * }}}
      */
    def unique: Array[Float] =
      if vec.length == 0 then Array.empty[Float]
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

        val result = Array.ofDim[Float](elementCount)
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

    /** The positions that would sort this array: element 0 of the result is the position of the smallest element. The
      * array itself is not changed. Use [[select]] to apply the result.
      *
      * The order is ascending, with NaN values sorted to the end and -0.0 before 0.0. This follows the IEEE total
      * ordering implemented by `java.lang.Float.compare`, ensuring deterministic placement for `NaN`, infinities, and
      * normal values. Equal elements keep their original order.
      *
      * {{{
      * Array[Float](30, 10, 20).argsort // => [1, 2, 0]
      * Array[Float](5, Float.NaN, 5, 1).argsort // => [3, 0, 2, 1]
      * }}}
      */
    def argsort: Array[Int] =
      val n = vec.length
      if n == 0 then Array.empty[Int]
      else
        val idx = Array.tabulate(n)(identity)
        val scratch = new Array[Int](n)

        val InsertionCutoff = 32

        // Sorts `idx` in `[lo, hi)` by insertion, for short runs.
        def insertion(lo: Int, hi: Int): Unit =
          var i = lo + 1
          while i < hi do
            val key = idx(i)
            val keyValue = vec(key)
            var j = i - 1
            while j >= lo && java.lang.Float.compare(vec(idx(j)), keyValue) > 0 do
              idx(j + 1) = idx(j)
              j -= 1
            end while
            idx(j + 1) = key
            i += 1
          end while
        end insertion

        // Merges the sorted `[lo, mid)` and `[mid, hi)` of `idx`. Takes the left one on a tie, which keeps the sort stable.
        def merge(lo: Int, mid: Int, hi: Int): Unit =
          val leftLen = mid - lo
          var i = 0
          while i < leftLen do
            scratch(i) = idx(lo + i)
            i += 1
          end while

          var left = 0
          var right = mid
          var out = lo

          while left < leftLen && right < hi do
            val leftIdx = scratch(left)
            val rightIdx = idx(right)
            if java.lang.Float.compare(vec(leftIdx), vec(rightIdx)) <= 0 then
              idx(out) = leftIdx
              left += 1
            else
              idx(out) = rightIdx
              right += 1
            end if
            out += 1
          end while

          while left < leftLen do
            idx(out) = scratch(left)
            left += 1
            out += 1
          end while
        end merge

        def sort(lo: Int, hi: Int): Unit =
          if hi - lo <= InsertionCutoff then insertion(lo, hi)
          else
            val mid = (lo + hi) >>> 1
            sort(lo, mid)
            sort(mid, hi)
            merge(lo, mid, hi)

        sort(0, n)
        idx
      end if
    end argsort
  end extension

end FloatArraysX
