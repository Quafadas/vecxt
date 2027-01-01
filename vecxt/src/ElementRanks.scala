package vecxt

/** Ranks from 1, ties sharing the average of the ranks they span. The kernel of `elementRanks` on every platform.
  *
  * {{{
  * Array(30.0, 10.0, 20.0, 10.0).elementRanks // => [4.0, 1.5, 3.0, 1.5]
  * }}}
  *
  * Sorts the values and their positions together, in primitive arrays. Sorting an `Array[(Double, Int)]` allocates a
  * tuple per element and compares through an `Ordering`; see `benchmark/src/ElementRanksBenchmark.scala`.
  *
  * -0.0 and 0.0 are a tie. NaNs rank above everything else and are not ties: they rank in the order they appear.
  *
  * {{{
  * Array(Double.NaN, 5.0, Double.NaN, 7.0).elementRanks // => [3.0, 1.0, 4.0, 2.0]
  * Array(0.0, -0.0, -1.0).elementRanks // => [2.5, 2.5, 1.0]
  * }}}
  */
private[vecxt] object ElementRanks:

  /** Runs of this length are insertion sorted before merging. */
  private final val Run = 16

  /** The rank of each element of `vec`, in the order of `vec`, which is not changed.
    *
    * A merge sort, so it takes `O(n log n)` time for any input, and less for one that is already sorted. An empty array
    * gives an empty result.
    */
  def apply(vec: Array[Double]): Array[Double] =
    val n = vec.length
    val ranks = new Array[Double](n)
    val keys = new Array[Double](n)
    val order = new Array[Int](n)
    // Set the NaNs aside, so that the sort can use a plain `<`.
    var m = 0
    var i = 0
    while i < n do
      val v = vec(i)
      if v == v then
        keys(m) = v
        order(m) = i
        m += 1
      end if
      i += 1
    end while
    if m < n then
      var rank = m
      i = 0
      while i < n do
        if vec(i) != vec(i) then
          rank += 1
          ranks(i) = rank
        end if
        i += 1
      end while
    end if

    sortRuns(keys, order, m)
    if m <= Run then assignRanks(keys, order, m, ranks)
    else
      var fromKeys = keys
      var fromOrder = order
      var toKeys = new Array[Double](m)
      var toOrder = new Array[Int](m)
      var width = Run
      while width < m do
        var lo = 0
        while lo < m do
          // `m - lo`, not `lo + width`, which can overflow
          val mid = if m - lo > width then lo + width else m
          val hi = if m - mid > width then mid + width else m
          merge(fromKeys, fromOrder, lo, mid, hi, toKeys, toOrder)
          lo = hi
        end while
        val k = fromKeys
        fromKeys = toKeys
        toKeys = k
        val o = fromOrder
        fromOrder = toOrder
        toOrder = o
        width = if width > m / 2 then m else width * 2
      end while
      assignRanks(fromKeys, fromOrder, m, ranks)
    end if
    ranks
  end apply

  /** Ranks of `Float`s. Widening to `Double` is exact, so it changes neither the order nor the ties.
    *
    * The ranks are rounded to `Float`. That is exact for up to 2²³ elements, and beyond that neighbouring ranks can
    * become equal.
    *
    * {{{
    * Array(0.5f, 0.25f, 0.5f).elementRanks // => [2.5, 1.0, 2.5]
    * }}}
    */
  def apply(vec: Array[Float]): Array[Float] =
    val n = vec.length
    val wide = new Array[Double](n)
    var i = 0
    while i < n do
      wide(i) = vec(i).toDouble
      i += 1
    end while
    val ranks = apply(wide)
    val out = new Array[Float](n)
    i = 0
    while i < n do
      out(i) = ranks(i).toFloat
      i += 1
    end while
    out
  end apply

  /** Sorts each block of [[Run]] elements of the first `m` of `keys` by insertion, moving `order` along with them.
    * Stable. `keys` must not hold a NaN.
    */
  private def sortRuns(keys: Array[Double], order: Array[Int], m: Int): Unit =
    var lo = 0
    while lo < m do
      val hi = if m - lo > Run then lo + Run else m
      var i = lo + 1
      while i < hi do
        val key = keys(i)
        val pos = order(i)
        var j = i - 1
        while j >= lo && key < keys(j) do
          keys(j + 1) = keys(j)
          order(j + 1) = order(j)
          j -= 1
        end while
        keys(j + 1) = key
        order(j + 1) = pos
        i += 1
      end while
      lo = hi
    end while
  end sortRuns

  /** Merges the sorted `[lo, mid)` and `[mid, hi)` of `keys` into `[lo, hi)` of `toKeys`, and `order` likewise. Stable:
    * of equal keys, the one from the first range comes first.
    */
  private def merge(
      keys: Array[Double],
      order: Array[Int],
      lo: Int,
      mid: Int,
      hi: Int,
      toKeys: Array[Double],
      toOrder: Array[Int]
  ): Unit =
    if mid == hi || keys(mid - 1) <= keys(mid) then
      System.arraycopy(keys, lo, toKeys, lo, hi - lo)
      System.arraycopy(order, lo, toOrder, lo, hi - lo)
    else
      var l = lo
      var r = mid
      var out = lo
      while l < mid && r < hi do
        // Measured against a version with no branch here, which gained 12-28% on 100k distinct values, but lost 23-48%
        // on 100 values and 32-42% on 100k with ties.
        val left = keys(l)
        val right = keys(r)
        if right < left then
          toKeys(out) = right
          toOrder(out) = order(r)
          r += 1
        else
          toKeys(out) = left
          toOrder(out) = order(l)
          l += 1
        end if
        out += 1
      end while
      while l < mid do
        toKeys(out) = keys(l)
        toOrder(out) = order(l)
        l += 1
        out += 1
      end while
      while r < hi do
        toKeys(out) = keys(r)
        toOrder(out) = order(r)
        r += 1
        out += 1
      end while
    end if
  end merge

  /** Writes the rank of each of the first `m` sorted `keys` to `ranks`, at the position `order` gives. Equal keys all
    * get the average of the ranks they span.
    */
  private def assignRanks(keys: Array[Double], order: Array[Int], m: Int, ranks: Array[Double]): Unit =
    var start = 0
    while start < m do
      val key = keys(start)
      var end = start + 1
      while end < m && keys(end) == key do end += 1
      end while
      val rank = (1.0 + start + end) / 2.0
      while start < end do
        ranks(order(start)) = rank
        start += 1
      end while
    end while
  end assignRanks

end ElementRanks
