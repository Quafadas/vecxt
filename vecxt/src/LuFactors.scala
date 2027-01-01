package vecxt

/** What the determinant and the inverse need from the LU factors of an `n` x `n` matrix, in one row-major array: U on
  * and above the diagonal, L below it, with the 1s on the diagonal of L left out. `Determinant` makes them.
  */
private[vecxt] object LuFactors:

  /** The distance from 1 to the next larger `Double`, which is `2^-52`.
    */
  private final val Epsilon = 2.220446049250313e-16

  /** Whether the matrix is singular, as far as `Double` arithmetic can tell.
    *
    * Each pivot is an element of the matrix less a sum of products of L and U. If it is no larger than the rounding
    * error of that sum, it may as well be 0. Comparing with the sum, not with a fixed number, means that scaling the
    * matrix, or one of its rows or columns, makes no difference.
    *
    * A pivot of NaN does not count as singular, so NaN normally carries through to the result. An infinite pivot after
    * the first does count as singular, because it is compared with an infinite sum.
    *
    * @param lu
    *   the factors in one row-major array, as described on [[LuFactors]]
    * @param n
    *   the number of rows and of columns
    */
  def isSingular(lu: Array[Double], n: Int): Boolean =
    var singular = false
    var k = 0
    while k < n && !singular do
      val pivot = Math.abs(lu(k * n + k))
      var size = pivot
      var j = 0
      while j < k do
        size += Math.abs(lu(k * n + j) * lu(j * n + k))
        j += 1
      end while
      singular = pivot == 0.0 || (k > 0 && pivot <= n * Epsilon * size)
      k += 1
    end while
    singular
  end isSingular

  /** The inverse, row-major, in a new array. Row `k` was swapped with row `pivots(k)`, for each `k` in turn.
    *
    * Solves L U X = P by substitution, O(n³). It works on whole rows, which are adjacent in memory.
    *
    * It divides by the pivots without checking them, so call [[isSingular]] first.
    */
  def inverse(lu: Array[Double], n: Int, pivots: Array[Int]): Array[Double] =
    val x = permutation(n, pivots)
    var i = 1
    while i < n do
      var j = 0
      while j < i do
        subtractRow(x, n, i, j, lu(i * n + j))
        j += 1
      end while
      i += 1
    end while
    i = n - 1
    while i >= 0 do
      var j = i + 1
      while j < n do
        subtractRow(x, n, i, j, lu(i * n + j))
        j += 1
      end while
      divideRow(x, n, i, lu(i * n + i))
      i -= 1
    end while
    x
  end inverse

  /** The identity, row-major, with its rows swapped as `pivots` says.
    */
  private def permutation(n: Int, pivots: Array[Int]): Array[Double] =
    val source = Array.range(0, n)
    val p = new Array[Double](n * n)
    var k = 0
    while k < n do
      val t = source(k)
      source(k) = source(pivots(k))
      source(pivots(k)) = t
      k += 1
    end while
    k = 0
    while k < n do
      p(k * n + source(k)) = 1.0
      k += 1
    end while
    p
  end permutation

  /** Row `to` -= `factor` * row `from`, in the row-major `x` with `n` columns.
    */
  private def subtractRow(x: Array[Double], n: Int, to: Int, from: Int, factor: Double): Unit =
    val t = to * n
    val f = from * n
    var c = 0
    while c < n do
      x(t + c) -= factor * x(f + c)
      c += 1
    end while
  end subtractRow

  /** Row `row` /= `d`, in the row-major `x` with `n` columns.
    */
  private def divideRow(x: Array[Double], n: Int, row: Int, d: Double): Unit =
    val r = row * n
    var c = 0
    while c < n do
      x(r + c) /= d
      c += 1
    end while
  end divideRow

end LuFactors
