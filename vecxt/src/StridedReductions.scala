package vecxt

import vecxt.annotations.AllocFree
import vecxt.annotations.HotPath

/** Scalar reductions of `len` elements starting at `from`, `step` apart, shared by every platform.
  *
  * Four independent accumulators, for the reason given on `doublearrays.sumSIMD`. `Float` accumulates in `Double`.
  *
  * In every method, element `i` of the run is `data(from + i * step)`. `step` may be negative, or 0 to repeat one
  * element. Nothing is checked, so the caller must make sure the whole run is inside the array. With `len` 0 each
  * returns the starting value of its reduction: 0 for a sum, 1 for a product, and the lowest or highest value of the
  * type for `max` and `min`.
  *
  * The result of a floating-point sum or product can differ in the last bits from adding the elements in order.
  *
  * These are what an `NDArray` view that is not adjacent in memory is reduced with:
  *
  * {{{
  * val a = NDArray.fromArray(Array(1.0, 2.0, 3.0, 4.0, 5.0))
  * val everyOther = a(4 to 0 by -2)
  * everyOther // => [5.0, 3.0, 1.0]
  * everyOther.sum // => 9.0
  * everyOther.max // => 5.0
  * }}}
  */
private[vecxt] object StridedReductions:

  /** Folds the run into four accumulators in turn, merges them, then folds in the last `len % 4` elements.
    *
    * `initial` is used four times, so it must be neutral for `merge`. `f` and `merge` must be associative and
    * commutative, or nearly so, as in floating point. `inline` for the concrete element type and to avoid allocating
    * closures.
    */
  private inline def fold4[A, B](data: Array[A], from: Int, len: Int, step: Int, inline initial: B)(
      inline f: (B, A) => B,
      inline merge: (B, B) => B
  ): B =
    var a0 = initial
    var a1 = initial
    var a2 = initial
    var a3 = initial
    var p = from
    var i = 0
    val bound4 = len - (len % 4)
    while i < bound4 do
      a0 = f(a0, data(p))
      a1 = f(a1, data(p + step))
      a2 = f(a2, data(p + 2 * step))
      a3 = f(a3, data(p + 3 * step))
      p += 4 * step
      i += 4
    end while
    var t = merge(merge(a0, a1), merge(a2, a3))
    while i < len do
      t = f(t, data(p))
      p += step
      i += 1
    end while
    t
  end fold4

  /** Sum of the run. 0 if it is empty. */
  @AllocFree
  @HotPath
  def sum(data: Array[Double], from: Int, len: Int, step: Int): Double =
    fold4(data, from, len, step, 0.0)((acc, x) => acc + x, _ + _)

  /** Product of the run. 1 if it is empty. */
  @AllocFree
  @HotPath
  def product(data: Array[Double], from: Int, len: Int, step: Int): Double =
    fold4(data, from, len, step, 1.0)((acc, x) => acc * x, _ * _)

  /** Sum of squared deviations from `μ`. With `μ` 0 this is the sum of squares.
    *
    * The squares overflow to infinity for deviations above about 1e154, and vanish below about 1e-162.
    */
  @AllocFree
  @HotPath
  def sumSqDev(data: Array[Double], from: Int, len: Int, step: Int, μ: Double): Double =
    fold4(data, from, len, step, 0.0)((acc, x) => acc + (x - μ) * (x - μ), _ + _)

  /** Sum of products of two runs of `len` elements, each with its own start and step. Four accumulators, as in `fold4`.
    */
  @AllocFree
  @HotPath
  def dot(a: Array[Double], fromA: Int, stepA: Int, b: Array[Double], fromB: Int, stepB: Int, len: Int): Double =
    var a0 = 0.0
    var a1 = 0.0
    var a2 = 0.0
    var a3 = 0.0
    var p = fromA
    var q = fromB
    var i = 0
    val bound4 = len - (len % 4)
    while i < bound4 do
      a0 += a(p) * b(q)
      a1 += a(p + stepA) * b(q + stepB)
      a2 += a(p + 2 * stepA) * b(q + 2 * stepB)
      a3 += a(p + 3 * stepA) * b(q + 3 * stepB)
      p += 4 * stepA
      q += 4 * stepB
      i += 4
    end while
    var t = (a0 + a1) + (a2 + a3)
    while i < len do
      t += a(p) * b(q)
      p += stepA
      q += stepB
      i += 1
    end while
    t
  end dot

  // `x <= acc` is false when either is NaN, so a NaN element is taken, and `acc != acc` then keeps it.
  /** Maximum of the run, or NaN if any element is NaN. Negative infinity if it is empty.
    *
    * `0.0` and `-0.0` count as equal, so it can return either, unlike `Math.max`, which prefers `0.0`.
    */
  @AllocFree
  def max(data: Array[Double], from: Int, len: Int, step: Int): Double =
    fold4(data, from, len, step, Double.NegativeInfinity)(
      (acc, x) => if x <= acc || acc != acc then acc else x,
      (acc, x) => if x <= acc || acc != acc then acc else x
    )

  /** Minimum of the run, or NaN if any element is NaN. Positive infinity if it is empty.
    *
    * `0.0` and `-0.0` count as equal, so it can return either, unlike `Math.min`, which prefers `-0.0`.
    */
  @AllocFree
  def min(data: Array[Double], from: Int, len: Int, step: Int): Double =
    fold4(data, from, len, step, Double.PositiveInfinity)(
      (acc, x) => if x >= acc || acc != acc then acc else x,
      (acc, x) => if x >= acc || acc != acc then acc else x
    )

  /** Sum of the run, added up in `Double` and not rounded to `Float`. */
  @AllocFree
  @HotPath
  def sum(data: Array[Float], from: Int, len: Int, step: Int): Double =
    fold4(data, from, len, step, 0.0)((acc, x) => acc + x.toDouble, _ + _)

  /** Product of the run, multiplied up in `Double` and not rounded to `Float`. */
  @AllocFree
  @HotPath
  def product(data: Array[Float], from: Int, len: Int, step: Int): Double =
    fold4(data, from, len, step, 1.0)((acc, x) => acc * x.toDouble, _ * _)

  /** Sum of squared deviations from `μ`, computed in `Double`, so the squares of `Float`s cannot overflow. */
  @AllocFree
  @HotPath
  def sumSqDev(data: Array[Float], from: Int, len: Int, step: Int, μ: Double): Double =
    fold4(data, from, len, step, 0.0)((acc, x) => acc + (x.toDouble - μ) * (x.toDouble - μ), _ + _)

  /** Maximum of the run, or NaN if any element is NaN. Negative infinity if it is empty. Signed zeros as for `Double`.
    */
  @AllocFree
  def max(data: Array[Float], from: Int, len: Int, step: Int): Float =
    fold4(data, from, len, step, Float.NegativeInfinity)(
      (acc, x) => if x <= acc || acc != acc then acc else x,
      (acc, x) => if x <= acc || acc != acc then acc else x
    )

  /** Minimum of the run, or NaN if any element is NaN. Positive infinity if it is empty. Signed zeros as for `Double`.
    */
  @AllocFree
  def min(data: Array[Float], from: Int, len: Int, step: Int): Float =
    fold4(data, from, len, step, Float.PositiveInfinity)(
      (acc, x) => if x >= acc || acc != acc then acc else x,
      (acc, x) => if x >= acc || acc != acc then acc else x
    )

  /** Sum of the run. Wraps around if it does not fit in an `Int`: see [[sumInDouble]]. */
  @AllocFree
  @HotPath
  def sum(data: Array[Int], from: Int, len: Int, step: Int): Int =
    fold4(data, from, len, step, 0)(_ + _, _ + _)

  /** For when the sum may not fit in an `Int`. Exact while it is below 2⁵³. */
  @AllocFree
  @HotPath
  def sumInDouble(data: Array[Int], from: Int, len: Int, step: Int): Double =
    fold4(data, from, len, step, 0.0)((acc, x) => acc + x.toDouble, _ + _)

  /** Product of the run. Wraps around if it does not fit in an `Int`. */
  @AllocFree
  @HotPath
  def product(data: Array[Int], from: Int, len: Int, step: Int): Int =
    fold4(data, from, len, step, 1)(_ * _, _ * _)

  /** Maximum of the run. `Int.MinValue` if it is empty. */
  @AllocFree
  @HotPath
  def max(data: Array[Int], from: Int, len: Int, step: Int): Int =
    fold4(data, from, len, step, Int.MinValue)(Math.max(_, _), Math.max(_, _))

  /** Minimum of the run. `Int.MaxValue` if it is empty. */
  @AllocFree
  @HotPath
  def min(data: Array[Int], from: Int, len: Int, step: Int): Int =
    fold4(data, from, len, step, Int.MaxValue)(Math.min(_, _), Math.min(_, _))

  /** The number of elements of the run that are `true`. */
  @AllocFree
  @HotPath
  def countTrue(data: Array[Boolean], from: Int, len: Int, step: Int): Int =
    var count = 0
    var p = from
    var i = 0
    while i < len do
      if data(p) then count += 1
      end if
      p += step
      i += 1
    end while
    count
  end countTrue

  /** Whether any element equals `value`. Stops at the first that does. `false` if the run is empty. */
  @AllocFree
  @HotPath
  def contains(data: Array[Boolean], from: Int, len: Int, step: Int, value: Boolean): Boolean =
    var found = false
    var p = from
    var i = 0
    while i < len && !found do
      found = data(p) == value
      p += step
      i += 1
    end while
    found
  end contains

end StridedReductions
