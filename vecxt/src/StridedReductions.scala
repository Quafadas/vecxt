package vecxt

/** Scalar reductions of `len` elements starting at `from`, `step` apart, shared by every platform.
  *
  * Four independent accumulators, for the reason given on `doublearrays.sumSIMD`. `Float` accumulates in `Double`.
  */
private[vecxt] object StridedReductions:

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

  def sum(data: Array[Double], from: Int, len: Int, step: Int): Double =
    fold4(data, from, len, step, 0.0)((acc, x) => acc + x, _ + _)

  def product(data: Array[Double], from: Int, len: Int, step: Int): Double =
    fold4(data, from, len, step, 1.0)((acc, x) => acc * x, _ * _)

  /** Sum of squared deviations from `μ`. */
  def sumSqDev(data: Array[Double], from: Int, len: Int, step: Int, μ: Double): Double =
    fold4(data, from, len, step, 0.0)((acc, x) => acc + (x - μ) * (x - μ), _ + _)

  /** Four accumulators, as in `fold4`. */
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
  def max(data: Array[Double], from: Int, len: Int, step: Int): Double =
    fold4(data, from, len, step, Double.NegativeInfinity)(
      (acc, x) => if x <= acc || acc != acc then acc else x,
      (acc, x) => if x <= acc || acc != acc then acc else x
    )

  def min(data: Array[Double], from: Int, len: Int, step: Int): Double =
    fold4(data, from, len, step, Double.PositiveInfinity)(
      (acc, x) => if x >= acc || acc != acc then acc else x,
      (acc, x) => if x >= acc || acc != acc then acc else x
    )

  def sum(data: Array[Float], from: Int, len: Int, step: Int): Double =
    fold4(data, from, len, step, 0.0)((acc, x) => acc + x.toDouble, _ + _)

  def product(data: Array[Float], from: Int, len: Int, step: Int): Double =
    fold4(data, from, len, step, 1.0)((acc, x) => acc * x.toDouble, _ * _)

  /** Sum of squared deviations from `μ`. */
  def sumSqDev(data: Array[Float], from: Int, len: Int, step: Int, μ: Double): Double =
    fold4(data, from, len, step, 0.0)((acc, x) => acc + (x.toDouble - μ) * (x.toDouble - μ), _ + _)

  def max(data: Array[Float], from: Int, len: Int, step: Int): Float =
    fold4(data, from, len, step, Float.NegativeInfinity)(
      (acc, x) => if x <= acc || acc != acc then acc else x,
      (acc, x) => if x <= acc || acc != acc then acc else x
    )

  def min(data: Array[Float], from: Int, len: Int, step: Int): Float =
    fold4(data, from, len, step, Float.PositiveInfinity)(
      (acc, x) => if x >= acc || acc != acc then acc else x,
      (acc, x) => if x >= acc || acc != acc then acc else x
    )

  def sum(data: Array[Int], from: Int, len: Int, step: Int): Int =
    fold4(data, from, len, step, 0)(_ + _, _ + _)

  /** For when the sum may not fit in an `Int`. Exact while it is below 2⁵³. */
  def sumInDouble(data: Array[Int], from: Int, len: Int, step: Int): Double =
    fold4(data, from, len, step, 0.0)((acc, x) => acc + x.toDouble, _ + _)

  def product(data: Array[Int], from: Int, len: Int, step: Int): Int =
    fold4(data, from, len, step, 1)(_ * _, _ * _)

  def max(data: Array[Int], from: Int, len: Int, step: Int): Int =
    fold4(data, from, len, step, Int.MinValue)(Math.max(_, _), Math.max(_, _))

  def min(data: Array[Int], from: Int, len: Int, step: Int): Int =
    fold4(data, from, len, step, Int.MaxValue)(Math.min(_, _), Math.min(_, _))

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

  /** Whether any element equals `value`. */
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
