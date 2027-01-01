package vecxt

/** Scalar reduction kernels shared by the JS and Native `doublearrays`.
  *
  * Each keeps several independent accumulators. With one, every add waits on the previous result, so the loop runs at
  * FP-add latency rather than issue rate; neither LLVM (without fast-math) nor V8 will reassociate floating point adds
  * to fix that on their own. Four chains measured ~3x faster than one for `sum` (see
  * `benchmark/src/SumBenchmark.scala`); eight were no better here, unlike the JVM's SIMD kernel.
  *
  * Variance is two-pass for Double, Float and Int, matching the JVM `meanAndVarianceTwoPass`. It replaces single-pass
  * Welford, which divides once per element and measured ~7x slower (see `benchmark/src/VarianceBenchmark.scala`).
  *
  * The changed association order moves results by summation-order noise only.
  *
  * Nothing here checks its arguments. Where there are two arrays, the second must be at least as long as the first, and
  * its extra elements are ignored. The suffix gives the element type: none for `Double`, `F` for `Float`, `I` for
  * `Int`.
  */
private[vecxt] object JsNativeReductions:

  /** The sum. Zero for an empty array. */
  def sum(vec: Array[Double]): Double =
    val n = vec.length
    val bound4 = n - (n % 4)
    var a0 = 0.0
    var a1 = 0.0
    var a2 = 0.0
    var a3 = 0.0
    var i = 0
    while i < bound4 do
      a0 += vec(i)
      a1 += vec(i + 1)
      a2 += vec(i + 2)
      a3 += vec(i + 3)
      i += 4
    end while
    var t = (a0 + a1) + (a2 + a3)
    while i < n do
      t += vec(i)
      i += 1
    end while
    t
  end sum

  /** Sum of squared deviations from `μ`. Zero for an empty array. */
  def sumSqDev(vec: Array[Double], μ: Double): Double =
    val n = vec.length
    val bound4 = n - (n % 4)
    var a0 = 0.0
    var a1 = 0.0
    var a2 = 0.0
    var a3 = 0.0
    var i = 0
    while i < bound4 do
      val d0 = vec(i) - μ
      val d1 = vec(i + 1) - μ
      val d2 = vec(i + 2) - μ
      val d3 = vec(i + 3) - μ
      a0 += d0 * d0
      a1 += d1 * d1
      a2 += d2 * d2
      a3 += d3 * d3
      i += 4
    end while
    var t = (a0 + a1) + (a2 + a3)
    while i < n do
      val d = vec(i) - μ
      t += d * d
      i += 1
    end while
    t
  end sumSqDev

  /** The mean, and the variance about it. Both are NaN for an empty array. `Sample` of one element gives a NaN
    * variance.
    */
  def meanAndVariance(vec: Array[Double], mode: VarianceMode): MeanAndVariance =
    val μ = sum(vec) / vec.length
    MeanAndVariance(μ, sumSqDev(vec, μ) / VarianceMode.denominator(vec.length, mode))
  end meanAndVariance

  /** The product. One for an empty array. */
  def product(vec: Array[Double]): Double =
    val n = vec.length
    val bound4 = n - (n % 4)
    var a0 = 1.0
    var a1 = 1.0
    var a2 = 1.0
    var a3 = 1.0
    var i = 0
    while i < bound4 do
      a0 *= vec(i)
      a1 *= vec(i + 1)
      a2 *= vec(i + 2)
      a3 *= vec(i + 3)
      i += 4
    end while
    var t = (a0 * a1) * (a2 * a3)
    while i < n do
      t *= vec(i)
      i += 1
    end while
    t
  end product

  /** Sum of `(a(i) - μa) * (b(i) - μb)`, the cross-product pass of a two-pass covariance. */
  def sumCrossDev(a: Array[Double], μa: Double, b: Array[Double], μb: Double): Double =
    val n = a.length
    val bound4 = n - (n % 4)
    var a0 = 0.0
    var a1 = 0.0
    var a2 = 0.0
    var a3 = 0.0
    var i = 0
    while i < bound4 do
      a0 += (a(i) - μa) * (b(i) - μb)
      a1 += (a(i + 1) - μa) * (b(i + 1) - μb)
      a2 += (a(i + 2) - μa) * (b(i + 2) - μb)
      a3 += (a(i + 3) - μa) * (b(i + 3) - μb)
      i += 4
    end while
    var t = (a0 + a1) + (a2 + a3)
    while i < n do
      t += (a(i) - μa) * (b(i) - μb)
      i += 1
    end while
    t
  end sumCrossDev

  // ── Float: accumulate in Double, as these platforms always have ──────────────

  /** The sum, accumulated in `Double` and not rounded to `Float`. Zero for an empty array. */
  def sumF(vec: Array[Float]): Double =
    val n = vec.length
    val bound4 = n - (n % 4)
    var a0 = 0.0
    var a1 = 0.0
    var a2 = 0.0
    var a3 = 0.0
    var i = 0
    while i < bound4 do
      a0 += vec(i)
      a1 += vec(i + 1)
      a2 += vec(i + 2)
      a3 += vec(i + 3)
      i += 4
    end while
    var t = (a0 + a1) + (a2 + a3)
    while i < n do
      t += vec(i)
      i += 1
    end while
    t
  end sumF

  /** The product, accumulated in `Double` and not rounded to `Float`. One for an empty array. */
  def productF(vec: Array[Float]): Double =
    val n = vec.length
    val bound4 = n - (n % 4)
    var a0 = 1.0
    var a1 = 1.0
    var a2 = 1.0
    var a3 = 1.0
    var i = 0
    while i < bound4 do
      a0 *= vec(i)
      a1 *= vec(i + 1)
      a2 *= vec(i + 2)
      a3 *= vec(i + 3)
      i += 4
    end while
    var t = (a0 * a1) * (a2 * a3)
    while i < n do
      t *= vec(i)
      i += 1
    end while
    t
  end productF

  /** Sum of squared deviations from `μ`, computed in `Double`. Zero for an empty array. */
  def sumSqDevF(vec: Array[Float], μ: Double): Double =
    val n = vec.length
    val bound4 = n - (n % 4)
    var a0 = 0.0
    var a1 = 0.0
    var a2 = 0.0
    var a3 = 0.0
    var i = 0
    while i < bound4 do
      val d0 = vec(i).toDouble - μ
      val d1 = vec(i + 1).toDouble - μ
      val d2 = vec(i + 2).toDouble - μ
      val d3 = vec(i + 3).toDouble - μ
      a0 += d0 * d0
      a1 += d1 * d1
      a2 += d2 * d2
      a3 += d3 * d3
      i += 4
    end while
    var t = (a0 + a1) + (a2 + a3)
    while i < n do
      val d = vec(i).toDouble - μ
      t += d * d
      i += 1
    end while
    t
  end sumSqDevF

  /** [[meanAndVariance]] for `Float`. It is computed in `Double`, and only the two results are rounded. */
  def meanAndVarianceF(vec: Array[Float], mode: VarianceMode): MeanAndVarianceF =
    val μ = sumF(vec) / vec.length
    MeanAndVarianceF(μ.toFloat, (sumSqDevF(vec, μ) / VarianceMode.denominator(vec.length, mode)).toFloat)
  end meanAndVarianceF

  /** Float cross-product pass: the deviations and their product stay in `Float`, as before, and accumulate in `Double`.
    */
  def sumCrossDevF(a: Array[Float], μa: Float, b: Array[Float], μb: Float): Double =
    val n = a.length
    val bound4 = n - (n % 4)
    var a0 = 0.0
    var a1 = 0.0
    var a2 = 0.0
    var a3 = 0.0
    var i = 0
    while i < bound4 do
      a0 += (a(i) - μa) * (b(i) - μb)
      a1 += (a(i + 1) - μa) * (b(i + 1) - μb)
      a2 += (a(i + 2) - μa) * (b(i + 2) - μb)
      a3 += (a(i + 3) - μa) * (b(i + 3) - μb)
      i += 4
    end while
    var t = (a0 + a1) + (a2 + a3)
    while i < n do
      t += (a(i) - μa) * (b(i) - μb)
      i += 1
    end while
    t
  end sumCrossDevF

  // ── Int ──────────────────────────────────────────────────────────────────────

  /** The dot product. Products and sums wrap on overflow. Integer addition wraps exactly, so the result is
    * bit-identical to a single accumulator.
    */
  def dotI(a: Array[Int], b: Array[Int]): Int =
    val n = a.length
    val bound4 = n - (n % 4)
    var a0 = 0
    var a1 = 0
    var a2 = 0
    var a3 = 0
    var i = 0
    while i < bound4 do
      a0 += a(i) * b(i)
      a1 += a(i + 1) * b(i + 1)
      a2 += a(i + 2) * b(i + 2)
      a3 += a(i + 3) * b(i + 3)
      i += 4
    end while
    var t = (a0 + a1) + (a2 + a3)
    while i < n do
      t += a(i) * b(i)
      i += 1
    end while
    t
  end dotI

  /** Sum of Ints accumulated in `Double`, so it cannot overflow. Exact while it is below 2^53. */
  def sumI(vec: Array[Int]): Double =
    val n = vec.length
    val bound4 = n - (n % 4)
    var a0 = 0.0
    var a1 = 0.0
    var a2 = 0.0
    var a3 = 0.0
    var i = 0
    while i < bound4 do
      a0 += vec(i)
      a1 += vec(i + 1)
      a2 += vec(i + 2)
      a3 += vec(i + 3)
      i += 4
    end while
    var t = (a0 + a1) + (a2 + a3)
    while i < n do
      t += vec(i)
      i += 1
    end while
    t
  end sumI

  /** Sum of squared deviations from `μ`, computed in `Double`, so the squares cannot overflow. */
  def sumSqDevI(vec: Array[Int], μ: Double): Double =
    val n = vec.length
    val bound4 = n - (n % 4)
    var a0 = 0.0
    var a1 = 0.0
    var a2 = 0.0
    var a3 = 0.0
    var i = 0
    while i < bound4 do
      val d0 = vec(i) - μ
      val d1 = vec(i + 1) - μ
      val d2 = vec(i + 2) - μ
      val d3 = vec(i + 3) - μ
      a0 += d0 * d0
      a1 += d1 * d1
      a2 += d2 * d2
      a3 += d3 * d3
      i += 4
    end while
    var t = (a0 + a1) + (a2 + a3)
    while i < n do
      val d = vec(i) - μ
      t += d * d
      i += 1
    end while
    t
  end sumSqDevI

  /** [[meanAndVariance]] for `Int`, computed in `Double`. */
  def meanAndVarianceI(vec: Array[Int], mode: VarianceMode): MeanAndVariance =
    val μ = sumI(vec) / vec.length
    MeanAndVariance(μ, sumSqDevI(vec, μ) / VarianceMode.denominator(vec.length, mode))
  end meanAndVarianceI

  // ── Max / min: ±Infinity start, and any NaN makes the result NaN, as on the JVM ──────────────────────────────────
  // Nothing rounds, so splitting the chain cannot change the result, except which of +0.0 / -0.0 is returned when
  // both are the extreme value.

  /** The largest element, or NaN if any is NaN. Negative infinity for an empty array. */
  def max(vec: Array[Double]): Double =
    val n = vec.length
    val bound4 = n - (n % 4)
    var a0 = Double.NegativeInfinity
    var a1 = Double.NegativeInfinity
    var a2 = Double.NegativeInfinity
    var a3 = Double.NegativeInfinity
    var i = 0
    while i < bound4 do
      val v0 = vec(i)
      val v1 = vec(i + 1)
      val v2 = vec(i + 2)
      val v3 = vec(i + 3)
      if !(v0 <= a0) then
        if v0 != v0 then return Double.NaN
        end if
        a0 = v0
      end if
      if !(v1 <= a1) then
        if v1 != v1 then return Double.NaN
        end if
        a1 = v1
      end if
      if !(v2 <= a2) then
        if v2 != v2 then return Double.NaN
        end if
        a2 = v2
      end if
      if !(v3 <= a3) then
        if v3 != v3 then return Double.NaN
        end if
        a3 = v3
      end if
      i += 4
    end while
    if a1 > a0 then a0 = a1
    end if
    if a3 > a2 then a2 = a3
    end if
    if a2 > a0 then a0 = a2
    end if
    while i < n do
      val v = vec(i)
      if !(v <= a0) then
        if v != v then return Double.NaN
        end if
        a0 = v
      end if
      i += 1
    end while
    a0
  end max

  /** The smallest element, or NaN if any is NaN. Positive infinity for an empty array. */
  def min(vec: Array[Double]): Double =
    val n = vec.length
    val bound4 = n - (n % 4)
    var a0 = Double.PositiveInfinity
    var a1 = Double.PositiveInfinity
    var a2 = Double.PositiveInfinity
    var a3 = Double.PositiveInfinity
    var i = 0
    while i < bound4 do
      val v0 = vec(i)
      val v1 = vec(i + 1)
      val v2 = vec(i + 2)
      val v3 = vec(i + 3)
      if !(v0 >= a0) then
        if v0 != v0 then return Double.NaN
        end if
        a0 = v0
      end if
      if !(v1 >= a1) then
        if v1 != v1 then return Double.NaN
        end if
        a1 = v1
      end if
      if !(v2 >= a2) then
        if v2 != v2 then return Double.NaN
        end if
        a2 = v2
      end if
      if !(v3 >= a3) then
        if v3 != v3 then return Double.NaN
        end if
        a3 = v3
      end if
      i += 4
    end while
    if a1 < a0 then a0 = a1
    end if
    if a3 < a2 then a2 = a3
    end if
    if a2 < a0 then a0 = a2
    end if
    while i < n do
      val v = vec(i)
      if !(v >= a0) then
        if v != v then return Double.NaN
        end if
        a0 = v
      end if
      i += 1
    end while
    a0
  end min

  // ── Pearson: two-pass ──────────────────────────────────────────────────────────────────────────────────────────

  /** Pearson's r, two-pass: centre on the means, then sum the deviation products. Replaces the one-pass `n·Σxy − Σx·Σy`
    * form, which cancels catastrophically when the mean is large relative to the spread (wrong in the third digit at an
    * offset of 1e6, NaN at 1e8). Two independent sets of three accumulators: six chains.
    *
    * Very large and very small values are rescaled, so they do not overflow or underflow. NaN if there are fewer than
    * two elements, if either array is constant, or if any element is NaN or infinite.
    */
  def pearson(a: Array[Double], b: Array[Double]): Double =
    val n = a.length
    val μa = sum(a) / n
    val μb = sum(b) / n
    val bound2 = n - (n % 2)
    var ab0 = 0.0
    var aa0 = 0.0
    var bb0 = 0.0
    var ab1 = 0.0
    var aa1 = 0.0
    var bb1 = 0.0
    var i = 0
    while i < bound2 do
      val da0 = a(i) - μa
      val db0 = b(i) - μb
      val da1 = a(i + 1) - μa
      val db1 = b(i + 1) - μb
      ab0 += da0 * db0
      aa0 += da0 * da0
      bb0 += db0 * db0
      ab1 += da1 * db1
      aa1 += da1 * da1
      bb1 += db1 * db1
      i += 2
    end while
    if i < n then
      val da = a(i) - μa
      val db = b(i) - μb
      ab0 += da * db
      aa0 += da * da
      bb0 += db * db
    end if
    val aa = aa0 + aa1
    val bb = bb0 + bb1
    if PearsonExtremes.inSafeRange(aa) && PearsonExtremes.inSafeRange(bb) then (ab0 + ab1) / Math.sqrt(aa * bb)
    else PearsonExtremes.rescaled(a, b)
    end if
  end pearson

  /** Float Pearson, computed in `Double` (means included) as these platforms always have. Needs no rescaling: the
    * squares of even the largest and smallest `Float` are well within the range of a `Double`.
    */
  def pearsonF(a: Array[Float], b: Array[Float]): Double =
    val n = a.length
    val μa = sumF(a) / n
    val μb = sumF(b) / n
    val bound2 = n - (n % 2)
    var ab0 = 0.0
    var aa0 = 0.0
    var bb0 = 0.0
    var ab1 = 0.0
    var aa1 = 0.0
    var bb1 = 0.0
    var i = 0
    while i < bound2 do
      val da0 = a(i) - μa
      val db0 = b(i) - μb
      val da1 = a(i + 1) - μa
      val db1 = b(i + 1) - μb
      ab0 += da0 * db0
      aa0 += da0 * da0
      bb0 += db0 * db0
      ab1 += da1 * db1
      aa1 += da1 * da1
      bb1 += db1 * db1
      i += 2
    end while
    if i < n then
      val da = a(i) - μa
      val db = b(i) - μb
      ab0 += da * db
      aa0 += da * da
      bb0 += db * db
    end if
    (ab0 + ab1) / Math.sqrt((aa0 + aa1) * (bb0 + bb1))
  end pearsonF
end JsNativeReductions
