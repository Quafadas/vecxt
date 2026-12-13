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
  */
private[vecxt] object JsNativeReductions:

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

  /** Sum of squared deviations from `μ`. */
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

  def meanAndVariance(vec: Array[Double], mode: VarianceMode): MeanAndVariance =
    val μ = sum(vec) / vec.length
    MeanAndVariance(μ, sumSqDev(vec, μ) / VarianceMode.denominator(vec.length, mode))
  end meanAndVariance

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

  /** Integer addition wraps exactly, so the result is bit-identical to a single accumulator. */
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

  /** Sum of Ints accumulated in `Double`, so it cannot overflow. */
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

  def meanAndVarianceI(vec: Array[Int], mode: VarianceMode): MeanAndVariance =
    val μ = sumI(vec) / vec.length
    MeanAndVariance(μ, sumSqDevI(vec, μ) / VarianceMode.denominator(vec.length, mode))
  end meanAndVarianceI
end JsNativeReductions
