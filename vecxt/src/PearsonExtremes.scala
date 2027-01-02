package vecxt

import vecxt.annotations.HotPath

/** Pearson's r for arrays whose sums of squared deviations leave the range of a `Double`. Each platform computes r its
  * own way first, and calls [[rescaled]] only if [[inSafeRange]] is false for either sum.
  */
private[vecxt] object PearsonExtremes:

  /** Whether a sum of squared deviations is far enough from the limits of a `Double` that its product with another such
    * sum neither overflows nor loses precision to underflow. False for zero, NaN and infinity.
    */
  def inSafeRange(sumSqDev: Double): Boolean = sumSqDev > 1e-140 && sumSqDev < 1e140

  /** Pearson's r of `a` and `b`, each scaled to have a largest absolute value of about one. r does not depend on scale.
    *
    * NaN if either array is constant, or has an element that is NaN or infinite. Does not check that the lengths match.
    */
  @HotPath
  def rescaled(a: Array[Double], b: Array[Double]): Double =
    val n = a.length
    val sa = scaleFor(a)
    val sb = scaleFor(b)
    var μa = 0.0
    var μb = 0.0
    var i = 0
    while i < n do
      μa += a(i) * sa
      μb += b(i) * sb
      i += 1
    end while
    μa /= n
    μb /= n

    var ab = 0.0
    var aa = 0.0
    var bb = 0.0
    i = 0
    while i < n do
      val da = a(i) * sa - μa
      val db = b(i) * sb - μb
      ab += da * db
      aa += da * da
      bb += db * db
      i += 1
    end while
    ab / Math.sqrt(aa * bb)
  end rescaled

  /** A factor that brings the largest absolute value in `v` to between 1 and 2, or to at least 2^-51 if it is
    * subnormal.
    *
    * A power of two, so that multiplying by it is exact. Any rounding would be relative to the elements, and so could
    * swamp a spread that is small next to the mean. Only elements some 300 orders of magnitude below the largest can
    * round, which does not matter.
    */
  private def scaleFor(v: Array[Double]): Double =
    var max = 0.0
    var i = 0
    while i < v.length do
      val x = Math.abs(v(i))
      if x > max then max = x
      end if
      i += 1
    end while
    // `getExponent` should give -1023 for zero and subnormals, but on Native it gives the true exponent, which is lower.
    // The factor would then be infinite. From -1023 up, a `Double` can hold it.
    Math.scalb(1.0, -Math.max(Math.getExponent(max), -1023))
  end scaleFor
end PearsonExtremes
