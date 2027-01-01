package vecxt.reinsurance

/** Tail risk measures of a set of simulated or observed outcomes, each taken to be equally likely.
  *
  * These are not part of `vecxt.all`: use `import vecxt.reinsurance.*`.
  */
extension (thisVector: Array[Double])

  /** Calculate tail dependence between two distributions. Tail dependence measures the proportion of observations that
    * appear in both tails at a given confidence level. This is useful for understanding the co-movement of extreme
    * values in two related datasets.
    *
    * The tail here is the *largest* values, unlike for the other methods in this file. Element `i` of both arrays must
    * belong to the same scenario.
    *
    * {{{
    * import vecxt.reinsurance.*
    *
    * val a = Array(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0)
    * val b = Array(2.0, 1.0, 4.0, 3.0, 8.0, 5.0, 6.0, 7.0)
    * a.qdep(0.75, a) // => 1.0
    * a.qdep(0.75, b) // => 0.5
    * a.qdep(0.75, a * -1.0) // => 0.0
    * }}}
    *
    * Caveats:
    *   - The number shared is divided by `n * (1 - alpha)`, which is not rounded, while the tail is. So the result is
    *     below 1 even for identical data, unless that is a whole number.
    *   - There is no tolerance for rounding error here. With 10 values, `alpha = 0.9` should leave a tail of one value,
    *     but `10 * (1 - 0.9)` is a little less than 1, so the tail is empty and the result is 0, even for identical
    *     data.
    *   - If values are tied at the edge of the tail, the ones that come first in the array are taken.
    *   - Lengths are not compared: a mismatch gives a meaningless number. A NaN counts as the largest value.
    *   - `alpha = 1` gives NaN.
    *
    * {{{
    * import vecxt.reinsurance.*
    *
    * val a = Array(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0)
    * a.qdep(0.75, a) // => 0.8
    * a.qdep(0.9, a) // => 0.0
    * }}}
    *
    * @param alpha
    *   Confidence level (e.g., 0.95 for 95% confidence)
    * @param thatVector
    *   The second array to compare against, as long as this one
    * @return
    *   The proportion of shared tail observations (0.0 to 1.0)
    */
  def qdep(alpha: Double, thatVector: Array[Double]): Double =
    val numYears = thisVector.length
    val nte = numYears * (1.0 - alpha);

    val fte = Math.floor(nte).toInt;

    val order = Ordering.Double.TotalOrdering.reverse

    val (_, originalPositionThis) =
      thisVector.toVector.zipWithIndex.sortBy(_._1)(using order).unzip
    val (_, originalPositionThat) =
      thatVector.toVector.zipWithIndex.sortBy(_._1)(using order).unzip

    val tailIdxThis = originalPositionThis.slice(0, fte).toSet
    val tailIdxThat = originalPositionThat.slice(0, fte).toSet

    val sharedTail = tailIdxThis.intersect(tailIdxThat).size
    sharedTail.toDouble / nte
  end qdep

  /** Calculate Tail Value at Risk (TVaR), also known as Conditional Value at Risk (CVaR) or Expected Shortfall: the
    * mean of the worst, here the smallest, `1 - alpha` of the values.
    *
    * {{{
    * import vecxt.reinsurance.*
    *
    * val profit = Array(5.0, 1.0, 4.0, 2.0, 3.0, 6.0, 10.0, 9.0, 8.0, 7.0)
    * profit.tVar(0.8) // => 1.5
    * profit.tVar(0.5) // => 3.0
    * }}}
    *
    * The smallest values are the worst for a profit. For losses, where high is bad, negate the values first and the
    * result after. The sign of the result is not changed, although many texts report the measure of a profit as a
    * positive loss.
    *
    * {{{
    * import vecxt.reinsurance.*
    *
    * val losses = Array(5.0, 1.0, 4.0, 2.0, 3.0, 6.0, 10.0, 9.0, 8.0, 7.0)
    * -(losses * -1.0).tVar(0.8) // => 9.5
    * -(losses * -1.0).VaR(0.8) // => 9.0
    * }}}
    *
    * Caveats:
    *   - The tail is a whole number of values. The usual definition of Expected Shortfall gives a partial weight to the
    *     next value, so the two agree only if `n * (1 - alpha)` is whole. Below, a tail of 2.5 values is cut to 2, and
    *     the usual definition gives 1.8.
    *   - A tolerance of `1e-11` keeps an exact tail from being rounded down to one value less. It is too small for
    *     about a million values and more: with 1,000,000 values and `alpha = 0.9`, the tail currently has 99,999 and
    *     not 100,000.
    *   - If there is not one whole value in the tail, the result is NaN. [[VaR]] gives the minimum in that case.
    *   - `alpha` is not checked. Passing 95 instead of 0.95 gives zero, and a negative `alpha` reads past the end of
    *     the array.
    *   - A NaN counts as the largest value, so it is left out of the tail without notice.
    *
    * {{{
    * import vecxt.reinsurance.*
    *
    * val profit = Array(5.0, 1.0, 4.0, 2.0, 3.0, 6.0, 10.0, 9.0, 8.0, 7.0)
    * profit.tVar(0.75) // => 1.5
    * profit.tVar(0.95).isNaN // => true
    * }}}
    *
    * @param alpha
    *   Confidence level (e.g., 0.95 for 95% confidence)
    * @return
    *   The average value in the tail (lower values)
    */
  def tVar(alpha: Double): Double =
    val numYears = thisVector.length
    val nte = numYears * (1.0 - alpha);
    val fte = Math.floor(nte + 0.00000000001).toInt; // numberic precision is a pain.
    val sorted = thisVector.sorted
    var i = 0
    var tailSum = 0.0;
    while i < fte do
      tailSum += sorted(i);
      i += 1;
    end while
    tailSum / fte.toDouble;
  end tVar

  /** Calculate Value at Risk (VaR) at the given confidence level alpha: the largest value in the tail that [[tVar]]
    * averages, which is an estimate of the `1 - alpha` quantile.
    *
    * {{{
    * import vecxt.reinsurance.*
    *
    * val profit = Array(5.0, 1.0, 4.0, 2.0, 3.0, 6.0, 10.0, 9.0, 8.0, 7.0)
    * profit.VaR(0.8) // => 2.0
    * profit.VaR(0.95) // => 1.0
    * }}}
    *
    * It is always one of the values, without interpolation, so it differs from the default quantile of NumPy or R. Its
    * sign is not changed, so it is a threshold on the profit and not a positive loss. See [[tVar]] for how to use it on
    * losses.
    *
    * Caveats: if there is not one whole value in the tail, the result is the minimum, as in the second call above.
    * `alpha` is not checked, and an empty array fails with an index error (undefined behaviour on JS).
    *
    * @param alpha
    *   Confidence level (e.g., 0.95 for 95% confidence)
    * @return
    *   The VaR value at the specified confidence level
    */
  def VaR(alpha: Double): Double =
    val numYears = thisVector.length
    val nte = numYears * (1.0 - alpha);
    val fte = Math.floor(nte + 0.00000000001).toInt;
    val sorted = thisVector.sorted
    if fte > 0 then sorted(fte - 1) else sorted(0)
    end if
  end VaR

  /** Calculate both TVaR and VaR at the given confidence level alpha. It sorts once, so it is cheaper than calling
    * [[tVar]] and [[VaR]], and has the same caveats.
    *
    * {{{
    * import vecxt.reinsurance.*
    *
    * val profit = Array(5.0, 1.0, 4.0, 2.0, 3.0, 6.0, 10.0, 9.0, 8.0, 7.0)
    * val r = profit.tVarWithVaR(0.5)
    * r.VaR // => 5.0
    * r.TVaR // => 3.0
    * r.cl // => 0.5
    * }}}
    *
    * Caveat: `cl` is `1 - alpha`, the size of the tail, and not the confidence level that was passed in.
    *
    * @param alpha
    *   Confidence level (e.g., 0.95 for 95% confidence)
    * @return
    *   A named tuple with (cl, VaR, TVaR) where cl = 1-alpha
    */
  def tVarWithVaR(alpha: Double): (cl: Double, VaR: Double, TVaR: Double) =
    val numYears = thisVector.length
    val nte = numYears * (1.0 - alpha);
    val fte = Math.floor(nte + 0.00000000001).toInt;
    val sorted = thisVector.sorted

    var i = 0
    var tailSum = 0.0;
    while i < fte do
      tailSum += sorted(i);
      i += 1;
    end while
    val tvar = tailSum / fte.toDouble
    val var_value = if fte > 0 then sorted(fte - 1) else sorted(0)
    val confidence_level = 1.0 - alpha

    (cl = confidence_level, VaR = var_value, TVaR = tvar)
  end tVarWithVaR

  /** Calculate multiple (TVaR, VaR) pairs for different confidence levels. This is more efficient than calling
    * tVarWithVaR multiple times as it only sorts once. The caveats of [[tVar]] and [[VaR]] apply.
    *
    * {{{
    * import vecxt.reinsurance.*
    *
    * val profit = Array(5.0, 1.0, 4.0, 2.0, 3.0, 6.0, 10.0, 9.0, 8.0, 7.0)
    * val rs = profit.tVarWithVaRBatch(Array(0.5, 0.75))
    * rs.map(_.VaR) // => [5.0, 2.0]
    * rs.map(_.TVaR) // => [3.0, 1.5]
    * rs.map(_.cl) // => [0.5, 0.25]
    * }}}
    *
    * @param alphas
    *   Array of confidence levels
    * @return
    *   Array of named tuples containing (cl, VaR, TVaR) for each confidence level where cl = 1-alpha, in the order of
    *   `alphas`
    */
  def tVarWithVaRBatch(alphas: Array[Double]): Array[(cl: Double, VaR: Double, TVaR: Double)] =
    val sorted = thisVector.sorted
    val numYears = thisVector.length
    val result = Array.ofDim[(cl: Double, VaR: Double, TVaR: Double)](alphas.length)

    var alphaIdx = 0
    while alphaIdx < alphas.length do
      val alpha = alphas(alphaIdx)
      val nte = numYears * (1.0 - alpha)
      val fte = Math.floor(nte + 0.00000000001).toInt

      var i = 0
      var tailSum = 0.0
      while i < fte do
        tailSum += sorted(i)
        i += 1
      end while

      val tvar = tailSum / fte.toDouble
      val var_value = if fte > 0 then sorted(fte - 1) else sorted(0)
      val confidence_level = 1.0 - alpha

      result(alphaIdx) = (cl = confidence_level, VaR = var_value, TVaR = tvar)
      alphaIdx += 1
    end while

    result
  end tVarWithVaRBatch

  /** Return a boolean mask indicating which elements are in the tail (used in TVaR calculation). This is useful for
    * identifying which observations contribute to the tail risk.
    *
    * {{{
    * import vecxt.reinsurance.*
    *
    * val profit = Array(5.0, 1.0, 4.0, 2.0, 3.0)
    * profit.tVarIdx(0.5) // => [false, true, false, true, false]
    *
    * // The same scenarios, in another set of results.
    * val other = Array(10.0, 20.0, 30.0, 40.0, 50.0)
    * other.mask(profit.tVarIdx(0.5)) // => [20.0, 40.0]
    * }}}
    *
    * If values are tied at the edge of the tail, the ones that come first in the array are taken. If there is not one
    * whole value in the tail, every element of the mask is false.
    *
    * @param alpha
    *   Confidence level (e.g., 0.95 for 95% confidence)
    * @return
    *   A boolean array where true indicates the element is in the tail
    */
  def tVarIdx(alpha: Double): Array[Boolean] =
    val numYears = thisVector.length
    val nte = numYears * (1.0 - alpha);
    val fte = Math.floor(nte + 0.00000000001).toInt;
    val sorted = thisVector.toVector.zipWithIndex.sortBy(_._1).map(_._2)
    val idx = new Array[Boolean](numYears)
    var i = 0
    while i < fte do
      idx(sorted(i)) = true;
      i = i + 1
    end while
    idx

  end tVarIdx
end extension
