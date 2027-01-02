package vecxt.reinsurance

import vecxt.annotations.HotPath
import vecxt.dimCheck

/** The number of values in the tail: `n * (1 - alpha)` rounded down, but at least one if there are any values at all.
  *
  * In floating point, a product that should be whole can land just below it: `10 * (1 - 0.9)` is 0.9999999999999998.
  * The error grows with `n`, so the tolerance does too.
  */
private[vecxt] def tailSize(n: Int, alpha: Double): Int =
  require(alpha >= 0.0 && alpha <= 1.0, s"alpha must be between 0 and 1 (0.95 for 95%), but was $alpha")
  val whole = Math.floor(n * (1.0 - alpha) + n * 1e-12).toInt
  Math.min(n, Math.max(1, whole))
end tailSize

/** Tail risk measures of a set of simulated or observed outcomes, each taken to be equally likely.
  *
  * All of them use a tail of `n * (1 - alpha)` values, rounded down to a whole number, but never less than one value.
  * `alpha` must be between 0 and 1.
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
    *   - If values are tied at the edge of the tail, the ones that come first in the array are taken.
    *   - A NaN counts as the largest value.
    *   - Empty arrays give NaN.
    *
    * @param alpha
    *   Confidence level (e.g., 0.95 for 95% confidence)
    * @param thatVector
    *   The second array to compare against, as long as this one
    * @return
    *   The proportion of shared tail observations (0.0 to 1.0)
    * @throws java.lang.IllegalArgumentException
    *   if `alpha` is not between 0 and 1
    * @throws vecxt.VectorDimensionMismatch
    *   if the arrays differ in length
    */
  def qdep(alpha: Double, thatVector: Array[Double]): Double =
    dimCheck(thisVector, thatVector)
    val fte = tailSize(thisVector.length, alpha)

    val order = Ordering.Double.TotalOrdering.reverse

    val (_, originalPositionThis) =
      thisVector.toVector.zipWithIndex.sortBy(_._1)(using order).unzip
    val (_, originalPositionThat) =
      thatVector.toVector.zipWithIndex.sortBy(_._1)(using order).unzip

    val tailIdxThis = originalPositionThis.slice(0, fte).toSet
    val tailIdxThat = originalPositionThat.slice(0, fte).toSet

    val sharedTail = tailIdxThis.intersect(tailIdxThat).size
    sharedTail.toDouble / fte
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
    *   - If `n * (1 - alpha)` is less than one, the result is the minimum, as for [[VaR]]. The usual definition gives
    *     the minimum there too.
    *   - An empty array gives NaN.
    *   - A NaN counts as the largest value, so it is left out of the tail without notice.
    *
    * {{{
    * import vecxt.reinsurance.*
    *
    * val profit = Array(5.0, 1.0, 4.0, 2.0, 3.0, 6.0, 10.0, 9.0, 8.0, 7.0)
    * profit.tVar(0.75) // => 1.5
    * profit.tVar(0.95) // => 1.0
    * }}}
    *
    * @param alpha
    *   Confidence level (e.g., 0.95 for 95% confidence)
    * @return
    *   The average value in the tail (lower values)
    * @throws java.lang.IllegalArgumentException
    *   if `alpha` is not between 0 and 1
    */
  @HotPath
  def tVar(alpha: Double): Double =
    val numYears = thisVector.length
    val fte = tailSize(numYears, alpha)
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
    * If `n * (1 - alpha)` is less than one, the result is the minimum, as in the second call above. An empty array
    * gives NaN.
    *
    * @param alpha
    *   Confidence level (e.g., 0.95 for 95% confidence)
    * @return
    *   The VaR value at the specified confidence level
    * @throws java.lang.IllegalArgumentException
    *   if `alpha` is not between 0 and 1
    */
  def VaR(alpha: Double): Double =
    val numYears = thisVector.length
    val fte = tailSize(numYears, alpha)
    val sorted = thisVector.sorted
    if fte > 0 then sorted(fte - 1) else Double.NaN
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
    * @throws java.lang.IllegalArgumentException
    *   if `alpha` is not between 0 and 1
    */
  @HotPath
  def tVarWithVaR(alpha: Double): (cl: Double, VaR: Double, TVaR: Double) =
    val numYears = thisVector.length
    val fte = tailSize(numYears, alpha)
    val sorted = thisVector.sorted

    var i = 0
    var tailSum = 0.0;
    while i < fte do
      tailSum += sorted(i);
      i += 1;
    end while
    val tvar = tailSum / fte.toDouble
    val var_value = if fte > 0 then sorted(fte - 1) else Double.NaN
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
    * @throws java.lang.IllegalArgumentException
    *   if any of `alphas` is not between 0 and 1
    */
  @HotPath
  def tVarWithVaRBatch(alphas: Array[Double]): Array[(cl: Double, VaR: Double, TVaR: Double)] =
    val sorted = thisVector.sorted
    val numYears = thisVector.length
    val result = Array.ofDim[(cl: Double, VaR: Double, TVaR: Double)](alphas.length)

    var alphaIdx = 0
    while alphaIdx < alphas.length do
      val alpha = alphas(alphaIdx)
      val fte = tailSize(numYears, alpha)

      var i = 0
      var tailSum = 0.0
      while i < fte do
        tailSum += sorted(i)
        i += 1
      end while

      val tvar = tailSum / fte.toDouble
      val var_value = if fte > 0 then sorted(fte - 1) else Double.NaN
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
    * If values are tied at the edge of the tail, the ones that come first in the array are taken.
    *
    * @param alpha
    *   Confidence level (e.g., 0.95 for 95% confidence)
    * @return
    *   A boolean array where true indicates the element is in the tail
    * @throws java.lang.IllegalArgumentException
    *   if `alpha` is not between 0 and 1
    */
  @HotPath
  def tVarIdx(alpha: Double): Array[Boolean] =
    val numYears = thisVector.length
    val fte = tailSize(numYears, alpha)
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
