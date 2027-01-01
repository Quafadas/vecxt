package vecxt

/** What to divide the sum of squared deviations by, for the methods `variance`, `std`, `stdDev` and `meanAndVariance`.
  *
  * Those that can be called without a mode use [[VarianceMode.Population]]. That is also the default of NumPy, but not
  * of R, MATLAB or pandas, which use the sample variance.
  *
  * {{{
  * val x = Array(1.0, 3.0, 5.0, 7.0, 9.0)
  * x.variance // => 8.0
  * x.variance(VarianceMode.Population) // => 8.0
  * x.variance(VarianceMode.Sample) // => 10.0
  * }}}
  */
enum VarianceMode:
  /** Divides by `n`. This is the variance of the values themselves, if they are everything there is. */
  case Population

  /** Divides by `n - 1`, which is Bessel's correction. This is the unbiased estimate of a variance from an independent
    * sample. It is undefined for a single value, for which the result is NaN. For an empty array the variance is
    * currently `-0.0`, where the population variance is NaN.
    */
  case Sample
end VarianceMode

/** Holds [[denominator]]. */
object VarianceMode:
  /** The number to divide the sum of squared deviations of `length` values by.
    *
    * {{{
    * VarianceMode.denominator(5, VarianceMode.Population) // => 5.0
    * VarianceMode.denominator(5, VarianceMode.Sample) // => 4.0
    * }}}
    *
    * Caveat: nothing is checked. In `Sample` mode it is 0 for one value and -1 for none.
    */
  def denominator(length: Int, mode: VarianceMode): Double =
    mode match
      case VarianceMode.Population => length.toDouble
      case VarianceMode.Sample     => (length - 1).toDouble
end VarianceMode

/** The result of a mean-and-variance pass over `Array[Double]` or `Array[Int]`.
  *
  * {{{
  * val r = Array(1.0, 3.0, 5.0, 7.0, 9.0).meanAndVariance(VarianceMode.Sample)
  * r.mean // => 5.0
  * r.variance // => 10.0
  * Array(2, 4).meanAndVariance(VarianceMode.Population).variance // => 1.0
  * }}}
  *
  * Two results are equal if both numbers are the same, where NaN equals NaN but `0.0` does not equal `-0.0`. Equality
  * is exact, so compare with a tolerance to allow for rounding.
  *
  * {{{
  * MeanAndVariance(1.0, Double.NaN) == MeanAndVariance(1.0, Double.NaN) // => true
  * MeanAndVariance(0.0, 1.0) == MeanAndVariance(-0.0, 1.0) // => false
  * }}}
  *
  * Replaces the named tuple `(mean: Double, variance: Double)`, and the reason is measured rather than assumed
  * (vecxt/issues/105):
  *
  *   - A named tuple erases to `scala.Tuple2`, so reading one field costs an unbox. Check C3 measured `variance(mode)`
  *     — whose whole body is `meanAndVariance(mode).variance` — at 37 bytes against a 35-byte `MaxInlineSize`, roughly
  *     30 of them being the destructuring.
  *   - Check D1 measured 59.33 bytes/op allocated when a caller reads the pair. Notably it measured **zero** for
  *     `variance(mode)`, where the pair is dead and escape analysis scalarizes it — so the allocation is real only for
  *     callers who actually want both numbers, which is every caller of `meanAndVariance`.
  *
  * Two primitive `double` fields is one flat object with nothing nested for escape analysis to chase, and a field read
  * is an `invokevirtual` on a final class rather than an unbox.
  *
  * `final class`, not `case class`, for the reason recorded on [[vecxt.matrix.Layout]]: `case class` synthesises
  * `productElement: Int => Object`, which boxes.
  *
  * No `unapply`, deliberately. `val (m, v) = arr.meanAndVariance` was the old idiom and is now `.mean` / `.variance`;
  * `val (m, v) = x` is a `Tuple2` pattern and cannot match a non-tuple whatever the companion offers, so restoring
  * destructuring would mean `case MeanAndVariance(m, v) =>` at every site — new API surface to buy back a spelling.
  *
  * @param mean
  *   the arithmetic mean
  * @param variance
  *   the variance, for the [[VarianceMode]] that was asked for. It is not the standard deviation.
  */
final class MeanAndVariance(val mean: Double, val variance: Double):
  override def toString: String = s"mean: $mean, variance: $variance"

  // `java.lang.Double.compare` rather than `==`: an empty or single-element input gives a NaN variance, and
  // `NaN == NaN` is false, so `==` would make such a result unequal to itself.
  override def equals(that: Any): Boolean = that match
    case o: MeanAndVariance =>
      java.lang.Double.compare(mean, o.mean) == 0 && java.lang.Double.compare(variance, o.variance) == 0
    case _ => false

  override def hashCode: Int = 31 * mean.hashCode() + variance.hashCode()
end MeanAndVariance

/** The `Array[Float]` counterpart of [[MeanAndVariance]], carrying two primitive `float` fields.
  *
  * {{{
  * val r = Array(1.0f, 3.0f, 5.0f, 7.0f, 9.0f).meanAndVariance(VarianceMode.Sample)
  * r.mean // => 5.0
  * r.variance // => 10.0
  * }}}
  *
  * It has the same equality as [[MeanAndVariance]], and a `MeanAndVarianceF` never equals a `MeanAndVariance`.
  *
  * A separate class rather than one generic in the element type: `MeanAndVariance[A]` would erase `A` to `Object` and
  * box both fields, which is the cost being removed. The float kernels accumulate in `Double` and narrow once at the
  * end, so this describes the result, not the arithmetic.
  *
  * @param mean
  *   the arithmetic mean
  * @param variance
  *   the variance, for the [[VarianceMode]] that was asked for. It is not the standard deviation.
  */
final class MeanAndVarianceF(val mean: Float, val variance: Float):
  override def toString: String = s"mean: $mean, variance: $variance"

  override def equals(that: Any): Boolean = that match
    case o: MeanAndVarianceF =>
      java.lang.Float.compare(mean, o.mean) == 0 && java.lang.Float.compare(variance, o.variance) == 0
    case _ => false

  override def hashCode: Int = 31 * mean.hashCode() + variance.hashCode()
end MeanAndVarianceF
