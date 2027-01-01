package vecxt

import scala.annotation.targetName

import vecxt.MatrixNDArrayBridge.*
import vecxt.broadcast.ShapeMismatchException
import vecxt.matrix.Matrix
import vecxt.ndarray.*

/** `Array[Float]` methods whose names clash with the `NDArray` extensions below. */
private[vecxt] object NDArrayFloatReductionHelpers:
  import vecxt.floatarrays.*

  def sum(d: Array[Float]): Float = d.sum
  def product(d: Array[Float]): Float = d.productSIMD
  def variance(d: Array[Float]): Float = d.variance
  def max(d: Array[Float]): Float = d.maxSIMD
  def min(d: Array[Float]): Float = d.minSIMD
  def argmax(d: Array[Float]): Int = d.argmax
  def argmin(d: Array[Float]): Int = d.argmin
  def dot(d1: Array[Float], d2: Array[Float]): Float = d1.dot(d2)
  def matmul(m1: Matrix[Float], m2: Matrix[Float]): Matrix[Float] = vecxt.all.matmul(m1)(m2, 1.0f, 0.0f)

end NDArrayFloatReductionHelpers

/** Reductions of an `NDArray[Float]`: to one number, or along one axis; and the dot and matrix products.
  *
  * Without an argument each reduces every element, whatever the number of axes. With `axis` it reduces that axis away,
  * so the result has one fewer. That is a new dense column-major array, and is 0-dimensional if the input was 1-D: read
  * it with `.scalar`.
  *
  * {{{
  * val a = NDArray(Array(1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f), Array(2, 3))
  * a // => [[1.0, 3.0, 5.0], [2.0, 4.0, 6.0]]
  * a.sum // => 21.0
  * a.sum(0) // => [3.0, 7.0, 11.0]
  * a.sum(1) // => [9.0, 12.0]
  * a.sum(1).sum(0).scalar // => 21.0
  * }}}
  *
  * Any view can be reduced: a slice, transposed, reversed or broadcast. Nothing here changes its input.
  */
object NDArrayFloatReductions:

  // ── Private helper functions ──────────────────────────────────────────────

  /** Remove axis `axis` from a shape array, producing a shape with one fewer dimension. */
  private[NDArrayFloatReductions] def removeAxis(shape: Array[Int], axis: Int): Array[Int] =
    val result = new Array[Int](shape.length - 1)
    var i = 0
    var j = 0
    while i < shape.length do
      if i != axis then
        result(j) = shape(i)
        j += 1
      end if
      i += 1
    end while
    result
  end removeAxis

  /** Reduces all of `a`, one run at a time. */
  private[NDArrayFloatReductions] inline def reduceRuns(
      a: NDArray[Float],
      inline initial: Double,
      inline kernel: (Array[Float], Int, Int, Int) => Double,
      inline f: (Double, Double) => Double
  ): Double =
    var acc = initial
    NDArrayRuns.foreachRun(a)((start, len, step) => acc = f(acc, kernel(a.data, start, len, step)))
    acc
  end reduceRuns

  /** Axis reduction kernel: reduces `a` along `axis` using `f` with `initial` accumulator.
    *
    * Output shape = `a.shape` with dimension `axis` removed. Output is always col-major.
    *
    * `kernel` reduces one run, and is used where elements along `axis` are adjacent. If not `simdOnly`, it is also used
    * without SIMD and for any run along the first axis, for its independent accumulators. The scalar `max` / `min` of
    * floating point must be `simdOnly`: of -0.0 and 0.0 they keep the first.
    */
  private[NDArrayFloatReductions] inline def reduceAxis(
      a: NDArray[Float],
      axis: Int,
      inline initial: Float,
      inline f: (Float, Float) => Float,
      inline simdOnly: Boolean,
      inline kernel: (Array[Float], Int, Int, Int) => Float
  ): NDArray[Float] =
    val outShape = removeAxis(a.shape, axis)
    val out = new Array[Float](shapeProduct(outShape))
    val adjacent = NDArrayRuns.adjacentAlong(a, axis)
    if if simdOnly then RunReductions.HasSimd && adjacent else adjacent || axis == 0 then
      NDArrayRuns.reduceEachRun(a, axis, out)((start, len, step) => kernel(a.data, start, len, step))
    else
      java.util.Arrays.fill(out, initial)
      NDArrayRuns.foldAxis(a, axis, out)(f)
    end if
    mkNDArray(out, outShape, colMajorStrides(outShape), 0)
  end reduceAxis

  /** Sums along `axis`, added up in `Double`, in the column-major order of the result. */
  private[NDArrayFloatReductions] def sumAxisInDouble(a: NDArray[Float], axis: Int): Array[Double] =
    val out = new Array[Double](shapeProduct(removeAxis(a.shape, axis)))
    // Not `RunReductions.sum`, whose SIMD accumulates in `Float` and so stops growing at a large enough total.
    if NDArrayRuns.adjacentAlong(a, axis) || axis == 0 then
      NDArrayRuns.reduceEachRun(a, axis, out)((start, len, step) => StridedReductions.sum(a.data, start, len, step))
    else NDArrayRuns.foldAxis(a, axis, out)(_ + _)
    end if
    out
  end sumAxisInDouble

  /** Sums along `axis`, each divided by `divisor`. Rounds to `Float` only once, at the end. */
  private[NDArrayFloatReductions] def scaledSumAxis(a: NDArray[Float], axis: Int, divisor: Double): NDArray[Float] =
    val sums = sumAxisInDouble(a, axis)
    val out = new Array[Float](sums.length)
    var i = 0
    while i < out.length do
      out(i) = (sums(i) / divisor).toFloat
      i += 1
    end while
    val outShape = removeAxis(a.shape, axis)
    mkNDArray(out, outShape, colMajorStrides(outShape), 0)
  end scaledSumAxis

  /** `f(sum of squared deviations, length)` of the elements along `axis`, for each element of the result. Deviations
    * are from the element of `centres` in the same place, in column-major order. Added up in `Double`.
    */
  private inline def squaredDeviations(a: NDArray[Float], axis: Int, centres: Array[Double])(
      inline f: (Double, Int) => Double
  ): NDArray[Float] =
    val outShape = removeAxis(a.shape, axis)
    val out = new Array[Float](centres.length)
    val len = a.shape(axis)
    var r = 0
    while r < out.length do
      val start = NDArrayRuns.runStart(a, axis, r)
      out(r) = f(StridedReductions.sumSqDev(a.data, start, len, a.strides(axis), centres(r)), len).toFloat
      r += 1
    end while
    mkNDArray(out, outShape, colMajorStrides(outShape), 0)
  end squaredDeviations

  /** Means along `axis`, not yet rounded to `Float`. */
  private def meansInDouble(a: NDArray[Float], axis: Int): Array[Double] =
    val means = sumAxisInDouble(a, axis)
    var i = 0
    while i < means.length do
      means(i) /= a.shape(axis)
      i += 1
    end while
    means
  end meansInDouble

  /** Axis arg-reduction kernel: returns the index along `axis` of the extremum at each output position. */
  private[NDArrayFloatReductions] inline def argReduceAxis(
      a: NDArray[Float],
      axis: Int,
      inline initial: Float,
      inline compare: (Float, Float) => Boolean
  ): NDArray[Int] =
    val outShape = removeAxis(a.shape, axis)
    val outN = shapeProduct(outShape)
    val bestVals = new Array[Float](outN)
    java.util.Arrays.fill(bestVals, initial)
    val outIdx = new Array[Int](outN)

    val n = a.numel
    val ndim = a.ndim
    val inCumProd = colMajorStrides(a.shape)
    val outStrides = reducedStrides(a.shape, axis)
    // Neighbours along the first axis are a fixed step apart, so only the start of each column needs the divisions.
    val rows = a.shape(0)
    val stepIn = a.strides(0)
    val stepOut = outStrides(0)
    val stepCoord = if axis == 0 then 1 else 0

    var j = 0
    while j < n do
      var posIn = a.offset
      var posOut = 0
      var axisCoord = 0
      var k = 1
      while k < ndim do
        val coord = (j / inCumProd(k)) % a.shape(k)
        posIn += coord * a.strides(k)
        posOut += coord * outStrides(k)
        if k == axis then axisCoord = coord
        end if
        k += 1
      end while
      val end = j + rows
      while j < end do
        val v = a.data(posIn)
        if compare(v, bestVals(posOut)) then
          bestVals(posOut) = v
          outIdx(posOut) = axisCoord
        end if
        posIn += stepIn
        posOut += stepOut
        axisCoord += stepCoord
        j += 1
      end while
    end while

    mkNDArray(outIdx, outShape, colMajorStrides(outShape), 0)
  end argReduceAxis

  // ── Extension methods on NDArray[Float] ─────────────────────────────────

  extension (a: NDArray[Float])

    // ── Full reductions ────────────────────────────────────────────────────

    /** Sum of all elements. 0 if there are none.
      *
      * {{{
      * NDArray(Array(1.0f, 2.0f, 3.0f, 4.0f), Array(2, 2)).sum // => 10.0
      * }}}
      *
      * Caveat: on the JVM, elements that are adjacent in memory are added up in `Float`, so a small element added to a
      * large running total can be lost. JS and Native add up in `Double`. So does `sum(axis)`, on every platform, and
      * it rounds only at the end: for a long 1-D array, `a.sum(0).scalar` is more accurate on the JVM.
      */
    @targetName("ndFloatSum")
    def sum: Float =
      if a.isContiguous then NDArrayFloatReductionHelpers.sum(a.data)
      else reduceRuns(a, 0.0, RunReductions.sum, _ + _).toFloat

    /** Arithmetic mean of all elements. NaN if there are none.
      *
      * {{{
      * NDArray(Array(1.0f, 2.0f, 3.0f, 4.0f), Array(2, 2)).mean // => 2.5
      * }}}
      *
      * Caveat: this divides the result of `sum`, which is a `Float`, so it is infinite if the sum does not fit in one.
      * `mean(axis)` divides before rounding, and is not.
      *
      * {{{
      * val a = NDArray.fromArray(Array(3e38f, 3e38f))
      * a.mean.isInfinite // => true
      * a.mean(0).scalar == 3e38f // => true
      * }}}
      */
    @targetName("ndFloatMean")
    def mean: Float =
      a.sum / a.numel.toFloat

    /** Minimum element, or NaN if any element is NaN.
      *
      * Caveat: if there are no elements this is positive infinity, and does not throw.
      *
      * {{{
      * NDArray(Array(4.0f, 1.0f, 7.0f, 3.0f), Array(2, 2)).min // => 1.0
      * NDArray.fromArray(Array(1.0f, Float.NaN)).min // => NaN
      * NDArray.empty[Float]().min // => Infinity
      * }}}
      *
      * If the minimum is zero and the array holds both `0.0` and `-0.0`, the result can be either of them.
      */
    @targetName("ndFloatMin")
    def min: Float =
      if a.isContiguous then NDArrayFloatReductionHelpers.min(a.data)
      else reduceRuns(a, Double.PositiveInfinity, RunReductions.min(_, _, _, _).toDouble, Math.min(_, _)).toFloat

    /** Maximum element, or NaN if any element is NaN.
      *
      * Caveat: if there are no elements this is negative infinity, and does not throw.
      *
      * {{{
      * NDArray(Array(4.0f, 1.0f, 7.0f, 3.0f), Array(2, 2)).max // => 7.0
      * NDArray.fromArray(Array(1.0f, Float.NaN)).max // => NaN
      * NDArray.empty[Float]().max // => -Infinity
      * }}}
      *
      * If the maximum is zero and the array holds both `0.0` and `-0.0`, the result can be either of them.
      */
    @targetName("ndFloatMax")
    def max: Float =
      if a.isContiguous then NDArrayFloatReductionHelpers.max(a.data)
      else reduceRuns(a, Double.NegativeInfinity, RunReductions.max(_, _, _, _).toDouble, Math.max(_, _)).toFloat

    /** Product of all elements. 1 if there are none.
      *
      * {{{
      * NDArray(Array(1.0f, 2.0f, 3.0f, 4.0f), Array(2, 2)).product // => 24.0
      * }}}
      *
      * Elements are not multiplied in order, and a partial product can overflow even if the whole product would not. On
      * the JVM partial products can be held in `Float`.
      */
    @targetName("ndFloatProduct")
    def product: Float =
      if a.isContiguous then NDArrayFloatReductionHelpers.product(a.data)
      else reduceRuns(a, 1.0, RunReductions.product, _ * _).toFloat

    /** Population variance: the mean squared deviation from the mean, dividing by `numel` and not by `numel - 1`.
      *
      * NaN if there are no elements, and 0 if there is one. For the sample variance, use
      * `a.toArray.variance(VarianceMode.Sample)`.
      *
      * {{{
      * val a = NDArray(Array(1.0f, 3.0f, 5.0f, 7.0f), Array(2, 2))
      * a.variance // => 5.0
      * NDArray(Array(1.0f, 2.0f, 3.0f), Array(3)).toArray.variance(VarianceMode.Sample) // => 1.0
      * }}}
      *
      * Caveat: on the JVM the mean is currently rounded to `Float` before the deviations are taken from it. If the
      * spread of the values is close to the spacing of `Float`s of that size, the result can be too large, for instance
      * twice the true variance.
      */
    @targetName("ndFloatVariance")
    def variance: Float =
      if a.isContiguous then NDArrayFloatReductionHelpers.variance(a.data)
      else
        val m = reduceRuns(a, 0.0, RunReductions.sum, _ + _) / a.numel
        (reduceRuns(a, 0.0, RunReductions.sumSqDev(_, _, _, _, m), _ + _) / a.numel).toFloat

    /** Population standard deviation: the square root of `variance`, which divides by `numel` and not by `numel - 1`.
      * NaN if there are no elements, and 0 if there is one.
      *
      * {{{
      * NDArray.fromArray(Array(1.0f, 3.0f, 5.0f, 3.0f, 3.0f, 3.0f, 1.0f, 5.0f)).variance // => 2.0
      * NDArray.fromArray(Array(2.0f, 4.0f, 4.0f, 4.0f, 5.0f, 5.0f, 7.0f, 9.0f)).std // => 2.0
      * }}}
      *
      * Caveat: on the JVM this shares the rounding of the mean described at `variance`. `std(axis)` does not.
      */
    @targetName("ndFloatStd")
    def std: Float = Math.sqrt(a.variance).toFloat

    /** L2 (Euclidean) norm: √(Σ xᵢ²). 0 if there are no elements.
      *
      * For a 2-D array this is the Frobenius norm, and not the spectral one.
      *
      * {{{
      * NDArray.fromArray(Array(3.0f, 4.0f)).norm // => 5.0
      * NDArray(Array(1.0f, 1.0f, 1.0f, 1.0f), Array(2, 2)).norm // => 2.0
      * }}}
      *
      * Caveat: the squares are added up without scaling. On the JVM that currently happens in `Float` for elements that
      * are adjacent in memory, so the result can be infinite if an element is above about 1e19, and elements below
      * about 1e-23 can count as 0. JS and Native add them up in `Double`, which has room for the square of any `Float`.
      */
    @targetName("ndFloatNorm")
    def norm: Float =
      Math.sqrt(reduceRuns(a, 0.0, RunReductions.sumSqDev(_, _, _, _, 0.0), _ + _)).toFloat

    /** Index of the maximum element (flat, col-major order).
      *
      * That is the position in `a.flatten`. In a 2-D array it is row `i % rows`, column `i / rows`. The first one wins
      * a tie, and a NaN counts as the maximum, so the first NaN wins if there is one.
      *
      * {{{
      * val a = NDArray(Array(4.0f, 9.0f, 1.0f, 9.0f, 1.0f, 2.0f), Array(2, 3))
      * a // => [[4.0, 1.0, 1.0], [9.0, 9.0, 2.0]]
      * a.argmax // => 1
      * a.T.argmax // => 3
      * NDArray.fromArray(Array(1.0f, Float.NaN, 2.0f)).argmax // => 1
      * }}}
      *
      * Caveat: if there are no elements this is -1 for an array that owns its data, but currently 0 for an empty view.
      */
    @targetName("ndFloatArgmax")
    def argmax: Int =
      if a.isColMajor then NDArrayFloatReductionHelpers.argmax(a.data)
      else
        val best = a.max
        if best != best then NDArrayRuns.firstIndex(a)(p => a.data(p) != a.data(p))
        else NDArrayRuns.firstIndex(a)(p => a.data(p) == best)
        end if
    end argmax

    /** Index of the minimum element (flat, col-major order).
      *
      * That is the position in `a.flatten`. In a 2-D array it is row `i % rows`, column `i / rows`. The first one wins
      * a tie, and a NaN counts as the minimum, so the first NaN wins if there is one.
      *
      * {{{
      * val a = NDArray(Array(4.0f, 9.0f, 1.0f, 9.0f, 1.0f, 2.0f), Array(2, 3))
      * a // => [[4.0, 1.0, 1.0], [9.0, 9.0, 2.0]]
      * a.argmin // => 2
      * a.T.argmin // => 1
      * NDArray.fromArray(Array(1.0f, Float.NaN, 2.0f)).argmin // => 1
      * }}}
      *
      * Caveat: if there are no elements this is -1 for an array that owns its data, but currently 0 for an empty view.
      */
    @targetName("ndFloatArgmin")
    def argmin: Int =
      if a.isColMajor then NDArrayFloatReductionHelpers.argmin(a.data)
      else
        val best = a.min
        if best != best then NDArrayRuns.firstIndex(a)(p => a.data(p) != a.data(p))
        else NDArrayRuns.firstIndex(a)(p => a.data(p) == best)
        end if
    end argmin

    // ── Axis reductions ────────────────────────────────────────────────────

    /** Sum along axis `axis`. Result has one fewer dimension.
      *
      * In a 2-D array axis 0 runs down the rows, so `sum(0)` gives one total for each column, and `sum(1)` one for each
      * row.
      *
      * Added up in `Double` and rounded to `Float` once, at the end.
      *
      * {{{
      * val a = NDArray(Array(1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f), Array(2, 3))
      * a // => [[1.0, 3.0, 5.0], [2.0, 4.0, 6.0]]
      * a.sum(0) // => [3.0, 7.0, 11.0]
      * a.sum(1) // => [9.0, 12.0]
      * a.sum(2) // throws InvalidNDArray
      * }}}
      *
      * @param axis
      *   the axis to reduce, in `[0, ndim)`. Negative axes are not supported.
      * @throws vecxt.InvalidNDArray
      *   if there is no such axis
      */
    @targetName("ndFloatSumAxis")
    def sum(axis: Int): NDArray[Float] =
      if axis < 0 || axis >= a.ndim then throw InvalidNDArray(s"Axis $axis out of range [0, ${a.ndim})")
      end if
      scaledSumAxis(a, axis, 1.0)
    end sum

    /** Mean along axis `axis`. The sums are `Double`, and are rounded to `Float` only after dividing.
      *
      * {{{
      * val a = NDArray(Array(1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f), Array(2, 3))
      * a.mean(0) // => [1.5, 3.5, 5.5]
      * a.mean(1) // => [3.0, 4.0]
      * }}}
      *
      * @param axis
      *   the axis to reduce, in `[0, ndim)`. Negative axes are not supported.
      * @throws vecxt.InvalidNDArray
      *   if there is no such axis
      */
    @targetName("ndFloatMeanAxis")
    def mean(axis: Int): NDArray[Float] =
      if axis < 0 || axis >= a.ndim then throw InvalidNDArray(s"Axis $axis out of range [0, ${a.ndim})")
      end if
      scaledSumAxis(a, axis, a.shape(axis).toDouble)
    end mean

    /** Population variance along axis `axis`: each sum of squared deviations is divided by the length of the axis, and
      * not by one less.
      *
      * {{{
      * val a = NDArray(Array(1.0f, 2.0f, 3.0f, 6.0f, 5.0f, 10.0f), Array(2, 3))
      * a // => [[1.0, 3.0, 5.0], [2.0, 6.0, 10.0]]
      * a.variance(0) // => [0.25, 2.25, 6.25]
      * }}}
      *
      * The mean is kept in `Double`, and only the result is rounded to `Float`. On the JVM this is more accurate than
      * `variance` without an argument: for a 1-D array, use `a.variance(0).scalar`.
      *
      * @param axis
      *   the axis to reduce, in `[0, ndim)`. Negative axes are not supported.
      * @throws vecxt.InvalidNDArray
      *   if there is no such axis
      */
    @targetName("ndFloatVarianceAxis")
    def variance(axis: Int): NDArray[Float] =
      if axis < 0 || axis >= a.ndim then throw InvalidNDArray(s"Axis $axis out of range [0, ${a.ndim})")
      end if
      squaredDeviations(a, axis, meansInDouble(a, axis))(_ / _)
    end variance

    /** Population standard deviation along axis `axis`: the square root of `variance(axis)`.
      *
      * {{{
      * val a = NDArray(Array(1.0f, 2.0f, 3.0f, 6.0f, 5.0f, 10.0f), Array(2, 3))
      * a // => [[1.0, 3.0, 5.0], [2.0, 6.0, 10.0]]
      * a.std(0) // => [0.5, 1.5, 2.5]
      * }}}
      *
      * @param axis
      *   the axis to reduce, in `[0, ndim)`. Negative axes are not supported.
      * @throws vecxt.InvalidNDArray
      *   if there is no such axis
      */
    @targetName("ndFloatStdAxis")
    def std(axis: Int): NDArray[Float] =
      if axis < 0 || axis >= a.ndim then throw InvalidNDArray(s"Axis $axis out of range [0, ${a.ndim})")
      end if
      squaredDeviations(a, axis, meansInDouble(a, axis))((s, n) => Math.sqrt(s / n))
    end std

    /** L2 (Euclidean) norm along axis `axis`. In a 2-D array `norm(0)` gives the length of each column, and `norm(1)`
      * of each row.
      *
      * {{{
      * val a = NDArray(Array(3.0f, 4.0f, 0.0f, 2.0f, 6.0f, 8.0f), Array(2, 3))
      * a // => [[3.0, 0.0, 6.0], [4.0, 2.0, 8.0]]
      * a.norm(0) // => [5.0, 2.0, 10.0]
      * }}}
      *
      * The squares are added up in `Double` on every platform, which has room for the square of any `Float`. So this
      * does not overflow where `norm` without an argument can.
      *
      * @param axis
      *   the axis to reduce, in `[0, ndim)`. Negative axes are not supported.
      * @throws vecxt.InvalidNDArray
      *   if there is no such axis
      */
    @targetName("ndFloatNormAxis")
    def norm(axis: Int): NDArray[Float] =
      if axis < 0 || axis >= a.ndim then throw InvalidNDArray(s"Axis $axis out of range [0, ${a.ndim})")
      end if
      squaredDeviations(a, axis, new Array[Double](shapeProduct(removeAxis(a.shape, axis))))((s, _) => Math.sqrt(s))
    end norm

    /** Min along axis `axis`. NaN wherever the elements reduced include a NaN.
      *
      * {{{
      * val a = NDArray(Array(4.0f, 9.0f, 1.0f, 7.0f, 8.0f, 2.0f), Array(2, 3))
      * a // => [[4.0, 1.0, 8.0], [9.0, 7.0, 2.0]]
      * a.min(0) // => [4.0, 1.0, 2.0]
      * a.min(1) // => [1.0, 2.0]
      * }}}
      *
      * @param axis
      *   the axis to reduce, in `[0, ndim)`. Negative axes are not supported.
      * @throws vecxt.InvalidNDArray
      *   if there is no such axis
      */
    @targetName("ndFloatMinAxis")
    def min(axis: Int): NDArray[Float] =
      if axis < 0 || axis >= a.ndim then throw InvalidNDArray(s"Axis $axis out of range [0, ${a.ndim})")
      end if
      reduceAxis(a, axis, Float.PositiveInfinity, Math.min(_, _), true, RunReductions.min)
    end min

    /** Max along axis `axis`. NaN wherever the elements reduced include a NaN.
      *
      * {{{
      * val a = NDArray(Array(4.0f, 9.0f, 1.0f, 7.0f, 8.0f, 2.0f), Array(2, 3))
      * a // => [[4.0, 1.0, 8.0], [9.0, 7.0, 2.0]]
      * a.max(0) // => [9.0, 7.0, 8.0]
      * a.max(1) // => [8.0, 9.0]
      * }}}
      *
      * @param axis
      *   the axis to reduce, in `[0, ndim)`. Negative axes are not supported.
      * @throws vecxt.InvalidNDArray
      *   if there is no such axis
      */
    @targetName("ndFloatMaxAxis")
    def max(axis: Int): NDArray[Float] =
      if axis < 0 || axis >= a.ndim then throw InvalidNDArray(s"Axis $axis out of range [0, ${a.ndim})")
      end if
      reduceAxis(a, axis, Float.NegativeInfinity, Math.max(_, _), true, RunReductions.max)
    end max

    /** Product along axis `axis`. Multiplied up in `Float`, so a partial product can overflow even if the whole would
      * not.
      *
      * {{{
      * val a = NDArray(Array(1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f), Array(2, 3))
      * a.product(0) // => [2.0, 12.0, 30.0]
      * a.product(1) // => [15.0, 48.0]
      * }}}
      *
      * @param axis
      *   the axis to reduce, in `[0, ndim)`. Negative axes are not supported.
      * @throws vecxt.InvalidNDArray
      *   if there is no such axis
      */
    @targetName("ndFloatProductAxis")
    def product(axis: Int): NDArray[Float] =
      if axis < 0 || axis >= a.ndim then throw InvalidNDArray(s"Axis $axis out of range [0, ${a.ndim})")
      end if
      val outShape = removeAxis(a.shape, axis)
      val out = new Array[Float](shapeProduct(outShape))
      java.util.Arrays.fill(out, 1.0f)
      NDArrayRuns.foldAxis(a, axis, out)(_ * _)
      mkNDArray(out, outShape, colMajorStrides(outShape), 0)
    end product

    /** Argmax along axis `axis`. Returns NDArray[Int] of indices.
      *
      * Each is a position along `axis`, and not a flat index as from `argmax` without an argument. The first wins a
      * tie. A NaN counts as the maximum, so the first NaN wins.
      *
      * {{{
      * val a = NDArray(Array(4.0f, 9.0f, 1.0f, 7.0f, 8.0f, 2.0f), Array(2, 3))
      * a // => [[4.0, 1.0, 8.0], [9.0, 7.0, 2.0]]
      * a.argmax(0) // => [1, 1, 0]
      * a.argmax(1) // => [2, 0]
      * }}}
      *
      * @param axis
      *   the axis to reduce, in `[0, ndim)`. Negative axes are not supported.
      * @throws vecxt.InvalidNDArray
      *   if there is no such axis
      */
    @targetName("ndFloatArgmaxAxis")
    def argmax(axis: Int): NDArray[Int] =
      if axis < 0 || axis >= a.ndim then throw InvalidNDArray(s"Axis $axis out of range [0, ${a.ndim})")
      end if
      argReduceAxis(a, axis, Float.NegativeInfinity, (x, best) => best == best && !(x <= best))
    end argmax

    /** Argmin along axis `axis`. Returns NDArray[Int] of indices.
      *
      * Each is a position along `axis`, and not a flat index as from `argmin` without an argument. The first wins a
      * tie. A NaN counts as the minimum, so the first NaN wins.
      *
      * {{{
      * val a = NDArray(Array(4.0f, 9.0f, 1.0f, 7.0f, 8.0f, 2.0f), Array(2, 3))
      * a // => [[4.0, 1.0, 8.0], [9.0, 7.0, 2.0]]
      * a.argmin(0) // => [0, 0, 1]
      * a.argmin(1) // => [1, 2]
      * }}}
      *
      * @param axis
      *   the axis to reduce, in `[0, ndim)`. Negative axes are not supported.
      * @throws vecxt.InvalidNDArray
      *   if there is no such axis
      */
    @targetName("ndFloatArgminAxis")
    def argmin(axis: Int): NDArray[Int] =
      if axis < 0 || axis >= a.ndim then throw InvalidNDArray(s"Axis $axis out of range [0, ${a.ndim})")
      end if
      argReduceAxis(a, axis, Float.PositiveInfinity, (x, best) => best == best && !(x >= best))
    end argmin

    // ── Linear algebra ─────────────────────────────────────────────────────

    /** Dot product of two 1-D NDArrays.
      *
      * {{{
      * val a = NDArray.fromArray(Array(1.0f, 2.0f, 3.0f))
      * val b = NDArray.fromArray(Array(4.0f, 5.0f, 6.0f))
      * a.dot(b) // => 32.0
      * a.dot(b(2 to 0 by -1)) // => 28.0
      * a.dot(b.slice(0, 0, 2)) // throws ShapeMismatchException
      * }}}
      *
      * Caveat: if both arrays are dense, the products are added up in `Float`, so a small one added to a large running
      * total can be lost, and a product above about 3e38 is infinite. If either is a view they are added up in
      * `Double`.
      *
      * Caveat: two empty arrays give 0 on the JVM and JS. On Native this currently throws, unless one of them is a
      * view.
      *
      * @throws vecxt.InvalidNDArray
      *   if either is not 1-D. For a matrix times a vector, use [[matmul]] with `unsqueeze(1)`.
      * @throws vecxt.broadcast.ShapeMismatchException
      *   if the lengths differ
      */
    @targetName("ndFloatDot")
    def dot(b: NDArray[Float]): Float =
      if a.ndim != 1 then throw InvalidNDArray(s"dot requires 1-D arrays, got ndim=${a.ndim}")
      end if
      if b.ndim != 1 then throw InvalidNDArray(s"dot requires 1-D arrays, got ndim=${b.ndim}")
      end if
      if a.shape(0) != b.shape(0) then
        throw ShapeMismatchException(s"dot: length mismatch: ${a.shape(0)} vs ${b.shape(0)}")
      end if

      if a.isColMajor && b.isColMajor then NDArrayFloatReductionHelpers.dot(a.data, b.data)
      else
        var acc = 0.0
        var i = 0
        while i < a.shape(0) do
          acc += a.data(a.offset + i * a.strides(0)).toDouble * b.data(b.offset + i * b.strides(0))
          i += 1
        end while
        acc.toFloat
      end if
    end dot

    /** Matrix multiply two 2-D NDArrays. Result shape: [a.shape(0), b.shape(1)].
      *
      * The result is a new dense column-major array. Either operand may be any view.
      *
      * {{{
      * val a = NDArray(Array(1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f), Array(2, 3))
      * a // => [[1.0, 3.0, 5.0], [2.0, 4.0, 6.0]]
      * a.matmul(a.T) // => [[35.0, 44.0], [44.0, 56.0]]
      *
      * val v = NDArray.fromArray(Array(1.0f, 0.0f, 2.0f))
      * a.matmul(v.unsqueeze(1)).squeeze(1) // => [11.0, 14.0]
      * a.matmul(a) // throws ShapeMismatchException
      * }}}
      *
      * Unlike numpy's `matmul`, this takes neither 1-D arrays nor stacks of matrices. Neither array may have a
      * dimension of 0: on the JVM that currently throws an `IndexOutOfBoundsException`.
      *
      * @throws vecxt.InvalidNDArray
      *   if either is not 2-D
      * @throws vecxt.broadcast.ShapeMismatchException
      *   if `a.shape(1)` is not `b.shape(0)`
      */
    @targetName("ndFloatMatmul")
    def matmul(b: NDArray[Float]): NDArray[Float] =
      if a.ndim != 2 then throw InvalidNDArray(s"matmul requires 2-D arrays, got ndim=${a.ndim}")
      end if
      if b.ndim != 2 then throw InvalidNDArray(s"matmul requires 2-D arrays, got ndim=${b.ndim}")
      end if
      if a.shape(1) != b.shape(0) then
        throw ShapeMismatchException(s"matmul: inner dimension mismatch: ${a.shape(1)} vs ${b.shape(0)}")
      end if
      NDArrayFloatReductionHelpers.matmul(a.toMatrix, b.toMatrix).toNDArray
    end matmul

    /** Alias for matmul.
      *
      * It binds more tightly than `+`, and than the elementwise `*`: `a * b @@ c` is `a * (b @@ c)`.
      *
      * {{{
      * val a = NDArray(Array(1.0f, 2.0f, 3.0f, 4.0f), Array(2, 2))
      * val b = NDArray(Array(0.0f, 1.0f, 1.0f, 0.0f), Array(2, 2))
      * a @@ b // => [[3.0, 1.0], [4.0, 2.0]]
      * a + a @@ b // => [[4.0, 4.0], [6.0, 6.0]]
      * }}}
      */
    @targetName("ndFloatMatmulOperator")
    def @@(b: NDArray[Float]): NDArray[Float] = a.matmul(b)

  end extension

end NDArrayFloatReductions
