package vecxt

import vecxt.annotations.HotPath
import vecxt.broadcast.ShapeMismatchException
import vecxt.doublearrays.*
import vecxt.matrix.*
import vecxt.ndarray.*

/** Private helper object for delegating to Array[Double] and Matrix[Double] extension methods.
  *
  * This is defined as a top-level private object (not nested inside NDArrayReductions) so that NDArrayReductions'
  * extension methods are NOT in scope here. This prevents name-shadowing when calling, e.g., `arrays.dot` on
  * `Array[Double]`.
  */
private object NDArrayReductionHelpers:
  import vecxt.doublearrays.*
  import vecxt.DoubleMatrix.*

  def mean(d: Array[Double]): Double = d.mean
  def variance(d: Array[Double]): Double = d.variance
  def norm(d: Array[Double]): Double = d.norm
  def argmax(d: Array[Double]): Int = d.argmax
  def argmin(d: Array[Double]): Int = d.argmin
  def dot(d1: Array[Double], d2: Array[Double]): Double =
    d1.dot(d2)
  def matmul(m1: Matrix[Double], m2: Matrix[Double]): Matrix[Double] =
    m1.matmul(m2)

end NDArrayReductionHelpers

/** Reductions of an `NDArray[Double]`: to one number, or along one axis; and the dot and matrix products.
  *
  * Without an argument each reduces every element, whatever the number of axes. With `axis` it reduces that axis away,
  * so the result has one fewer. That is a new dense column-major array, and is 0-dimensional if the input was 1-D: read
  * it with `.scalar`.
  *
  * {{{
  * val a = NDArray(Array(1.0, 2.0, 3.0, 4.0, 5.0, 6.0), Array(2, 3))
  * a // => [[1.0, 3.0, 5.0], [2.0, 4.0, 6.0]]
  * a.sum // => 21.0
  * a.sum(0) // => [3.0, 7.0, 11.0]
  * a.sum(1) // => [9.0, 12.0]
  * a.sum(1).sum(0).scalar // => 21.0
  * }}}
  *
  * Any view can be reduced: a slice, transposed, reversed or broadcast. Nothing here changes its input.
  */
object NDArrayReductions:

  // ── Private helper functions ──────────────────────────────────────────────

  /** Remove axis `axis` from a shape array, producing a shape with one fewer dimension. */
  private[NDArrayReductions] def removeAxis(shape: Array[Int], axis: Int): Array[Int] =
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
  private[NDArrayReductions] inline def reduceRuns(
      a: NDArray[Double],
      inline initial: Double,
      inline kernel: (Array[Double], Int, Int, Int) => Double,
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
  private[NDArrayReductions] inline def reduceAxis(
      a: NDArray[Double],
      axis: Int,
      inline initial: Double,
      inline f: (Double, Double) => Double,
      inline simdOnly: Boolean,
      inline kernel: (Array[Double], Int, Int, Int) => Double
  ): NDArray[Double] =
    val outShape = removeAxis(a.shape, axis)
    val out = new Array[Double](shapeProduct(outShape))
    val adjacent = NDArrayRuns.adjacentAlong(a, axis)
    if if simdOnly then RunReductions.HasSimd && adjacent else adjacent || axis == 0 then
      NDArrayRuns.reduceEachRun(a, axis, out)((start, len, step) => kernel(a.data, start, len, step))
    else
      java.util.Arrays.fill(out, initial)
      NDArrayRuns.foldAxis(a, axis, out)(f)
    end if
    mkNDArray(out, outShape, colMajorStrides(outShape), 0)
  end reduceAxis

  /** Axis arg-reduction kernel: returns the index along `axis` of the extremum at each output position.
    *
    * `initial` should be `Double.NegativeInfinity` for argmax, `Double.PositiveInfinity` for argmin. `compare(newVal,
    * bestSoFar)` should return `true` when `newVal` is a better candidate. Elements along `axis` are visited in
    * increasing order, so a `compare` that takes a NaN and then never replaces one gives numpy's first-NaN rule.
    *
    * Output is `NDArray[Int]` of integral indices.
    */
  private[NDArrayReductions] inline def argReduceAxis(
      a: NDArray[Double],
      axis: Int,
      inline initial: Double,
      inline compare: (Double, Double) => Boolean
  ): NDArray[Int] =
    val outShape = removeAxis(a.shape, axis)
    val outN = shapeProduct(outShape)
    val bestVals = new Array[Double](outN)
    java.util.Arrays.fill(bestVals, initial)
    val outIdx = new Array[Int](outN)
    // There is no position to give. -1, as for `argmax` and `argmin` of a whole array with no elements.
    if a.shape(axis) == 0 then java.util.Arrays.fill(outIdx, -1)
    end if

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

  /** `f(sum of squared deviations, length)` of the elements along `axis`, for each element of the result. Deviations
    * are from the element of `centres` in the same place, in column-major order.
    */
  private inline def squaredDeviations(a: NDArray[Double], axis: Int, centres: Array[Double])(
      inline f: (Double, Int) => Double
  ): NDArray[Double] =
    val outShape = removeAxis(a.shape, axis)
    val out = new Array[Double](centres.length)
    val len = a.shape(axis)
    var r = 0
    while r < out.length do
      val start = NDArrayRuns.runStart(a, axis, r)
      out(r) = f(RunReductions.sumSqDev(a.data, start, len, a.strides(axis), centres(r)), len)
      r += 1
    end while
    mkNDArray(out, outShape, colMajorStrides(outShape), 0)
  end squaredDeviations

  // ── Extension methods on NDArray[Double] ─────────────────────────────────

  extension (a: NDArray[Double])

    // ── Full reductions ────────────────────────────────────────────────────

    /** Sum of all elements. 0 if there are none.
      *
      * Elements are not added in order, so the last bits can differ between layouts and platforms.
      *
      * {{{
      * NDArray(Array(1.0, 2.0, 3.0, 4.0), Array(2, 2)).sum // => 10.0
      * }}}
      */
    @HotPath
    def sum: Double =
      if a.isContiguous then a.data.sumSIMD // not `.sum`: shadowed here, so it boxes via `Numeric`
      else reduceRuns(a, 0.0, RunReductions.sum, _ + _)

    /** Arithmetic mean of all elements. NaN if there are none.
      *
      * {{{
      * NDArray(Array(1.0, 2.0, 3.0, 4.0), Array(2, 2)).mean // => 2.5
      * }}}
      */
    def mean: Double =
      if a.isContiguous then NDArrayReductionHelpers.mean(a.data)
      else a.sum / a.numel

    /** Minimum element, or NaN if any element is NaN.
      *
      * Caveat: if there are no elements this is positive infinity, and does not throw.
      *
      * {{{
      * NDArray(Array(4.0, 1.0, 7.0, 3.0), Array(2, 2)).min // => 1.0
      * NDArray.fromArray(Array(1.0, Double.NaN)).min // => NaN
      * NDArray.empty[Double]().min // => Infinity
      * }}}
      *
      * If the minimum is zero and the array holds both `0.0` and `-0.0`, the result can be either of them.
      */
    @HotPath
    def min: Double =
      if a.isContiguous then a.data.minSIMD
      else reduceRuns(a, Double.PositiveInfinity, RunReductions.min, Math.min(_, _))

    /** Maximum element, or NaN if any element is NaN.
      *
      * Caveat: if there are no elements this is negative infinity, and does not throw.
      *
      * {{{
      * NDArray(Array(4.0, 1.0, 7.0, 3.0), Array(2, 2)).max // => 7.0
      * NDArray.fromArray(Array(1.0, Double.NaN)).max // => NaN
      * NDArray.empty[Double]().max // => -Infinity
      * }}}
      *
      * If the maximum is zero and the array holds both `0.0` and `-0.0`, the result can be either of them.
      */
    @HotPath
    def max: Double =
      if a.isContiguous then a.data.maxSIMD
      else reduceRuns(a, Double.NegativeInfinity, RunReductions.max, Math.max(_, _))

    /** Product of all elements. 1 if there are none.
      *
      * {{{
      * NDArray(Array(1.0, 2.0, 3.0, 4.0), Array(2, 2)).product // => 24.0
      * }}}
      *
      * Elements are not multiplied in order, and a partial product can overflow even if the whole product would not.
      */
    @HotPath
    def product: Double =
      if a.isContiguous then a.data.productSIMD // not `.product`, as for `sum`
      else reduceRuns(a, 1.0, RunReductions.product, _ * _)

    /** Population variance: the mean squared deviation from the mean, dividing by `numel` and not by `numel - 1`.
      *
      * NaN if there are no elements, and 0 if there is one. For the sample variance, use
      * `a.toArray.variance(VarianceMode.Sample)`.
      *
      * {{{
      * val a = NDArray(Array(1.0, 3.0, 5.0, 7.0), Array(2, 2))
      * a.variance // => 5.0
      * NDArray(Array(1.0, 2.0, 3.0), Array(3)).toArray.variance(VarianceMode.Sample) // => 1.0
      * }}}
      */
    @HotPath
    def variance: Double =
      if a.isContiguous then NDArrayReductionHelpers.variance(a.data)
      else
        val m = a.mean
        reduceRuns(a, 0.0, RunReductions.sumSqDev(_, _, _, _, m), _ + _) / a.numel

    /** Population standard deviation: the square root of `variance`, which divides by `numel` and not by `numel - 1`.
      * NaN if there are no elements, and 0 if there is one.
      *
      * {{{
      * NDArray.fromArray(Array(1.0, 3.0, 5.0, 3.0, 3.0, 3.0, 1.0, 5.0)).variance // => 2.0
      * NDArray.fromArray(Array(2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0)).std // => 2.0
      * }}}
      */
    def std: Double = Math.sqrt(a.variance)

    /** L2 (Euclidean) norm: √(Σ xᵢ²). 0 if there are no elements.
      *
      * For a 2-D array this is the Frobenius norm, and not the spectral one.
      *
      * {{{
      * NDArray.fromArray(Array(3.0, 4.0)).norm // => 5.0
      * NDArray(Array(1.0, 1.0, 1.0, 1.0), Array(2, 2)).norm // => 2.0
      * }}}
      *
      * Caveat: the squares are in general added up without scaling, so the result is infinite if an element is above
      * about 1e154, and elements below about 1e-162 count as 0. The exception is a dense array on Native, which is
      * scaled.
      */
    @HotPath
    def norm: Double =
      if a.isContiguous then NDArrayReductionHelpers.norm(a.data)
      else Math.sqrt(reduceRuns(a, 0.0, RunReductions.sumSqDev(_, _, _, _, 0.0), _ + _))

    /** Index of the maximum element (flat, col-major order).
      *
      * That is the position in `a.flatten`. In a 2-D array it is row `i % rows`, column `i / rows`. The first one wins
      * a tie, and a NaN counts as the maximum, so the first NaN wins if there is one.
      *
      * {{{
      * val a = NDArray(Array(4.0, 9.0, 1.0, 9.0, 1.0, 2.0), Array(2, 3))
      * a // => [[4.0, 1.0, 1.0], [9.0, 9.0, 2.0]]
      * a.argmax // => 1
      * a.T.argmax // => 3
      * NDArray.fromArray(Array(1.0, Double.NaN, 2.0)).argmax // => 1
      * }}}
      *
      * If there are no elements this is -1.
      */
    def argmax: Int =
      if a.isColMajor then NDArrayReductionHelpers.argmax(a.data)
      else
        val best = a.max
        if best != best then NDArrayRuns.firstIndex(a)(p => a.data(p) != a.data(p))
        else NDArrayRuns.firstIndex(a)(p => a.data(p) == best)
        end if

    /** Index of the minimum element (flat, col-major order).
      *
      * That is the position in `a.flatten`. In a 2-D array it is row `i % rows`, column `i / rows`. The first one wins
      * a tie, and a NaN counts as the minimum, so the first NaN wins if there is one.
      *
      * {{{
      * val a = NDArray(Array(4.0, 9.0, 1.0, 9.0, 1.0, 2.0), Array(2, 3))
      * a // => [[4.0, 1.0, 1.0], [9.0, 9.0, 2.0]]
      * a.argmin // => 2
      * a.T.argmin // => 1
      * NDArray.fromArray(Array(1.0, Double.NaN, 2.0)).argmin // => 1
      * }}}
      *
      * If there are no elements this is -1.
      */
    def argmin: Int =
      if a.isColMajor then NDArrayReductionHelpers.argmin(a.data)
      else
        val best = a.min
        if best != best then NDArrayRuns.firstIndex(a)(p => a.data(p) != a.data(p))
        else NDArrayRuns.firstIndex(a)(p => a.data(p) == best)
        end if

    // ── Axis reductions ────────────────────────────────────────────────────

    /** Sum along axis `axis`. Result has one fewer dimension.
      *
      * In a 2-D array axis 0 runs down the rows, so `sum(0)` gives one total for each column, and `sum(1)` one for each
      * row.
      *
      * {{{
      * val a = NDArray(Array(1.0, 2.0, 3.0, 4.0, 5.0, 6.0), Array(2, 3))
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
    def sum(axis: Int): NDArray[Double] =
      if axis < 0 || axis >= a.ndim then throw InvalidNDArray(s"Axis $axis out of range [0, ${a.ndim})")
      end if
      reduceAxis(a, axis, 0.0, _ + _, false, RunReductions.sum)
    end sum

    /** Mean along axis `axis`.
      *
      * {{{
      * val a = NDArray(Array(1.0, 2.0, 3.0, 4.0, 5.0, 6.0), Array(2, 3))
      * a.mean(0) // => [1.5, 3.5, 5.5]
      * a.mean(1) // => [3.0, 4.0]
      * }}}
      *
      * @param axis
      *   the axis to reduce, in `[0, ndim)`. Negative axes are not supported.
      * @throws vecxt.InvalidNDArray
      *   if there is no such axis
      */
    def mean(axis: Int): NDArray[Double] =
      if axis < 0 || axis >= a.ndim then throw InvalidNDArray(s"Axis $axis out of range [0, ${a.ndim})")
      end if
      val result = reduceAxis(a, axis, 0.0, _ + _, false, RunReductions.sum)
      val n = a.shape(axis).toDouble
      var i = 0
      while i < result.data.length do
        result.data(i) /= n
        i += 1
      end while
      result
    end mean

    /** Population variance along axis `axis`: each sum of squared deviations is divided by the length of the axis, and
      * not by one less.
      *
      * {{{
      * val a = NDArray(Array(1.0, 2.0, 3.0, 6.0, 5.0, 10.0), Array(2, 3))
      * a // => [[1.0, 3.0, 5.0], [2.0, 6.0, 10.0]]
      * a.variance(0) // => [0.25, 2.25, 6.25]
      * }}}
      *
      * @param axis
      *   the axis to reduce, in `[0, ndim)`. Negative axes are not supported.
      * @throws vecxt.InvalidNDArray
      *   if there is no such axis
      */
    @HotPath
    def variance(axis: Int): NDArray[Double] =
      if axis < 0 || axis >= a.ndim then throw InvalidNDArray(s"Axis $axis out of range [0, ${a.ndim})")
      end if
      squaredDeviations(a, axis, a.mean(axis).data)(_ / _)
    end variance

    /** Population standard deviation along axis `axis`: the square root of `variance(axis)`.
      *
      * {{{
      * val a = NDArray(Array(1.0, 2.0, 3.0, 6.0, 5.0, 10.0), Array(2, 3))
      * a // => [[1.0, 3.0, 5.0], [2.0, 6.0, 10.0]]
      * a.std(0) // => [0.5, 1.5, 2.5]
      * }}}
      *
      * @param axis
      *   the axis to reduce, in `[0, ndim)`. Negative axes are not supported.
      * @throws vecxt.InvalidNDArray
      *   if there is no such axis
      */
    @HotPath
    def std(axis: Int): NDArray[Double] =
      if axis < 0 || axis >= a.ndim then throw InvalidNDArray(s"Axis $axis out of range [0, ${a.ndim})")
      end if
      squaredDeviations(a, axis, a.mean(axis).data)((s, n) => Math.sqrt(s / n))
    end std

    /** L2 (Euclidean) norm along axis `axis`. In a 2-D array `norm(0)` gives the length of each column, and `norm(1)`
      * of each row.
      *
      * {{{
      * val a = NDArray(Array(3.0, 4.0, 0.0, 2.0, 6.0, 8.0), Array(2, 3))
      * a // => [[3.0, 0.0, 6.0], [4.0, 2.0, 8.0]]
      * a.norm(0) // => [5.0, 2.0, 10.0]
      * }}}
      *
      * Caveat: the squares are added up without scaling, on every platform, so the result is infinite if an element is
      * above about 1e154, and elements below about 1e-162 count as 0.
      *
      * @param axis
      *   the axis to reduce, in `[0, ndim)`. Negative axes are not supported.
      * @throws vecxt.InvalidNDArray
      *   if there is no such axis
      */
    @HotPath
    def norm(axis: Int): NDArray[Double] =
      if axis < 0 || axis >= a.ndim then throw InvalidNDArray(s"Axis $axis out of range [0, ${a.ndim})")
      end if
      squaredDeviations(a, axis, new Array[Double](shapeProduct(removeAxis(a.shape, axis))))((s, _) => Math.sqrt(s))
    end norm

    /** Min along axis `axis`. NaN wherever the elements reduced include a NaN.
      *
      * {{{
      * val a = NDArray(Array(4.0, 9.0, 1.0, 7.0, 8.0, 2.0), Array(2, 3))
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
    def min(axis: Int): NDArray[Double] =
      if axis < 0 || axis >= a.ndim then throw InvalidNDArray(s"Axis $axis out of range [0, ${a.ndim})")
      end if
      reduceAxis(a, axis, Double.PositiveInfinity, Math.min(_, _), true, RunReductions.min)
    end min

    /** Max along axis `axis`. NaN wherever the elements reduced include a NaN.
      *
      * {{{
      * val a = NDArray(Array(4.0, 9.0, 1.0, 7.0, 8.0, 2.0), Array(2, 3))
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
    def max(axis: Int): NDArray[Double] =
      if axis < 0 || axis >= a.ndim then throw InvalidNDArray(s"Axis $axis out of range [0, ${a.ndim})")
      end if
      reduceAxis(a, axis, Double.NegativeInfinity, Math.max(_, _), true, RunReductions.max)
    end max

    /** Product along axis `axis`.
      *
      * {{{
      * val a = NDArray(Array(1.0, 2.0, 3.0, 4.0, 5.0, 6.0), Array(2, 3))
      * a.product(0) // => [2.0, 12.0, 30.0]
      * a.product(1) // => [15.0, 48.0]
      * }}}
      *
      * @param axis
      *   the axis to reduce, in `[0, ndim)`. Negative axes are not supported.
      * @throws vecxt.InvalidNDArray
      *   if there is no such axis
      */
    def product(axis: Int): NDArray[Double] =
      if axis < 0 || axis >= a.ndim then throw InvalidNDArray(s"Axis $axis out of range [0, ${a.ndim})")
      end if
      reduceAxis(a, axis, 1.0, _ * _, false, RunReductions.product)
    end product

    /** Argmax along axis `axis`. Returns NDArray[Int] of indices.
      *
      * Each is a position along `axis`, and not a flat index as from `argmax` without an argument. The first wins a
      * tie. A NaN counts as the maximum, so the first NaN wins. If `axis` has length 0, each is -1.
      *
      * {{{
      * val a = NDArray(Array(4.0, 9.0, 1.0, 7.0, 8.0, 2.0), Array(2, 3))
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
    def argmax(axis: Int): NDArray[Int] =
      if axis < 0 || axis >= a.ndim then throw InvalidNDArray(s"Axis $axis out of range [0, ${a.ndim})")
      end if
      argReduceAxis(a, axis, Double.NegativeInfinity, (x, best) => best == best && !(x <= best))
    end argmax

    /** Argmin along axis `axis`. Returns NDArray[Int] of indices.
      *
      * Each is a position along `axis`, and not a flat index as from `argmin` without an argument. The first wins a
      * tie. A NaN counts as the minimum, so the first NaN wins. If `axis` has length 0, each is -1.
      *
      * {{{
      * val a = NDArray(Array(4.0, 9.0, 1.0, 7.0, 8.0, 2.0), Array(2, 3))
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
    def argmin(axis: Int): NDArray[Int] =
      if axis < 0 || axis >= a.ndim then throw InvalidNDArray(s"Axis $axis out of range [0, ${a.ndim})")
      end if
      argReduceAxis(a, axis, Double.PositiveInfinity, (x, best) => best == best && !(x >= best))
    end argmin

    // ── Linear algebra ─────────────────────────────────────────────────────

    /** Dot product of two 1-D NDArrays. 0 if they have no elements.
      *
      * {{{
      * val a = NDArray.fromArray(Array(1.0, 2.0, 3.0))
      * val b = NDArray.fromArray(Array(4.0, 5.0, 6.0))
      * a.dot(b) // => 32.0
      * a.dot(b(2 to 0 by -1)) // => 28.0
      * a.dot(b.slice(0, 0, 2)) // throws ShapeMismatchException
      * }}}
      *
      * @throws vecxt.InvalidNDArray
      *   if either is not 1-D. For a matrix times a vector, use [[matmul]] with `unsqueeze(1)`.
      * @throws vecxt.broadcast.ShapeMismatchException
      *   if the lengths differ
      */
    def dot(b: NDArray[Double]): Double =

      if a.ndim != 1 then throw InvalidNDArray(s"dot requires 1-D arrays, got ndim=${a.ndim}")
      end if
      if b.ndim != 1 then throw InvalidNDArray(s"dot requires 1-D arrays, got ndim=${b.ndim}")
      end if
      if a.shape(0) != b.shape(0) then
        throw ShapeMismatchException(s"dot: length mismatch: ${a.shape(0)} vs ${b.shape(0)}")
      end if

      if a.isColMajor && b.isColMajor then NDArrayReductionHelpers.dot(a.data, b.data)
      else RunReductions.dot(a.data, a.offset, a.strides(0), b.data, b.offset, b.strides(0), a.shape(0))
      end if
    end dot

    /** Matrix multiply two 2-D NDArrays. Result shape: [a.shape(0), b.shape(1)].
      *
      * The result is a new dense column-major array. Either operand may be any view.
      *
      * {{{
      * val a = NDArray(Array(1.0, 2.0, 3.0, 4.0, 5.0, 6.0), Array(2, 3))
      * a // => [[1.0, 3.0, 5.0], [2.0, 4.0, 6.0]]
      * a.matmul(a.T) // => [[35.0, 44.0], [44.0, 56.0]]
      *
      * val v = NDArray.fromArray(Array(1.0, 0.0, 2.0))
      * a.matmul(v.unsqueeze(1)).squeeze(1) // => [11.0, 14.0]
      * a.matmul(a) // throws ShapeMismatchException
      * }}}
      *
      * Unlike numpy's `matmul`, this takes neither 1-D arrays nor stacks of matrices.
      *
      * @throws vecxt.InvalidNDArray
      *   if either is not 2-D
      * @throws vecxt.broadcast.ShapeMismatchException
      *   if `a.shape(1)` is not `b.shape(0)`
      * @throws vecxt.InvalidMatrix
      *   if either has a dimension of 0
      */
    def matmul(b: NDArray[Double]): NDArray[Double] =

      if a.ndim != 2 then throw InvalidNDArray(s"matmul requires 2-D arrays, got ndim=${a.ndim}")
      end if
      if b.ndim != 2 then throw InvalidNDArray(s"matmul requires 2-D arrays, got ndim=${b.ndim}")
      end if
      if a.shape(1) != b.shape(0) then
        throw ShapeMismatchException(
          s"matmul: inner dimension mismatch: ${a.shape(1)} vs ${b.shape(0)}"
        )
      end if

      val matA = Matrix[Double](a.data, a.shape(0), a.shape(1), a.strides(0), a.strides(1), a.offset)
      val matB = Matrix[Double](b.data, b.shape(0), b.shape(1), b.strides(0), b.strides(1), b.offset)
      val result = NDArrayReductionHelpers.matmul(matA, matB)
      val outShape = Array(result.rows, result.cols)
      mkNDArray(result.raw, outShape, colMajorStrides(outShape), 0)
    end matmul

    /** Alias for matmul.
      *
      * It binds more tightly than `+`, and than the elementwise `*`: `a * b @@ c` is `a * (b @@ c)`.
      *
      * {{{
      * val a = NDArray(Array(1.0, 2.0, 3.0, 4.0), Array(2, 2))
      * val b = NDArray(Array(0.0, 1.0, 1.0, 0.0), Array(2, 2))
      * a @@ b // => [[3.0, 1.0], [4.0, 2.0]]
      * a + a @@ b // => [[4.0, 4.0], [6.0, 6.0]]
      * }}}
      */
    def @@(b: NDArray[Double]): NDArray[Double] = a.matmul(b)

  end extension

end NDArrayReductions
