package vecxt

import scala.annotation.targetName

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

end NDArrayFloatReductionHelpers

object NDArrayFloatReductions:

  // ── Private helper functions ──────────────────────────────────────────────

  /** Remove axis `k` from a shape array, producing a shape with one fewer dimension. */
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

    /** Sum of all elements. */
    @targetName("ndFloatSum")
    def sum: Float =
      if a.isContiguous then NDArrayFloatReductionHelpers.sum(a.data)
      else reduceRuns(a, 0.0, RunReductions.sum, _ + _).toFloat

    /** Arithmetic mean of all elements. */
    @targetName("ndFloatMean")
    def mean: Float =
      a.sum / a.numel.toFloat

    /** Minimum element, or NaN if any element is NaN. */
    @targetName("ndFloatMin")
    def min: Float =
      if a.isContiguous then NDArrayFloatReductionHelpers.min(a.data)
      else reduceRuns(a, Double.PositiveInfinity, RunReductions.min(_, _, _, _).toDouble, Math.min(_, _)).toFloat

    /** Maximum element, or NaN if any element is NaN. */
    @targetName("ndFloatMax")
    def max: Float =
      if a.isContiguous then NDArrayFloatReductionHelpers.max(a.data)
      else reduceRuns(a, Double.NegativeInfinity, RunReductions.max(_, _, _, _).toDouble, Math.max(_, _)).toFloat

    /** Product of all elements. */
    @targetName("ndFloatProduct")
    def product: Float =
      if a.isContiguous then NDArrayFloatReductionHelpers.product(a.data)
      else reduceRuns(a, 1.0, RunReductions.product, _ * _).toFloat

    /** Population variance. */
    @targetName("ndFloatVariance")
    def variance: Float =
      if a.isContiguous then NDArrayFloatReductionHelpers.variance(a.data)
      else
        val m = reduceRuns(a, 0.0, RunReductions.sum, _ + _) / a.numel
        (reduceRuns(a, 0.0, RunReductions.sumSqDev(_, _, _, _, m), _ + _) / a.numel).toFloat

    /** L2 (Euclidean) norm: √(Σ xᵢ²). */
    @targetName("ndFloatNorm")
    def norm: Float =
      Math.sqrt(reduceRuns(a, 0.0, RunReductions.sumSqDev(_, _, _, _, 0.0), _ + _)).toFloat

    /** Index of the maximum element (flat, col-major order). */
    @targetName("ndFloatArgmax")
    def argmax: Int =
      if a.isColMajor then NDArrayFloatReductionHelpers.argmax(a.data)
      else
        val best = a.max
        if best != best then NDArrayRuns.firstIndex(a)(p => a.data(p) != a.data(p))
        else NDArrayRuns.firstIndex(a)(p => a.data(p) == best)
        end if
    end argmax

    /** Index of the minimum element (flat, col-major order). */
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

    /** Sum along axis `axis`. Result has one fewer dimension. */
    @targetName("ndFloatSumAxis")
    def sum(axis: Int): NDArray[Float] =
      if axis < 0 || axis >= a.ndim then throw InvalidNDArray(s"Axis $axis out of range [0, ${a.ndim})")
      end if
      scaledSumAxis(a, axis, 1.0)
    end sum

    /** Mean along axis `axis`. */
    @targetName("ndFloatMeanAxis")
    def mean(axis: Int): NDArray[Float] =
      if axis < 0 || axis >= a.ndim then throw InvalidNDArray(s"Axis $axis out of range [0, ${a.ndim})")
      end if
      scaledSumAxis(a, axis, a.shape(axis).toDouble)
    end mean

    /** Min along axis `axis`. NaN wherever the elements reduced include a NaN. */
    @targetName("ndFloatMinAxis")
    def min(axis: Int): NDArray[Float] =
      if axis < 0 || axis >= a.ndim then throw InvalidNDArray(s"Axis $axis out of range [0, ${a.ndim})")
      end if
      reduceAxis(a, axis, Float.PositiveInfinity, Math.min(_, _), true, RunReductions.min)
    end min

    /** Max along axis `axis`. NaN wherever the elements reduced include a NaN. */
    @targetName("ndFloatMaxAxis")
    def max(axis: Int): NDArray[Float] =
      if axis < 0 || axis >= a.ndim then throw InvalidNDArray(s"Axis $axis out of range [0, ${a.ndim})")
      end if
      reduceAxis(a, axis, Float.NegativeInfinity, Math.max(_, _), true, RunReductions.max)
    end max

    /** Product along axis `axis`. */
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

    /** Argmax along axis `axis`. Returns NDArray[Int] of indices. */
    @targetName("ndFloatArgmaxAxis")
    def argmax(axis: Int): NDArray[Int] =
      if axis < 0 || axis >= a.ndim then throw InvalidNDArray(s"Axis $axis out of range [0, ${a.ndim})")
      end if
      argReduceAxis(a, axis, Float.NegativeInfinity, (x, best) => best == best && !(x <= best))
    end argmax

    /** Argmin along axis `axis`. Returns NDArray[Int] of indices. */
    @targetName("ndFloatArgminAxis")
    def argmin(axis: Int): NDArray[Int] =
      if axis < 0 || axis >= a.ndim then throw InvalidNDArray(s"Axis $axis out of range [0, ${a.ndim})")
      end if
      argReduceAxis(a, axis, Float.PositiveInfinity, (x, best) => best == best && !(x >= best))
    end argmin

  end extension

end NDArrayFloatReductions
