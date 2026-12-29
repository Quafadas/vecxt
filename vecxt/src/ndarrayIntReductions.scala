package vecxt

import scala.annotation.targetName

import vecxt.ndarray.*

private object NDArrayIntReductionHelpers:
  // Placeholder — Int reductions use inline flat loops directly
end NDArrayIntReductionHelpers

object NDArrayIntReductions:

  // ── Private helper functions ──────────────────────────────────────────────

  /** Remove axis `k` from a shape array, producing a shape with one fewer dimension. */
  private[NDArrayIntReductions] def removeAxis(shape: Array[Int], axis: Int): Array[Int] =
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
  private[NDArrayIntReductions] inline def reduceRuns(
      a: NDArray[Int],
      inline initial: Int,
      inline kernel: (Array[Int], Int, Int, Int) => Int,
      inline f: (Int, Int) => Int
  ): Int =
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
  private[NDArrayIntReductions] inline def reduceAxis(
      a: NDArray[Int],
      axis: Int,
      inline initial: Int,
      inline f: (Int, Int) => Int,
      inline simdOnly: Boolean,
      inline kernel: (Array[Int], Int, Int, Int) => Int
  ): NDArray[Int] =
    val outShape = removeAxis(a.shape, axis)
    val out = new Array[Int](shapeProduct(outShape))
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
  private[NDArrayIntReductions] def sumAxisInDouble(a: NDArray[Int], axis: Int): Array[Double] =
    val out = new Array[Double](shapeProduct(removeAxis(a.shape, axis)))
    if NDArrayRuns.adjacentAlong(a, axis) || axis == 0 then
      NDArrayRuns.reduceEachRun(a, axis, out)((start, len, step) => RunReductions.sumInDouble(a.data, start, len, step))
    else NDArrayRuns.foldAxis(a, axis, out)(_ + _)
    end if
    out
  end sumAxisInDouble

  /** Axis arg-reduction kernel: returns the index along `axis` of the extremum at each output position. */
  private[NDArrayIntReductions] inline def argReduceAxis(
      a: NDArray[Int],
      axis: Int,
      inline initial: Int,
      inline compare: (Int, Int) => Boolean
  ): NDArray[Int] =
    val outShape = removeAxis(a.shape, axis)
    val outN = shapeProduct(outShape)
    val bestVals = new Array[Int](outN)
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

  // ── Extension methods on NDArray[Int] ─────────────────────────────────────

  extension (a: NDArray[Int])

    // ── Full reductions ────────────────────────────────────────────────────

    /** Sum of all elements. */
    @targetName("ndIntSum")
    def sum: Int =
      reduceRuns(a, 0, RunReductions.sum, _ + _)

    /** Arithmetic mean of all elements. Returns Double since integer mean is fractional. */
    @targetName("ndIntMean")
    def mean: Double =
      // Added up in `Double`, because the sum of a few large elements does not fit in an `Int`.
      var total = 0.0
      NDArrayRuns.foreachRun(a)((start, len, step) => total += RunReductions.sumInDouble(a.data, start, len, step))
      total / a.numel
    end mean

    /** Minimum element. */
    @targetName("ndIntMin")
    def min: Int =
      reduceRuns(a, Int.MaxValue, RunReductions.min, Math.min(_, _))

    /** Maximum element. */
    @targetName("ndIntMax")
    def max: Int =
      reduceRuns(a, Int.MinValue, RunReductions.max, Math.max(_, _))

    /** Product of all elements. */
    @targetName("ndIntProduct")
    def product: Int =
      reduceRuns(a, 1, RunReductions.product, _ * _)

    /** Index of the maximum element (flat, col-major order). */
    @targetName("ndIntArgmax")
    def argmax: Int =
      if a.isColMajor then
        var bestIdx = 0
        var bestVal = Int.MinValue
        var i = 0
        while i < a.data.length do
          if a.data(i) > bestVal then
            bestVal = a.data(i)
            bestIdx = i
          end if
          i += 1
        end while
        bestIdx
      else
        val best = a.max
        NDArrayRuns.firstIndex(a)(p => a.data(p) == best)
      end if
    end argmax

    /** Index of the minimum element (flat, col-major order). */
    @targetName("ndIntArgmin")
    def argmin: Int =
      if a.isColMajor then
        var bestIdx = 0
        var bestVal = Int.MaxValue
        var i = 0
        while i < a.data.length do
          if a.data(i) < bestVal then
            bestVal = a.data(i)
            bestIdx = i
          end if
          i += 1
        end while
        bestIdx
      else
        val best = a.min
        NDArrayRuns.firstIndex(a)(p => a.data(p) == best)
      end if
    end argmin

    // ── Axis reductions ────────────────────────────────────────────────────

    /** Sum along axis `axis`. Result has one fewer dimension. */
    @targetName("ndIntSumAxis")
    def sum(axis: Int): NDArray[Int] =
      if axis < 0 || axis >= a.ndim then throw InvalidNDArray(s"Axis $axis out of range [0, ${a.ndim})")
      end if
      reduceAxis(a, axis, 0, _ + _, false, RunReductions.sum)
    end sum

    /** Mean along axis `axis`. Returns NDArray[Double] since integer mean is fractional. */
    @targetName("ndIntMeanAxis")
    def mean(axis: Int): NDArray[Double] =
      if axis < 0 || axis >= a.ndim then throw InvalidNDArray(s"Axis $axis out of range [0, ${a.ndim})")
      end if
      val out = sumAxisInDouble(a, axis)
      val n = a.shape(axis).toDouble
      var i = 0
      while i < out.length do
        out(i) /= n
        i += 1
      end while
      val outShape = removeAxis(a.shape, axis)
      mkNDArray(out, outShape, colMajorStrides(outShape), 0)
    end mean

    /** Min along axis `axis`. */
    @targetName("ndIntMinAxis")
    def min(axis: Int): NDArray[Int] =
      if axis < 0 || axis >= a.ndim then throw InvalidNDArray(s"Axis $axis out of range [0, ${a.ndim})")
      end if
      reduceAxis(a, axis, Int.MaxValue, Math.min(_, _), false, RunReductions.min)
    end min

    /** Max along axis `axis`. */
    @targetName("ndIntMaxAxis")
    def max(axis: Int): NDArray[Int] =
      if axis < 0 || axis >= a.ndim then throw InvalidNDArray(s"Axis $axis out of range [0, ${a.ndim})")
      end if
      reduceAxis(a, axis, Int.MinValue, Math.max(_, _), false, RunReductions.max)
    end max

    /** Product along axis `axis`. */
    @targetName("ndIntProductAxis")
    def product(axis: Int): NDArray[Int] =
      if axis < 0 || axis >= a.ndim then throw InvalidNDArray(s"Axis $axis out of range [0, ${a.ndim})")
      end if
      reduceAxis(a, axis, 1, _ * _, false, RunReductions.product)
    end product

    /** Argmax along axis `axis`. Returns NDArray[Int] of indices. */
    @targetName("ndIntArgmaxAxis")
    def argmax(axis: Int): NDArray[Int] =
      if axis < 0 || axis >= a.ndim then throw InvalidNDArray(s"Axis $axis out of range [0, ${a.ndim})")
      end if
      argReduceAxis(a, axis, Int.MinValue, _ > _)
    end argmax

    /** Argmin along axis `axis`. Returns NDArray[Int] of indices. */
    @targetName("ndIntArgminAxis")
    def argmin(axis: Int): NDArray[Int] =
      if axis < 0 || axis >= a.ndim then throw InvalidNDArray(s"Axis $axis out of range [0, ${a.ndim})")
      end if
      argReduceAxis(a, axis, Int.MaxValue, _ < _)
    end argmin

  end extension

end NDArrayIntReductions
