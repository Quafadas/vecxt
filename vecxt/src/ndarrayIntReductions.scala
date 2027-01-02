package vecxt

import vecxt.annotations.HotPath

import scala.annotation.targetName

import vecxt.ndarray.*

private object NDArrayIntReductionHelpers:
  // Placeholder — Int reductions use inline flat loops directly
end NDArrayIntReductionHelpers

/** Reductions of an `NDArray[Int]`: to one number, or along one axis.
  *
  * Without an argument each reduces every element, whatever the number of axes. With `axis` it reduces that axis away,
  * so the result has one fewer. That is a new dense column-major array, and is 0-dimensional if the input was 1-D: read
  * it with `.scalar`.
  *
  * {{{
  * val a = NDArray(Array(1, 2, 3, 4, 5, 6), Array(2, 3))
  * a // => [[1, 3, 5], [2, 4, 6]]
  * a.sum // => 21
  * a.sum(0) // => [3, 7, 11]
  * a.sum(1) // => [9, 12]
  * a.sum(1).sum(0).scalar // => 21
  * }}}
  *
  * Any view can be reduced: a slice, transposed, reversed or broadcast. Nothing here changes its input.
  */
object NDArrayIntReductions:

  // ── Private helper functions ──────────────────────────────────────────────

  /** Remove axis `axis` from a shape array, producing a shape with one fewer dimension. */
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

  // ── Extension methods on NDArray[Int] ─────────────────────────────────────

  extension (a: NDArray[Int])

    // ── Full reductions ────────────────────────────────────────────────────

    /** Sum of all elements. 0 if there are none.
      *
      * Caveat: it wraps around if it does not fit in an `Int`. `a.mean * a.numel` gives a larger total as a `Double`.
      *
      * {{{
      * NDArray(Array(1, 2, 3, 4), Array(2, 2)).sum // => 10
      * NDArray.fromArray(Array(Int.MaxValue, 1)).sum // => -2147483648
      * }}}
      */
    @HotPath
    @targetName("ndIntSum")
    def sum: Int =
      reduceRuns(a, 0, RunReductions.sum, _ + _)

    /** Arithmetic mean of all elements. Returns Double since integer mean is fractional. NaN if there are none.
      *
      * The sum is added up in `Double`, so unlike `sum` it does not wrap around.
      *
      * {{{
      * NDArray(Array(1, 2, 3, 4), Array(2, 2)).mean // => 2.5
      * NDArray.fromArray(Array(Int.MaxValue, Int.MaxValue)).mean == Int.MaxValue // => true
      * }}}
      */
    @HotPath
    @targetName("ndIntMean")
    def mean: Double =
      // Added up in `Double`, because the sum of a few large elements does not fit in an `Int`.
      var total = 0.0
      NDArrayRuns.foreachRun(a)((start, len, step) => total += RunReductions.sumInDouble(a.data, start, len, step))
      total / a.numel
    end mean

    /** Minimum element.
      *
      * Caveat: if there are no elements this is `Int.MaxValue`, and does not throw.
      *
      * {{{
      * NDArray(Array(4, 1, 7, 3), Array(2, 2)).min // => 1
      * NDArray.empty[Int]().min == Int.MaxValue // => true
      * }}}
      */
    @HotPath
    @targetName("ndIntMin")
    def min: Int =
      reduceRuns(a, Int.MaxValue, RunReductions.min, Math.min(_, _))

    /** Maximum element.
      *
      * Caveat: if there are no elements this is `Int.MinValue`, and does not throw.
      *
      * {{{
      * NDArray(Array(4, 1, 7, 3), Array(2, 2)).max // => 7
      * NDArray.empty[Int]().max == Int.MinValue // => true
      * }}}
      */
    @HotPath
    @targetName("ndIntMax")
    def max: Int =
      reduceRuns(a, Int.MinValue, RunReductions.max, Math.max(_, _))

    /** Product of all elements. 1 if there are none. Wraps around if it does not fit in an `Int`.
      *
      * {{{
      * NDArray(Array(1, 2, 3, 4), Array(2, 2)).product // => 24
      * }}}
      */
    @HotPath
    @targetName("ndIntProduct")
    def product: Int =
      reduceRuns(a, 1, RunReductions.product, _ * _)

    /** Index of the maximum element (flat, col-major order).
      *
      * That is the position in `a.flatten`. In a 2-D array it is row `i % rows`, column `i / rows`. The first one wins
      * a tie.
      *
      * {{{
      * val a = NDArray(Array(4, 9, 1, 9, 1, 2), Array(2, 3))
      * a // => [[4, 1, 1], [9, 9, 2]]
      * a.argmax // => 1
      * a.T.argmax // => 3
      * }}}
      *
      * If there are no elements this is -1.
      */
    @HotPath
    @targetName("ndIntArgmax")
    def argmax: Int =
      if a.isColMajor then
        var bestIdx = if a.data.length == 0 then -1 else 0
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

    /** Index of the minimum element (flat, col-major order).
      *
      * That is the position in `a.flatten`. In a 2-D array it is row `i % rows`, column `i / rows`. The first one wins
      * a tie.
      *
      * {{{
      * val a = NDArray(Array(4, 9, 1, 9, 1, 2), Array(2, 3))
      * a // => [[4, 1, 1], [9, 9, 2]]
      * a.argmin // => 2
      * a.T.argmin // => 1
      * }}}
      *
      * If there are no elements this is -1.
      */
    @HotPath
    @targetName("ndIntArgmin")
    def argmin: Int =
      if a.isColMajor then
        var bestIdx = if a.data.length == 0 then -1 else 0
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

    /** Sum along axis `axis`. Result has one fewer dimension.
      *
      * In a 2-D array axis 0 runs down the rows, so `sum(0)` gives one total for each column, and `sum(1)` one for each
      * row.
      *
      * Wraps around if a sum does not fit in an `Int`.
      *
      * {{{
      * val a = NDArray(Array(1, 2, 3, 4, 5, 6), Array(2, 3))
      * a // => [[1, 3, 5], [2, 4, 6]]
      * a.sum(0) // => [3, 7, 11]
      * a.sum(1) // => [9, 12]
      * a.sum(2) // throws InvalidNDArray
      * }}}
      *
      * @param axis
      *   the axis to reduce, in `[0, ndim)`. Negative axes are not supported.
      * @throws vecxt.InvalidNDArray
      *   if there is no such axis
      */
    @targetName("ndIntSumAxis")
    def sum(axis: Int): NDArray[Int] =
      if axis < 0 || axis >= a.ndim then throw InvalidNDArray(s"Axis $axis out of range [0, ${a.ndim})")
      end if
      reduceAxis(a, axis, 0, _ + _, false, RunReductions.sum)
    end sum

    /** Mean along axis `axis`. Returns NDArray[Double] since integer mean is fractional.
      *
      * {{{
      * val a = NDArray(Array(1, 2, 3, 4, 5, 6), Array(2, 3))
      * a.mean(0) // => [1.5, 3.5, 5.5]
      * a.mean(1) // => [3.0, 4.0]
      * }}}
      *
      * @param axis
      *   the axis to reduce, in `[0, ndim)`. Negative axes are not supported.
      * @throws vecxt.InvalidNDArray
      *   if there is no such axis
      */
    @HotPath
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

    /** Min along axis `axis`.
      *
      * {{{
      * val a = NDArray(Array(4, 9, 1, 7, 8, 2), Array(2, 3))
      * a // => [[4, 1, 8], [9, 7, 2]]
      * a.min(0) // => [4, 1, 2]
      * a.min(1) // => [1, 2]
      * }}}
      *
      * @param axis
      *   the axis to reduce, in `[0, ndim)`. Negative axes are not supported.
      * @throws vecxt.InvalidNDArray
      *   if there is no such axis
      */
    @targetName("ndIntMinAxis")
    def min(axis: Int): NDArray[Int] =
      if axis < 0 || axis >= a.ndim then throw InvalidNDArray(s"Axis $axis out of range [0, ${a.ndim})")
      end if
      reduceAxis(a, axis, Int.MaxValue, Math.min(_, _), false, RunReductions.min)
    end min

    /** Max along axis `axis`.
      *
      * {{{
      * val a = NDArray(Array(4, 9, 1, 7, 8, 2), Array(2, 3))
      * a // => [[4, 1, 8], [9, 7, 2]]
      * a.max(0) // => [9, 7, 8]
      * a.max(1) // => [8, 9]
      * }}}
      *
      * @param axis
      *   the axis to reduce, in `[0, ndim)`. Negative axes are not supported.
      * @throws vecxt.InvalidNDArray
      *   if there is no such axis
      */
    @targetName("ndIntMaxAxis")
    def max(axis: Int): NDArray[Int] =
      if axis < 0 || axis >= a.ndim then throw InvalidNDArray(s"Axis $axis out of range [0, ${a.ndim})")
      end if
      reduceAxis(a, axis, Int.MinValue, Math.max(_, _), false, RunReductions.max)
    end max

    /** Product along axis `axis`. Wraps around if one does not fit in an `Int`.
      *
      * {{{
      * val a = NDArray(Array(1, 2, 3, 4, 5, 6), Array(2, 3))
      * a.product(0) // => [2, 12, 30]
      * a.product(1) // => [15, 48]
      * }}}
      *
      * @param axis
      *   the axis to reduce, in `[0, ndim)`. Negative axes are not supported.
      * @throws vecxt.InvalidNDArray
      *   if there is no such axis
      */
    @targetName("ndIntProductAxis")
    def product(axis: Int): NDArray[Int] =
      if axis < 0 || axis >= a.ndim then throw InvalidNDArray(s"Axis $axis out of range [0, ${a.ndim})")
      end if
      reduceAxis(a, axis, 1, _ * _, false, RunReductions.product)
    end product

    /** Argmax along axis `axis`. Returns NDArray[Int] of indices.
      *
      * Each is a position along `axis`, and not a flat index as from `argmax` without an argument. The first wins a
      * tie. If `axis` has length 0, each is -1.
      *
      * {{{
      * val a = NDArray(Array(4, 9, 1, 7, 8, 2), Array(2, 3))
      * a // => [[4, 1, 8], [9, 7, 2]]
      * a.argmax(0) // => [1, 1, 0]
      * a.argmax(1) // => [2, 0]
      * }}}
      *
      * @param axis
      *   the axis to reduce, in `[0, ndim)`. Negative axes are not supported.
      * @throws vecxt.InvalidNDArray
      *   if there is no such axis
      */
    @targetName("ndIntArgmaxAxis")
    def argmax(axis: Int): NDArray[Int] =
      if axis < 0 || axis >= a.ndim then throw InvalidNDArray(s"Axis $axis out of range [0, ${a.ndim})")
      end if
      argReduceAxis(a, axis, Int.MinValue, _ > _)
    end argmax

    /** Argmin along axis `axis`. Returns NDArray[Int] of indices.
      *
      * Each is a position along `axis`, and not a flat index as from `argmin` without an argument. The first wins a
      * tie. If `axis` has length 0, each is -1.
      *
      * {{{
      * val a = NDArray(Array(4, 9, 1, 7, 8, 2), Array(2, 3))
      * a // => [[4, 1, 8], [9, 7, 2]]
      * a.argmin(0) // => [0, 0, 1]
      * a.argmin(1) // => [1, 2]
      * }}}
      *
      * @param axis
      *   the axis to reduce, in `[0, ndim)`. Negative axes are not supported.
      * @throws vecxt.InvalidNDArray
      *   if there is no such axis
      */
    @targetName("ndIntArgminAxis")
    def argmin(axis: Int): NDArray[Int] =
      if axis < 0 || axis >= a.ndim then throw InvalidNDArray(s"Axis $axis out of range [0, ${a.ndim})")
      end if
      argReduceAxis(a, axis, Int.MaxValue, _ < _)
    end argmin

  end extension

end NDArrayIntReductions
