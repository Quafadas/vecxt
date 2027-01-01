package vecxt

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

object NDArrayReductions:

  // ── Private helper functions ──────────────────────────────────────────────

  /** Remove axis `k` from a shape array, producing a shape with one fewer dimension. */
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

    /** Sum of all elements. */
    def sum: Double =
      if a.isContiguous then a.data.sumSIMD // not `.sum`: shadowed here, so it boxes via `Numeric`
      else reduceRuns(a, 0.0, RunReductions.sum, _ + _)

    /** Arithmetic mean of all elements. */
    def mean: Double =
      if a.isContiguous then NDArrayReductionHelpers.mean(a.data)
      else a.sum / a.numel

    /** Minimum element, or NaN if any element is NaN. */
    def min: Double =
      if a.isContiguous then a.data.minSIMD
      else reduceRuns(a, Double.PositiveInfinity, RunReductions.min, Math.min(_, _))

    /** Maximum element, or NaN if any element is NaN. */
    def max: Double =
      if a.isContiguous then a.data.maxSIMD
      else reduceRuns(a, Double.NegativeInfinity, RunReductions.max, Math.max(_, _))

    /** Product of all elements. */
    def product: Double =
      if a.isContiguous then a.data.productSIMD // not `.product`, as for `sum`
      else reduceRuns(a, 1.0, RunReductions.product, _ * _)

    /** Population variance. */
    def variance: Double =
      if a.isContiguous then NDArrayReductionHelpers.variance(a.data)
      else
        val m = a.mean
        reduceRuns(a, 0.0, RunReductions.sumSqDev(_, _, _, _, m), _ + _) / a.numel

    /** Population standard deviation. */
    def std: Double = Math.sqrt(a.variance)

    /** L2 (Euclidean) norm: √(Σ xᵢ²). */
    def norm: Double =
      if a.isContiguous then NDArrayReductionHelpers.norm(a.data)
      else Math.sqrt(reduceRuns(a, 0.0, RunReductions.sumSqDev(_, _, _, _, 0.0), _ + _))

    /** Index of the maximum element (flat, col-major order). */
    def argmax: Int =
      if a.isColMajor then NDArrayReductionHelpers.argmax(a.data)
      else
        val best = a.max
        if best != best then NDArrayRuns.firstIndex(a)(p => a.data(p) != a.data(p))
        else NDArrayRuns.firstIndex(a)(p => a.data(p) == best)
        end if

    /** Index of the minimum element (flat, col-major order). */
    def argmin: Int =
      if a.isColMajor then NDArrayReductionHelpers.argmin(a.data)
      else
        val best = a.min
        if best != best then NDArrayRuns.firstIndex(a)(p => a.data(p) != a.data(p))
        else NDArrayRuns.firstIndex(a)(p => a.data(p) == best)
        end if

    // ── Axis reductions ────────────────────────────────────────────────────

    /** Sum along axis `axis`. Result has one fewer dimension. */
    def sum(axis: Int): NDArray[Double] =
      if axis < 0 || axis >= a.ndim then throw InvalidNDArray(s"Axis $axis out of range [0, ${a.ndim})")
      end if
      reduceAxis(a, axis, 0.0, _ + _, false, RunReductions.sum)
    end sum

    /** Mean along axis `axis`. */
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

    /** Population variance along axis `axis`. */
    def variance(axis: Int): NDArray[Double] =
      if axis < 0 || axis >= a.ndim then throw InvalidNDArray(s"Axis $axis out of range [0, ${a.ndim})")
      end if
      squaredDeviations(a, axis, a.mean(axis).data)(_ / _)
    end variance

    /** Population standard deviation along axis `axis`. */
    def std(axis: Int): NDArray[Double] =
      if axis < 0 || axis >= a.ndim then throw InvalidNDArray(s"Axis $axis out of range [0, ${a.ndim})")
      end if
      squaredDeviations(a, axis, a.mean(axis).data)((s, n) => Math.sqrt(s / n))
    end std

    /** L2 (Euclidean) norm along axis `axis`. */
    def norm(axis: Int): NDArray[Double] =
      if axis < 0 || axis >= a.ndim then throw InvalidNDArray(s"Axis $axis out of range [0, ${a.ndim})")
      end if
      squaredDeviations(a, axis, new Array[Double](shapeProduct(removeAxis(a.shape, axis))))((s, _) => Math.sqrt(s))
    end norm

    /** Min along axis `axis`. NaN wherever the elements reduced include a NaN. */
    def min(axis: Int): NDArray[Double] =
      if axis < 0 || axis >= a.ndim then throw InvalidNDArray(s"Axis $axis out of range [0, ${a.ndim})")
      end if
      reduceAxis(a, axis, Double.PositiveInfinity, Math.min(_, _), true, RunReductions.min)
    end min

    /** Max along axis `axis`. NaN wherever the elements reduced include a NaN. */
    def max(axis: Int): NDArray[Double] =
      if axis < 0 || axis >= a.ndim then throw InvalidNDArray(s"Axis $axis out of range [0, ${a.ndim})")
      end if
      reduceAxis(a, axis, Double.NegativeInfinity, Math.max(_, _), true, RunReductions.max)
    end max

    /** Product along axis `axis`. */
    def product(axis: Int): NDArray[Double] =
      if axis < 0 || axis >= a.ndim then throw InvalidNDArray(s"Axis $axis out of range [0, ${a.ndim})")
      end if
      reduceAxis(a, axis, 1.0, _ * _, false, RunReductions.product)
    end product

    /** Argmax along axis `axis`. Returns NDArray[Int] of indices. */
    def argmax(axis: Int): NDArray[Int] =
      if axis < 0 || axis >= a.ndim then throw InvalidNDArray(s"Axis $axis out of range [0, ${a.ndim})")
      end if
      argReduceAxis(a, axis, Double.NegativeInfinity, (x, best) => best == best && !(x <= best))
    end argmax

    /** Argmin along axis `axis`. Returns NDArray[Int] of indices. */
    def argmin(axis: Int): NDArray[Int] =
      if axis < 0 || axis >= a.ndim then throw InvalidNDArray(s"Axis $axis out of range [0, ${a.ndim})")
      end if
      argReduceAxis(a, axis, Double.PositiveInfinity, (x, best) => best == best && !(x >= best))
    end argmin

    // ── Linear algebra ─────────────────────────────────────────────────────

    /** Dot product of two 1-D NDArrays. */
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

    /** Matrix multiply two 2-D NDArrays. Result shape: [a.shape(0), b.shape(1)]. */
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

    /** Alias for matmul. */
    def @@(b: NDArray[Double]): NDArray[Double] = a.matmul(b)

  end extension

end NDArrayReductions
