package vecxt

import scala.annotation.targetName

import vecxt.ndarray.*

/** `Array[Float]` methods whose names clash with the `NDArray` extensions below. */
private[vecxt] object NDArrayFloatReductionHelpers:
  import vecxt.floatarrays.*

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

  /** General reduce kernel: iterates all elements of `a` in column-major coordinate order. */
  private[NDArrayFloatReductions] inline def reduceGeneral(
      a: NDArray[Float],
      inline initial: Float,
      inline f: (Float, Float) => Float
  ): Float =
    val n = a.numel
    val ndim = a.ndim
    val cumProd = colMajorStrides(a.shape)
    var acc = initial
    var j = 0
    while j < n do
      var pos = a.offset
      var k = 0
      while k < ndim do
        val coord = (j / cumProd(k)) % a.shape(k)
        pos += coord * a.strides(k)
        k += 1
      end while
      acc = f(acc, a.data(pos))
      j += 1
    end while
    acc
  end reduceGeneral

  /** Axis reduction kernel: reduces `a` along `axis` using `f` with `initial` accumulator. */
  private[NDArrayFloatReductions] inline def reduceAxis(
      a: NDArray[Float],
      axis: Int,
      inline initial: Float,
      inline f: (Float, Float) => Float
  ): NDArray[Float] =
    val outShape = removeAxis(a.shape, axis)
    val outN = shapeProduct(outShape)
    val out = new Array[Float](outN)
    java.util.Arrays.fill(out, initial)

    val n = a.numel
    val ndim = a.ndim
    val inCumProd = colMajorStrides(a.shape)
    val outStrides = reducedStrides(a.shape, axis)
    // Neighbours along the first axis are a fixed step apart, so only the start of each column needs the divisions.
    val rows = a.shape(0)
    val stepIn = a.strides(0)
    val stepOut = outStrides(0)

    var j = 0
    while j < n do
      var posIn = a.offset
      var posOut = 0
      var k = 1
      while k < ndim do
        val coord = (j / inCumProd(k)) % a.shape(k)
        posIn += coord * a.strides(k)
        posOut += coord * outStrides(k)
        k += 1
      end while
      val end = j + rows
      if axis == 0 then
        // The whole column reduces to one element, so keep it out of memory until the end.
        var acc = out(posOut)
        while j < end do
          acc = f(acc, a.data(posIn))
          posIn += stepIn
          j += 1
        end while
        out(posOut) = acc
      else
        while j < end do
          out(posOut) = f(out(posOut), a.data(posIn))
          posIn += stepIn
          posOut += stepOut
          j += 1
        end while
      end if
    end while

    mkNDArray(out, outShape, colMajorStrides(outShape), 0)
  end reduceAxis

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
      if a.isContiguous then
        var acc = 0.0f
        var i = 0
        while i < a.data.length do
          acc += a.data(i)
          i += 1
        end while
        acc
      else reduceGeneral(a, 0.0f, _ + _)

    /** Arithmetic mean of all elements. */
    @targetName("ndFloatMean")
    def mean: Float =
      a.sum / a.numel.toFloat

    /** Minimum element, or NaN if any element is NaN. */
    @targetName("ndFloatMin")
    def min: Float =
      if a.isContiguous then FloatExtrema.min(a.data)
      else reduceGeneral(a, Float.PositiveInfinity, Math.min(_, _))

    /** Maximum element, or NaN if any element is NaN. */
    @targetName("ndFloatMax")
    def max: Float =
      if a.isContiguous then FloatExtrema.max(a.data)
      else reduceGeneral(a, Float.NegativeInfinity, Math.max(_, _))

    /** Product of all elements. */
    @targetName("ndFloatProduct")
    def product: Float =
      if a.isContiguous then
        var acc = 1.0f
        var i = 0
        while i < a.data.length do
          acc *= a.data(i)
          i += 1
        end while
        acc
      else reduceGeneral(a, 1.0f, _ * _)

    /** Population variance. */
    @targetName("ndFloatVariance")
    def variance: Float =
      if a.isContiguous then
        val m = a.mean
        val n = a.numel
        var acc = 0.0f
        var i = 0
        while i < a.data.length do
          val d = a.data(i) - m
          acc += d * d
          i += 1
        end while
        acc / n.toFloat
      else
        val m = a.mean
        val n = a.numel
        val ndim = a.ndim
        val cumProd = colMajorStrides(a.shape)
        var acc = 0.0f
        var j = 0
        while j < n do
          var pos = a.offset
          var k = 0
          while k < ndim do
            val coord = (j / cumProd(k)) % a.shape(k)
            pos += coord * a.strides(k)
            k += 1
          end while
          val d = a.data(pos) - m
          acc += d * d
          j += 1
        end while
        acc / n.toFloat

    /** L2 (Euclidean) norm: √(Σ xᵢ²). */
    @targetName("ndFloatNorm")
    def norm: Float =
      Math.sqrt(reduceGeneral(a, 0.0f, (acc, x) => acc + x * x).toDouble).toFloat

    /** Index of the maximum element (flat, col-major order). */
    @targetName("ndFloatArgmax")
    def argmax: Int =
      val n = a.numel
      val ndim = a.ndim
      if a.isColMajor then NDArrayFloatReductionHelpers.argmax(a.data)
      else
        val cumProd = colMajorStrides(a.shape)
        var bestIdx = 0
        var bestVal = Float.NegativeInfinity
        var j = 0
        while j < n do
          var pos = a.offset
          var k = 0
          while k < ndim do
            val coord = (j / cumProd(k)) % a.shape(k)
            pos += coord * a.strides(k)
            k += 1
          end while
          val v = a.data(pos)
          if !(v <= bestVal) then // a strictly better value, or NaN
            if v != v then return j
            end if
            bestVal = v
            bestIdx = j
          end if
          j += 1
        end while
        bestIdx
      end if
    end argmax

    /** Index of the minimum element (flat, col-major order). */
    @targetName("ndFloatArgmin")
    def argmin: Int =
      val n = a.numel
      val ndim = a.ndim
      if a.isColMajor then NDArrayFloatReductionHelpers.argmin(a.data)
      else
        val cumProd = colMajorStrides(a.shape)
        var bestIdx = 0
        var bestVal = Float.PositiveInfinity
        var j = 0
        while j < n do
          var pos = a.offset
          var k = 0
          while k < ndim do
            val coord = (j / cumProd(k)) % a.shape(k)
            pos += coord * a.strides(k)
            k += 1
          end while
          val v = a.data(pos)
          if !(v >= bestVal) then // a strictly better value, or NaN
            if v != v then return j
            end if
            bestVal = v
            bestIdx = j
          end if
          j += 1
        end while
        bestIdx
      end if
    end argmin

    // ── Axis reductions ────────────────────────────────────────────────────

    /** Sum along axis `axis`. Result has one fewer dimension. */
    @targetName("ndFloatSumAxis")
    def sum(axis: Int): NDArray[Float] =
      if axis < 0 || axis >= a.ndim then throw InvalidNDArray(s"Axis $axis out of range [0, ${a.ndim})")
      end if
      reduceAxis(a, axis, 0.0f, _ + _)
    end sum

    /** Mean along axis `axis`. */
    @targetName("ndFloatMeanAxis")
    def mean(axis: Int): NDArray[Float] =
      if axis < 0 || axis >= a.ndim then throw InvalidNDArray(s"Axis $axis out of range [0, ${a.ndim})")
      end if
      val result = reduceAxis(a, axis, 0.0f, _ + _)
      val n = a.shape(axis).toFloat
      var i = 0
      while i < result.data.length do
        result.data(i) /= n
        i += 1
      end while
      result
    end mean

    /** Min along axis `axis`. NaN wherever the elements reduced include a NaN. */
    @targetName("ndFloatMinAxis")
    def min(axis: Int): NDArray[Float] =
      if axis < 0 || axis >= a.ndim then throw InvalidNDArray(s"Axis $axis out of range [0, ${a.ndim})")
      end if
      reduceAxis(a, axis, Float.PositiveInfinity, Math.min(_, _))
    end min

    /** Max along axis `axis`. NaN wherever the elements reduced include a NaN. */
    @targetName("ndFloatMaxAxis")
    def max(axis: Int): NDArray[Float] =
      if axis < 0 || axis >= a.ndim then throw InvalidNDArray(s"Axis $axis out of range [0, ${a.ndim})")
      end if
      reduceAxis(a, axis, Float.NegativeInfinity, Math.max(_, _))
    end max

    /** Product along axis `axis`. */
    @targetName("ndFloatProductAxis")
    def product(axis: Int): NDArray[Float] =
      if axis < 0 || axis >= a.ndim then throw InvalidNDArray(s"Axis $axis out of range [0, ${a.ndim})")
      end if
      reduceAxis(a, axis, 1.0f, _ * _)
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
