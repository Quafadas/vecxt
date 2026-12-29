package vecxt

import vecxt.broadcast.*
import vecxt.ndarray.*

object NDArrayBooleanOps:

  // ── General-case iteration kernels ──────────────────────────────────────

  private[NDArrayBooleanOps] def binaryLogicalGeneral(
      a: NDArray[Boolean],
      b: NDArray[Boolean],
      f: (Boolean, Boolean) => Boolean
  ): NDArray[Boolean] =
    val n = a.numel
    val ndim = a.ndim
    val out = new Array[Boolean](n)
    val cumProd = colMajorStrides(a.shape)
    // Neighbours along the first axis are a fixed step apart, so only the start of each column needs the divisions.
    val rows = if ndim == 0 then 1 else a.shape(0)
    val stepA = if ndim == 0 then 0 else a.strides(0)
    val stepB = if ndim == 0 then 0 else b.strides(0)
    var j = 0
    while j < n do
      var posA = a.offset
      var posB = b.offset
      var k = 1
      while k < ndim do
        val coord = (j / cumProd(k)) % a.shape(k)
        posA += coord * a.strides(k)
        posB += coord * b.strides(k)
        k += 1
      end while
      val end = j + rows
      while j < end do
        out(j) = f(a.data(posA), b.data(posB))
        posA += stepA
        posB += stepB
        j += 1
      end while
    end while
    mkNDArray(out, a.shape.clone(), colMajorStrides(a.shape), 0)
  end binaryLogicalGeneral

  private[NDArrayBooleanOps] def unaryLogicalGeneral(a: NDArray[Boolean]): NDArray[Boolean] =
    val n = a.numel
    val ndim = a.ndim
    val out = new Array[Boolean](n)
    val cumProd = colMajorStrides(a.shape)
    // Neighbours along the first axis are a fixed step apart, so only the start of each column needs the divisions.
    val rows = if ndim == 0 then 1 else a.shape(0)
    val stepA = if ndim == 0 then 0 else a.strides(0)
    var j = 0
    while j < n do
      var posA = a.offset
      var k = 1
      while k < ndim do
        val coord = (j / cumProd(k)) % a.shape(k)
        posA += coord * a.strides(k)
        k += 1
      end while
      val end = j + rows
      while j < end do
        out(j) = !a.data(posA)
        posA += stepA
        j += 1
      end while
    end while
    mkNDArray(out, a.shape.clone(), colMajorStrides(a.shape), 0)
  end unaryLogicalGeneral

  /** Boolean axis reduce — same structure as NDArrayReductions.reduceAxis */
  private[NDArrayBooleanOps] inline def reduceAxisBool(
      a: NDArray[Boolean],
      axis: Int,
      inline initial: Boolean,
      inline f: (Boolean, Boolean) => Boolean
  ): NDArray[Boolean] =
    val outShape = removeAxis(a.shape, axis)
    val outN = shapeProduct(outShape)
    val out = new Array[Boolean](outN)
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
  end reduceAxisBool

  /** countTrue axis reduce — accumulates Int */
  private[NDArrayBooleanOps] def countTrueAxis(
      a: NDArray[Boolean],
      axis: Int
  ): NDArray[Int] =
    val outShape = removeAxis(a.shape, axis)
    val outN = shapeProduct(outShape)
    val out = new Array[Int](outN)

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
      while j < end do
        if a.data(posIn) then out(posOut) += 1
        end if
        posIn += stepIn
        posOut += stepOut
        j += 1
      end while
    end while

    mkNDArray(out, outShape, colMajorStrides(outShape), 0)
  end countTrueAxis

  private[NDArrayBooleanOps] def removeAxis(shape: Array[Int], axis: Int): Array[Int] =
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

  // ── Flat-array loop helpers (col-major fast path) ────────────────────────

  private def flatUnaryNot(data: Array[Boolean]): Array[Boolean] =
    val n = data.length
    val out = new Array[Boolean](n)
    var i = 0
    while i < n do
      out(i) = !data(i)
      i += 1
    end while
    out
  end flatUnaryNot

  private inline def flatBinaryLogical(
      aData: Array[Boolean],
      bData: Array[Boolean],
      inline f: (Boolean, Boolean) => Boolean
  ): Array[Boolean] =
    val n = aData.length
    val out = new Array[Boolean](n)
    var i = 0
    while i < n do
      out(i) = f(aData(i), bData(i))
      i += 1
    end while
    out
  end flatBinaryLogical

  // ── Extension methods on NDArray[Boolean] ─────────────────────────────────

  extension (a: NDArray[Boolean])

    // ── Logical binary ops (same shape required) ──────────────────────────

    /** Element-wise logical AND. Operands must have the same shape. */
    def &&(b: NDArray[Boolean]): NDArray[Boolean] =
      if !sameShape(a.shape, b.shape) then
        throw ShapeMismatchException(
          s"Logical && requires same shape: [${a.shape.mkString(",")}] vs [${b.shape.mkString(",")}]. " +
            "Use broadcastTo to align shapes first."
        )
      end if
      if a.isColMajor && b.isColMajor then
        mkNDArray(flatBinaryLogical(a.data, b.data, _ && _), a.shape.clone(), colMajorStrides(a.shape), 0)
      else binaryLogicalGeneral(a, b, _ && _)
      end if
    end &&

    /** Element-wise logical OR. Operands must have the same shape. */
    def ||(b: NDArray[Boolean]): NDArray[Boolean] =
      if !sameShape(a.shape, b.shape) then
        throw ShapeMismatchException(
          s"Logical || requires same shape: [${a.shape.mkString(",")}] vs [${b.shape.mkString(",")}]. " +
            "Use broadcastTo to align shapes first."
        )
      end if
      if a.isColMajor && b.isColMajor then
        mkNDArray(flatBinaryLogical(a.data, b.data, _ || _), a.shape.clone(), colMajorStrides(a.shape), 0)
      else binaryLogicalGeneral(a, b, _ || _)
      end if
    end ||

    // ── Unary ops ──────────────────────────────────────────────────────────

    /** Element-wise logical NOT. Returns a new NDArray[Boolean]. */
    def not: NDArray[Boolean] =
      if a.isColMajor then mkNDArray(flatUnaryNot(a.data), a.shape.clone(), colMajorStrides(a.shape), 0)
      else unaryLogicalGeneral(a)

    /** In-place element-wise logical NOT. `a` must be contiguous. */
    def `not!`: Unit =
      if !a.isColMajor then throw InvalidNDArray("In-place ops require a contiguous NDArray")
      end if
      var i = 0
      while i < a.data.length do
        a.data(i) = !a.data(i)
        i += 1
      end while
    end `not!`

    // ── Full reductions ────────────────────────────────────────────────────

    /** Returns true if any element is true. */
    def any: Boolean =
      if a.isContiguous then
        var i = 0
        var result = false
        while i < a.data.length && !result do
          if a.data(i) then result = true
          end if
          i += 1
        end while
        result
      else
        val n = a.numel
        val ndim = a.ndim
        val cumProd = colMajorStrides(a.shape)
        var j = 0
        var result = false
        while j < n && !result do
          var pos = a.offset
          var k = 0
          while k < ndim do
            val coord = (j / cumProd(k)) % a.shape(k)
            pos += coord * a.strides(k)
            k += 1
          end while
          if a.data(pos) then result = true
          end if
          j += 1
        end while
        result

    /** Returns true if all elements are true. */
    def all: Boolean =
      if a.isContiguous then
        var i = 0
        var result = true
        while i < a.data.length && result do
          if !a.data(i) then result = false
          end if
          i += 1
        end while
        result
      else
        val n = a.numel
        val ndim = a.ndim
        val cumProd = colMajorStrides(a.shape)
        var j = 0
        var result = true
        while j < n && result do
          var pos = a.offset
          var k = 0
          while k < ndim do
            val coord = (j / cumProd(k)) % a.shape(k)
            pos += coord * a.strides(k)
            k += 1
          end while
          if !a.data(pos) then result = false
          end if
          j += 1
        end while
        result

    /** Count of true elements. */
    def countTrue: Int =
      if a.isContiguous then
        var i = 0
        var acc = 0
        while i < a.data.length do
          if a.data(i) then acc += 1
          end if
          i += 1
        end while
        acc
      else
        val n = a.numel
        val ndim = a.ndim
        val cumProd = colMajorStrides(a.shape)
        var acc = 0
        var j = 0
        while j < n do
          var pos = a.offset
          var k = 0
          while k < ndim do
            val coord = (j / cumProd(k)) % a.shape(k)
            pos += coord * a.strides(k)
            k += 1
          end while
          if a.data(pos) then acc += 1
          end if
          j += 1
        end while
        acc

    // ── Axis reductions ────────────────────────────────────────────────────

    /** Returns NDArray[Boolean] where each element is true if any element along `axis` is true. */
    def any(axis: Int): NDArray[Boolean] =
      if axis < 0 || axis >= a.ndim then throw InvalidNDArray(s"Axis $axis out of range [0, ${a.ndim})")
      end if
      reduceAxisBool(a, axis, false, _ || _)
    end any

    /** Returns NDArray[Boolean] where each element is true if all elements along `axis` are true. */
    def all(axis: Int): NDArray[Boolean] =
      if axis < 0 || axis >= a.ndim then throw InvalidNDArray(s"Axis $axis out of range [0, ${a.ndim})")
      end if
      reduceAxisBool(a, axis, true, _ && _)
    end all

    /** Count true values along `axis`. Returns NDArray[Int]. */
    def countTrue(axis: Int): NDArray[Int] =
      if axis < 0 || axis >= a.ndim then throw InvalidNDArray(s"Axis $axis out of range [0, ${a.ndim})")
      end if
      countTrueAxis(a, axis)
    end countTrue

  end extension

end NDArrayBooleanOps
