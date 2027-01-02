package vecxt

import vecxt.NDArrayElementwise.*
import vecxt.broadcast.*
import vecxt.ndarray.*

object NDArrayBooleanOps:
  export vecxt.NDArrayBooleanGuards.*

  // ── Loops for views, one method for each operation (see `NDArrayElementwise`) ──

  // `&` and `|`, not `&&` and `||`, which are branches that a random mask makes unpredictable.
  private def andViews(a: NDArray[Boolean], b: NDArray[Boolean]): NDArray[Boolean] =
    zip(a, b)((x, px, sx, y, py, sy, out, po, len) => run(x, px, sx, y, py, sy, out, po, 0, len)(_ & _))
  private def orViews(a: NDArray[Boolean], b: NDArray[Boolean]): NDArray[Boolean] =
    zip(a, b)((x, px, sx, y, py, sy, out, po, len) => run(x, px, sx, y, py, sy, out, po, 0, len)(_ | _))
  private def notView(a: NDArray[Boolean]): NDArray[Boolean] = map(a)(x => !x)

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
        mkNDArray(BooleanArrayOps.and(a.data, b.data), a.shape.clone(), colMajorStrides(a.shape), 0)
      else andViews(a, b)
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
        mkNDArray(BooleanArrayOps.or(a.data, b.data), a.shape.clone(), colMajorStrides(a.shape), 0)
      else orViews(a, b)
      end if
    end ||

    // ── Unary ops ──────────────────────────────────────────────────────────

    /** Element-wise logical NOT. Returns a new NDArray[Boolean]. */
    def not: NDArray[Boolean] =
      if a.isColMajor then mkNDArray(flatUnaryNot(a.data), a.shape.clone(), colMajorStrides(a.shape), 0)
      else notView(a)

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
      var found = false
      NDArrayRuns.foreachRun(a) { (start, len, step) =>
        if !found then found = RunReductions.contains(a.data, start, len, step, true)
        end if
      }
      found
    end any

    /** Returns true if all elements are true. */
    def all: Boolean =
      var found = false
      NDArrayRuns.foreachRun(a) { (start, len, step) =>
        if !found then found = RunReductions.contains(a.data, start, len, step, false)
        end if
      }
      !found
    end all

    /** Count of true elements. */
    def countTrue: Int =
      var count = 0
      NDArrayRuns.foreachRun(a)((start, len, step) => count += RunReductions.countTrue(a.data, start, len, step))
      count
    end countTrue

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
