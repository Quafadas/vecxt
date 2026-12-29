package vecxt

import vecxt.annotations.HotPath
import vecxt.broadcast.*
import vecxt.ndarray.*
import vecxt.ndarrayOps.readableWhileWriting
import vecxt.ndarrayOps.sameAndContiguousMemoryLayout

object NDArrayDoubleOps:

  // ── General-case iteration kernels ──────────────────────────────────────

  /** Binary op kernel for arrays with arbitrary strides (same shape).
    *
    * Iterates all `a.numel` elements in column-major order, computing each element's physical position in `a.data` and
    * `b.data` using their respective strides. Handles broadcast views (stride-0) correctly. Produces a fresh
    * column-major result.
    */
  @HotPath
  private[NDArrayDoubleOps] def binaryOpGeneral(
      a: NDArray[Double],
      b: NDArray[Double],
      f: (Double, Double) => Double
  ): NDArray[Double] =
    val n = a.numel
    val ndim = a.ndim
    val out = new Array[Double](n)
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
  end binaryOpGeneral

  /** Unary op kernel for non-column-major arrays. Produces a fresh column-major result. */
  @HotPath
  private[NDArrayDoubleOps] def unaryOpGeneral(a: NDArray[Double], f: Double => Double): NDArray[Double] =
    val n = a.numel
    val ndim = a.ndim
    val out = new Array[Double](n)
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
        out(j) = f(a.data(posA))
        posA += stepA
        j += 1
      end while
    end while
    mkNDArray(out, a.shape.clone(), colMajorStrides(a.shape), 0)
  end unaryOpGeneral

  /** Binary comparison kernel for arrays with arbitrary strides (same shape). */
  @HotPath
  private[NDArrayDoubleOps] def compareGeneral(
      a: NDArray[Double],
      b: NDArray[Double],
      f: (Double, Double) => Boolean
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
  end compareGeneral

  /** Scalar comparison kernel for non-column-major arrays. */
  @HotPath
  private[NDArrayDoubleOps] def compareScalarGeneral(
      a: NDArray[Double],
      s: Double,
      f: (Double, Double) => Boolean
  ): NDArray[Boolean] =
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
        out(j) = f(a.data(posA), s)
        posA += stepA
        j += 1
      end while
    end while
    mkNDArray(out, a.shape.clone(), colMajorStrides(a.shape), 0)
  end compareScalarGeneral

  /** In-place binary op kernel: mutates `a.data` via its strides, reads `other` via its strides.
    *
    * `a` must be contiguous (checked by caller). Iterates in column-major coordinate order.
    */
  @HotPath
  private[NDArrayDoubleOps] def binaryOpInPlaceGeneral(
      a: NDArray[Double],
      other: NDArray[Double],
      f: (Double, Double) => Double
  ): Unit =
    val b = readableWhileWriting(other, a)
    val n = a.numel
    val ndim = a.ndim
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
        a.data(posA) = f(a.data(posA), b.data(posB))
        posA += stepA
        posB += stepB
        j += 1
      end while
    end while
  end binaryOpInPlaceGeneral

  // ── Flat-array loop helpers ──────────────────────────────────────────────

  private inline def flatUnaryOp(data: Array[Double], inline f: Double => Double): Array[Double] =
    val n = data.length
    val out = new Array[Double](n)
    var i = 0
    while i < n do
      out(i) = f(data(i))
      i += 1
    end while
    out
  end flatUnaryOp

  private inline def flatBinaryCompare(
      aData: Array[Double],
      bData: Array[Double],
      inline f: (Double, Double) => Boolean
  ): Array[Boolean] =
    val n = aData.length
    val out = new Array[Boolean](n)
    var i = 0
    while i < n do
      out(i) = f(aData(i), bData(i))
      i += 1
    end while
    out
  end flatBinaryCompare

  private inline def flatScalarCompare(
      data: Array[Double],
      s: Double,
      inline f: (Double, Double) => Boolean
  ): Array[Boolean] =
    val n = data.length
    val out = new Array[Boolean](n)
    var i = 0
    while i < n do
      out(i) = f(data(i), s)
      i += 1
    end while
    out
  end flatScalarCompare

  // ── Extension methods on NDArray[Double] ─────────────────────────────────

  extension (a: NDArray[Double])

    // ── Binary ops (same shape required) ──────────────────────────────────

    /** Element-wise addition. Operands must have the same shape; use `broadcastTo` or `broadcastPair` first if needed.
      * If either operand is 0-d, it is treated as a scalar and broadcast to the other operand's shape.
      */
    def +(b: NDArray[Double]): NDArray[Double] =
      if a.ndim == 0 then b + a.data(a.offset)
      else if b.ndim == 0 then a + b.data(b.offset)
      else

        if !sameShape(a.shape, b.shape) then
          throw ShapeMismatchException(
            s"Binary op + requires same shape: [${a.shape.mkString(",")}] vs [${b.shape.mkString(",")}]. " +
              "Use broadcastTo or broadcastPair to align shapes first."
          )
        end if

        if sameAndContiguousMemoryLayout(a, b) then
          mkNDArray(
            vecxt.doublearrays.+(a.data)(b.data),
            a.shape,
            a.strides,
            0
          )
        else binaryOpGeneral(a, b, _ + _)
        end if
      end if
    end +

    /** Element-wise subtraction. Operands must have the same shape. If either operand is 0-d, it is treated as a
      * scalar.
      */
    def -(b: NDArray[Double]): NDArray[Double] =
      if a.ndim == 0 then (a.data(a.offset): Double) - b
      else if b.ndim == 0 then a - b.data(b.offset)
      else
        if !sameShape(a.shape, b.shape) then
          throw ShapeMismatchException(
            s"Binary op - requires same shape: [${a.shape.mkString(",")}] vs [${b.shape.mkString(",")}]. " +
              "Use broadcastTo or broadcastPair to align shapes first."
          )
        end if

        if sameAndContiguousMemoryLayout(a, b) then
          mkNDArray(
            vecxt.doublearrays.-(a.data)(b.data),
            a.shape,
            a.strides,
            0
          )
        else binaryOpGeneral(a, b, _ - _)
        end if
      end if
    end -

    /** Element-wise multiplication (Hadamard product). Operands must have the same shape. If either operand is 0-d, it
      * is treated as a scalar.
      */
    def *(b: NDArray[Double]): NDArray[Double] =
      if a.ndim == 0 then b * a.data(a.offset)
      else if b.ndim == 0 then a * b.data(b.offset)
      else
        if !sameShape(a.shape, b.shape) then
          throw ShapeMismatchException(
            s"Binary op * requires same shape: [${a.shape.mkString(",")}] vs [${b.shape.mkString(",")}]. " +
              "Use broadcastTo or broadcastPair to align shapes first."
          )
        end if

        if sameAndContiguousMemoryLayout(a, b) then
          mkNDArray(
            vecxt.doublearrays.*:*(a.data)(b.data),
            a.shape,
            a.strides,
            0
          )
        else binaryOpGeneral(a, b, _ * _)
        end if
      end if
    end *

    /** Element-wise division. Operands must have the same shape. If either operand is 0-d, it is treated as a scalar.
      */
    def /(b: NDArray[Double]): NDArray[Double] =
      if a.ndim == 0 then (a.data(a.offset): Double) / b
      else if b.ndim == 0 then a / b.data(b.offset)
      else

        if !sameShape(a.shape, b.shape) then
          throw ShapeMismatchException(
            s"Binary op / requires same shape: [${a.shape.mkString(",")}] vs [${b.shape.mkString(",")}]. " +
              "Use broadcastTo or broadcastPair to align shapes first."
          )
        end if

        if sameAndContiguousMemoryLayout(a, b) then
          mkNDArray(
            vecxt.doublearrays./(a.data)(b.data),
            a.shape,
            a.strides,
            0
          )
        else binaryOpGeneral(a, b, _ / _)
        end if
      end if
    end /

    // ── Scalar binary ops ──────────────────────────────────────────────────

    /** Add scalar `s` to every element. */
    def +(s: Double): NDArray[Double] =
      if a.isContiguous then mkNDArray(vecxt.doublearrays.+(a.data)(s), a.shape, a.strides, 0)
      else unaryOpGeneral(a, _ + s)

    /** Subtract scalar `s` from every element. */
    def -(s: Double): NDArray[Double] =
      if a.isContiguous then mkNDArray(vecxt.doublearrays.-(a.data)(s), a.shape, a.strides, 0)
      else unaryOpGeneral(a, _ - s)

    /** Multiply every element by scalar `s`. */
    def *(s: Double): NDArray[Double] =
      if a.isContiguous then mkNDArray(vecxt.doublearrays.*(a.data)(s), a.shape, a.strides, 0)
      else unaryOpGeneral(a, _ * s)

    /** Divide every element by scalar `s`. */
    def /(s: Double): NDArray[Double] =
      if a.isContiguous then mkNDArray(vecxt.doublearrays./(a.data)(s), a.shape, a.strides, 0)
      else unaryOpGeneral(a, _ / s)

    // ── Unary ops ──────────────────────────────────────────────────────────

    /** Element-wise negation. */
    def neg: NDArray[Double] =
      if a.isContiguous then mkNDArray(vecxt.doublearrays.unary_-(a.data), a.shape, a.strides, 0)
      else unaryOpGeneral(a, x => -x)

    /** Element-wise absolute value. */
    def abs: NDArray[Double] =
      if a.isContiguous then mkNDArray(flatUnaryOp(a.data, Math.abs), a.shape, a.strides, 0)
      else unaryOpGeneral(a, Math.abs)

    /** Element-wise natural exponential. */
    def exp: NDArray[Double] =
      if a.isContiguous then mkNDArray(vecxt.doublearrays.exp(a.data), a.shape, a.strides, 0)
      else unaryOpGeneral(a, Math.exp)

    /** Element-wise natural logarithm. */
    def log: NDArray[Double] =
      if a.isContiguous then mkNDArray(vecxt.doublearrays.log(a.data), a.shape, a.strides, 0)
      else unaryOpGeneral(a, Math.log)

    /** Element-wise square root. */
    def sqrt: NDArray[Double] =
      if a.isContiguous then mkNDArray(vecxt.doublearrays.sqrt(a.data), a.shape, a.strides, 0)
      else unaryOpGeneral(a, Math.sqrt)

    /** Element-wise hyperbolic tangent. */
    def tanh: NDArray[Double] =
      if a.isContiguous then mkNDArray(flatUnaryOp(a.data, Math.tanh), a.shape, a.strides, 0)
      else unaryOpGeneral(a, Math.tanh)

    /** Element-wise sigmoid: `1 / (1 + exp(-x))`. */
    def sigmoid: NDArray[Double] =
      val sig = (x: Double) => 1.0 / (1.0 + Math.exp(-x))
      if a.isContiguous then mkNDArray(flatUnaryOp(a.data, sig), a.shape, a.strides, 0)
      else unaryOpGeneral(a, sig)
      end if
    end sigmoid

    // ── In-place binary ops ────────────────────────────────────────────────

    /** In-place element-wise addition. `a` must be contiguous; operands must have the same shape. If `b` is 0-d, its
      * scalar value is added to every element of `a`.
      */
    def +=(b: NDArray[Double]): Unit =
      if b.ndim == 0 then a += b.data(b.offset)
      else
        if !a.isContiguous then throw new UnsupportedOperationException("In-place ops require a contiguous NDArray")
        end if
        if !sameShape(a.shape, b.shape) then
          throw ShapeMismatchException(
            s"In-place += requires same shape: [${a.shape.mkString(",")}] vs [${b.shape.mkString(",")}]. " +
              "Use broadcastTo to align shapes first."
          )
        end if
        if sameAndContiguousMemoryLayout(a, b) then vecxt.doublearrays.+=(a.data)(b.data)
        else binaryOpInPlaceGeneral(a, b, _ + _)
        end if
      end if
    end +=

    /** In-place element-wise subtraction. `a` must be contiguous; operands must have the same shape. If `b` is 0-d, its
      * scalar value is subtracted from every element of `a`.
      */
    def -=(b: NDArray[Double]): Unit =
      if b.ndim == 0 then a -= b.data(b.offset)
      else
        if !a.isContiguous then throw new UnsupportedOperationException("In-place ops require a contiguous NDArray")
        end if
        if !sameShape(a.shape, b.shape) then
          throw ShapeMismatchException(
            s"In-place -= requires same shape: [${a.shape.mkString(",")}] vs [${b.shape.mkString(",")}]. " +
              "Use broadcastTo to align shapes first."
          )
        end if
        if sameAndContiguousMemoryLayout(a, b) then vecxt.doublearrays.-=(a.data)(b.data)
        else binaryOpInPlaceGeneral(a, b, _ - _)
        end if
      end if
    end -=

    /** In-place element-wise multiplication. `a` must be contiguous; operands must have the same shape. If `b` is 0-d,
      * every element of `a` is multiplied by `b`'s scalar value.
      */
    def *=(b: NDArray[Double]): Unit =
      if b.ndim == 0 then a *= b.data(b.offset)
      else
        if !a.isContiguous then throw new UnsupportedOperationException("In-place ops require a contiguous NDArray")
        end if
        if !sameShape(a.shape, b.shape) then
          throw ShapeMismatchException(
            s"In-place *= requires same shape: [${a.shape.mkString(",")}] vs [${b.shape.mkString(",")}]. " +
              "Use broadcastTo to align shapes first."
          )
        end if
        if sameAndContiguousMemoryLayout(a, b) then vecxt.doublearrays.*=(a.data)(b.data)
        else binaryOpInPlaceGeneral(a, b, _ * _)
        end if
      end if
    end *=

    /** In-place element-wise division. `a` must be contiguous; operands must have the same shape. If `b` is 0-d, every
      * element of `a` is divided by `b`'s scalar value.
      */
    def /=(b: NDArray[Double]): Unit =
      if b.ndim == 0 then a /= b.data(b.offset)
      else
        if !a.isContiguous then throw new UnsupportedOperationException("In-place ops require a contiguous NDArray")
        end if
        if !sameShape(a.shape, b.shape) then
          throw ShapeMismatchException(
            s"In-place /= requires same shape: [${a.shape.mkString(",")}] vs [${b.shape.mkString(",")}]. " +
              "Use broadcastTo to align shapes first."
          )
        end if
        if sameAndContiguousMemoryLayout(a, b) then
          val n = a.numel
          var i = 0
          while i < n do
            a.data(i) /= b.data(i)
            i += 1
          end while
        else binaryOpInPlaceGeneral(a, b, _ / _)
        end if
      end if
    end /=

    // ── In-place scalar ops ────────────────────────────────────────────────

    /** Add scalar `s` to every element in place. `a` must be contiguous. */
    def +=(s: Double): Unit =
      if !a.isContiguous then throw new UnsupportedOperationException("In-place ops require a contiguous NDArray")
      end if
      var i = 0
      while i < a.data.length do
        a.data(i) += s
        i += 1
      end while
    end +=

    /** Subtract scalar `s` from every element in place. `a` must be contiguous. */
    def -=(s: Double): Unit =
      if !a.isContiguous then throw new UnsupportedOperationException("In-place ops require a contiguous NDArray")
      end if
      var i = 0
      while i < a.data.length do
        a.data(i) -= s
        i += 1
      end while
    end -=

    /** Multiply every element by scalar `s` in place. `a` must be contiguous. */
    def *=(s: Double): Unit =
      if !a.isContiguous then throw new UnsupportedOperationException("In-place ops require a contiguous NDArray")
      end if
      var i = 0
      while i < a.data.length do
        a.data(i) *= s
        i += 1
      end while
    end *=

    /** Divide every element by scalar `s` in place. `a` must be contiguous. */
    def /=(s: Double): Unit =
      if !a.isContiguous then throw new UnsupportedOperationException("In-place ops require a contiguous NDArray")
      end if
      var i = 0
      while i < a.data.length do
        a.data(i) /= s
        i += 1
      end while
    end /=

    // ── Comparison ops (array vs array) ───────────────────────────────────

    /** Element-wise greater-than. Operands must have the same shape. If either operand is 0-d, it is treated as a
      * scalar.
      */
    def >(b: NDArray[Double]): NDArray[Boolean] =
      if a.ndim == 0 then b < a.data(a.offset)
      else if b.ndim == 0 then a > b.data(b.offset)
      else
        if !sameShape(a.shape, b.shape) then
          throw ShapeMismatchException(
            s"Comparison > requires same shape: [${a.shape.mkString(",")}] vs [${b.shape.mkString(",")}]. " +
              "Use broadcastTo to align shapes first."
          )
        end if
        if sameAndContiguousMemoryLayout(a, b) then
          mkNDArray(flatBinaryCompare(a.data, b.data, _ > _), a.shape, a.strides, 0)
        else compareGeneral(a, b, _ > _)
        end if
      end if
    end >

    /** Element-wise less-than. Operands must have the same shape. If either operand is 0-d, it is treated as a scalar.
      */
    def <(b: NDArray[Double]): NDArray[Boolean] =
      if a.ndim == 0 then b > a.data(a.offset)
      else if b.ndim == 0 then a < b.data(b.offset)
      else
        if !sameShape(a.shape, b.shape) then
          throw ShapeMismatchException(
            s"Comparison < requires same shape: [${a.shape.mkString(",")}] vs [${b.shape.mkString(",")}]. " +
              "Use broadcastTo to align shapes first."
          )
        end if
        if sameAndContiguousMemoryLayout(a, b) then
          mkNDArray(flatBinaryCompare(a.data, b.data, _ < _), a.shape, a.strides, 0)
        else compareGeneral(a, b, _ < _)
        end if
      end if
    end <

    /** Element-wise greater-than-or-equal. Operands must have the same shape. If either operand is 0-d, it is treated
      * as a scalar.
      */
    def >=(b: NDArray[Double]): NDArray[Boolean] =
      if a.ndim == 0 then b <= a.data(a.offset)
      else if b.ndim == 0 then a >= b.data(b.offset)
      else
        if !sameShape(a.shape, b.shape) then
          throw ShapeMismatchException(
            s"Comparison >= requires same shape: [${a.shape.mkString(",")}] vs [${b.shape.mkString(",")}]. " +
              "Use broadcastTo or broadcastPair to align shapes first."
          )
        end if
        if sameAndContiguousMemoryLayout(a, b) then
          mkNDArray(flatBinaryCompare(a.data, b.data, _ >= _), a.shape, a.strides, 0)
        else compareGeneral(a, b, _ >= _)
        end if
      end if
    end >=

    /** Element-wise less-than-or-equal. Operands must have the same shape. If either operand is 0-d, it is treated as a
      * scalar.
      */
    def <=(b: NDArray[Double]): NDArray[Boolean] =
      if a.ndim == 0 then b >= a.data(a.offset)
      else if b.ndim == 0 then a <= b.data(b.offset)
      else
        if !sameShape(a.shape, b.shape) then
          throw ShapeMismatchException(
            s"Comparison <= requires same shape: [${a.shape.mkString(",")}] vs [${b.shape.mkString(",")}]. " +
              "Use broadcastTo or broadcastPair to align shapes first."
          )
        end if
        if sameAndContiguousMemoryLayout(a, b) then
          mkNDArray(flatBinaryCompare(a.data, b.data, _ <= _), a.shape, a.strides, 0)
        else compareGeneral(a, b, _ <= _)
        end if
      end if
    end <=

    /** Element-wise equality. Operands must have the same shape. If either operand is 0-d, it is treated as a scalar.
      */
    def =:=(b: NDArray[Double]): NDArray[Boolean] =
      if a.ndim == 0 then b =:= a.data(a.offset)
      else if b.ndim == 0 then a =:= b.data(b.offset)
      else
        if !sameShape(a.shape, b.shape) then
          throw ShapeMismatchException(
            s"Comparison =:= requires same shape: [${a.shape.mkString(",")}] vs [${b.shape.mkString(",")}]. " +
              "Use broadcastTo or broadcastPair to align shapes first."
          )
        end if
        if sameAndContiguousMemoryLayout(a, b) then
          mkNDArray(flatBinaryCompare(a.data, b.data, _ == _), a.shape, a.strides, 0)
        else compareGeneral(a, b, _ == _)
        end if
      end if
    end =:=

    /** Element-wise inequality. Operands must have the same shape. If either operand is 0-d, it is treated as a scalar.
      */
    def !:=(b: NDArray[Double]): NDArray[Boolean] =
      if a.ndim == 0 then b !:= a.data(a.offset)
      else if b.ndim == 0 then a !:= b.data(b.offset)
      else
        if !sameShape(a.shape, b.shape) then
          throw ShapeMismatchException(
            s"Comparison !:= requires same shape: [${a.shape.mkString(",")}] vs [${b.shape.mkString(",")}]. " +
              "Use broadcastTo or broadcastPair to align shapes first."
          )
        end if
        if sameAndContiguousMemoryLayout(a, b) then
          mkNDArray(flatBinaryCompare(a.data, b.data, _ != _), a.shape, a.strides, 0)
        else compareGeneral(a, b, _ != _)
        end if
      end if
    end !:=

    // ── Comparison ops (array vs scalar) ──────────────────────────────────

    /** Element-wise greater-than scalar. */
    def >(s: Double): NDArray[Boolean] =
      if a.isContiguous then mkNDArray(flatScalarCompare(a.data, s, _ > _), a.shape, a.strides, 0)
      else compareScalarGeneral(a, s, _ > _)

    /** Element-wise less-than scalar. */
    def <(s: Double): NDArray[Boolean] =
      if a.isContiguous then mkNDArray(flatScalarCompare(a.data, s, _ < _), a.shape, a.strides, 0)
      else compareScalarGeneral(a, s, _ < _)

    /** Element-wise greater-than-or-equal scalar. */
    def >=(s: Double): NDArray[Boolean] =
      if a.isContiguous then mkNDArray(flatScalarCompare(a.data, s, _ >= _), a.shape, a.strides, 0)
      else compareScalarGeneral(a, s, _ >= _)

    /** Element-wise less-than-or-equal scalar. */
    def <=(s: Double): NDArray[Boolean] =
      if a.isContiguous then mkNDArray(flatScalarCompare(a.data, s, _ <= _), a.shape, a.strides, 0)
      else compareScalarGeneral(a, s, _ <= _)

    /** Element-wise equality with scalar. */
    def =:=(s: Double): NDArray[Boolean] =
      if a.isContiguous then mkNDArray(flatScalarCompare(a.data, s, _ == _), a.shape, a.strides, 0)
      else compareScalarGeneral(a, s, _ == _)

    /** Element-wise inequality with scalar. */
    def !:=(s: Double): NDArray[Boolean] =
      if a.isContiguous then mkNDArray(flatScalarCompare(a.data, s, _ != _), a.shape, a.strides, 0)
      else compareScalarGeneral(a, s, _ != _)

  end extension

  // ── Left-scalar ops (`scalar op ndarray`) ─────────────────────────────────

  extension (s: Double)

    /** Scalar + NDArray[Double]: equivalent to `arr + s`. */
    def +(a: NDArray[Double]): NDArray[Double] = a + s

    /** Scalar - NDArray[Double]: `s - arr(i)` for each element. */
    def -(a: NDArray[Double]): NDArray[Double] =
      if a.isContiguous then mkNDArray(vecxt.doublearrays.-(s)(a.data), a.shape, a.strides, 0)
      else unaryOpGeneral(a, x => s - x)

    /** Scalar * NDArray[Double]: equivalent to `arr * s`. */
    def *(a: NDArray[Double]): NDArray[Double] = a * s

    /** Scalar / NDArray[Double]: `s / arr(i)` for each element. */
    def /(a: NDArray[Double]): NDArray[Double] =
      if a.isContiguous then mkNDArray(vecxt.doublearrays./(s)(a.data), a.shape, a.strides, 0)
      else unaryOpGeneral(a, x => s / x)

  end extension

end NDArrayDoubleOps
