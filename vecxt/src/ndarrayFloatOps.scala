package vecxt

import scala.annotation.targetName

import vecxt.NDArrayElementwise.*
import vecxt.broadcast.*
import vecxt.ndarray.*
import vecxt.ndarrayOps.deepCopy
import vecxt.ndarrayOps.sameAndContiguousMemoryLayout

object NDArrayFloatOps:

  // ── Loops for views ─────────────────────────────────────────────────────
  //
  // One method for each operation, so that each has loops of its own (see `NDArrayElementwise`).

  private def addViews(a: NDArray[Float], b: NDArray[Float]): NDArray[Float] =
    zip(a, b)(ElementwiseRuns.add(_, _, _, _, _, _, _, _, _))
  private def subtractViews(a: NDArray[Float], b: NDArray[Float]): NDArray[Float] =
    zip(a, b)(ElementwiseRuns.subtract(_, _, _, _, _, _, _, _, _))
  private def multiplyViews(a: NDArray[Float], b: NDArray[Float]): NDArray[Float] =
    zip(a, b)(ElementwiseRuns.multiply(_, _, _, _, _, _, _, _, _))
  private def divideViews(a: NDArray[Float], b: NDArray[Float]): NDArray[Float] =
    zip(a, b)(ElementwiseRuns.divide(_, _, _, _, _, _, _, _, _))

  private def greaterViews(a: NDArray[Float], b: NDArray[Float]): NDArray[Boolean] =
    zip(a, b)(ElementwiseRuns.greater(_, _, _, _, _, _, _, _, _))
  private def greaterOrEqualViews(a: NDArray[Float], b: NDArray[Float]): NDArray[Boolean] =
    zip(a, b)(ElementwiseRuns.greaterOrEqual(_, _, _, _, _, _, _, _, _))
  private def equalViews(a: NDArray[Float], b: NDArray[Float]): NDArray[Boolean] =
    zip(a, b)(ElementwiseRuns.equal(_, _, _, _, _, _, _, _, _))
  private def notEqualViews(a: NDArray[Float], b: NDArray[Float]): NDArray[Boolean] =
    zip(a, b)(ElementwiseRuns.notEqual(_, _, _, _, _, _, _, _, _))

  // A view and a number.

  private def addNumber(a: NDArray[Float], s: Float): NDArray[Float] =
    zipNumber(a, Array(s))(ElementwiseRuns.add(_, _, _, _, _, _, _, _, _))
  private def subtractNumber(a: NDArray[Float], s: Float): NDArray[Float] =
    zipNumber(a, Array(s))(ElementwiseRuns.subtract(_, _, _, _, _, _, _, _, _))
  private def multiplyNumber(a: NDArray[Float], s: Float): NDArray[Float] =
    zipNumber(a, Array(s))(ElementwiseRuns.multiply(_, _, _, _, _, _, _, _, _))
  private def divideNumber(a: NDArray[Float], s: Float): NDArray[Float] =
    zipNumber(a, Array(s))(ElementwiseRuns.divide(_, _, _, _, _, _, _, _, _))
  private def subtractFromNumber(s: Float, a: NDArray[Float]): NDArray[Float] = zipNumber(a, Array(s))(
    (x, px, sx, y, py, sy, out, po, len) => ElementwiseRuns.subtract(y, py, sy, x, px, sx, out, po, len)
  )
  private def divideFromNumber(s: Float, a: NDArray[Float]): NDArray[Float] = zipNumber(a, Array(s))(
    (x, px, sx, y, py, sy, out, po, len) => ElementwiseRuns.divide(y, py, sy, x, px, sx, out, po, len)
  )

  private def greaterNumber(a: NDArray[Float], s: Float): NDArray[Boolean] =
    zipNumber(a, Array(s))(ElementwiseRuns.greater(_, _, _, _, _, _, _, _, _))
  private def greaterOrEqualNumber(a: NDArray[Float], s: Float): NDArray[Boolean] =
    zipNumber(a, Array(s))(ElementwiseRuns.greaterOrEqual(_, _, _, _, _, _, _, _, _))
  private def equalNumber(a: NDArray[Float], s: Float): NDArray[Boolean] =
    zipNumber(a, Array(s))(ElementwiseRuns.equal(_, _, _, _, _, _, _, _, _))
  private def notEqualNumber(a: NDArray[Float], s: Float): NDArray[Boolean] =
    zipNumber(a, Array(s))(ElementwiseRuns.notEqual(_, _, _, _, _, _, _, _, _))
  private def lessNumber(a: NDArray[Float], s: Float): NDArray[Boolean] = zipNumber(a, Array(s))(
    (x, px, sx, y, py, sy, out, po, len) => ElementwiseRuns.greater(y, py, sy, x, px, sx, out, po, len)
  )
  private def lessOrEqualNumber(a: NDArray[Float], s: Float): NDArray[Boolean] = zipNumber(a, Array(s))(
    (x, px, sx, y, py, sy, out, po, len) => ElementwiseRuns.greaterOrEqual(y, py, sy, x, px, sx, out, po, len)
  )

  private def addInPlace(a: NDArray[Float], b: NDArray[Float]): Unit =
    zipInPlace(a, b)(ElementwiseRuns.add(_, _, _, _, _, _, _, _, _))
  private def subtractInPlace(a: NDArray[Float], b: NDArray[Float]): Unit =
    zipInPlace(a, b)(ElementwiseRuns.subtract(_, _, _, _, _, _, _, _, _))
  private def multiplyInPlace(a: NDArray[Float], b: NDArray[Float]): Unit =
    zipInPlace(a, b)(ElementwiseRuns.multiply(_, _, _, _, _, _, _, _, _))
  private def divideInPlace(a: NDArray[Float], b: NDArray[Float]): Unit =
    zipInPlace(a, b)(ElementwiseRuns.divide(_, _, _, _, _, _, _, _, _))

  private def negateView(a: NDArray[Float]): NDArray[Float] = map(a)(x => -x)
  private def absView(a: NDArray[Float]): NDArray[Float] = map(a)(x => Math.abs(x))
  private def expView(a: NDArray[Float]): NDArray[Float] = map(a)(x => Math.exp(x).toFloat)
  private def logView(a: NDArray[Float]): NDArray[Float] = map(a)(x => Math.log(x).toFloat)
  private def sqrtView(a: NDArray[Float]): NDArray[Float] = map(a)(x => Math.sqrt(x).toFloat)
  private def tanhView(a: NDArray[Float]): NDArray[Float] = map(a)(x => Math.tanh(x).toFloat)
  private def sinView(a: NDArray[Float]): NDArray[Float] = map(a)(x => Math.sin(x).toFloat)
  private def cosView(a: NDArray[Float]): NDArray[Float] = map(a)(x => Math.cos(x).toFloat)
  private def atanView(a: NDArray[Float]): NDArray[Float] = map(a)(x => Math.atan(x).toFloat)
  private def sigmoidView(a: NDArray[Float]): NDArray[Float] = map(a)(x => (1.0 / (1.0 + Math.exp(-x))).toFloat)

  // ── Flat-array loop helpers (contiguous fast path) ────────────────────────

  private inline def flatBinaryOp(
      aData: Array[Float],
      bData: Array[Float],
      inline f: (Float, Float) => Float
  ): Array[Float] =
    val n = aData.length
    val out = new Array[Float](n)
    var i = 0
    while i < n do
      out(i) = f(aData(i), bData(i))
      i += 1
    end while
    out
  end flatBinaryOp

  private[vecxt] def sigmoidFlat(data: Array[Float]): Array[Float] =
    if RunReductions.HasSimd then
      // exp(x) / (1 + exp(x)), as exp(-x) overflows a `Float` below about -88, where the sigmoid is small but not 0.
      // The clamp stops exp(x) overflowing instead: the sigmoid of 32 already rounds to 1.
      val out = new Array[Float](data.length)
      var i = 0
      while i < out.length do
        out(i) = Math.min(data(i), 32.0f)
        i += 1
      end while
      vecxt.floatarrays.`exp!`(out)
      i = 0
      while i < out.length do
        out(i) = out(i) / (1.0f + out(i))
        i += 1
      end while
      out
    else flatUnaryOp(data, x => (1.0 / (1.0 + Math.exp(-x))).toFloat)
  end sigmoidFlat

  private inline def flatUnaryOp(data: Array[Float], inline f: Float => Float): Array[Float] =
    val n = data.length
    val out = new Array[Float](n)
    var i = 0
    while i < n do
      out(i) = f(data(i))
      i += 1
    end while
    out
  end flatUnaryOp

  private inline def flatBinaryCompare(
      aData: Array[Float],
      bData: Array[Float],
      inline f: (Float, Float) => Boolean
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
      data: Array[Float],
      s: Float,
      inline f: (Float, Float) => Boolean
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

  // ── Extension methods on NDArray[Float] ─────────────────────────────────

  extension (a: NDArray[Float])

    // ── Binary ops (same shape required) ──────────────────────────────────

    /** Element-wise addition. Operands must have the same shape. If either operand is 0-d, it is treated as a scalar.
      */
    @targetName("ndFloatAdd")
    def +(b: NDArray[Float]): NDArray[Float] =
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
            vecxt.floatarrays.+(a.data)(b.data),
            a.shape,
            a.strides,
            0
          )
        else addViews(a, b)
        end if
      end if
    end +

    /** Element-wise subtraction. Operands must have the same shape. If either operand is 0-d, it is treated as a
      * scalar.
      */
    @targetName("ndFloatSub")
    def -(b: NDArray[Float]): NDArray[Float] =
      if a.ndim == 0 then (a.data(a.offset): Float) - b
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
            vecxt.floatarrays.-(a.data)(b.data),
            a.shape,
            a.strides,
            0
          )
        else subtractViews(a, b)
        end if
      end if
    end -

    /** Element-wise multiplication. Operands must have the same shape. If either operand is 0-d, it is treated as a
      * scalar.
      */
    @targetName("ndFloatMul")
    def *(b: NDArray[Float]): NDArray[Float] =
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
            vecxt.floatarrays.*:*(a.data)(b.data),
            a.shape,
            a.strides,
            0
          )
        else multiplyViews(a, b)
        end if
      end if
    end *

    /** Element-wise division. Operands must have the same shape. If either operand is 0-d, it is treated as a scalar.
      */
    @targetName("ndFloatDiv")
    def /(b: NDArray[Float]): NDArray[Float] =
      if a.ndim == 0 then (a.data(a.offset): Float) / b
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
            vecxt.floatarrays./:/(a.data)(b.data),
            a.shape,
            a.strides,
            0
          )
        else divideViews(a, b)
        end if
      end if
    end /

    // ── Scalar binary ops ──────────────────────────────────────────────────

    /** Add scalar `s` to every element. */
    def +(s: Float): NDArray[Float] =
      if a.isContiguous then mkNDArray(vecxt.floatarrays.+(a.data)(s), a.shape, a.strides, 0)
      else addNumber(a, s)

    /** Subtract scalar `s` from every element. */
    def -(s: Float): NDArray[Float] =
      if a.isContiguous then mkNDArray(vecxt.floatarrays.-(a.data)(s), a.shape, a.strides, 0)
      else subtractNumber(a, s)

    /** Multiply every element by scalar `s`. */
    def *(s: Float): NDArray[Float] =
      if a.isContiguous then mkNDArray(vecxt.floatarrays.*(a.data)(s), a.shape, a.strides, 0)
      else multiplyNumber(a, s)

    /** Divide every element by scalar `s`. */
    def /(s: Float): NDArray[Float] =
      if a.isContiguous then mkNDArray(vecxt.floatarrays./(a.data)(s), a.shape, a.strides, 0)
      else divideNumber(a, s)

    /** Raise every element to `power`. */
    @targetName("ndFloatPower")
    def **(power: Float): NDArray[Float] =
      if a.isContiguous then mkNDArray(vecxt.floatarrays.**(a.data)(power), a.shape, a.strides, 0)
      else a.deepCopy ** power

    // ── Unary ops ──────────────────────────────────────────────────────────

    /** Element-wise negation. */
    @targetName("ndFloatNeg")
    def neg: NDArray[Float] =
      if a.isContiguous then mkNDArray(vecxt.floatarrays.unary_-(a.data), a.shape, a.strides, 0)
      else negateView(a)

    /** Element-wise absolute value. */
    @targetName("ndFloatAbs")
    def abs: NDArray[Float] =
      if a.isContiguous then mkNDArray(vecxt.floatarrays.abs(a.data), a.shape, a.strides, 0)
      else absView(a)

    /** Element-wise natural exponential. */
    @targetName("ndFloatExp")
    def exp: NDArray[Float] =
      if a.isContiguous then mkNDArray(vecxt.floatarrays.exp(a.data), a.shape, a.strides, 0)
      else if worthCopying(a) then a.deepCopy.exp
      else expView(a)

    /** Element-wise natural logarithm. */
    @targetName("ndFloatLog")
    def log: NDArray[Float] =
      if a.isContiguous then mkNDArray(vecxt.floatarrays.log(a.data), a.shape, a.strides, 0)
      else if worthCopying(a) then a.deepCopy.log
      else logView(a)

    /** Element-wise square root. */
    @targetName("ndFloatSqrt")
    def sqrt: NDArray[Float] =
      if a.isContiguous then mkNDArray(vecxt.floatarrays.sqrt(a.data), a.shape, a.strides, 0)
      else if worthCopying(a) then a.deepCopy.sqrt
      else sqrtView(a)

    /** Element-wise hyperbolic tangent. */
    @targetName("ndFloatTanh")
    def tanh: NDArray[Float] =
      if a.isContiguous then mkNDArray(vecxt.floatarrays.tanh(a.data), a.shape, a.strides, 0)
      else if worthCopying(a) then a.deepCopy.tanh
      else tanhView(a)

    /** Element-wise sine. */
    @targetName("ndFloatSin")
    def sin: NDArray[Float] =
      if a.isContiguous then mkNDArray(vecxt.floatarrays.sin(a.data), a.shape.clone(), a.strides.clone(), 0)
      else if worthCopying(a) then a.deepCopy.sin
      else sinView(a)

    /** Element-wise cosine. */
    @targetName("ndFloatCos")
    def cos: NDArray[Float] =
      if a.isContiguous then mkNDArray(vecxt.floatarrays.cos(a.data), a.shape.clone(), a.strides.clone(), 0)
      else if worthCopying(a) then a.deepCopy.cos
      else cosView(a)

    /** Element-wise arc tangent. */
    @targetName("ndFloatAtan")
    def atan: NDArray[Float] =
      if a.isContiguous then mkNDArray(vecxt.floatarrays.atan(a.data), a.shape.clone(), a.strides.clone(), 0)
      else if worthCopying(a) then a.deepCopy.atan
      else atanView(a)

    /** Element-wise sigmoid: `1 / (1 + exp(-x))`. */
    @targetName("ndFloatSigmoid")
    def sigmoid: NDArray[Float] =
      if a.isContiguous then mkNDArray(sigmoidFlat(a.data), a.shape, a.strides, 0)
      else if worthCopying(a) then a.deepCopy.sigmoid
      else sigmoidView(a)
      end if
    end sigmoid

    // ── In-place binary ops ────────────────────────────────────────────────

    /** In-place element-wise addition. `a` must be contiguous; operands must have the same shape. If `b` is 0-d, its
      * scalar value is added to every element of `a`.
      */
    @targetName("ndFloatAddAssign")
    def +=(b: NDArray[Float]): Unit =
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
        if sameAndContiguousMemoryLayout(a, b) then
          val n = a.numel
          var i = 0
          while i < n do
            a.data(i) += b.data(i)
            i += 1
          end while
        else addInPlace(a, b)
        end if
      end if
    end +=

    /** In-place element-wise subtraction. `a` must be contiguous; operands must have the same shape. If `b` is 0-d, its
      * scalar value is subtracted from every element of `a`.
      */
    @targetName("ndFloatSubAssign")
    def -=(b: NDArray[Float]): Unit =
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
        if sameAndContiguousMemoryLayout(a, b) then
          val n = a.numel
          var i = 0
          while i < n do
            a.data(i) -= b.data(i)
            i += 1
          end while
        else subtractInPlace(a, b)
        end if
      end if
    end -=

    /** In-place element-wise multiplication. `a` must be contiguous; operands must have the same shape. If `b` is 0-d,
      * every element of `a` is multiplied by `b`'s scalar value.
      */
    @targetName("ndFloatMulAssign")
    def *=(b: NDArray[Float]): Unit =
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
        if sameAndContiguousMemoryLayout(a, b) then
          val n = a.numel
          var i = 0
          while i < n do
            a.data(i) *= b.data(i)
            i += 1
          end while
        else multiplyInPlace(a, b)
        end if
      end if
    end *=

    /** In-place element-wise division. `a` must be contiguous; operands must have the same shape. If `b` is 0-d, every
      * element of `a` is divided by `b`'s scalar value.
      */
    @targetName("ndFloatDivAssign")
    def /=(b: NDArray[Float]): Unit =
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
        else divideInPlace(a, b)
        end if
      end if
    end /=

    // ── In-place scalar ops ────────────────────────────────────────────────

    /** Add scalar `s` to every element in place. `a` must be contiguous. */
    def +=(s: Float): Unit =
      if !a.isContiguous then throw new UnsupportedOperationException("In-place ops require a contiguous NDArray")
      end if
      var i = 0
      while i < a.data.length do
        a.data(i) += s
        i += 1
      end while
    end +=

    /** Subtract scalar `s` from every element in place. `a` must be contiguous. */
    def -=(s: Float): Unit =
      if !a.isContiguous then throw new UnsupportedOperationException("In-place ops require a contiguous NDArray")
      end if
      var i = 0
      while i < a.data.length do
        a.data(i) -= s
        i += 1
      end while
    end -=

    /** Multiply every element by scalar `s` in place. `a` must be contiguous. */
    def *=(s: Float): Unit =
      if !a.isContiguous then throw new UnsupportedOperationException("In-place ops require a contiguous NDArray")
      end if
      var i = 0
      while i < a.data.length do
        a.data(i) *= s
        i += 1
      end while
    end *=

    /** Divide every element by scalar `s` in place. `a` must be contiguous. */
    def /=(s: Float): Unit =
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
    @targetName("ndFloatGt")
    def >(b: NDArray[Float]): NDArray[Boolean] =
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
        else greaterViews(a, b)
        end if
      end if
    end >

    /** Element-wise less-than. Operands must have the same shape. If either operand is 0-d, it is treated as a scalar.
      */
    @targetName("ndFloatLt")
    def <(b: NDArray[Float]): NDArray[Boolean] =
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
        else greaterViews(b, a)
        end if
      end if
    end <

    /** Element-wise greater-than-or-equal. Operands must have the same shape. If either operand is 0-d, it is treated
      * as a scalar.
      */
    @targetName("ndFloatGe")
    def >=(b: NDArray[Float]): NDArray[Boolean] =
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
        else greaterOrEqualViews(a, b)
        end if
      end if
    end >=

    /** Element-wise less-than-or-equal. Operands must have the same shape. If either operand is 0-d, it is treated as a
      * scalar.
      */
    @targetName("ndFloatLe")
    def <=(b: NDArray[Float]): NDArray[Boolean] =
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
        else greaterOrEqualViews(b, a)
        end if
      end if
    end <=

    /** Element-wise equality. Operands must have the same shape. If either operand is 0-d, it is treated as a scalar.
      */
    @targetName("ndFloatEq")
    def =:=(b: NDArray[Float]): NDArray[Boolean] =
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
        else equalViews(a, b)
        end if
      end if
    end =:=

    /** Element-wise inequality. Operands must have the same shape. If either operand is 0-d, it is treated as a scalar.
      */
    @targetName("ndFloatNe")
    def !:=(b: NDArray[Float]): NDArray[Boolean] =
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
        else notEqualViews(a, b)
        end if
      end if
    end !:=

    // ── Comparison ops (array vs scalar) ──────────────────────────────────

    /** Element-wise greater-than scalar. */
    def >(s: Float): NDArray[Boolean] =
      if a.isContiguous then mkNDArray(flatScalarCompare(a.data, s, _ > _), a.shape, a.strides, 0)
      else greaterNumber(a, s)

    /** Element-wise less-than scalar. */
    def <(s: Float): NDArray[Boolean] =
      if a.isContiguous then mkNDArray(flatScalarCompare(a.data, s, _ < _), a.shape, a.strides, 0)
      else lessNumber(a, s)

    /** Element-wise greater-than-or-equal scalar. */
    def >=(s: Float): NDArray[Boolean] =
      if a.isContiguous then mkNDArray(flatScalarCompare(a.data, s, _ >= _), a.shape, a.strides, 0)
      else greaterOrEqualNumber(a, s)

    /** Element-wise less-than-or-equal scalar. */
    def <=(s: Float): NDArray[Boolean] =
      if a.isContiguous then mkNDArray(flatScalarCompare(a.data, s, _ <= _), a.shape, a.strides, 0)
      else lessOrEqualNumber(a, s)

    /** Element-wise equality with scalar. */
    def =:=(s: Float): NDArray[Boolean] =
      if a.isContiguous then mkNDArray(flatScalarCompare(a.data, s, _ == _), a.shape, a.strides, 0)
      else equalNumber(a, s)

    /** Element-wise inequality with scalar. */
    def !:=(s: Float): NDArray[Boolean] =
      if a.isContiguous then mkNDArray(flatScalarCompare(a.data, s, _ != _), a.shape, a.strides, 0)
      else notEqualNumber(a, s)

  end extension

  // ── Left-scalar ops (`scalar op ndarray`) ─────────────────────────────────

  extension (s: Float)

    /** Scalar + NDArray[Float]: equivalent to `arr + s`. */
    @targetName("floatPlusNDArray")
    def +(a: NDArray[Float]): NDArray[Float] = a + s

    /** Scalar - NDArray[Float]: `s - arr(i)` for each element. */
    @targetName("floatMinusNDArray")
    def -(a: NDArray[Float]): NDArray[Float] =
      if a.isContiguous then mkNDArray(flatUnaryOp(a.data, x => s - x), a.shape, a.strides, 0)
      else subtractFromNumber(s, a)

    /** Scalar * NDArray[Float]: equivalent to `arr * s`. */
    @targetName("floatTimesNDArray")
    def *(a: NDArray[Float]): NDArray[Float] = a * s

    /** Scalar / NDArray[Float]: `s / arr(i)` for each element. */
    @targetName("floatDivNDArray")
    def /(a: NDArray[Float]): NDArray[Float] =
      if a.isContiguous then mkNDArray(flatUnaryOp(a.data, x => s / x), a.shape, a.strides, 0)
      else divideFromNumber(s, a)

  end extension

  // ── In-place ops on `a(mask)` ───────────────────────────────────────────
  //
  // Never called. They are exactly as specific as the in-place operators of `NDArray[Float]`, so `a(mask) += x` is
  // ambiguous, and the compiler rewrites it to `a(mask) = a(mask) + x` (see `Masked`). Without them it would change a
  // copy and leave `a` alone, silently. Every in-place operator needs one.

  extension (a: Masked[Float])
    @targetName("maskedFloatAddArray")
    inline def +=(b: NDArray[Float]): Unit = scala.compiletime.error(NDArrayBooleanIndexing.InPlaceOnCopy)
    @targetName("maskedFloatAddNumber")
    inline def +=(b: Float): Unit = scala.compiletime.error(NDArrayBooleanIndexing.InPlaceOnCopy)
    @targetName("maskedFloatSubtractArray")
    inline def -=(b: NDArray[Float]): Unit = scala.compiletime.error(NDArrayBooleanIndexing.InPlaceOnCopy)
    @targetName("maskedFloatSubtractNumber")
    inline def -=(b: Float): Unit = scala.compiletime.error(NDArrayBooleanIndexing.InPlaceOnCopy)
    @targetName("maskedFloatMultiplyArray")
    inline def *=(b: NDArray[Float]): Unit = scala.compiletime.error(NDArrayBooleanIndexing.InPlaceOnCopy)
    @targetName("maskedFloatMultiplyNumber")
    inline def *=(b: Float): Unit = scala.compiletime.error(NDArrayBooleanIndexing.InPlaceOnCopy)
    @targetName("maskedFloatDivideArray")
    inline def /=(b: NDArray[Float]): Unit = scala.compiletime.error(NDArrayBooleanIndexing.InPlaceOnCopy)
    @targetName("maskedFloatDivideNumber")
    inline def /=(b: Float): Unit = scala.compiletime.error(NDArrayBooleanIndexing.InPlaceOnCopy)
  end extension

end NDArrayFloatOps
