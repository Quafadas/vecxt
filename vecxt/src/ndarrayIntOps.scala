package vecxt

import scala.annotation.targetName

import vecxt.NDArrayElementwise.*
import vecxt.broadcast.*
import vecxt.ndarray.*
import vecxt.ndarrayOps.sameAndContiguousMemoryLayout

object NDArrayIntOps:

  // ── Loops for views ─────────────────────────────────────────────────────
  //
  // One method for each operation, so that each has loops of its own (see `NDArrayElementwise`).

  private def addViews(a: NDArray[Int], b: NDArray[Int]): NDArray[Int] =
    zip(a, b)(ElementwiseRuns.add(_, _, _, _, _, _, _, _, _))
  private def subtractViews(a: NDArray[Int], b: NDArray[Int]): NDArray[Int] =
    zip(a, b)(ElementwiseRuns.subtract(_, _, _, _, _, _, _, _, _))
  private def multiplyViews(a: NDArray[Int], b: NDArray[Int]): NDArray[Int] =
    zip(a, b)(ElementwiseRuns.multiply(_, _, _, _, _, _, _, _, _))
  private def divideViews(a: NDArray[Int], b: NDArray[Int]): NDArray[Int] =
    zip(a, b)(ElementwiseRuns.divide(_, _, _, _, _, _, _, _, _))
  private def remainderViews(a: NDArray[Int], b: NDArray[Int]): NDArray[Int] =
    zip(a, b)(ElementwiseRuns.remainder(_, _, _, _, _, _, _, _, _))

  private def greaterViews(a: NDArray[Int], b: NDArray[Int]): NDArray[Boolean] =
    zip(a, b)(ElementwiseRuns.greater(_, _, _, _, _, _, _, _, _))
  private def greaterOrEqualViews(a: NDArray[Int], b: NDArray[Int]): NDArray[Boolean] =
    zip(a, b)(ElementwiseRuns.greaterOrEqual(_, _, _, _, _, _, _, _, _))
  private def equalViews(a: NDArray[Int], b: NDArray[Int]): NDArray[Boolean] =
    zip(a, b)(ElementwiseRuns.equal(_, _, _, _, _, _, _, _, _))
  private def notEqualViews(a: NDArray[Int], b: NDArray[Int]): NDArray[Boolean] =
    zip(a, b)(ElementwiseRuns.notEqual(_, _, _, _, _, _, _, _, _))

  // A view and a number.

  private def addNumber(a: NDArray[Int], s: Int): NDArray[Int] =
    zipNumber(a, Array(s))(ElementwiseRuns.add(_, _, _, _, _, _, _, _, _))
  private def subtractNumber(a: NDArray[Int], s: Int): NDArray[Int] =
    zipNumber(a, Array(s))(ElementwiseRuns.subtract(_, _, _, _, _, _, _, _, _))
  private def multiplyNumber(a: NDArray[Int], s: Int): NDArray[Int] =
    zipNumber(a, Array(s))(ElementwiseRuns.multiply(_, _, _, _, _, _, _, _, _))
  private def divideNumber(a: NDArray[Int], s: Int): NDArray[Int] =
    zipNumber(a, Array(s))(ElementwiseRuns.divide(_, _, _, _, _, _, _, _, _))
  private def remainderNumber(a: NDArray[Int], s: Int): NDArray[Int] =
    zipNumber(a, Array(s))(ElementwiseRuns.remainder(_, _, _, _, _, _, _, _, _))
  private def subtractFromNumber(s: Int, a: NDArray[Int]): NDArray[Int] = zipNumber(a, Array(s))(
    (x, px, sx, y, py, sy, out, po, len) => ElementwiseRuns.subtract(y, py, sy, x, px, sx, out, po, len)
  )
  private def divideFromNumber(s: Int, a: NDArray[Int]): NDArray[Int] = zipNumber(a, Array(s))(
    (x, px, sx, y, py, sy, out, po, len) => ElementwiseRuns.divide(y, py, sy, x, px, sx, out, po, len)
  )

  private def greaterNumber(a: NDArray[Int], s: Int): NDArray[Boolean] =
    zipNumber(a, Array(s))(ElementwiseRuns.greater(_, _, _, _, _, _, _, _, _))
  private def greaterOrEqualNumber(a: NDArray[Int], s: Int): NDArray[Boolean] =
    zipNumber(a, Array(s))(ElementwiseRuns.greaterOrEqual(_, _, _, _, _, _, _, _, _))
  private def equalNumber(a: NDArray[Int], s: Int): NDArray[Boolean] =
    zipNumber(a, Array(s))(ElementwiseRuns.equal(_, _, _, _, _, _, _, _, _))
  private def notEqualNumber(a: NDArray[Int], s: Int): NDArray[Boolean] =
    zipNumber(a, Array(s))(ElementwiseRuns.notEqual(_, _, _, _, _, _, _, _, _))
  private def lessNumber(a: NDArray[Int], s: Int): NDArray[Boolean] = zipNumber(a, Array(s))(
    (x, px, sx, y, py, sy, out, po, len) => ElementwiseRuns.greater(y, py, sy, x, px, sx, out, po, len)
  )
  private def lessOrEqualNumber(a: NDArray[Int], s: Int): NDArray[Boolean] = zipNumber(a, Array(s))(
    (x, px, sx, y, py, sy, out, po, len) => ElementwiseRuns.greaterOrEqual(y, py, sy, x, px, sx, out, po, len)
  )

  private def addInPlace(a: NDArray[Int], b: NDArray[Int]): Unit =
    zipInPlace(a, b)(ElementwiseRuns.add(_, _, _, _, _, _, _, _, _))
  private def subtractInPlace(a: NDArray[Int], b: NDArray[Int]): Unit =
    zipInPlace(a, b)(ElementwiseRuns.subtract(_, _, _, _, _, _, _, _, _))
  private def multiplyInPlace(a: NDArray[Int], b: NDArray[Int]): Unit =
    zipInPlace(a, b)(ElementwiseRuns.multiply(_, _, _, _, _, _, _, _, _))

  private def negateView(a: NDArray[Int]): NDArray[Int] = map(a)(x => -x)
  private def absView(a: NDArray[Int]): NDArray[Int] = map(a)(x => if x < 0 then -x else x)

  // ── Flat-array loop helpers (col-major fast path) ────────────────────────

  private inline def flatBinaryOp(
      aData: Array[Int],
      bData: Array[Int],
      inline f: (Int, Int) => Int
  ): Array[Int] =
    val n = aData.length
    val out = new Array[Int](n)
    var i = 0
    while i < n do
      out(i) = f(aData(i), bData(i))
      i += 1
    end while
    out
  end flatBinaryOp

  private inline def flatUnaryOp(data: Array[Int], inline f: Int => Int): Array[Int] =
    val n = data.length
    val out = new Array[Int](n)
    var i = 0
    while i < n do
      out(i) = f(data(i))
      i += 1
    end while
    out
  end flatUnaryOp

  private inline def flatBinaryCompare(
      aData: Array[Int],
      bData: Array[Int],
      inline f: (Int, Int) => Boolean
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
      data: Array[Int],
      s: Int,
      inline f: (Int, Int) => Boolean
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

  // ── Extension methods on NDArray[Int] ─────────────────────────────────────

  extension (a: NDArray[Int])

    // ── Binary ops (same shape required) ──────────────────────────────────

    /** Element-wise addition. Operands must have the same shape. */
    @targetName("ndIntAdd")
    def +(b: NDArray[Int]): NDArray[Int] =
      if !sameShape(a.shape, b.shape) then
        throw ShapeMismatchException(
          s"Binary op + requires same shape: [${a.shape.mkString(",")}] vs [${b.shape.mkString(",")}]. " +
            "Use broadcastTo or broadcastPair to align shapes first."
        )
      end if
      if a.isColMajor && b.isColMajor then
        mkNDArray(flatBinaryOp(a.data, b.data, _ + _), a.shape.clone(), colMajorStrides(a.shape), 0)
      else addViews(a, b)
      end if
    end +

    /** Element-wise subtraction. Operands must have the same shape. */
    @targetName("ndIntSub")
    def -(b: NDArray[Int]): NDArray[Int] =
      if !sameShape(a.shape, b.shape) then
        throw ShapeMismatchException(
          s"Binary op - requires same shape: [${a.shape.mkString(",")}] vs [${b.shape.mkString(",")}]. " +
            "Use broadcastTo or broadcastPair to align shapes first."
        )
      end if
      if a.isColMajor && b.isColMajor then
        mkNDArray(flatBinaryOp(a.data, b.data, _ - _), a.shape.clone(), colMajorStrides(a.shape), 0)
      else subtractViews(a, b)
      end if
    end -

    /** Element-wise multiplication. Operands must have the same shape. */
    @targetName("ndIntMul")
    def *(b: NDArray[Int]): NDArray[Int] =
      if !sameShape(a.shape, b.shape) then
        throw ShapeMismatchException(
          s"Binary op * requires same shape: [${a.shape.mkString(",")}] vs [${b.shape.mkString(",")}]. " +
            "Use broadcastTo or broadcastPair to align shapes first."
        )
      end if
      if a.isColMajor && b.isColMajor then
        mkNDArray(flatBinaryOp(a.data, b.data, _ * _), a.shape.clone(), colMajorStrides(a.shape), 0)
      else multiplyViews(a, b)
      end if
    end *

    /** Element-wise integer division. Operands must have the same shape. */
    @targetName("ndIntDiv")
    def /(b: NDArray[Int]): NDArray[Int] =
      if !sameShape(a.shape, b.shape) then
        throw ShapeMismatchException(
          s"Binary op / requires same shape: [${a.shape.mkString(",")}] vs [${b.shape.mkString(",")}]. " +
            "Use broadcastTo or broadcastPair to align shapes first."
        )
      end if
      if a.isColMajor && b.isColMajor then
        mkNDArray(flatBinaryOp(a.data, b.data, _ / _), a.shape.clone(), colMajorStrides(a.shape), 0)
      else divideViews(a, b)
      end if
    end /

    /** Element-wise modulo. Operands must have the same shape. */
    @targetName("ndIntMod")
    def %(b: NDArray[Int]): NDArray[Int] =
      if !sameShape(a.shape, b.shape) then
        throw ShapeMismatchException(
          s"Binary op % requires same shape: [${a.shape.mkString(",")}] vs [${b.shape.mkString(",")}]. " +
            "Use broadcastTo or broadcastPair to align shapes first."
        )
      end if
      if a.isColMajor && b.isColMajor then
        mkNDArray(flatBinaryOp(a.data, b.data, _ % _), a.shape.clone(), colMajorStrides(a.shape), 0)
      else remainderViews(a, b)
      end if
    end %

    // ── Scalar binary ops ──────────────────────────────────────────────────

    /** Add scalar `s` to every element. */
    def +(s: Int): NDArray[Int] =
      if a.isColMajor then mkNDArray(flatUnaryOp(a.data, _ + s), a.shape.clone(), colMajorStrides(a.shape), 0)
      else addNumber(a, s)

    /** Subtract scalar `s` from every element. */
    def -(s: Int): NDArray[Int] =
      if a.isColMajor then mkNDArray(flatUnaryOp(a.data, _ - s), a.shape.clone(), colMajorStrides(a.shape), 0)
      else subtractNumber(a, s)

    /** Multiply every element by scalar `s`. */
    def *(s: Int): NDArray[Int] =
      if a.isColMajor then mkNDArray(flatUnaryOp(a.data, _ * s), a.shape.clone(), colMajorStrides(a.shape), 0)
      else multiplyNumber(a, s)

    /** Divide every element by scalar `s` (integer division). */
    def /(s: Int): NDArray[Int] =
      if a.isColMajor then mkNDArray(flatUnaryOp(a.data, _ / s), a.shape.clone(), colMajorStrides(a.shape), 0)
      else divideNumber(a, s)

    /** Modulo every element by scalar `s`. */
    def %(s: Int): NDArray[Int] =
      if a.isColMajor then mkNDArray(flatUnaryOp(a.data, _ % s), a.shape.clone(), colMajorStrides(a.shape), 0)
      else remainderNumber(a, s)

    // ── Unary ops ──────────────────────────────────────────────────────────

    /** Element-wise negation. */
    @targetName("ndIntNeg")
    def neg: NDArray[Int] =
      if a.isColMajor then mkNDArray(flatUnaryOp(a.data, x => -x), a.shape.clone(), colMajorStrides(a.shape), 0)
      else negateView(a)

    /** Element-wise absolute value. */
    @targetName("ndIntAbs")
    def abs: NDArray[Int] =
      if a.isColMajor then
        mkNDArray(flatUnaryOp(a.data, x => if x < 0 then -x else x), a.shape.clone(), colMajorStrides(a.shape), 0)
      else absView(a)

    // ── In-place binary ops ────────────────────────────────────────────────

    /** In-place element-wise addition. `a` must be contiguous; operands must have the same shape. */
    @targetName("ndIntAddAssign")
    def +=(b: NDArray[Int]): Unit =
      if !a.isContiguous then throw InvalidNDArray("In-place ops require a contiguous NDArray")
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
    end +=

    /** In-place element-wise subtraction. `a` must be contiguous; operands must have the same shape. */
    @targetName("ndIntSubAssign")
    def -=(b: NDArray[Int]): Unit =
      if !a.isContiguous then throw InvalidNDArray("In-place ops require a contiguous NDArray")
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
    end -=

    /** In-place element-wise multiplication. `a` must be contiguous; operands must have the same shape. */
    @targetName("ndIntMulAssign")
    def *=(b: NDArray[Int]): Unit =
      if !a.isContiguous then throw InvalidNDArray("In-place ops require a contiguous NDArray")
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
    end *=

    // ── In-place scalar ops ────────────────────────────────────────────────

    /** Add scalar `s` to every element in place. `a` must be contiguous. */
    def +=(s: Int): Unit =
      if !a.isContiguous then throw InvalidNDArray("In-place ops require a contiguous NDArray")
      end if
      var i = 0
      while i < a.data.length do
        a.data(i) += s
        i += 1
      end while
    end +=

    /** Subtract scalar `s` from every element in place. `a` must be contiguous. */
    def -=(s: Int): Unit =
      if !a.isContiguous then throw InvalidNDArray("In-place ops require a contiguous NDArray")
      end if
      var i = 0
      while i < a.data.length do
        a.data(i) -= s
        i += 1
      end while
    end -=

    /** Multiply every element by scalar `s` in place. `a` must be contiguous. */
    def *=(s: Int): Unit =
      if !a.isContiguous then throw InvalidNDArray("In-place ops require a contiguous NDArray")
      end if
      var i = 0
      while i < a.data.length do
        a.data(i) *= s
        i += 1
      end while
    end *=

    // ── Comparison ops (array vs array) ───────────────────────────────────

    /** Element-wise greater-than. Operands must have the same shape. */
    @targetName("ndIntGt")
    def >(b: NDArray[Int]): NDArray[Boolean] =
      if !sameShape(a.shape, b.shape) then
        throw ShapeMismatchException(
          s"Comparison > requires same shape: [${a.shape.mkString(",")}] vs [${b.shape.mkString(",")}]. " +
            "Use broadcastTo to align shapes first."
        )
      end if
      if a.isColMajor && b.isColMajor then
        mkNDArray(flatBinaryCompare(a.data, b.data, _ > _), a.shape.clone(), colMajorStrides(a.shape), 0)
      else greaterViews(a, b)
      end if
    end >

    /** Element-wise less-than. Operands must have the same shape. */
    @targetName("ndIntLt")
    def <(b: NDArray[Int]): NDArray[Boolean] =
      if !sameShape(a.shape, b.shape) then
        throw ShapeMismatchException(
          s"Comparison < requires same shape: [${a.shape.mkString(",")}] vs [${b.shape.mkString(",")}]. " +
            "Use broadcastTo to align shapes first."
        )
      end if
      if a.isColMajor && b.isColMajor then
        mkNDArray(flatBinaryCompare(a.data, b.data, _ < _), a.shape.clone(), colMajorStrides(a.shape), 0)
      else greaterViews(b, a)
      end if
    end <

    /** Element-wise greater-than-or-equal. Operands must have the same shape. */
    @targetName("ndIntGe")
    def >=(b: NDArray[Int]): NDArray[Boolean] =
      if !sameShape(a.shape, b.shape) then
        throw ShapeMismatchException(
          s"Comparison >= requires same shape: [${a.shape.mkString(",")}] vs [${b.shape.mkString(",")}]. " +
            "Use broadcastTo or broadcastPair to align shapes first."
        )
      end if
      if a.isColMajor && b.isColMajor then
        mkNDArray(flatBinaryCompare(a.data, b.data, _ >= _), a.shape.clone(), colMajorStrides(a.shape), 0)
      else greaterOrEqualViews(a, b)
      end if
    end >=

    /** Element-wise less-than-or-equal. Operands must have the same shape. */
    @targetName("ndIntLe")
    def <=(b: NDArray[Int]): NDArray[Boolean] =
      if !sameShape(a.shape, b.shape) then
        throw ShapeMismatchException(
          s"Comparison <= requires same shape: [${a.shape.mkString(",")}] vs [${b.shape.mkString(",")}]. " +
            "Use broadcastTo or broadcastPair to align shapes first."
        )
      end if
      if a.isColMajor && b.isColMajor then
        mkNDArray(flatBinaryCompare(a.data, b.data, _ <= _), a.shape.clone(), colMajorStrides(a.shape), 0)
      else greaterOrEqualViews(b, a)
      end if
    end <=

    /** Element-wise equality. Operands must have the same shape. */
    @targetName("ndIntEq")
    def =:=(b: NDArray[Int]): NDArray[Boolean] =
      if !sameShape(a.shape, b.shape) then
        throw ShapeMismatchException(
          s"Comparison =:= requires same shape: [${a.shape.mkString(",")}] vs [${b.shape.mkString(",")}]. " +
            "Use broadcastTo or broadcastPair to align shapes first."
        )
      end if
      if a.isColMajor && b.isColMajor then
        mkNDArray(flatBinaryCompare(a.data, b.data, _ == _), a.shape.clone(), colMajorStrides(a.shape), 0)
      else equalViews(a, b)
      end if
    end =:=

    /** Element-wise inequality. Operands must have the same shape. */
    @targetName("ndIntNe")
    def !:=(b: NDArray[Int]): NDArray[Boolean] =
      if !sameShape(a.shape, b.shape) then
        throw ShapeMismatchException(
          s"Comparison !:= requires same shape: [${a.shape.mkString(",")}] vs [${b.shape.mkString(",")}]. " +
            "Use broadcastTo or broadcastPair to align shapes first."
        )
      end if
      if a.isColMajor && b.isColMajor then
        mkNDArray(flatBinaryCompare(a.data, b.data, _ != _), a.shape.clone(), colMajorStrides(a.shape), 0)
      else notEqualViews(a, b)
      end if
    end !:=

    // ── Comparison ops (array vs scalar) ──────────────────────────────────

    /** Element-wise greater-than scalar. */
    def >(s: Int): NDArray[Boolean] =
      if a.isColMajor then mkNDArray(flatScalarCompare(a.data, s, _ > _), a.shape.clone(), colMajorStrides(a.shape), 0)
      else greaterNumber(a, s)

    /** Element-wise less-than scalar. */
    def <(s: Int): NDArray[Boolean] =
      if a.isColMajor then mkNDArray(flatScalarCompare(a.data, s, _ < _), a.shape.clone(), colMajorStrides(a.shape), 0)
      else lessNumber(a, s)

    /** Element-wise greater-than-or-equal scalar. */
    def >=(s: Int): NDArray[Boolean] =
      if a.isColMajor then mkNDArray(flatScalarCompare(a.data, s, _ >= _), a.shape.clone(), colMajorStrides(a.shape), 0)
      else greaterOrEqualNumber(a, s)

    /** Element-wise less-than-or-equal scalar. */
    def <=(s: Int): NDArray[Boolean] =
      if a.isColMajor then mkNDArray(flatScalarCompare(a.data, s, _ <= _), a.shape.clone(), colMajorStrides(a.shape), 0)
      else lessOrEqualNumber(a, s)

    /** Element-wise equality with scalar. */
    def =:=(s: Int): NDArray[Boolean] =
      if a.isColMajor then mkNDArray(flatScalarCompare(a.data, s, _ == _), a.shape.clone(), colMajorStrides(a.shape), 0)
      else equalNumber(a, s)

    /** Element-wise inequality with scalar. */
    def !:=(s: Int): NDArray[Boolean] =
      if a.isColMajor then mkNDArray(flatScalarCompare(a.data, s, _ != _), a.shape.clone(), colMajorStrides(a.shape), 0)
      else notEqualNumber(a, s)

  end extension

  // ── Left-scalar ops (`scalar op ndarray`) ─────────────────────────────────

  extension (s: Int)

    /** Scalar + NDArray[Int]: equivalent to `arr + s`. */
    @targetName("intPlusNDArray")
    def +(a: NDArray[Int]): NDArray[Int] = a + s

    /** Scalar - NDArray[Int]: `s - arr(i)` for each element. */
    @targetName("intMinusNDArray")
    def -(a: NDArray[Int]): NDArray[Int] =
      if a.isColMajor then mkNDArray(flatUnaryOp(a.data, x => s - x), a.shape.clone(), colMajorStrides(a.shape), 0)
      else subtractFromNumber(s, a)

    /** Scalar * NDArray[Int]: equivalent to `arr * s`. */
    @targetName("intTimesNDArray")
    def *(a: NDArray[Int]): NDArray[Int] = a * s

    /** Scalar / NDArray[Int]: `s / arr(i)` for each element. */
    @targetName("intDivNDArray")
    def /(a: NDArray[Int]): NDArray[Int] =
      if a.isColMajor then mkNDArray(flatUnaryOp(a.data, x => s / x), a.shape.clone(), colMajorStrides(a.shape), 0)
      else divideFromNumber(s, a)

  end extension

  // ── In-place ops on `a(mask)` ───────────────────────────────────────────
  //
  // Never called. They are exactly as specific as the in-place operators of `NDArray[Int]`, so `a(mask) += x` is
  // ambiguous, and the compiler rewrites it to `a(mask) = a(mask) + x` (see `Masked`). Without them it would change a
  // copy and leave `a` alone, silently. Every in-place operator needs one.

  extension (a: Masked[Int])
    @targetName("maskedIntAddArray")
    inline def +=(b: NDArray[Int]): Unit = scala.compiletime.error(NDArrayBooleanIndexing.InPlaceOnCopy)
    @targetName("maskedIntAddNumber")
    inline def +=(b: Int): Unit = scala.compiletime.error(NDArrayBooleanIndexing.InPlaceOnCopy)
    @targetName("maskedIntSubtractArray")
    inline def -=(b: NDArray[Int]): Unit = scala.compiletime.error(NDArrayBooleanIndexing.InPlaceOnCopy)
    @targetName("maskedIntSubtractNumber")
    inline def -=(b: Int): Unit = scala.compiletime.error(NDArrayBooleanIndexing.InPlaceOnCopy)
    @targetName("maskedIntMultiplyArray")
    inline def *=(b: NDArray[Int]): Unit = scala.compiletime.error(NDArrayBooleanIndexing.InPlaceOnCopy)
    @targetName("maskedIntMultiplyNumber")
    inline def *=(b: Int): Unit = scala.compiletime.error(NDArrayBooleanIndexing.InPlaceOnCopy)
  end extension

end NDArrayIntOps
