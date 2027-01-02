package vecxt

import vecxt.annotations.HotPath

import scala.annotation.targetName

import vecxt.NDArrayElementwise.*
import vecxt.broadcast.*
import vecxt.ndarray.*
import vecxt.ndarrayOps.sameAndContiguousMemoryLayout

/** Elementwise arithmetic and comparisons for `NDArray[Int]`.
  *
  * These rules hold for every operation here:
  *
  *   - Two arrays must have the same shape. Shapes are not broadcast for you: call `broadcastTo` or `broadcastPair`
  *     first. The one exception is a 0-d array, which acts as a number.
  *   - Arithmetic is that of `Int`: it wraps around on overflow without an error, and division drops the remainder.
  *   - Every operation works on any layout, including slices, transposes, reversed and broadcast views. The exceptions
  *     are `+=`, `-=` and `*=`, which need a contiguous array on the left.
  *   - An operation that returns an array allocates it, dense and column-major, so the result never shares its elements
  *     with an operand.
  *   - There is no conversion to `Double`: `a / 2.0` does not compile, and there is no `**`.
  *
  * In the examples an array is written as nested rows, so `[[1, 2], [3, 4]]` has the first row `1, 2`.
  *
  * {{{
  * val a = NDArray(Array(1, 4, 2, 5, 3, 6), Array(2, 3))
  * a // => [[1, 2, 3], [4, 5, 6]]
  *
  * val perRow = NDArray(Array(10, 20), Array(2, 1))
  * a + perRow.broadcastTo(a.shape) // => [[11, 12, 13], [24, 25, 26]]
  * a + NDArray.scalar(1) // => [[2, 3, 4], [5, 6, 7]]
  * }}}
  */
object NDArrayIntOps:

  // ── Loops for views ─────────────────────────────────────────────────────
  //
  // One method for each operation, so that each has loops of its own (see `NDArrayElementwise`).

  @HotPath
  private def addViews(a: NDArray[Int], b: NDArray[Int]): NDArray[Int] =
    zip(a, b)(ElementwiseRuns.add(_, _, _, _, _, _, _, _, _))
  @HotPath
  private def subtractViews(a: NDArray[Int], b: NDArray[Int]): NDArray[Int] =
    zip(a, b)(ElementwiseRuns.subtract(_, _, _, _, _, _, _, _, _))
  @HotPath
  private def multiplyViews(a: NDArray[Int], b: NDArray[Int]): NDArray[Int] =
    zip(a, b)(ElementwiseRuns.multiply(_, _, _, _, _, _, _, _, _))
  @HotPath
  private def divideViews(a: NDArray[Int], b: NDArray[Int]): NDArray[Int] =
    zip(a, b)(ElementwiseRuns.divide(_, _, _, _, _, _, _, _, _))
  @HotPath
  private def remainderViews(a: NDArray[Int], b: NDArray[Int]): NDArray[Int] =
    zip(a, b)(ElementwiseRuns.remainder(_, _, _, _, _, _, _, _, _))

  @HotPath
  private def greaterViews(a: NDArray[Int], b: NDArray[Int]): NDArray[Boolean] =
    zip(a, b)(ElementwiseRuns.greater(_, _, _, _, _, _, _, _, _))
  @HotPath
  private def greaterOrEqualViews(a: NDArray[Int], b: NDArray[Int]): NDArray[Boolean] =
    zip(a, b)(ElementwiseRuns.greaterOrEqual(_, _, _, _, _, _, _, _, _))
  @HotPath
  private def equalViews(a: NDArray[Int], b: NDArray[Int]): NDArray[Boolean] =
    zip(a, b)(ElementwiseRuns.equal(_, _, _, _, _, _, _, _, _))
  @HotPath
  private def notEqualViews(a: NDArray[Int], b: NDArray[Int]): NDArray[Boolean] =
    zip(a, b)(ElementwiseRuns.notEqual(_, _, _, _, _, _, _, _, _))

  // A view and a number.

  @HotPath
  private def addNumber(a: NDArray[Int], s: Int): NDArray[Int] =
    zipNumber(a, Array(s))(ElementwiseRuns.add(_, _, _, _, _, _, _, _, _))
  @HotPath
  private def subtractNumber(a: NDArray[Int], s: Int): NDArray[Int] =
    zipNumber(a, Array(s))(ElementwiseRuns.subtract(_, _, _, _, _, _, _, _, _))
  @HotPath
  private def multiplyNumber(a: NDArray[Int], s: Int): NDArray[Int] =
    zipNumber(a, Array(s))(ElementwiseRuns.multiply(_, _, _, _, _, _, _, _, _))
  @HotPath
  private def divideNumber(a: NDArray[Int], s: Int): NDArray[Int] =
    zipNumber(a, Array(s))(ElementwiseRuns.divide(_, _, _, _, _, _, _, _, _))
  @HotPath
  private def remainderNumber(a: NDArray[Int], s: Int): NDArray[Int] =
    zipNumber(a, Array(s))(ElementwiseRuns.remainder(_, _, _, _, _, _, _, _, _))
  @HotPath
  private def subtractFromNumber(s: Int, a: NDArray[Int]): NDArray[Int] = zipNumber(a, Array(s))(
    (x, px, sx, y, py, sy, out, po, len) => ElementwiseRuns.subtract(y, py, sy, x, px, sx, out, po, len)
  )
  @HotPath
  private def divideFromNumber(s: Int, a: NDArray[Int]): NDArray[Int] = zipNumber(a, Array(s))(
    (x, px, sx, y, py, sy, out, po, len) => ElementwiseRuns.divide(y, py, sy, x, px, sx, out, po, len)
  )

  @HotPath
  private def remainderFromNumber(s: Int, a: NDArray[Int]): NDArray[Int] = zipNumber(a, Array(s))(
    (x, px, sx, y, py, sy, out, po, len) => ElementwiseRuns.remainder(y, py, sy, x, px, sx, out, po, len)
  )

  @HotPath
  private def greaterNumber(a: NDArray[Int], s: Int): NDArray[Boolean] =
    zipNumber(a, Array(s))(ElementwiseRuns.greater(_, _, _, _, _, _, _, _, _))
  @HotPath
  private def greaterOrEqualNumber(a: NDArray[Int], s: Int): NDArray[Boolean] =
    zipNumber(a, Array(s))(ElementwiseRuns.greaterOrEqual(_, _, _, _, _, _, _, _, _))
  @HotPath
  private def equalNumber(a: NDArray[Int], s: Int): NDArray[Boolean] =
    zipNumber(a, Array(s))(ElementwiseRuns.equal(_, _, _, _, _, _, _, _, _))
  @HotPath
  private def notEqualNumber(a: NDArray[Int], s: Int): NDArray[Boolean] =
    zipNumber(a, Array(s))(ElementwiseRuns.notEqual(_, _, _, _, _, _, _, _, _))
  @HotPath
  private def lessNumber(a: NDArray[Int], s: Int): NDArray[Boolean] = zipNumber(a, Array(s))(
    (x, px, sx, y, py, sy, out, po, len) => ElementwiseRuns.greater(y, py, sy, x, px, sx, out, po, len)
  )
  @HotPath
  private def lessOrEqualNumber(a: NDArray[Int], s: Int): NDArray[Boolean] = zipNumber(a, Array(s))(
    (x, px, sx, y, py, sy, out, po, len) => ElementwiseRuns.greaterOrEqual(y, py, sy, x, px, sx, out, po, len)
  )

  @HotPath
  private def addInPlace(a: NDArray[Int], b: NDArray[Int]): Unit =
    zipInPlace(a, b)(ElementwiseRuns.add(_, _, _, _, _, _, _, _, _))
  @HotPath
  private def subtractInPlace(a: NDArray[Int], b: NDArray[Int]): Unit =
    zipInPlace(a, b)(ElementwiseRuns.subtract(_, _, _, _, _, _, _, _, _))
  @HotPath
  private def multiplyInPlace(a: NDArray[Int], b: NDArray[Int]): Unit =
    zipInPlace(a, b)(ElementwiseRuns.multiply(_, _, _, _, _, _, _, _, _))

  @HotPath
  private def negateView(a: NDArray[Int]): NDArray[Int] = map(a)(x => -x)
  @HotPath
  private def absView(a: NDArray[Int]): NDArray[Int] = map(a)(x => if x < 0 then -x else x)

  // ── Flat-array loop helpers (col-major fast path) ────────────────────────

  /** `f` of each pair of elements, in a new array. `bData` must be at least as long as `aData`. */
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

  /** `f` of each element, in a new array. */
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

  /** `f` of each pair of elements. `bData` must be at least as long as `aData`. */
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

  /** `f` of each element and `s`. */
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

    /** Adds two arrays of the same shape, element by element. If either is 0-d, its value is added to every element of
      * the other. A sum that overflows wraps around.
      *
      * {{{
      * val a = NDArray(Array(1, 4, 2, 5, 3, 6), Array(2, 3))
      * val b = NDArray(Array(10, 20, 30, 40, 50, 60), Array(3, 2))
      * a + b.T // => [[11, 22, 33], [44, 55, 66]]
      * a + b // throws ShapeMismatchException
      * }}}
      *
      * @throws vecxt.broadcast.ShapeMismatchException
      *   if the shapes differ and neither array is 0-d
      */
    @HotPath
    @targetName("ndIntAdd")
    def +(b: NDArray[Int]): NDArray[Int] =
      if a.ndim == 0 then b + a.data(a.offset)
      else if b.ndim == 0 then a + b.data(b.offset)
      else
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
      end if
    end +

    /** Subtracts `b` from this array, element by element. Either may be 0-d, which acts as a number.
      *
      * {{{
      * val a = NDArray(Array(1, 4, 2, 5, 3, 6), Array(2, 3))
      * a.slice(1, 1, 3) - a.slice(1, 0, 2) // => [[1, 1], [1, 1]]
      * NDArray.scalar(10) - a // => [[9, 8, 7], [6, 5, 4]]
      * }}}
      *
      * @throws vecxt.broadcast.ShapeMismatchException
      *   if the shapes differ and neither array is 0-d
      */
    @HotPath
    @targetName("ndIntSub")
    def -(b: NDArray[Int]): NDArray[Int] =
      if a.ndim == 0 then a.data(a.offset) - b
      else if b.ndim == 0 then a - b.data(b.offset)
      else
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
      end if
    end -

    /** Multiplies two arrays of the same shape, element by element. This is not matrix multiplication. Either array may
      * be 0-d, which acts as a number. A product that overflows wraps around.
      *
      * {{{
      * val a = NDArray(Array(1, 4, 2, 5, 3, 6), Array(2, 3))
      * a * a // => [[1, 4, 9], [16, 25, 36]]
      * }}}
      *
      * @throws vecxt.broadcast.ShapeMismatchException
      *   if the shapes differ and neither array is 0-d
      */
    @HotPath
    @targetName("ndIntMul")
    def *(b: NDArray[Int]): NDArray[Int] =
      if a.ndim == 0 then b * a.data(a.offset)
      else if b.ndim == 0 then a * b.data(b.offset)
      else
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
      end if
    end *

    /** Divides this array by `b`, element by element, rounding towards zero. Either may be 0-d, which acts as a number.
      *
      * {{{
      * NDArray(Array(7, -7, 9), Array(3)) / NDArray(Array(2, 2, 3), Array(3)) // => [3, -3, 3]
      * NDArray(Array(7, -7, 9), Array(3)) / NDArray(Array(2, 0, 3), Array(3)) // throws ArithmeticException
      * }}}
      *
      * @throws vecxt.broadcast.ShapeMismatchException
      *   if the shapes differ and neither array is 0-d
      * @throws java.lang.ArithmeticException
      *   if any element of `b` is zero
      */
    @HotPath
    @targetName("ndIntDiv")
    def /(b: NDArray[Int]): NDArray[Int] =
      if a.ndim == 0 then a.data(a.offset) / b
      else if b.ndim == 0 then a / b.data(b.offset)
      else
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
      end if
    end /

    /** The remainder of dividing this array by `b`, element by element. It has the sign of the element of this array,
      * not of `b`, which differs from `%` in NumPy. Either array may be 0-d, which acts as a number.
      *
      * {{{
      * NDArray(Array(7, -7, 9), Array(3)) % NDArray(Array(3, 3, -5), Array(3)) // => [1, -1, 4]
      * NDArray.scalar(7) % NDArray(Array(2, 4, -5), Array(3)) // => [1, 3, 2]
      * }}}
      *
      * @throws vecxt.broadcast.ShapeMismatchException
      *   if the shapes differ and neither array is 0-d
      * @throws java.lang.ArithmeticException
      *   if any element of `b` is zero
      */
    @HotPath
    @targetName("ndIntMod")
    def %(b: NDArray[Int]): NDArray[Int] =
      if a.ndim == 0 then remainderFromNumber(a.data(a.offset), b)
      else if b.ndim == 0 then a % b.data(b.offset)
      else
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
      end if
    end %

    // ── Scalar binary ops ──────────────────────────────────────────────────

    /** Adds `s` to every element.
      *
      * {{{
      * NDArray(Array(1, 2, 3), Array(3)) + 10 // => [11, 12, 13]
      * NDArray(Array(Int.MaxValue), Array(1)) + 1 // => [-2147483648]
      * }}}
      */
    @HotPath
    def +(s: Int): NDArray[Int] =
      if a.isColMajor then mkNDArray(flatUnaryOp(a.data, _ + s), a.shape.clone(), colMajorStrides(a.shape), 0)
      else addNumber(a, s)

    /** Subtracts `s` from every element.
      *
      * {{{
      * NDArray(Array(1, 2, 3), Array(3)) - 10 // => [-9, -8, -7]
      * }}}
      */
    @HotPath
    def -(s: Int): NDArray[Int] =
      if a.isColMajor then mkNDArray(flatUnaryOp(a.data, _ - s), a.shape.clone(), colMajorStrides(a.shape), 0)
      else subtractNumber(a, s)

    /** Multiplies every element by `s`.
      *
      * {{{
      * NDArray(Array(1, 2, 3), Array(3)) * 10 // => [10, 20, 30]
      * }}}
      */
    @HotPath
    def *(s: Int): NDArray[Int] =
      if a.isColMajor then mkNDArray(flatUnaryOp(a.data, _ * s), a.shape.clone(), colMajorStrides(a.shape), 0)
      else multiplyNumber(a, s)

    /** Divides every element by `s`, rounding towards zero.
      *
      * {{{
      * NDArray(Array(7, -7, 9), Array(3)) / 2 // => [3, -3, 4]
      * }}}
      *
      * @throws java.lang.ArithmeticException
      *   if `s` is zero
      */
    @HotPath
    def /(s: Int): NDArray[Int] =
      if a.isColMajor then mkNDArray(flatUnaryOp(a.data, _ / s), a.shape.clone(), colMajorStrides(a.shape), 0)
      else divideNumber(a, s)

    /** The remainder of dividing every element by `s`. It has the sign of the element, so a negative element gives a
      * negative remainder.
      *
      * {{{
      * NDArray(Array(7, -7, 9), Array(3)) % 3 // => [1, -1, 0]
      * }}}
      *
      * @throws java.lang.ArithmeticException
      *   if `s` is zero
      */
    @HotPath
    def %(s: Int): NDArray[Int] =
      if a.isColMajor then mkNDArray(flatUnaryOp(a.data, _ % s), a.shape.clone(), colMajorStrides(a.shape), 0)
      else remainderNumber(a, s)

    // ── Unary ops ──────────────────────────────────────────────────────────

    /** Negates every element. An `NDArray[Int]` has no unary minus, so `-a` does not compile.
      *
      * `Int.MinValue` has no positive counterpart and stays as it is.
      *
      * {{{
      * NDArray(Array(1, -2), Array(2)).neg // => [-1, 2]
      * }}}
      */
    @HotPath
    @targetName("ndIntNeg")
    def neg: NDArray[Int] =
      if a.isColMajor then mkNDArray(flatUnaryOp(a.data, x => -x), a.shape.clone(), colMajorStrides(a.shape), 0)
      else negateView(a)

    /** The absolute value of every element, except that `Int.MinValue` has no positive counterpart and stays negative.
      *
      * {{{
      * NDArray(Array(3, -3), Array(2)).abs // => [3, 3]
      * NDArray(Array(Int.MinValue), Array(1)).abs // => [-2147483648]
      * }}}
      */
    @HotPath
    @targetName("ndIntAbs")
    def abs: NDArray[Int] =
      if a.isColMajor then
        mkNDArray(flatUnaryOp(a.data, x => if x < 0 then -x else x), a.shape.clone(), colMajorStrides(a.shape), 0)
      else absView(a)

    // ── In-place binary ops ────────────────────────────────────────────────

    /** Adds `b` to this array in place, element by element. If `b` is 0-d, its value is added to every element.
      *
      * This writes to `data`, so every array that shares it changes too. `b` may be a view of this same array. This
      * array must be contiguous: dense and covering all of `data`, in column-major or row-major order. To change a
      * view, write to its elements or work on the whole array.
      *
      * {{{
      * val a = NDArray(Array(1, 2, 3, 4), Array(2, 2))
      * val t = a.T
      * a += t
      * a // => [[2, 5], [5, 8]]
      * a.slice(1, 0, 1) += 1 // throws InvalidNDArray
      * }}}
      *
      * With a mask, `a(mask) += b` changes the selected elements of `a`. There `b` is a number, or has one element for
      * each selected one.
      *
      * {{{
      * val a = NDArray(Array(1, 2, 3), Array(3))
      * a(a > 1) += 10
      * a // => [1, 12, 13]
      * a(a > 1) += NDArray(Array(1, 2), Array(2))
      * a // => [1, 13, 15]
      * }}}
      *
      * @throws vecxt.InvalidNDArray
      *   if this array is not contiguous, as most slices are not
      * @throws vecxt.broadcast.ShapeMismatchException
      *   if the shapes differ and `b` is not 0-d
      */
    @HotPath
    @targetName("ndIntAddAssign")
    def +=(b: NDArray[Int]): Unit =
      if b.ndim == 0 then a += b.data(b.offset)
      else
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
      end if
    end +=

    /** Subtracts `b` from this array in place, element by element. A 0-d `b` acts as a number. The rules for memory are
      * those of `+=`.
      *
      * {{{
      * val a = NDArray(Array(1, 2, 3), Array(3))
      * a -= NDArray(Array(10, 20, 30), Array(3))
      * a // => [-9, -18, -27]
      * }}}
      *
      * @throws vecxt.InvalidNDArray
      *   if this array is not contiguous, as most slices are not
      * @throws vecxt.broadcast.ShapeMismatchException
      *   if the shapes differ and `b` is not 0-d
      */
    @HotPath
    @targetName("ndIntSubAssign")
    def -=(b: NDArray[Int]): Unit =
      if b.ndim == 0 then a -= b.data(b.offset)
      else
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
      end if
    end -=

    /** Multiplies this array by `b` in place, element by element. A 0-d `b` acts as a number. The rules for memory are
      * those of `+=`.
      *
      * {{{
      * val a = NDArray(Array(1, 2, 3), Array(3))
      * a *= NDArray(Array(10, 20, 30), Array(3))
      * a // => [10, 40, 90]
      * }}}
      *
      * @throws vecxt.InvalidNDArray
      *   if this array is not contiguous, as most slices are not
      * @throws vecxt.broadcast.ShapeMismatchException
      *   if the shapes differ and `b` is not 0-d
      */
    @HotPath
    @targetName("ndIntMulAssign")
    def *=(b: NDArray[Int]): Unit =
      if b.ndim == 0 then a *= b.data(b.offset)
      else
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
      end if
    end *=

    // ── In-place scalar ops ────────────────────────────────────────────────

    /** Adds `s` to every element in place. Every array that shares `data` changes too.
      *
      * {{{
      * val a = NDArray(Array(1, 2, 3), Array(3))
      * a += 10
      * a // => [11, 12, 13]
      * }}}
      *
      * @throws vecxt.InvalidNDArray
      *   if this array is not contiguous, as most slices are not
      */
    @HotPath
    def +=(s: Int): Unit =
      if !a.isContiguous then throw InvalidNDArray("In-place ops require a contiguous NDArray")
      end if
      var i = 0
      while i < a.data.length do
        a.data(i) += s
        i += 1
      end while
    end +=

    /** Subtracts `s` from every element in place. Every array that shares `data` changes too.
      *
      * {{{
      * val a = NDArray(Array(1, 2, 3), Array(3))
      * a -= 10
      * a // => [-9, -8, -7]
      * }}}
      *
      * @throws vecxt.InvalidNDArray
      *   if this array is not contiguous, as most slices are not
      */
    @HotPath
    def -=(s: Int): Unit =
      if !a.isContiguous then throw InvalidNDArray("In-place ops require a contiguous NDArray")
      end if
      var i = 0
      while i < a.data.length do
        a.data(i) -= s
        i += 1
      end while
    end -=

    /** Multiplies every element by `s` in place. Every array that shares `data` changes too.
      *
      * {{{
      * val a = NDArray(Array(1, 2, 3), Array(3))
      * a *= 10
      * a // => [10, 20, 30]
      * }}}
      *
      * @throws vecxt.InvalidNDArray
      *   if this array is not contiguous, as most slices are not
      */
    @HotPath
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

    /** A mask that is true where an element is greater than the element of `b` in the same place. Either array may be
      * 0-d, which acts as a number.
      *
      * {{{
      * val a = NDArray(Array(1, 2, 3), Array(3))
      * a > NDArray(Array(2, 2, 2), Array(3)) // => [false, false, true]
      * }}}
      *
      * @throws vecxt.broadcast.ShapeMismatchException
      *   if the shapes differ and neither array is 0-d
      */
    @HotPath
    @targetName("ndIntGt")
    def >(b: NDArray[Int]): NDArray[Boolean] =
      if a.ndim == 0 then b < a.data(a.offset)
      else if b.ndim == 0 then a > b.data(b.offset)
      else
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
      end if
    end >

    /** A mask that is true where an element is less than the element of `b` in the same place. Either array may be 0-d,
      * which acts as a number.
      *
      * {{{
      * val a = NDArray(Array(1, 2, 3), Array(3))
      * a < NDArray(Array(2, 2, 2), Array(3)) // => [true, false, false]
      * }}}
      *
      * @throws vecxt.broadcast.ShapeMismatchException
      *   if the shapes differ and neither array is 0-d
      */
    @HotPath
    @targetName("ndIntLt")
    def <(b: NDArray[Int]): NDArray[Boolean] =
      if a.ndim == 0 then b > a.data(a.offset)
      else if b.ndim == 0 then a < b.data(b.offset)
      else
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
      end if
    end <

    /** A mask that is true where an element is greater than or equal to the element of `b` in the same place. Either
      * array may be 0-d, which acts as a number.
      *
      * {{{
      * val a = NDArray(Array(1, 2, 3), Array(3))
      * a >= NDArray(Array(2, 2, 2), Array(3)) // => [false, true, true]
      * }}}
      *
      * @throws vecxt.broadcast.ShapeMismatchException
      *   if the shapes differ and neither array is 0-d
      */
    @HotPath
    @targetName("ndIntGe")
    def >=(b: NDArray[Int]): NDArray[Boolean] =
      if a.ndim == 0 then b <= a.data(a.offset)
      else if b.ndim == 0 then a >= b.data(b.offset)
      else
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
      end if
    end >=

    /** A mask that is true where an element is less than or equal to the element of `b` in the same place. Either array
      * may be 0-d, which acts as a number.
      *
      * {{{
      * val a = NDArray(Array(1, 2, 3), Array(3))
      * a <= NDArray(Array(2, 2, 2), Array(3)) // => [true, true, false]
      * }}}
      *
      * @throws vecxt.broadcast.ShapeMismatchException
      *   if the shapes differ and neither array is 0-d
      */
    @HotPath
    @targetName("ndIntLe")
    def <=(b: NDArray[Int]): NDArray[Boolean] =
      if a.ndim == 0 then b >= a.data(a.offset)
      else if b.ndim == 0 then a <= b.data(b.offset)
      else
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
      end if
    end <=

    /** A mask that is true where an element is equal to the element of `b` in the same place. Either array may be 0-d,
      * which acts as a number.
      *
      * Use this and not `==`, which for two arrays only asks whether they are the same object.
      *
      * {{{
      * val a = NDArray(Array(1, 2, 3), Array(3))
      * a =:= NDArray(Array(2, 2, 2), Array(3)) // => [false, true, false]
      * a == NDArray(Array(1, 2, 3), Array(3)) // => false
      * }}}
      *
      * @throws vecxt.broadcast.ShapeMismatchException
      *   if the shapes differ and neither array is 0-d
      */
    @HotPath
    @targetName("ndIntEq")
    def =:=(b: NDArray[Int]): NDArray[Boolean] =
      if a.ndim == 0 then b =:= a.data(a.offset)
      else if b.ndim == 0 then a =:= b.data(b.offset)
      else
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
      end if
    end =:=

    /** A mask that is true where an element is not equal to the element of `b` in the same place. Either array may be
      * 0-d, which acts as a number.
      *
      * The name ends in `=`, so Scala gives it the lowest precedence, that of an assignment. Put it in parentheses when
      * combining masks: `(a !:= b) && mask`.
      *
      * {{{
      * val a = NDArray(Array(1, 2, 3), Array(3))
      * a !:= NDArray(Array(2, 2, 2), Array(3)) // => [true, false, true]
      * }}}
      *
      * @throws vecxt.broadcast.ShapeMismatchException
      *   if the shapes differ and neither array is 0-d
      */
    @HotPath
    @targetName("ndIntNe")
    def !:=(b: NDArray[Int]): NDArray[Boolean] =
      if a.ndim == 0 then b !:= a.data(a.offset)
      else if b.ndim == 0 then a !:= b.data(b.offset)
      else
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
      end if
    end !:=

    // ── Comparison ops (array vs scalar) ──────────────────────────────────

    /** A mask that is true where an element is greater than `s`.
      *
      * {{{
      * val a = NDArray(Array(1, 2, 3), Array(3))
      * a > 1 // => [false, true, true]
      * a > 1 && a < 3 // => [false, true, false]
      * }}}
      */
    @HotPath
    def >(s: Int): NDArray[Boolean] =
      if a.isColMajor then mkNDArray(flatScalarCompare(a.data, s, _ > _), a.shape.clone(), colMajorStrides(a.shape), 0)
      else greaterNumber(a, s)

    /** A mask that is true where an element is less than `s`.
      *
      * {{{
      * val a = NDArray(Array(1, 2, 3), Array(3))
      * a < 1 // => [false, false, false]
      * }}}
      */
    @HotPath
    def <(s: Int): NDArray[Boolean] =
      if a.isColMajor then mkNDArray(flatScalarCompare(a.data, s, _ < _), a.shape.clone(), colMajorStrides(a.shape), 0)
      else lessNumber(a, s)

    /** A mask that is true where an element is greater than or equal to `s`.
      *
      * {{{
      * val a = NDArray(Array(1, 2, 3), Array(3))
      * a >= 1 // => [true, true, true]
      * }}}
      */
    @HotPath
    def >=(s: Int): NDArray[Boolean] =
      if a.isColMajor then mkNDArray(flatScalarCompare(a.data, s, _ >= _), a.shape.clone(), colMajorStrides(a.shape), 0)
      else greaterOrEqualNumber(a, s)

    /** A mask that is true where an element is less than or equal to `s`.
      *
      * {{{
      * val a = NDArray(Array(1, 2, 3), Array(3))
      * a <= 1 // => [true, false, false]
      * }}}
      */
    @HotPath
    def <=(s: Int): NDArray[Boolean] =
      if a.isColMajor then mkNDArray(flatScalarCompare(a.data, s, _ <= _), a.shape.clone(), colMajorStrides(a.shape), 0)
      else lessOrEqualNumber(a, s)

    /** A mask that is true where an element is equal to `s`.
      *
      * {{{
      * val a = NDArray(Array(1, 2, 3), Array(3))
      * a =:= 1 // => [true, false, false]
      * (a % 2) =:= 0 // => [false, true, false]
      * }}}
      */
    @HotPath
    def =:=(s: Int): NDArray[Boolean] =
      if a.isColMajor then mkNDArray(flatScalarCompare(a.data, s, _ == _), a.shape.clone(), colMajorStrides(a.shape), 0)
      else equalNumber(a, s)

    /** A mask that is true where an element is not equal to `s`. Needs parentheses next to another operator.
      *
      * {{{
      * val a = NDArray(Array(1, 2, 3), Array(3))
      * a !:= 1 // => [false, true, true]
      * (a !:= 1) && (a < 3) // => [false, true, false]
      * }}}
      */
    @HotPath
    def !:=(s: Int): NDArray[Boolean] =
      if a.isColMajor then mkNDArray(flatScalarCompare(a.data, s, _ != _), a.shape.clone(), colMajorStrides(a.shape), 0)
      else notEqualNumber(a, s)

  end extension

  // ── Left-scalar ops (`scalar op ndarray`) ─────────────────────────────────

  extension (s: Int)

    /** Adds this number to every element of `a`. The same as `a + s`.
      *
      * {{{
      * 10 + NDArray(Array(1, 2), Array(2)) // => [11, 12]
      * }}}
      */
    @targetName("intPlusNDArray")
    def +(a: NDArray[Int]): NDArray[Int] = a + s

    /** Subtracts every element of `a` from this number.
      *
      * {{{
      * 10 - NDArray(Array(1, 2), Array(2)) // => [9, 8]
      * }}}
      */
    @HotPath
    @targetName("intMinusNDArray")
    def -(a: NDArray[Int]): NDArray[Int] =
      if a.isColMajor then mkNDArray(flatUnaryOp(a.data, x => s - x), a.shape.clone(), colMajorStrides(a.shape), 0)
      else subtractFromNumber(s, a)

    /** Multiplies every element of `a` by this number. The same as `a * s`.
      *
      * {{{
      * 10 * NDArray(Array(1, 2), Array(2)) // => [10, 20]
      * }}}
      */
    @targetName("intTimesNDArray")
    def *(a: NDArray[Int]): NDArray[Int] = a * s

    /** Divides this number by every element of `a`, rounding towards zero.
      *
      * {{{
      * 10 / NDArray(Array(3, -4), Array(2)) // => [3, -2]
      * }}}
      *
      * @throws java.lang.ArithmeticException
      *   if any element of `a` is zero
      */
    @HotPath
    @targetName("intDivNDArray")
    def /(a: NDArray[Int]): NDArray[Int] =
      if a.isColMajor then mkNDArray(flatUnaryOp(a.data, x => s / x), a.shape.clone(), colMajorStrides(a.shape), 0)
      else divideFromNumber(s, a)

  end extension

  // ── In-place ops on a selection ───────────────────────────────────────────
  //
  // Never called. They are exactly as specific as the in-place operators of `NDArray[Int]`, so `a(mask) += x` is
  // ambiguous, and the compiler rewrites it to `a(mask) = a(mask) + x` (see `SelectedNDArray`). Without them it would change a
  // copy and leave `a` alone, silently. Every in-place operator needs one.

  extension (a: SelectedNDArray[Int])
    @targetName("maskedIntAddArray")
    inline def +=(b: NDArray[Int]): Unit = scala.compiletime.error(SelectionCopy.InPlace)
    @targetName("maskedIntAddNumber")
    inline def +=(b: Int): Unit = scala.compiletime.error(SelectionCopy.InPlace)
    @targetName("maskedIntSubtractArray")
    inline def -=(b: NDArray[Int]): Unit = scala.compiletime.error(SelectionCopy.InPlace)
    @targetName("maskedIntSubtractNumber")
    inline def -=(b: Int): Unit = scala.compiletime.error(SelectionCopy.InPlace)
    @targetName("maskedIntMultiplyArray")
    inline def *=(b: NDArray[Int]): Unit = scala.compiletime.error(SelectionCopy.InPlace)
    @targetName("maskedIntMultiplyNumber")
    inline def *=(b: Int): Unit = scala.compiletime.error(SelectionCopy.InPlace)
  end extension

end NDArrayIntOps
