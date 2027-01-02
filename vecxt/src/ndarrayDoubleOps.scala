package vecxt

import vecxt.annotations.HotPath

import scala.annotation.targetName

import vecxt.NDArrayElementwise.*
import vecxt.broadcast.*
import vecxt.ndarray.*
import vecxt.ndarrayOps.deepCopy
import vecxt.ndarrayOps.sameAndContiguousMemoryLayout

/** Elementwise arithmetic, comparisons and the most used maths functions for `NDArray[Double]`. The other functions,
  * such as `tan`, `log10` and `clamp`, and versions that work in place, such as `exp!`, are in [[NDArrayDoubleMath]].
  *
  * These rules hold for every operation here:
  *
  *   - Two arrays must have the same shape. Shapes are not broadcast for you: call `broadcastTo` or `broadcastPair`
  *     first. The one exception is a 0-d array, which acts as a number.
  *   - Every operation works on any layout, including slices, transposes, reversed and broadcast views. The exceptions
  *     are `+=`, `-=`, `*=` and `/=`, which need a contiguous array on the left.
  *   - An operation that returns an array allocates it, so the result never shares its elements with an operand. The
  *     result is row-major if every operand is a dense row-major array, such as the transpose of a whole matrix, and
  *     column-major otherwise. Read it by index, not through `data`, unless you know which.
  *   - A number must be on the right, or a `Double` on the left: `a * 2` and `2.0 * a` compile, but `2 * a` does not.
  *
  * In the examples an array is written as nested rows, so `[[1, 2], [3, 4]]` has the first row `1, 2`.
  *
  * {{{
  * val a = NDArray(Array(1.0, 4.0, 2.0, 5.0, 3.0, 6.0), Array(2, 3))
  * a // => [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
  *
  * val perRow = NDArray(Array(10.0, 20.0), Array(2, 1))
  * a + perRow.broadcastTo(a.shape) // => [[11.0, 12.0, 13.0], [24.0, 25.0, 26.0]]
  *
  * (a.T * 2.0).shape // => [3, 2]
  * }}}
  */
object NDArrayDoubleOps:

  // ── Loops for views ─────────────────────────────────────────────────────
  //
  // One method for each operation, so that each has loops of its own (see `NDArrayElementwise`).

  @HotPath
  private def addViews(a: NDArray[Double], b: NDArray[Double]): NDArray[Double] =
    zip(a, b)(ElementwiseRuns.add(_, _, _, _, _, _, _, _, _))
  @HotPath
  private def subtractViews(a: NDArray[Double], b: NDArray[Double]): NDArray[Double] =
    zip(a, b)(ElementwiseRuns.subtract(_, _, _, _, _, _, _, _, _))
  @HotPath
  private def multiplyViews(a: NDArray[Double], b: NDArray[Double]): NDArray[Double] =
    zip(a, b)(ElementwiseRuns.multiply(_, _, _, _, _, _, _, _, _))
  @HotPath
  private def divideViews(a: NDArray[Double], b: NDArray[Double]): NDArray[Double] =
    zip(a, b)(ElementwiseRuns.divide(_, _, _, _, _, _, _, _, _))

  @HotPath
  private def greaterViews(a: NDArray[Double], b: NDArray[Double]): NDArray[Boolean] =
    zip(a, b)(ElementwiseRuns.greater(_, _, _, _, _, _, _, _, _))
  @HotPath
  private def greaterOrEqualViews(a: NDArray[Double], b: NDArray[Double]): NDArray[Boolean] =
    zip(a, b)(ElementwiseRuns.greaterOrEqual(_, _, _, _, _, _, _, _, _))
  @HotPath
  private def equalViews(a: NDArray[Double], b: NDArray[Double]): NDArray[Boolean] =
    zip(a, b)(ElementwiseRuns.equal(_, _, _, _, _, _, _, _, _))
  @HotPath
  private def notEqualViews(a: NDArray[Double], b: NDArray[Double]): NDArray[Boolean] =
    zip(a, b)(ElementwiseRuns.notEqual(_, _, _, _, _, _, _, _, _))

  // A view and a number.

  @HotPath
  private def addNumber(a: NDArray[Double], s: Double): NDArray[Double] =
    zipNumber(a, Array(s))(ElementwiseRuns.add(_, _, _, _, _, _, _, _, _))
  @HotPath
  private def subtractNumber(a: NDArray[Double], s: Double): NDArray[Double] =
    zipNumber(a, Array(s))(ElementwiseRuns.subtract(_, _, _, _, _, _, _, _, _))
  @HotPath
  private def multiplyNumber(a: NDArray[Double], s: Double): NDArray[Double] =
    zipNumber(a, Array(s))(ElementwiseRuns.multiply(_, _, _, _, _, _, _, _, _))
  @HotPath
  private def divideNumber(a: NDArray[Double], s: Double): NDArray[Double] =
    zipNumber(a, Array(s))(ElementwiseRuns.divide(_, _, _, _, _, _, _, _, _))
  @HotPath
  private def subtractFromNumber(s: Double, a: NDArray[Double]): NDArray[Double] = zipNumber(a, Array(s))(
    (x, px, sx, y, py, sy, out, po, len) => ElementwiseRuns.subtract(y, py, sy, x, px, sx, out, po, len)
  )
  @HotPath
  private def divideFromNumber(s: Double, a: NDArray[Double]): NDArray[Double] = zipNumber(a, Array(s))(
    (x, px, sx, y, py, sy, out, po, len) => ElementwiseRuns.divide(y, py, sy, x, px, sx, out, po, len)
  )

  @HotPath
  private def greaterNumber(a: NDArray[Double], s: Double): NDArray[Boolean] =
    zipNumber(a, Array(s))(ElementwiseRuns.greater(_, _, _, _, _, _, _, _, _))
  @HotPath
  private def greaterOrEqualNumber(a: NDArray[Double], s: Double): NDArray[Boolean] =
    zipNumber(a, Array(s))(ElementwiseRuns.greaterOrEqual(_, _, _, _, _, _, _, _, _))
  @HotPath
  private def equalNumber(a: NDArray[Double], s: Double): NDArray[Boolean] =
    zipNumber(a, Array(s))(ElementwiseRuns.equal(_, _, _, _, _, _, _, _, _))
  @HotPath
  private def notEqualNumber(a: NDArray[Double], s: Double): NDArray[Boolean] =
    zipNumber(a, Array(s))(ElementwiseRuns.notEqual(_, _, _, _, _, _, _, _, _))
  @HotPath
  private def lessNumber(a: NDArray[Double], s: Double): NDArray[Boolean] = zipNumber(a, Array(s))(
    (x, px, sx, y, py, sy, out, po, len) => ElementwiseRuns.greater(y, py, sy, x, px, sx, out, po, len)
  )
  @HotPath
  private def lessOrEqualNumber(a: NDArray[Double], s: Double): NDArray[Boolean] = zipNumber(a, Array(s))(
    (x, px, sx, y, py, sy, out, po, len) => ElementwiseRuns.greaterOrEqual(y, py, sy, x, px, sx, out, po, len)
  )

  @HotPath
  private def addInPlace(a: NDArray[Double], b: NDArray[Double]): Unit =
    zipInPlace(a, b)(ElementwiseRuns.add(_, _, _, _, _, _, _, _, _))
  @HotPath
  private def subtractInPlace(a: NDArray[Double], b: NDArray[Double]): Unit =
    zipInPlace(a, b)(ElementwiseRuns.subtract(_, _, _, _, _, _, _, _, _))
  @HotPath
  private def multiplyInPlace(a: NDArray[Double], b: NDArray[Double]): Unit =
    zipInPlace(a, b)(ElementwiseRuns.multiply(_, _, _, _, _, _, _, _, _))
  @HotPath
  private def divideInPlace(a: NDArray[Double], b: NDArray[Double]): Unit =
    zipInPlace(a, b)(ElementwiseRuns.divide(_, _, _, _, _, _, _, _, _))

  @HotPath
  private def negateView(a: NDArray[Double]): NDArray[Double] = map(a)(x => -x)
  @HotPath
  private def absView(a: NDArray[Double]): NDArray[Double] = map(a)(x => Math.abs(x))
  @HotPath
  private def expView(a: NDArray[Double]): NDArray[Double] = map(a)(x => Math.exp(x))
  @HotPath
  private def logView(a: NDArray[Double]): NDArray[Double] = map(a)(x => Math.log(x))
  @HotPath
  private def sqrtView(a: NDArray[Double]): NDArray[Double] = map(a)(x => Math.sqrt(x))
  @HotPath
  private def tanhView(a: NDArray[Double]): NDArray[Double] = map(a)(x => Math.tanh(x))
  @HotPath
  private def sigmoidView(a: NDArray[Double]): NDArray[Double] = map(a)(x => (1.0 / (1.0 + Math.exp(-x))))

  // ── Flat-array loop helpers ──────────────────────────────────────────────

  /** `f` of each element, in a new array. */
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

  /** The sigmoid of each element, in a new array, using a SIMD `exp` where there is one. */
  @HotPath
  private[vecxt] def sigmoidFlat(data: Array[Double]): Array[Double] =
    if RunReductions.HasSimd then
      // `exp!` is the slow part, and uses SIMD.
      val out = vecxt.doublearrays.unary_-(data)
      vecxt.doublearrays.`exp!`(out)
      var i = 0
      while i < out.length do
        out(i) = 1.0 / (1.0 + out(i))
        i += 1
      end while
      out
    else flatUnaryOp(data, x => 1.0 / (1.0 + Math.exp(-x)))
  end sigmoidFlat

  /** `f` of each pair of elements. `bData` must be at least as long as `aData`. */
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

  /** `f` of each element and `s`. */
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

    /** Adds two arrays of the same shape, element by element. If either is 0-d, its value is added to every element of
      * the other.
      *
      * {{{
      * val a = NDArray(Array(1.0, 4.0, 2.0, 5.0, 3.0, 6.0), Array(2, 3))
      * a + a // => [[2.0, 4.0, 6.0], [8.0, 10.0, 12.0]]
      * a + NDArray.scalar(10.0) // => [[11.0, 12.0, 13.0], [14.0, 15.0, 16.0]]
      * a + a.T // throws ShapeMismatchException
      * }}}
      *
      * @throws vecxt.broadcast.ShapeMismatchException
      *   if the shapes differ and neither array is 0-d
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
        else addViews(a, b)
        end if
      end if
    end +

    /** Subtracts `b` from this array, element by element. Either may be 0-d, which acts as a number.
      *
      * {{{
      * val a = NDArray(Array(1.0, 4.0, 2.0, 5.0, 3.0, 6.0), Array(2, 3))
      * a.slice(1, 1, 3) - a.slice(1, 0, 2) // => [[1.0, 1.0], [1.0, 1.0]]
      * NDArray.scalar(10.0) - a // => [[9.0, 8.0, 7.0], [6.0, 5.0, 4.0]]
      * }}}
      *
      * @throws vecxt.broadcast.ShapeMismatchException
      *   if the shapes differ and neither array is 0-d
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
        else subtractViews(a, b)
        end if
      end if
    end -

    /** Multiplies two arrays of the same shape, element by element (the Hadamard product). This is not matrix
      * multiplication. Either array may be 0-d, which acts as a number.
      *
      * {{{
      * val a = NDArray(Array(1.0, 4.0, 2.0, 5.0, 3.0, 6.0), Array(2, 3))
      * val b = NDArray(Array(1.0, 2.0, 3.0, 4.0, 5.0, 6.0), Array(3, 2))
      * a * b.T // => [[1.0, 4.0, 9.0], [16.0, 25.0, 36.0]]
      * }}}
      *
      * @throws vecxt.broadcast.ShapeMismatchException
      *   if the shapes differ and neither array is 0-d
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
        else multiplyViews(a, b)
        end if
      end if
    end *

    /** Divides this array by `b`, element by element. Either may be 0-d, which acts as a number.
      *
      * Dividing by zero does not throw: it gives an infinity, or NaN for `0 / 0`.
      *
      * {{{
      * val a = NDArray(Array(6.0, -1.0, 0.0), Array(3))
      * a / NDArray(Array(4.0, 0.0, 0.0), Array(3)) // => [1.5, -Infinity, NaN]
      * }}}
      *
      * @throws vecxt.broadcast.ShapeMismatchException
      *   if the shapes differ and neither array is 0-d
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
        else divideViews(a, b)
        end if
      end if
    end /

    // ── Scalar binary ops ──────────────────────────────────────────────────

    /** Adds `s` to every element.
      *
      * {{{
      * NDArray(Array(1.0, 2.0, 3.0), Array(3)) + 0.5 // => [1.5, 2.5, 3.5]
      * }}}
      */
    def +(s: Double): NDArray[Double] =
      if a.isContiguous then mkNDArray(vecxt.doublearrays.+(a.data)(s), a.shape, a.strides, 0)
      else addNumber(a, s)

    /** Subtracts `s` from every element.
      *
      * {{{
      * NDArray(Array(1.0, 2.0, 3.0), Array(3)) - 0.5 // => [0.5, 1.5, 2.5]
      * }}}
      */
    def -(s: Double): NDArray[Double] =
      if a.isContiguous then mkNDArray(vecxt.doublearrays.-(a.data)(s), a.shape, a.strides, 0)
      else subtractNumber(a, s)

    /** Multiplies every element by `s`.
      *
      * {{{
      * NDArray(Array(1.0, 2.0, 3.0), Array(3)) * 0.5 // => [0.5, 1.0, 1.5]
      * }}}
      */
    def *(s: Double): NDArray[Double] =
      if a.isContiguous then mkNDArray(vecxt.doublearrays.*(a.data)(s), a.shape, a.strides, 0)
      else multiplyNumber(a, s)

    /** Divides every element by `s`. Dividing by zero gives an infinity or NaN and does not throw.
      *
      * {{{
      * NDArray(Array(1.0, -2.0, 0.0), Array(3)) / 4.0 // => [0.25, -0.5, 0.0]
      * NDArray(Array(1.0, -2.0, 0.0), Array(3)) / 0.0 // => [Infinity, -Infinity, NaN]
      * }}}
      */
    def /(s: Double): NDArray[Double] =
      if a.isContiguous then mkNDArray(vecxt.doublearrays./(a.data)(s), a.shape, a.strides, 0)
      else divideNumber(a, s)

    /** Raises every element to `power`.
      *
      * `**` has the same precedence as `*` and both group from the left, so `2.0 * a ** 2.0` squares `2.0 * a`. Use
      * parentheses.
      *
      * {{{
      * val a = NDArray(Array(1.0, 2.0, 3.0), Array(3))
      * a ** 2.0 // => [1.0, 4.0, 9.0]
      * 2.0 * (a ** 2.0) // => [2.0, 8.0, 18.0]
      * 2.0 * a ** 2.0 // => [4.0, 16.0, 36.0]
      * }}}
      *
      * Exponents 0, 1, 2 and 3 are much cheaper than others, as they need only multiplication. Special values follow
      * `Math.pow`: anything to the power 0 is 1, even NaN, and a negative number to a fractional power is NaN. The
      * power 0.5 differs from [[sqrt]] at negative infinity, where it gives infinity and not NaN.
      */
    @HotPath
    def **(power: Double): NDArray[Double] =
      if a.isContiguous then mkNDArray(vecxt.doublearrays.**(a.data)(power), a.shape, a.strides, 0)
      else a.deepCopy ** power

    // ── Unary ops ──────────────────────────────────────────────────────────

    /** Negates every element. `-a` is the same.
      *
      * {{{
      * NDArray(Array(1.0, -2.5), Array(2)).neg // => [-1.0, 2.5]
      * }}}
      *
      * The sign of a zero changes too, so 0.0 becomes -0.0.
      */
    def neg: NDArray[Double] =
      if a.isContiguous then mkNDArray(vecxt.doublearrays.unary_-(a.data), a.shape, a.strides, 0)
      else negateView(a)

    /** The absolute value of every element. NaN stays NaN.
      *
      * {{{
      * NDArray(Array(1.5, -2.5), Array(2)).abs // => [1.5, 2.5]
      * }}}
      */
    @HotPath
    def abs: NDArray[Double] =
      if a.isContiguous then mkNDArray(flatUnaryOp(a.data, Math.abs), a.shape, a.strides, 0)
      else absView(a)

    /** `e` to the power of every element.
      *
      * {{{
      * NDArray(Array(0.0, 1000.0, -1000.0), Array(3)).exp // => [1.0, Infinity, 0.0]
      * }}}
      *
      * The result overflows to infinity above about 709.8.
      */
    @HotPath
    def exp: NDArray[Double] =
      if a.isContiguous then mkNDArray(vecxt.doublearrays.exp(a.data), a.shape, a.strides, 0)
      else if worthCopying(a) then a.deepCopy.exp
      else expView(a)

    /** The natural logarithm (base e) of every element. The logarithm of zero is negative infinity, and of a negative
      * number NaN.
      *
      * {{{
      * NDArray(Array(1.0, 0.0, -1.0), Array(3)).log // => [0.0, -Infinity, NaN]
      * }}}
      */
    @HotPath
    def log: NDArray[Double] =
      if a.isContiguous then mkNDArray(vecxt.doublearrays.log(a.data), a.shape, a.strides, 0)
      else if worthCopying(a) then a.deepCopy.log
      else logView(a)

    /** The square root of every element. The root of a negative number is NaN.
      *
      * {{{
      * NDArray(Array(4.0, 2.25, -1.0), Array(3)).sqrt // => [2.0, 1.5, NaN]
      * }}}
      */
    @HotPath
    def sqrt: NDArray[Double] =
      if a.isContiguous then mkNDArray(vecxt.doublearrays.sqrt(a.data), a.shape, a.strides, 0)
      else if worthCopying(a) then a.deepCopy.sqrt
      else sqrtView(a)

    /** The hyperbolic tangent of every element, which lies between -1 and 1.
      *
      * {{{
      * NDArray(Array(0.0, 100.0, -100.0), Array(3)).tanh // => [0.0, 1.0, -1.0]
      * }}}
      */
    // Deliberately scalar: do not switch to `VectorOperators.TANH` without benchmarking on ARM. As of JDK 25,
    // `jdk.incubator.vector.VectorMathLibrary` declines TANH for SLEEF (aarch64, riscv64), so it runs `Math.tanh` lane
    // by lane: about 19.7 ns per element against 11.1 for this loop (M2 Pro, JDK 25.0.5). x86 (SVML) is unmeasured.
    // The JDK team knows, and may enable it later (May 2026):
    // https://github.com/openjdk/jdk/pull/29703#discussion_r3293344664
    // Do not work around it with another formula (e.g. EXPM1). Once the JDK supports it, follow `NDArray[Float].tanh`;
    // `Array[Double].tanh` would also have to be added on JS and Native.
    @HotPath
    def tanh: NDArray[Double] =
      if a.isContiguous then mkNDArray(flatUnaryOp(a.data, Math.tanh), a.shape, a.strides, 0)
      else tanhView(a)

    /** The logistic sigmoid of every element, `1 / (1 + exp(-x))`, which lies between 0 and 1.
      *
      * {{{
      * NDArray(Array(0.0, 1000.0, -1000.0), Array(3)).sigmoid // => [0.5, 1.0, 0.0]
      * }}}
      */
    @HotPath
    def sigmoid: NDArray[Double] =
      if a.isContiguous then mkNDArray(sigmoidFlat(a.data), a.shape, a.strides, 0)
      else if worthCopying(a) then a.deepCopy.sigmoid
      else sigmoidView(a)
      end if
    end sigmoid

    // ── In-place binary ops ────────────────────────────────────────────────

    /** Adds `b` to this array in place, element by element. If `b` is 0-d, its value is added to every element.
      *
      * This writes to `data`, so every array that shares it changes too. `b` may be a view of this same array. This
      * array must be contiguous: dense and covering all of `data`, in column-major or row-major order. To change a
      * view, write to its elements or work on the whole array.
      *
      * {{{
      * val a = NDArray(Array(1.0, 2.0, 3.0, 4.0), Array(2, 2))
      * val t = a.T
      * a += t
      * a // => [[2.0, 5.0], [5.0, 8.0]]
      * a.slice(1, 0, 1) += 1.0 // throws InvalidNDArray
      * }}}
      *
      * With a mask, `a(mask) += b` changes the selected elements of `a`. There `b` is a number, or has one element for
      * each selected one.
      *
      * {{{
      * val a = NDArray(Array(1.0, 2.0, 3.0), Array(3))
      * a(a > 1.0) += 10.0
      * a // => [1.0, 12.0, 13.0]
      * a(a > 1.0) += NDArray(Array(1.0, 2.0), Array(2))
      * a // => [1.0, 13.0, 15.0]
      * }}}
      *
      * @throws vecxt.InvalidNDArray
      *   if this array is not contiguous, as most slices are not
      * @throws vecxt.broadcast.ShapeMismatchException
      *   if the shapes differ and `b` is not 0-d
      */
    def +=(b: NDArray[Double]): Unit =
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
        if sameAndContiguousMemoryLayout(a, b) then vecxt.doublearrays.+=(a.data)(b.data)
        else addInPlace(a, b)
        end if
      end if
    end +=

    /** Subtracts `b` from this array in place, element by element. A 0-d `b` acts as a number. The rules for memory are
      * those of `+=`.
      *
      * {{{
      * val a = NDArray(Array(1.0, 2.0, 3.0), Array(3))
      * a -= NDArray(Array(1.0, 0.5, 1.0), Array(3))
      * a // => [0.0, 1.5, 2.0]
      * }}}
      *
      * @throws vecxt.InvalidNDArray
      *   if this array is not contiguous, as most slices are not
      * @throws vecxt.broadcast.ShapeMismatchException
      *   if the shapes differ and `b` is not 0-d
      */
    def -=(b: NDArray[Double]): Unit =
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
        if sameAndContiguousMemoryLayout(a, b) then vecxt.doublearrays.-=(a.data)(b.data)
        else subtractInPlace(a, b)
        end if
      end if
    end -=

    /** Multiplies this array by `b` in place, element by element. A 0-d `b` acts as a number. The rules for memory are
      * those of `+=`.
      *
      * {{{
      * val a = NDArray(Array(1.0, 2.0, 3.0), Array(3))
      * a *= NDArray(Array(1.0, 0.5, 1.0), Array(3))
      * a // => [1.0, 1.0, 3.0]
      * }}}
      *
      * @throws vecxt.InvalidNDArray
      *   if this array is not contiguous, as most slices are not
      * @throws vecxt.broadcast.ShapeMismatchException
      *   if the shapes differ and `b` is not 0-d
      */
    def *=(b: NDArray[Double]): Unit =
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
        if sameAndContiguousMemoryLayout(a, b) then vecxt.doublearrays.*=(a.data)(b.data)
        else multiplyInPlace(a, b)
        end if
      end if
    end *=

    /** Divides this array by `b` in place, element by element. A 0-d `b` acts as a number. Dividing by zero gives an
      * infinity or NaN. The rules for memory are those of `+=`.
      *
      * {{{
      * val a = NDArray(Array(1.0, 2.0, 3.0), Array(3))
      * a /= NDArray(Array(1.0, 0.5, 1.0), Array(3))
      * a // => [1.0, 4.0, 3.0]
      * }}}
      *
      * @throws vecxt.InvalidNDArray
      *   if this array is not contiguous, as most slices are not
      * @throws vecxt.broadcast.ShapeMismatchException
      *   if the shapes differ and `b` is not 0-d
      */
    @HotPath
    def /=(b: NDArray[Double]): Unit =
      if b.ndim == 0 then a /= b.data(b.offset)
      else
        if !a.isContiguous then throw InvalidNDArray("In-place ops require a contiguous NDArray")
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

    /** Adds `s` to every element in place. Every array that shares `data` changes too.
      *
      * {{{
      * val a = NDArray(Array(1.0, 2.0, 3.0), Array(3))
      * a += 0.5
      * a // => [1.5, 2.5, 3.5]
      * }}}
      *
      * @throws vecxt.InvalidNDArray
      *   if this array is not contiguous, as most slices are not
      */
    @HotPath
    def +=(s: Double): Unit =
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
      * val a = NDArray(Array(1.0, 2.0, 3.0), Array(3))
      * a -= 0.5
      * a // => [0.5, 1.5, 2.5]
      * }}}
      *
      * @throws vecxt.InvalidNDArray
      *   if this array is not contiguous, as most slices are not
      */
    @HotPath
    def -=(s: Double): Unit =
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
      * val a = NDArray(Array(1.0, 2.0, 3.0), Array(3))
      * a *= 0.5
      * a // => [0.5, 1.0, 1.5]
      * }}}
      *
      * @throws vecxt.InvalidNDArray
      *   if this array is not contiguous, as most slices are not
      */
    @HotPath
    def *=(s: Double): Unit =
      if !a.isContiguous then throw InvalidNDArray("In-place ops require a contiguous NDArray")
      end if
      var i = 0
      while i < a.data.length do
        a.data(i) *= s
        i += 1
      end while
    end *=

    /** Divides every element by `s` in place. Dividing by zero gives an infinity or NaN. Every array that shares `data`
      * changes too.
      *
      * {{{
      * val a = NDArray(Array(1.0, 2.0, 3.0), Array(3))
      * a /= 0.5
      * a // => [2.0, 4.0, 6.0]
      * }}}
      *
      * @throws vecxt.InvalidNDArray
      *   if this array is not contiguous, as most slices are not
      */
    @HotPath
    def /=(s: Double): Unit =
      if !a.isContiguous then throw InvalidNDArray("In-place ops require a contiguous NDArray")
      end if
      var i = 0
      while i < a.data.length do
        a.data(i) /= s
        i += 1
      end while
    end /=

    // ── Comparison ops (array vs array) ───────────────────────────────────

    /** A mask that is true where an element is greater than the element of `b` in the same place. Either array may be
      * 0-d, which acts as a number. A comparison with NaN is false.
      *
      * {{{
      * val a = NDArray(Array(1.0, 2.0, 3.0), Array(3))
      * a > NDArray(Array(2.0, 2.0, 2.0), Array(3)) // => [false, false, true]
      * }}}
      *
      * @throws vecxt.broadcast.ShapeMismatchException
      *   if the shapes differ and neither array is 0-d
      */
    @HotPath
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
        else greaterViews(a, b)
        end if
      end if
    end >

    /** A mask that is true where an element is less than the element of `b` in the same place. Either array may be 0-d,
      * which acts as a number. A comparison with NaN is false.
      *
      * {{{
      * val a = NDArray(Array(1.0, 2.0, 3.0), Array(3))
      * a < NDArray(Array(2.0, 2.0, 2.0), Array(3)) // => [true, false, false]
      * }}}
      *
      * @throws vecxt.broadcast.ShapeMismatchException
      *   if the shapes differ and neither array is 0-d
      */
    @HotPath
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
        else greaterViews(b, a)
        end if
      end if
    end <

    /** A mask that is true where an element is greater than or equal to the element of `b` in the same place. Either
      * array may be 0-d, which acts as a number. A comparison with NaN is false.
      *
      * {{{
      * val a = NDArray(Array(1.0, 2.0, 3.0), Array(3))
      * a >= NDArray(Array(2.0, 2.0, 2.0), Array(3)) // => [false, true, true]
      * }}}
      *
      * @throws vecxt.broadcast.ShapeMismatchException
      *   if the shapes differ and neither array is 0-d
      */
    @HotPath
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
        else greaterOrEqualViews(a, b)
        end if
      end if
    end >=

    /** A mask that is true where an element is less than or equal to the element of `b` in the same place. Either array
      * may be 0-d, which acts as a number. A comparison with NaN is false.
      *
      * {{{
      * val a = NDArray(Array(1.0, 2.0, 3.0), Array(3))
      * a <= NDArray(Array(2.0, 2.0, 2.0), Array(3)) // => [true, true, false]
      * }}}
      *
      * @throws vecxt.broadcast.ShapeMismatchException
      *   if the shapes differ and neither array is 0-d
      */
    @HotPath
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
        else greaterOrEqualViews(b, a)
        end if
      end if
    end <=

    /** A mask that is true where an element is equal to the element of `b` in the same place. Either array may be 0-d,
      * which acts as a number. NaN equals nothing, not even itself, and 0.0 equals -0.0.
      *
      * Use this and not `==`, which for two arrays only asks whether they are the same object.
      *
      * {{{
      * val a = NDArray(Array(1.0, 2.0, 3.0), Array(3))
      * a =:= NDArray(Array(2.0, 2.0, 2.0), Array(3)) // => [false, true, false]
      * a == NDArray(Array(1.0, 2.0, 3.0), Array(3)) // => false
      * }}}
      *
      * @throws vecxt.broadcast.ShapeMismatchException
      *   if the shapes differ and neither array is 0-d
      */
    @HotPath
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
        else equalViews(a, b)
        end if
      end if
    end =:=

    /** A mask that is true where an element is not equal to the element of `b` in the same place. Either array may be
      * 0-d, which acts as a number. NaN differs from everything, including itself.
      *
      * The name ends in `=`, so Scala gives it the lowest precedence, that of an assignment. Put it in parentheses when
      * combining masks: `(a !:= b) && mask`.
      *
      * {{{
      * val a = NDArray(Array(1.0, 2.0, 3.0), Array(3))
      * a !:= NDArray(Array(2.0, 2.0, 2.0), Array(3)) // => [true, false, true]
      * }}}
      *
      * @throws vecxt.broadcast.ShapeMismatchException
      *   if the shapes differ and neither array is 0-d
      */
    @HotPath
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
        else notEqualViews(a, b)
        end if
      end if
    end !:=

    // ── Comparison ops (array vs scalar) ──────────────────────────────────

    /** A mask that is true where an element is greater than `s`. A comparison with NaN is false.
      *
      * {{{
      * val a = NDArray(Array(1.0, 2.0, 3.0), Array(3))
      * a > 1.0 // => [false, true, true]
      * a > 1.0 && a < 3.0 // => [false, true, false]
      * }}}
      */
    @HotPath
    def >(s: Double): NDArray[Boolean] =
      if a.isContiguous then mkNDArray(flatScalarCompare(a.data, s, _ > _), a.shape, a.strides, 0)
      else greaterNumber(a, s)

    /** A mask that is true where an element is less than `s`. A comparison with NaN is false.
      *
      * {{{
      * val a = NDArray(Array(1.0, 2.0, 3.0), Array(3))
      * a < 1.0 // => [false, false, false]
      * }}}
      */
    @HotPath
    def <(s: Double): NDArray[Boolean] =
      if a.isContiguous then mkNDArray(flatScalarCompare(a.data, s, _ < _), a.shape, a.strides, 0)
      else lessNumber(a, s)

    /** A mask that is true where an element is greater than or equal to `s`. A comparison with NaN is false.
      *
      * {{{
      * val a = NDArray(Array(1.0, 2.0, 3.0), Array(3))
      * a >= 1.0 // => [true, true, true]
      * }}}
      */
    @HotPath
    def >=(s: Double): NDArray[Boolean] =
      if a.isContiguous then mkNDArray(flatScalarCompare(a.data, s, _ >= _), a.shape, a.strides, 0)
      else greaterOrEqualNumber(a, s)

    /** A mask that is true where an element is less than or equal to `s`. A comparison with NaN is false.
      *
      * {{{
      * val a = NDArray(Array(1.0, 2.0, 3.0), Array(3))
      * a <= 1.0 // => [true, false, false]
      * }}}
      */
    @HotPath
    def <=(s: Double): NDArray[Boolean] =
      if a.isContiguous then mkNDArray(flatScalarCompare(a.data, s, _ <= _), a.shape, a.strides, 0)
      else lessOrEqualNumber(a, s)

    /** A mask that is true where an element is equal to `s`. NaN equals nothing, not even itself, and 0.0 equals -0.0.
      *
      * {{{
      * val a = NDArray(Array(1.0, 2.0, 3.0), Array(3))
      * a =:= 1.0 // => [true, false, false]
      * }}}
      */
    @HotPath
    def =:=(s: Double): NDArray[Boolean] =
      if a.isContiguous then mkNDArray(flatScalarCompare(a.data, s, _ == _), a.shape, a.strides, 0)
      else equalNumber(a, s)

    /** A mask that is true where an element is not equal to `s`. NaN differs from everything, including itself. Needs
      * parentheses next to another operator.
      *
      * {{{
      * val a = NDArray(Array(1.0, 2.0, 3.0), Array(3))
      * a !:= 1.0 // => [false, true, true]
      * (a !:= 1.0) && (a < 3.0) // => [false, true, false]
      * }}}
      */
    @HotPath
    def !:=(s: Double): NDArray[Boolean] =
      if a.isContiguous then mkNDArray(flatScalarCompare(a.data, s, _ != _), a.shape, a.strides, 0)
      else notEqualNumber(a, s)

  end extension

  // ── Left-scalar ops (`scalar op ndarray`) ─────────────────────────────────

  extension (s: Double)

    /** Adds this number to every element of `a`. The same as `a + s`.
      *
      * {{{
      * 0.5 + NDArray(Array(1.0, 2.0), Array(2)) // => [1.5, 2.5]
      * }}}
      */
    def +(a: NDArray[Double]): NDArray[Double] = a + s

    /** Subtracts every element of `a` from this number.
      *
      * {{{
      * 10.0 - NDArray(Array(1.0, 2.0), Array(2)) // => [9.0, 8.0]
      * }}}
      */
    def -(a: NDArray[Double]): NDArray[Double] =
      if a.isContiguous then mkNDArray(vecxt.doublearrays.-(s)(a.data), a.shape, a.strides, 0)
      else subtractFromNumber(s, a)

    /** Multiplies every element of `a` by this number. The same as `a * s`.
      *
      * {{{
      * 2.0 * NDArray(Array(1.0, 2.5), Array(2)) // => [2.0, 5.0]
      * }}}
      */
    def *(a: NDArray[Double]): NDArray[Double] = a * s

    /** Divides this number by every element of `a`. An element that is zero gives an infinity and does not throw.
      *
      * {{{
      * 1.0 / NDArray(Array(2.0, 4.0, 0.0), Array(3)) // => [0.5, 0.25, Infinity]
      * }}}
      */
    def /(a: NDArray[Double]): NDArray[Double] =
      if a.isContiguous then mkNDArray(vecxt.doublearrays./(s)(a.data), a.shape, a.strides, 0)
      else divideFromNumber(s, a)

  end extension

  // ── In-place ops on a selection ───────────────────────────────────────────
  //
  // Never called. They are exactly as specific as the in-place operators of `NDArray[Double]`, so `a(mask) += x` is
  // ambiguous, and the compiler rewrites it to `a(mask) = a(mask) + x` (see `SelectedNDArray`). Without them it would change a
  // copy and leave `a` alone, silently. Every in-place operator needs one.

  extension (a: SelectedNDArray[Double])
    @targetName("maskedDoubleAddArray")
    inline def +=(b: NDArray[Double]): Unit = scala.compiletime.error(SelectionCopy.InPlace)
    @targetName("maskedDoubleAddNumber")
    inline def +=(b: Double): Unit = scala.compiletime.error(SelectionCopy.InPlace)
    @targetName("maskedDoubleSubtractArray")
    inline def -=(b: NDArray[Double]): Unit = scala.compiletime.error(SelectionCopy.InPlace)
    @targetName("maskedDoubleSubtractNumber")
    inline def -=(b: Double): Unit = scala.compiletime.error(SelectionCopy.InPlace)
    @targetName("maskedDoubleMultiplyArray")
    inline def *=(b: NDArray[Double]): Unit = scala.compiletime.error(SelectionCopy.InPlace)
    @targetName("maskedDoubleMultiplyNumber")
    inline def *=(b: Double): Unit = scala.compiletime.error(SelectionCopy.InPlace)
    @targetName("maskedDoubleDivideArray")
    inline def /=(b: NDArray[Double]): Unit = scala.compiletime.error(SelectionCopy.InPlace)
    @targetName("maskedDoubleDivideNumber")
    inline def /=(b: Double): Unit = scala.compiletime.error(SelectionCopy.InPlace)
  end extension

end NDArrayDoubleOps
