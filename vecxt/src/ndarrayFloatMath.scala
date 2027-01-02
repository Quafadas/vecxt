package vecxt

import vecxt.annotations.HotPath

import scala.annotation.targetName

import vecxt.NDArrayElementwise.*
import vecxt.broadcast.*
import vecxt.ndarray.*
import vecxt.ndarrayOps.deepCopy

/** The rest of the elementwise functions on `NDArray[Float]`, so that it has the same ones as `Array[Float]`:
  * trigonometric and hyperbolic functions apart from `sin`, `cos`, `atan` and `tanh`; `cbrt`, `expm1`, `log10` and
  * `log1p`; `clamp`, `maximum` and `minimum`; unary minus; and a version of each function that works in place.
  * Arithmetic, comparisons and the most used functions are in [[NDArrayFloatOps]].
  *
  * A name that ends in `!` overwrites the array instead of making a new one, and is written in backticks. Every array
  * that shares `data` changes too. Such a method needs a contiguous array: dense and covering all of `data`, in
  * column-major or row-major order. The others take any layout, allocate their result, and never change their input.
  *
  * {{{
  * val a = NDArray(Array(1.0f, 4.0f, 9.0f, 16.0f), Array(2, 2))
  * -a // => [[-1.0, -9.0], [-4.0, -16.0]]
  * a.clamp(2.0f, 10.0f) // => [[2.0, 9.0], [4.0, 10.0]]
  * a // => [[1.0, 9.0], [4.0, 16.0]]
  *
  * a.`sqrt!`
  * a // => [[1.0, 3.0], [2.0, 4.0]]
  * a.slice(1, 0, 1).`sqrt!` // throws InvalidNDArray
  * }}}
  *
  * Selecting with a mask or an index array makes a copy, so an in-place method directly on `a(mask)` does not compile:
  * it would leave `a` as it was. To change the selected elements of `a`, assign to them. To change only the copy, give
  * it the type `NDArray`.
  *
  * {{{
  * val a = NDArray(Array(1.0f, 4.0f, 9.0f), Array(3))
  * a(a > 2.0f) = a(a > 2.0f).sqrt
  * a // => [1.0, 2.0, 3.0]
  *
  * val s: NDArray[Float] = a(a > 1.0f)
  * s.`exp!` // changes s, not a
  * a // => [1.0, 2.0, 3.0]
  * }}}
  */
object NDArrayFloatMath:
  export vecxt.NDArrayFloatMathGuards.*

  // One method for each operation, so that each has loops of its own (see `NDArrayElementwise`).
  @HotPath
  private def tanView(a: NDArray[Float]): NDArray[Float] = map(a)(x => Math.tan(x).toFloat)
  @HotPath
  private def asinView(a: NDArray[Float]): NDArray[Float] = map(a)(x => Math.asin(x).toFloat)
  @HotPath
  private def acosView(a: NDArray[Float]): NDArray[Float] = map(a)(x => Math.acos(x).toFloat)
  @HotPath
  private def sinhView(a: NDArray[Float]): NDArray[Float] = map(a)(x => Math.sinh(x).toFloat)
  @HotPath
  private def coshView(a: NDArray[Float]): NDArray[Float] = map(a)(x => Math.cosh(x).toFloat)
  @HotPath
  private def cbrtView(a: NDArray[Float]): NDArray[Float] = map(a)(x => Math.cbrt(x).toFloat)
  @HotPath
  private def expm1View(a: NDArray[Float]): NDArray[Float] = map(a)(x => Math.expm1(x).toFloat)
  @HotPath
  private def log10View(a: NDArray[Float]): NDArray[Float] = map(a)(x => Math.log10(x).toFloat)
  @HotPath
  private def log1pView(a: NDArray[Float]): NDArray[Float] = map(a)(x => Math.log1p(x).toFloat)
  private def maximumViews(a: NDArray[Float], b: NDArray[Float]): NDArray[Float] =
    zip(a, b)((x, px, sx, y, py, sy, out, po, len) => run(x, px, sx, y, py, sy, out, po, 0, len)(Math.max(_, _)))
  private def minimumViews(a: NDArray[Float], b: NDArray[Float]): NDArray[Float] =
    zip(a, b)((x, px, sx, y, py, sy, out, po, len) => run(x, px, sx, y, py, sy, out, po, 0, len)(Math.min(_, _)))

  /** Throws unless `a` is contiguous. An in-place method then works on all of `a.data`, in whatever order it is. */
  private def checkContiguous(a: NDArray[Float]): Unit =
    if !a.isContiguous then throw InvalidNDArray("In-place ops require a contiguous NDArray")

  /** Throws unless the shapes are the same. `op` names the operation in the message. */
  private def checkSameShape(op: String, a: NDArray[Float], b: NDArray[Float]): Unit =
    if !sameShape(a.shape, b.shape) then
      throw ShapeMismatchException(
        s"$op requires same shape: [${a.shape.mkString(",")}] vs [${b.shape.mkString(",")}]. " +
          "Use broadcastTo or broadcastPair to align shapes first."
      )

  extension (a: NDArray[Float])

    /** Negates every element. The same as `neg`.
      *
      * {{{
      * -NDArray(Array(1.0f, -2.5f), Array(2)) // => [-1.0, 2.5]
      * }}}
      *
      * It binds more tightly than `**`, so `-a ** 2.0f` squares `-a`, unlike in Python. Write `-(a ** 2.0f)`.
      *
      * {{{
      * val a = NDArray(Array(1.0f, 3.0f), Array(2))
      * -a ** 2.0f // => [1.0, 9.0]
      * -(a ** 2.0f) // => [-1.0, -9.0]
      * }}}
      */
    @targetName("ndFloatUnaryMinus")
    def unary_- : NDArray[Float] = NDArrayFloatOps.neg(a)

    /** The tangent of every element, in radians. An infinity gives NaN.
      *
      * {{{
      * NDArray(Array(0.0f, 0.5f), Array(2)).tan.toArray.map(x => (x * 1000).round) // => [0, 546]
      * }}}
      */
    @HotPath
    @targetName("ndFloatTan")
    def tan: NDArray[Float] =
      if a.isContiguous then mkNDArray(vecxt.floatarrays.tan(a.data), a.shape, a.strides, 0)
      else if worthCopying(a) then a.deepCopy.tan
      else tanView(a)

    /** The arc sine of every element, in radians between -π/2 and π/2. An element outside -1 to 1 gives NaN.
      *
      * {{{
      * NDArray(Array(0.0f, 1.0f), Array(2)).asin.toArray.map(x => (x * 1000).round) // => [0, 1571]
      * NDArray(Array(2.0f), Array(1)).asin // => [NaN]
      * }}}
      */
    @HotPath
    @targetName("ndFloatAsin")
    def asin: NDArray[Float] =
      if a.isContiguous then mkNDArray(vecxt.floatarrays.asin(a.data), a.shape, a.strides, 0)
      else if worthCopying(a) then a.deepCopy.asin
      else asinView(a)

    /** The arc cosine of every element, in radians between 0 and π. An element outside -1 to 1 gives NaN.
      *
      * {{{
      * NDArray(Array(1.0f, 0.0f, -1.0f), Array(3)).acos.toArray.map(x => (x * 1000).round) // => [0, 1571, 3142]
      * NDArray(Array(2.0f), Array(1)).acos // => [NaN]
      * }}}
      */
    @HotPath
    @targetName("ndFloatAcos")
    def acos: NDArray[Float] =
      if a.isContiguous then mkNDArray(vecxt.floatarrays.acos(a.data), a.shape, a.strides, 0)
      else if worthCopying(a) then a.deepCopy.acos
      else acosView(a)

    /** The hyperbolic sine of every element. It overflows to an infinity beyond about ±89.
      *
      * {{{
      * NDArray(Array(0.0f, 1.0f), Array(2)).sinh.toArray.map(x => (x * 1000).round) // => [0, 1175]
      * }}}
      */
    @HotPath
    @targetName("ndFloatSinh")
    def sinh: NDArray[Float] =
      if a.isContiguous then mkNDArray(vecxt.floatarrays.sinh(a.data), a.shape, a.strides, 0)
      else if worthCopying(a) then a.deepCopy.sinh
      else sinhView(a)

    /** The hyperbolic cosine of every element. It overflows to infinity beyond about ±89.
      *
      * {{{
      * NDArray(Array(0.0f, 1.0f), Array(2)).cosh.toArray.map(x => (x * 1000).round) // => [1000, 1543]
      * }}}
      */
    @HotPath
    @targetName("ndFloatCosh")
    def cosh: NDArray[Float] =
      if a.isContiguous then mkNDArray(vecxt.floatarrays.cosh(a.data), a.shape, a.strides, 0)
      else if worthCopying(a) then a.deepCopy.cosh
      else coshView(a)

    /** The cube root of every element. Unlike a fractional power, it takes negative elements.
      *
      * {{{
      * NDArray(Array(8.0f, -27.0f), Array(2)).cbrt.toArray.map(x => (x * 1000).round) // => [2000, -3000]
      * }}}
      */
    @HotPath
    @targetName("ndFloatCbrt")
    def cbrt: NDArray[Float] =
      if a.isContiguous then mkNDArray(vecxt.floatarrays.cbrt(a.data), a.shape, a.strides, 0)
      else if worthCopying(a) then a.deepCopy.cbrt
      else cbrtView(a)

    /** `exp(x) - 1` for every element. It stays accurate near 0, where working out `a.exp - 1` loses most digits.
      *
      * {{{
      * val a = NDArray(Array(1e-10f), Array(1))
      * a.expm1.toArray.map(x => x > 0) // => [true]
      * (a.exp - 1.0f).toArray // => [0.0]
      * }}}
      */
    @HotPath
    @targetName("ndFloatExpm1")
    def expm1: NDArray[Float] =
      if a.isContiguous then mkNDArray(vecxt.floatarrays.expm1(a.data), a.shape, a.strides, 0)
      else if worthCopying(a) then a.deepCopy.expm1
      else expm1View(a)

    /** The base 10 logarithm of every element. The logarithm of zero is negative infinity, and of a negative number
      * NaN.
      *
      * {{{
      * NDArray(Array(1.0f, 1000.0f, 0.01f), Array(3)).log10.toArray.map(x => (x * 1000).round) // => [0, 3000, -2000]
      * NDArray(Array(0.0f, -1.0f), Array(2)).log10 // => [-Infinity, NaN]
      * }}}
      */
    @HotPath
    @targetName("ndFloatLog10")
    def log10: NDArray[Float] =
      if a.isContiguous then mkNDArray(vecxt.floatarrays.log10(a.data), a.shape, a.strides, 0)
      else if worthCopying(a) then a.deepCopy.log10
      else log10View(a)

    /** `log(1 + x)`, the natural logarithm, for every element. It stays accurate near 0, where `1 + x` would lose most
      * digits of `x`. An element of -1 gives negative infinity, and one below -1 NaN.
      *
      * {{{
      * NDArray(Array(0.0f, 1.0f), Array(2)).log1p.toArray.map(x => (x * 1000).round) // => [0, 693]
      * NDArray(Array(-1.0f, -2.0f), Array(2)).log1p // => [-Infinity, NaN]
      * }}}
      */
    @HotPath
    @targetName("ndFloatLog1p")
    def log1p: NDArray[Float] =
      if a.isContiguous then mkNDArray(vecxt.floatarrays.log1p(a.data), a.shape, a.strides, 0)
      else if worthCopying(a) then a.deepCopy.log1p
      else log1pView(a)

    /** Limits every element to the range `floor` to `ceil`.
      *
      * {{{
      * NDArray(Array(-1.0f, 0.5f, Float.NaN, 3.0f), Array(4)).clamp(0.0f, 1.0f) // => [0.0, 0.5, NaN, 1.0]
      * }}}
      *
      * NaN stays NaN. If `floor` is above `ceil`, every other element becomes `ceil`, and if either is NaN, so is every
      * element. Both are as in NumPy.
      */
    @HotPath
    @targetName("ndFloatClamp")
    def clamp(floor: Float, ceil: Float): NDArray[Float] =
      if a.isContiguous then mkNDArray(vecxt.floatarrays.clamp(a.data)(floor, ceil), a.shape, a.strides, 0)
      else a.deepCopy.clamp(floor, ceil)

    /** The larger of each pair of elements, or NaN if either is NaN. A 0-d operand is compared with every element.
      *
      * {{{
      * val a = NDArray(Array(1.0f, 5.0f, 2.0f), Array(3))
      * a.maximum(NDArray(Array(3.0f, 2.0f, Float.NaN), Array(3))) // => [3.0, 5.0, NaN]
      * a.maximum(NDArray.scalar(2.0f)) // => [2.0, 5.0, 2.0]
      * }}}
      *
      * To compare with one number, wrap it in `NDArray.scalar`, as above. This is not `max`, which reduces an array to
      * its largest element. The result is dense and column-major.
      *
      * @throws vecxt.broadcast.ShapeMismatchException
      *   if the shapes differ and neither array is 0-d
      */
    @targetName("ndFloatMaximum")
    def maximum(b: NDArray[Float]): NDArray[Float] =
      if a.ndim == 0 && b.ndim != 0 then maximumViews(a.broadcastTo(b.shape), b)
      else if b.ndim == 0 then maximumViews(a, b.broadcastTo(a.shape))
      else
        checkSameShape("maximum", a, b)
        maximumViews(a, b)

    /** The smaller of each pair of elements, or NaN if either is NaN. A 0-d operand is compared with every element.
      *
      * {{{
      * val a = NDArray(Array(1.0f, 5.0f, 2.0f), Array(3))
      * a.minimum(NDArray(Array(3.0f, 2.0f, Float.NaN), Array(3))) // => [1.0, 2.0, NaN]
      * a.minimum(NDArray.scalar(2.0f)) // => [1.0, 2.0, 2.0]
      * }}}
      *
      * To compare with one number, wrap it in `NDArray.scalar`, as above. This is not `min`, which reduces an array to
      * its smallest element. The result is dense and column-major.
      *
      * @throws vecxt.broadcast.ShapeMismatchException
      *   if the shapes differ and neither array is 0-d
      */
    @targetName("ndFloatMinimum")
    def minimum(b: NDArray[Float]): NDArray[Float] =
      if a.ndim == 0 && b.ndim != 0 then minimumViews(a.broadcastTo(b.shape), b)
      else if b.ndim == 0 then minimumViews(a, b.broadcastTo(a.shape))
      else
        checkSameShape("minimum", a, b)
        minimumViews(a, b)

    // ── In place. The array must be contiguous. ────────────────────────────

    /** The absolute value of every element, in place. See `abs`.
      *
      * {{{
      * val a = NDArray(Array(1.5f, -2.5f), Array(2))
      * a.`abs!`
      * a // => [1.5, 2.5]
      * }}}
      *
      * @throws vecxt.InvalidNDArray
      *   if this array is not contiguous, as most slices are not
      */
    @targetName("ndFloatAbsInPlace")
    def `abs!`: Unit =
      checkContiguous(a)
      vecxt.floatarrays.`abs!`(a.data)
    end `abs!`

    /** `e` to the power of every element, in place. See `exp`.
      *
      * {{{
      * val a = NDArray(Array(0.0f, Float.NegativeInfinity), Array(2))
      * a.`exp!`
      * a // => [1.0, 0.0]
      * }}}
      *
      * @throws vecxt.InvalidNDArray
      *   if this array is not contiguous, as most slices are not
      */
    @targetName("ndFloatExpInPlace")
    def `exp!`: Unit =
      checkContiguous(a)
      vecxt.floatarrays.`exp!`(a.data)
    end `exp!`

    /** The natural logarithm of every element, in place. See `log`.
      *
      * {{{
      * val a = NDArray(Array(1.0f, 0.0f), Array(2))
      * a.`log!`
      * a // => [0.0, -Infinity]
      * }}}
      *
      * @throws vecxt.InvalidNDArray
      *   if this array is not contiguous, as most slices are not
      */
    @targetName("ndFloatLogInPlace")
    def `log!`: Unit =
      checkContiguous(a)
      vecxt.floatarrays.`log!`(a.data)
    end `log!`

    /** The square root of every element, in place. See `sqrt`.
      *
      * {{{
      * val a = NDArray(Array(4.0f, 2.25f), Array(2))
      * a.`sqrt!`
      * a // => [2.0, 1.5]
      * }}}
      *
      * @throws vecxt.InvalidNDArray
      *   if this array is not contiguous, as most slices are not
      */
    @targetName("ndFloatSqrtInPlace")
    def `sqrt!`: Unit =
      checkContiguous(a)
      vecxt.floatarrays.`sqrt!`(a.data)
    end `sqrt!`

    /** The hyperbolic tangent of every element, in place. See `tanh`.
      *
      * {{{
      * val a = NDArray(Array(0.0f, 100.0f), Array(2))
      * a.`tanh!`
      * a // => [0.0, 1.0]
      * }}}
      *
      * @throws vecxt.InvalidNDArray
      *   if this array is not contiguous, as most slices are not
      */
    @targetName("ndFloatTanhInPlace")
    def `tanh!`: Unit =
      checkContiguous(a)
      vecxt.floatarrays.`tanh!`(a.data)
    end `tanh!`

    /** The logistic sigmoid of every element, `1 / (1 + exp(-x))`, in place. See `sigmoid`.
      *
      * {{{
      * val a = NDArray(Array(0.0f, 1000.0f), Array(2))
      * a.`sigmoid!`
      * a // => [0.5, 1.0]
      * }}}
      *
      * @throws vecxt.InvalidNDArray
      *   if this array is not contiguous, as most slices are not
      */
    @targetName("ndFloatSigmoidInPlace")
    def `sigmoid!`: Unit =
      checkContiguous(a)
      ArrayElementwise.`sigmoid!`(a.data)
    end `sigmoid!`

    /** The sine of every element, in radians, in place. See `sin`.
      *
      * {{{
      * val a = NDArray(Array(0.0f, Float.PositiveInfinity), Array(2))
      * a.`sin!`
      * a // => [0.0, NaN]
      * }}}
      *
      * @throws vecxt.InvalidNDArray
      *   if this array is not contiguous, as most slices are not
      */
    @targetName("ndFloatSinInPlace")
    def `sin!`: Unit =
      checkContiguous(a)
      vecxt.floatarrays.`sin!`(a.data)
    end `sin!`

    /** The cosine of every element, in radians, in place. See `cos`.
      *
      * {{{
      * val a = NDArray(Array(0.0f, Float.PositiveInfinity), Array(2))
      * a.`cos!`
      * a // => [1.0, NaN]
      * }}}
      *
      * @throws vecxt.InvalidNDArray
      *   if this array is not contiguous, as most slices are not
      */
    @targetName("ndFloatCosInPlace")
    def `cos!`: Unit =
      checkContiguous(a)
      vecxt.floatarrays.`cos!`(a.data)
    end `cos!`

    /** The tangent of every element, in radians, in place. See `tan`.
      *
      * {{{
      * val a = NDArray(Array(0.0f, Float.PositiveInfinity), Array(2))
      * a.`tan!`
      * a // => [0.0, NaN]
      * }}}
      *
      * @throws vecxt.InvalidNDArray
      *   if this array is not contiguous, as most slices are not
      */
    @targetName("ndFloatTanInPlace")
    def `tan!`: Unit =
      checkContiguous(a)
      vecxt.floatarrays.`tan!`(a.data)
    end `tan!`

    /** The arc sine of every element, in radians, in place. See `asin`.
      *
      * {{{
      * val a = NDArray(Array(0.0f, 2.0f), Array(2))
      * a.`asin!`
      * a // => [0.0, NaN]
      * }}}
      *
      * @throws vecxt.InvalidNDArray
      *   if this array is not contiguous, as most slices are not
      */
    @targetName("ndFloatAsinInPlace")
    def `asin!`: Unit =
      checkContiguous(a)
      vecxt.floatarrays.`asin!`(a.data)
    end `asin!`

    /** The arc cosine of every element, in radians, in place. See `acos`.
      *
      * {{{
      * val a = NDArray(Array(1.0f, 2.0f), Array(2))
      * a.`acos!`
      * a // => [0.0, NaN]
      * }}}
      *
      * @throws vecxt.InvalidNDArray
      *   if this array is not contiguous, as most slices are not
      */
    @targetName("ndFloatAcosInPlace")
    def `acos!`: Unit =
      checkContiguous(a)
      vecxt.floatarrays.`acos!`(a.data)
    end `acos!`

    /** The arc tangent of every element, in radians, in place. See `atan`.
      *
      * {{{
      * val a = NDArray(Array(0.0f, Float.NaN), Array(2))
      * a.`atan!`
      * a // => [0.0, NaN]
      * }}}
      *
      * @throws vecxt.InvalidNDArray
      *   if this array is not contiguous, as most slices are not
      */
    @targetName("ndFloatAtanInPlace")
    def `atan!`: Unit =
      checkContiguous(a)
      vecxt.floatarrays.`atan!`(a.data)
    end `atan!`

    /** The hyperbolic sine of every element, in place. See `sinh`.
      *
      * {{{
      * val a = NDArray(Array(0.0f, 1000.0f), Array(2))
      * a.`sinh!`
      * a // => [0.0, Infinity]
      * }}}
      *
      * @throws vecxt.InvalidNDArray
      *   if this array is not contiguous, as most slices are not
      */
    @targetName("ndFloatSinhInPlace")
    def `sinh!`: Unit =
      checkContiguous(a)
      vecxt.floatarrays.`sinh!`(a.data)
    end `sinh!`

    /** The hyperbolic cosine of every element, in place. See `cosh`.
      *
      * {{{
      * val a = NDArray(Array(0.0f, 1000.0f), Array(2))
      * a.`cosh!`
      * a // => [1.0, Infinity]
      * }}}
      *
      * @throws vecxt.InvalidNDArray
      *   if this array is not contiguous, as most slices are not
      */
    @targetName("ndFloatCoshInPlace")
    def `cosh!`: Unit =
      checkContiguous(a)
      vecxt.floatarrays.`cosh!`(a.data)
    end `cosh!`

    /** The cube root of every element, in place. See `cbrt`.
      *
      * {{{
      * val a = NDArray(Array(0.0f, 1.0f), Array(2))
      * a.`cbrt!`
      * a // => [0.0, 1.0]
      * }}}
      *
      * @throws vecxt.InvalidNDArray
      *   if this array is not contiguous, as most slices are not
      */
    @targetName("ndFloatCbrtInPlace")
    def `cbrt!`: Unit =
      checkContiguous(a)
      vecxt.floatarrays.`cbrt!`(a.data)
    end `cbrt!`

    /** `exp(x) - 1` for every element, accurate near 0, in place. See `expm1`.
      *
      * {{{
      * val a = NDArray(Array(0.0f, Float.NegativeInfinity), Array(2))
      * a.`expm1!`
      * a // => [0.0, -1.0]
      * }}}
      *
      * @throws vecxt.InvalidNDArray
      *   if this array is not contiguous, as most slices are not
      */
    @targetName("ndFloatExpm1InPlace")
    def `expm1!`: Unit =
      checkContiguous(a)
      vecxt.floatarrays.`expm1!`(a.data)
    end `expm1!`

    /** The base 10 logarithm of every element, in place. See `log10`.
      *
      * {{{
      * val a = NDArray(Array(1.0f, 0.0f), Array(2))
      * a.`log10!`
      * a // => [0.0, -Infinity]
      * }}}
      *
      * @throws vecxt.InvalidNDArray
      *   if this array is not contiguous, as most slices are not
      */
    @targetName("ndFloatLog10InPlace")
    def `log10!`: Unit =
      checkContiguous(a)
      vecxt.floatarrays.`log10!`(a.data)
    end `log10!`

    /** `log(1 + x)` for every element, accurate near 0, in place. See `log1p`.
      *
      * {{{
      * val a = NDArray(Array(0.0f, -1.0f), Array(2))
      * a.`log1p!`
      * a // => [0.0, -Infinity]
      * }}}
      *
      * @throws vecxt.InvalidNDArray
      *   if this array is not contiguous, as most slices are not
      */
    @targetName("ndFloatLog1pInPlace")
    def `log1p!`: Unit =
      checkContiguous(a)
      vecxt.floatarrays.`log1p!`(a.data)
    end `log1p!`

    /** Limits every element to the range `floor` to `ceil`, in place. If `floor` is above `ceil`, `ceil` wins, as for
      * `clamp`.
      *
      * {{{
      * val a = NDArray(Array(-1.0f, 0.5f, 3.0f), Array(3))
      * a.`clamp!`(0.0f, 1.0f)
      * a // => [0.0, 0.5, 1.0]
      * }}}
      *
      * @throws vecxt.InvalidNDArray
      *   if this array is not contiguous, as most slices are not
      */
    @targetName("ndFloatClampInPlace")
    def `clamp!`(floor: Float, ceil: Float): Unit =
      checkContiguous(a)
      vecxt.floatarrays.`clamp!`(a.data)(floor, ceil)
    end `clamp!`
  end extension
end NDArrayFloatMath
