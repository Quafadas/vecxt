package vecxt

import vecxt.NDArrayElementwise.*
import vecxt.broadcast.*
import vecxt.ndarray.*
import vecxt.ndarrayOps.deepCopy

/** The rest of the elementwise functions on `NDArray[Double]`, so that it has the same ones as `Array[Double]`:
  * trigonometric and hyperbolic functions apart from `tanh`; `cbrt`, `expm1`, `log10` and `log1p`; `clamp`, `maximum`
  * and `minimum`; unary minus; and a version of each function that works in place. Arithmetic, comparisons and the most
  * used functions are in [[NDArrayDoubleOps]].
  *
  * A name that ends in `!` overwrites the array instead of making a new one, and is written in backticks. Every array
  * that shares `data` changes too. Such a method needs a contiguous array: dense and covering all of `data`, in
  * column-major or row-major order. The others take any layout, allocate their result, and never change their input.
  *
  * {{{
  * val a = NDArray(Array(1.0, 4.0, 9.0, 16.0), Array(2, 2))
  * -a // => [[-1.0, -9.0], [-4.0, -16.0]]
  * a.clamp(2.0, 10.0) // => [[2.0, 9.0], [4.0, 10.0]]
  * a // => [[1.0, 9.0], [4.0, 16.0]]
  *
  * a.`sqrt!`
  * a // => [[1.0, 3.0], [2.0, 4.0]]
  * a.slice(1, 0, 1).`sqrt!` // throws UnsupportedOperationException
  * }}}
  *
  * A mask makes a copy, so `a(mask)` followed by an in-place method changes only the copy and leaves `a` as it was.
  */
object NDArrayDoubleMath:
  export vecxt.NDArrayDoubleMathGuards.*

  // One method for each operation, so that each has loops of its own (see `NDArrayElementwise`).
  private def sinView(a: NDArray[Double]): NDArray[Double] = map(a)(x => Math.sin(x))
  private def cosView(a: NDArray[Double]): NDArray[Double] = map(a)(x => Math.cos(x))
  private def tanView(a: NDArray[Double]): NDArray[Double] = map(a)(x => Math.tan(x))
  private def asinView(a: NDArray[Double]): NDArray[Double] = map(a)(x => Math.asin(x))
  private def acosView(a: NDArray[Double]): NDArray[Double] = map(a)(x => Math.acos(x))
  private def atanView(a: NDArray[Double]): NDArray[Double] = map(a)(x => Math.atan(x))
  private def sinhView(a: NDArray[Double]): NDArray[Double] = map(a)(x => Math.sinh(x))
  private def coshView(a: NDArray[Double]): NDArray[Double] = map(a)(x => Math.cosh(x))
  private def cbrtView(a: NDArray[Double]): NDArray[Double] = map(a)(x => Math.cbrt(x))
  private def expm1View(a: NDArray[Double]): NDArray[Double] = map(a)(x => Math.expm1(x))
  private def log10View(a: NDArray[Double]): NDArray[Double] = map(a)(x => Math.log10(x))
  private def log1pView(a: NDArray[Double]): NDArray[Double] = map(a)(x => Math.log1p(x))
  private def maximumViews(a: NDArray[Double], b: NDArray[Double]): NDArray[Double] =
    zip(a, b)((x, px, sx, y, py, sy, out, po, len) => run(x, px, sx, y, py, sy, out, po, 0, len)(Math.max(_, _)))
  private def minimumViews(a: NDArray[Double], b: NDArray[Double]): NDArray[Double] =
    zip(a, b)((x, px, sx, y, py, sy, out, po, len) => run(x, px, sx, y, py, sy, out, po, 0, len)(Math.min(_, _)))

  /** Throws unless `a` is contiguous. An in-place method then works on all of `a.data`, in whatever order it is. */
  private def checkContiguous(a: NDArray[Double]): Unit =
    if !a.isContiguous then throw InvalidNDArray("In-place ops require a contiguous NDArray")

  /** Throws unless the shapes are the same. `op` names the operation in the message. */
  private def checkSameShape(op: String, a: NDArray[Double], b: NDArray[Double]): Unit =
    if !sameShape(a.shape, b.shape) then
      throw ShapeMismatchException(
        s"$op requires same shape: [${a.shape.mkString(",")}] vs [${b.shape.mkString(",")}]. " +
          "Use broadcastTo or broadcastPair to align shapes first."
      )

  extension (a: NDArray[Double])

    /** Negates every element. The same as `neg`.
      *
      * {{{
      * -NDArray(Array(1.0, -2.5), Array(2)) // => [-1.0, 2.5]
      * }}}
      *
      * It binds more tightly than `**`, so `-a ** 2.0` squares `-a`, unlike in Python. Write `-(a ** 2.0)`.
      *
      * {{{
      * val a = NDArray(Array(1.0, 3.0), Array(2))
      * -a ** 2.0 // => [1.0, 9.0]
      * -(a ** 2.0) // => [-1.0, -9.0]
      * }}}
      */
    def unary_- : NDArray[Double] = NDArrayDoubleOps.neg(a)

    /** The sine of every element, in radians. An infinity gives NaN.
      *
      * {{{
      * NDArray(Array(0.0, 0.5), Array(2)).sin.toArray.map(x => (x * 1000).round) // => [0, 479]
      * }}}
      */
    def sin: NDArray[Double] =
      if a.isContiguous then mkNDArray(vecxt.doublearrays.sin(a.data), a.shape, a.strides, 0)
      else if worthCopying(a) then a.deepCopy.sin
      else sinView(a)

    /** The cosine of every element, in radians. An infinity gives NaN.
      *
      * {{{
      * NDArray(Array(0.0, 0.5), Array(2)).cos.toArray.map(x => (x * 1000).round) // => [1000, 878]
      * }}}
      */
    def cos: NDArray[Double] =
      if a.isContiguous then mkNDArray(vecxt.doublearrays.cos(a.data), a.shape, a.strides, 0)
      else if worthCopying(a) then a.deepCopy.cos
      else cosView(a)

    /** The tangent of every element, in radians. An infinity gives NaN.
      *
      * {{{
      * NDArray(Array(0.0, 0.5), Array(2)).tan.toArray.map(x => (x * 1000).round) // => [0, 546]
      * }}}
      */
    def tan: NDArray[Double] =
      if a.isContiguous then mkNDArray(vecxt.doublearrays.tan(a.data), a.shape, a.strides, 0)
      else if worthCopying(a) then a.deepCopy.tan
      else tanView(a)

    /** The arc sine of every element, in radians between -π/2 and π/2. An element outside -1 to 1 gives NaN.
      *
      * {{{
      * NDArray(Array(0.0, 1.0), Array(2)).asin.toArray.map(x => (x * 1000).round) // => [0, 1571]
      * NDArray(Array(2.0), Array(1)).asin // => [NaN]
      * }}}
      */
    def asin: NDArray[Double] =
      if a.isContiguous then mkNDArray(vecxt.doublearrays.asin(a.data), a.shape, a.strides, 0)
      else if worthCopying(a) then a.deepCopy.asin
      else asinView(a)

    /** The arc cosine of every element, in radians between 0 and π. An element outside -1 to 1 gives NaN.
      *
      * {{{
      * NDArray(Array(1.0, 0.0, -1.0), Array(3)).acos.toArray.map(x => (x * 1000).round) // => [0, 1571, 3142]
      * NDArray(Array(2.0), Array(1)).acos // => [NaN]
      * }}}
      */
    def acos: NDArray[Double] =
      if a.isContiguous then mkNDArray(vecxt.doublearrays.acos(a.data), a.shape, a.strides, 0)
      else if worthCopying(a) then a.deepCopy.acos
      else acosView(a)

    /** The arc tangent of every element, in radians between -π/2 and π/2.
      *
      * {{{
      * NDArray(Array(0.0, 1.0, -1.0), Array(3)).atan.toArray.map(x => (x * 1000).round) // => [0, 785, -785]
      * }}}
      */
    def atan: NDArray[Double] =
      if a.isContiguous then mkNDArray(vecxt.doublearrays.atan(a.data), a.shape, a.strides, 0)
      else if worthCopying(a) then a.deepCopy.atan
      else atanView(a)

    /** The hyperbolic sine of every element. It overflows to an infinity beyond about ±710.
      *
      * {{{
      * NDArray(Array(0.0, 1.0), Array(2)).sinh.toArray.map(x => (x * 1000).round) // => [0, 1175]
      * }}}
      */
    def sinh: NDArray[Double] =
      if a.isContiguous then mkNDArray(vecxt.doublearrays.sinh(a.data), a.shape, a.strides, 0)
      else if worthCopying(a) then a.deepCopy.sinh
      else sinhView(a)

    /** The hyperbolic cosine of every element. It overflows to infinity beyond about ±710.
      *
      * {{{
      * NDArray(Array(0.0, 1.0), Array(2)).cosh.toArray.map(x => (x * 1000).round) // => [1000, 1543]
      * }}}
      */
    def cosh: NDArray[Double] =
      if a.isContiguous then mkNDArray(vecxt.doublearrays.cosh(a.data), a.shape, a.strides, 0)
      else if worthCopying(a) then a.deepCopy.cosh
      else coshView(a)

    /** The cube root of every element. Unlike a fractional power, it takes negative elements.
      *
      * {{{
      * NDArray(Array(8.0, -27.0), Array(2)).cbrt.toArray.map(x => (x * 1000).round) // => [2000, -3000]
      * }}}
      */
    def cbrt: NDArray[Double] =
      if a.isContiguous then mkNDArray(vecxt.doublearrays.cbrt(a.data), a.shape, a.strides, 0)
      else if worthCopying(a) then a.deepCopy.cbrt
      else cbrtView(a)

    /** `exp(x) - 1` for every element. It stays accurate near 0, where working out `a.exp - 1` loses most digits.
      *
      * {{{
      * val a = NDArray(Array(1e-10), Array(1))
      * ((a.expm1 / a - 1.0).abs < 1e-9) // => [true]
      * (((a.exp - 1.0) / a - 1.0).abs < 1e-9) // => [false]
      * }}}
      */
    def expm1: NDArray[Double] =
      if a.isContiguous then mkNDArray(vecxt.doublearrays.expm1(a.data), a.shape, a.strides, 0)
      else if worthCopying(a) then a.deepCopy.expm1
      else expm1View(a)

    /** The base 10 logarithm of every element. The logarithm of zero is negative infinity, and of a negative number
      * NaN.
      *
      * {{{
      * NDArray(Array(1.0, 1000.0, 0.01), Array(3)).log10.toArray.map(x => (x * 1000).round) // => [0, 3000, -2000]
      * NDArray(Array(0.0, -1.0), Array(2)).log10 // => [-Infinity, NaN]
      * }}}
      */
    def log10: NDArray[Double] =
      if a.isContiguous then mkNDArray(vecxt.doublearrays.log10(a.data), a.shape, a.strides, 0)
      else if worthCopying(a) then a.deepCopy.log10
      else log10View(a)

    /** `log(1 + x)`, the natural logarithm, for every element. It stays accurate near 0, where `1 + x` would lose most
      * digits of `x`. An element of -1 gives negative infinity, and one below -1 NaN.
      *
      * {{{
      * NDArray(Array(0.0, 1.0), Array(2)).log1p.toArray.map(x => (x * 1000).round) // => [0, 693]
      * NDArray(Array(-1.0, -2.0), Array(2)).log1p // => [-Infinity, NaN]
      * }}}
      */
    def log1p: NDArray[Double] =
      if a.isContiguous then mkNDArray(vecxt.doublearrays.log1p(a.data), a.shape, a.strides, 0)
      else if worthCopying(a) then a.deepCopy.log1p
      else log1pView(a)

    /** Limits every element to the range `floor` to `ceil`.
      *
      * {{{
      * NDArray(Array(-1.0, 0.5, Double.NaN, 3.0), Array(4)).clamp(0.0, 1.0) // => [0.0, 0.5, NaN, 1.0]
      * }}}
      *
      * NaN stays NaN. `floor` must not be above `ceil`: this is not checked, and the result then differs between
      * platforms. On the JVM it even depends on the position of the element.
      */
    def clamp(floor: Double, ceil: Double): NDArray[Double] =
      if a.isContiguous then mkNDArray(vecxt.doublearrays.clamp(a.data)(floor, ceil), a.shape, a.strides, 0)
      else a.deepCopy.clamp(floor, ceil)

    /** The larger of each pair of elements, or NaN if either is NaN. A 0-d operand is compared with every element.
      *
      * {{{
      * val a = NDArray(Array(1.0, 5.0, 2.0), Array(3))
      * a.maximum(NDArray(Array(3.0, 2.0, Double.NaN), Array(3))) // => [3.0, 5.0, NaN]
      * a.maximum(NDArray.scalar(2.0)) // => [2.0, 5.0, 2.0]
      * }}}
      *
      * To compare with one number, wrap it in `NDArray.scalar`, as above. This is not `max`, which reduces an array to
      * its largest element. The result is dense and column-major.
      *
      * @throws vecxt.broadcast.ShapeMismatchException
      *   if the shapes differ and neither array is 0-d
      */
    def maximum(b: NDArray[Double]): NDArray[Double] =
      if a.ndim == 0 && b.ndim != 0 then maximumViews(a.broadcastTo(b.shape), b)
      else if b.ndim == 0 then maximumViews(a, b.broadcastTo(a.shape))
      else
        checkSameShape("maximum", a, b)
        maximumViews(a, b)

    /** The smaller of each pair of elements, or NaN if either is NaN. A 0-d operand is compared with every element.
      *
      * {{{
      * val a = NDArray(Array(1.0, 5.0, 2.0), Array(3))
      * a.minimum(NDArray(Array(3.0, 2.0, Double.NaN), Array(3))) // => [1.0, 2.0, NaN]
      * a.minimum(NDArray.scalar(2.0)) // => [1.0, 2.0, 2.0]
      * }}}
      *
      * To compare with one number, wrap it in `NDArray.scalar`, as above. This is not `min`, which reduces an array to
      * its smallest element. The result is dense and column-major.
      *
      * @throws vecxt.broadcast.ShapeMismatchException
      *   if the shapes differ and neither array is 0-d
      */
    def minimum(b: NDArray[Double]): NDArray[Double] =
      if a.ndim == 0 && b.ndim != 0 then minimumViews(a.broadcastTo(b.shape), b)
      else if b.ndim == 0 then minimumViews(a, b.broadcastTo(a.shape))
      else
        checkSameShape("minimum", a, b)
        minimumViews(a, b)

    // ── In place. The array must be contiguous. ────────────────────────────

    /** The absolute value of every element, in place. See `abs`.
      *
      * {{{
      * val a = NDArray(Array(1.5, -2.5), Array(2))
      * a.`abs!`
      * a // => [1.5, 2.5]
      * }}}
      *
      * @throws java.lang.UnsupportedOperationException
      *   if this array is not contiguous, as most slices are not
      */
    def `abs!`: Unit =
      checkContiguous(a)
      vecxt.doublearrays.`abs!`(a.data)
    end `abs!`

    /** `e` to the power of every element, in place. See `exp`.
      *
      * {{{
      * val a = NDArray(Array(0.0, Double.NegativeInfinity), Array(2))
      * a.`exp!`
      * a // => [1.0, 0.0]
      * }}}
      *
      * @throws java.lang.UnsupportedOperationException
      *   if this array is not contiguous, as most slices are not
      */
    def `exp!`: Unit =
      checkContiguous(a)
      vecxt.doublearrays.`exp!`(a.data)
    end `exp!`

    /** The natural logarithm of every element, in place. See `log`.
      *
      * {{{
      * val a = NDArray(Array(1.0, 0.0), Array(2))
      * a.`log!`
      * a // => [0.0, -Infinity]
      * }}}
      *
      * @throws java.lang.UnsupportedOperationException
      *   if this array is not contiguous, as most slices are not
      */
    def `log!`: Unit =
      checkContiguous(a)
      vecxt.doublearrays.`log!`(a.data)
    end `log!`

    /** The square root of every element, in place. See `sqrt`.
      *
      * {{{
      * val a = NDArray(Array(4.0, 2.25), Array(2))
      * a.`sqrt!`
      * a // => [2.0, 1.5]
      * }}}
      *
      * @throws java.lang.UnsupportedOperationException
      *   if this array is not contiguous, as most slices are not
      */
    def `sqrt!`: Unit =
      checkContiguous(a)
      vecxt.doublearrays.`sqrt!`(a.data)
    end `sqrt!`

    /** The hyperbolic tangent of every element, in place. See `tanh`.
      *
      * {{{
      * val a = NDArray(Array(0.0, 100.0), Array(2))
      * a.`tanh!`
      * a // => [0.0, 1.0]
      * }}}
      *
      * @throws java.lang.UnsupportedOperationException
      *   if this array is not contiguous, as most slices are not
      */
    def `tanh!`: Unit =
      checkContiguous(a)
      // Deliberately scalar: see `tanh` in `NDArrayDoubleOps`.
      var i = 0
      while i < a.data.length do
        a.data(i) = Math.tanh(a.data(i))
        i += 1
      end while
    end `tanh!`

    /** The logistic sigmoid of every element, `1 / (1 + exp(-x))`, in place. See `sigmoid`.
      *
      * {{{
      * val a = NDArray(Array(0.0, 1000.0), Array(2))
      * a.`sigmoid!`
      * a // => [0.5, 1.0]
      * }}}
      *
      * @throws java.lang.UnsupportedOperationException
      *   if this array is not contiguous, as most slices are not
      */
    def `sigmoid!`: Unit =
      checkContiguous(a)
      ArrayElementwise.`sigmoid!`(a.data)
    end `sigmoid!`

    /** The sine of every element, in radians, in place. See `sin`.
      *
      * {{{
      * val a = NDArray(Array(0.0, Double.PositiveInfinity), Array(2))
      * a.`sin!`
      * a // => [0.0, NaN]
      * }}}
      *
      * @throws java.lang.UnsupportedOperationException
      *   if this array is not contiguous, as most slices are not
      */
    def `sin!`: Unit =
      checkContiguous(a)
      vecxt.doublearrays.`sin!`(a.data)
    end `sin!`

    /** The cosine of every element, in radians, in place. See `cos`.
      *
      * {{{
      * val a = NDArray(Array(0.0, Double.PositiveInfinity), Array(2))
      * a.`cos!`
      * a // => [1.0, NaN]
      * }}}
      *
      * @throws java.lang.UnsupportedOperationException
      *   if this array is not contiguous, as most slices are not
      */
    def `cos!`: Unit =
      checkContiguous(a)
      vecxt.doublearrays.`cos!`(a.data)
    end `cos!`

    /** The tangent of every element, in radians, in place. See `tan`.
      *
      * {{{
      * val a = NDArray(Array(0.0, Double.PositiveInfinity), Array(2))
      * a.`tan!`
      * a // => [0.0, NaN]
      * }}}
      *
      * @throws java.lang.UnsupportedOperationException
      *   if this array is not contiguous, as most slices are not
      */
    def `tan!`: Unit =
      checkContiguous(a)
      vecxt.doublearrays.`tan!`(a.data)
    end `tan!`

    /** The arc sine of every element, in radians, in place. See `asin`.
      *
      * {{{
      * val a = NDArray(Array(0.0, 2.0), Array(2))
      * a.`asin!`
      * a // => [0.0, NaN]
      * }}}
      *
      * @throws java.lang.UnsupportedOperationException
      *   if this array is not contiguous, as most slices are not
      */
    def `asin!`: Unit =
      checkContiguous(a)
      vecxt.doublearrays.`asin!`(a.data)
    end `asin!`

    /** The arc cosine of every element, in radians, in place. See `acos`.
      *
      * {{{
      * val a = NDArray(Array(1.0, 2.0), Array(2))
      * a.`acos!`
      * a // => [0.0, NaN]
      * }}}
      *
      * @throws java.lang.UnsupportedOperationException
      *   if this array is not contiguous, as most slices are not
      */
    def `acos!`: Unit =
      checkContiguous(a)
      vecxt.doublearrays.`acos!`(a.data)
    end `acos!`

    /** The arc tangent of every element, in radians, in place. See `atan`.
      *
      * {{{
      * val a = NDArray(Array(0.0, Double.NaN), Array(2))
      * a.`atan!`
      * a // => [0.0, NaN]
      * }}}
      *
      * @throws java.lang.UnsupportedOperationException
      *   if this array is not contiguous, as most slices are not
      */
    def `atan!`: Unit =
      checkContiguous(a)
      vecxt.doublearrays.`atan!`(a.data)
    end `atan!`

    /** The hyperbolic sine of every element, in place. See `sinh`.
      *
      * {{{
      * val a = NDArray(Array(0.0, 1000.0), Array(2))
      * a.`sinh!`
      * a // => [0.0, Infinity]
      * }}}
      *
      * @throws java.lang.UnsupportedOperationException
      *   if this array is not contiguous, as most slices are not
      */
    def `sinh!`: Unit =
      checkContiguous(a)
      vecxt.doublearrays.`sinh!`(a.data)
    end `sinh!`

    /** The hyperbolic cosine of every element, in place. See `cosh`.
      *
      * {{{
      * val a = NDArray(Array(0.0, 1000.0), Array(2))
      * a.`cosh!`
      * a // => [1.0, Infinity]
      * }}}
      *
      * @throws java.lang.UnsupportedOperationException
      *   if this array is not contiguous, as most slices are not
      */
    def `cosh!`: Unit =
      checkContiguous(a)
      vecxt.doublearrays.`cosh!`(a.data)
    end `cosh!`

    /** The cube root of every element, in place. See `cbrt`.
      *
      * {{{
      * val a = NDArray(Array(0.0, 1.0), Array(2))
      * a.`cbrt!`
      * a // => [0.0, 1.0]
      * }}}
      *
      * @throws java.lang.UnsupportedOperationException
      *   if this array is not contiguous, as most slices are not
      */
    def `cbrt!`: Unit =
      checkContiguous(a)
      vecxt.doublearrays.`cbrt!`(a.data)
    end `cbrt!`

    /** `exp(x) - 1` for every element, accurate near 0, in place. See `expm1`.
      *
      * {{{
      * val a = NDArray(Array(0.0, Double.NegativeInfinity), Array(2))
      * a.`expm1!`
      * a // => [0.0, -1.0]
      * }}}
      *
      * @throws java.lang.UnsupportedOperationException
      *   if this array is not contiguous, as most slices are not
      */
    def `expm1!`: Unit =
      checkContiguous(a)
      vecxt.doublearrays.`expm1!`(a.data)
    end `expm1!`

    /** The base 10 logarithm of every element, in place. See `log10`.
      *
      * {{{
      * val a = NDArray(Array(1.0, 0.0), Array(2))
      * a.`log10!`
      * a // => [0.0, -Infinity]
      * }}}
      *
      * @throws java.lang.UnsupportedOperationException
      *   if this array is not contiguous, as most slices are not
      */
    def `log10!`: Unit =
      checkContiguous(a)
      vecxt.doublearrays.`log10!`(a.data)
    end `log10!`

    /** `log(1 + x)` for every element, accurate near 0, in place. See `log1p`.
      *
      * {{{
      * val a = NDArray(Array(0.0, -1.0), Array(2))
      * a.`log1p!`
      * a // => [0.0, -Infinity]
      * }}}
      *
      * @throws java.lang.UnsupportedOperationException
      *   if this array is not contiguous, as most slices are not
      */
    def `log1p!`: Unit =
      checkContiguous(a)
      vecxt.doublearrays.`log1p!`(a.data)
    end `log1p!`

    /** Limits every element to the range `floor` to `ceil`, in place. `floor` must not be above `ceil`, as for `clamp`.
      *
      * {{{
      * val a = NDArray(Array(-1.0, 0.5, 3.0), Array(3))
      * a.`clamp!`(0.0, 1.0)
      * a // => [0.0, 0.5, 1.0]
      * }}}
      *
      * @throws java.lang.UnsupportedOperationException
      *   if this array is not contiguous, as most slices are not
      */
    def `clamp!`(floor: Double, ceil: Double): Unit =
      checkContiguous(a)
      vecxt.doublearrays.`clamp!`(a.data)(floor, ceil)
    end `clamp!`
  end extension
end NDArrayDoubleMath
