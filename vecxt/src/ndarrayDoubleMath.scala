package vecxt

import vecxt.NDArrayElementwise.*
import vecxt.broadcast.*
import vecxt.ndarray.*
import vecxt.ndarrayOps.deepCopy

/** The rest of the elementwise functions on `NDArray[Double]`, so that it has the same ones as `Array[Double]`.
  * Arithmetic and the most used functions are in [[NDArrayDoubleOps]].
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

  private def checkContiguous(a: NDArray[Double]): Unit =
    if !a.isContiguous then throw new UnsupportedOperationException("In-place ops require a contiguous NDArray")

  private def checkSameShape(op: String, a: NDArray[Double], b: NDArray[Double]): Unit =
    if !sameShape(a.shape, b.shape) then
      throw ShapeMismatchException(
        s"$op requires same shape: [${a.shape.mkString(",")}] vs [${b.shape.mkString(",")}]. " +
          "Use broadcastTo or broadcastPair to align shapes first."
      )

  extension (a: NDArray[Double])

    /** Element-wise negation, as `neg`. */
    def unary_- : NDArray[Double] = NDArrayDoubleOps.neg(a)

    /** Element-wise sine. */
    def sin: NDArray[Double] =
      if a.isContiguous then mkNDArray(vecxt.doublearrays.sin(a.data), a.shape, a.strides, 0)
      else if worthCopying(a) then a.deepCopy.sin
      else sinView(a)

    /** Element-wise cosine. */
    def cos: NDArray[Double] =
      if a.isContiguous then mkNDArray(vecxt.doublearrays.cos(a.data), a.shape, a.strides, 0)
      else if worthCopying(a) then a.deepCopy.cos
      else cosView(a)

    /** Element-wise tangent. */
    def tan: NDArray[Double] =
      if a.isContiguous then mkNDArray(vecxt.doublearrays.tan(a.data), a.shape, a.strides, 0)
      else if worthCopying(a) then a.deepCopy.tan
      else tanView(a)

    /** Element-wise arc sine. */
    def asin: NDArray[Double] =
      if a.isContiguous then mkNDArray(vecxt.doublearrays.asin(a.data), a.shape, a.strides, 0)
      else if worthCopying(a) then a.deepCopy.asin
      else asinView(a)

    /** Element-wise arc cosine. */
    def acos: NDArray[Double] =
      if a.isContiguous then mkNDArray(vecxt.doublearrays.acos(a.data), a.shape, a.strides, 0)
      else if worthCopying(a) then a.deepCopy.acos
      else acosView(a)

    /** Element-wise arc tangent. */
    def atan: NDArray[Double] =
      if a.isContiguous then mkNDArray(vecxt.doublearrays.atan(a.data), a.shape, a.strides, 0)
      else if worthCopying(a) then a.deepCopy.atan
      else atanView(a)

    /** Element-wise hyperbolic sine. */
    def sinh: NDArray[Double] =
      if a.isContiguous then mkNDArray(vecxt.doublearrays.sinh(a.data), a.shape, a.strides, 0)
      else if worthCopying(a) then a.deepCopy.sinh
      else sinhView(a)

    /** Element-wise hyperbolic cosine. */
    def cosh: NDArray[Double] =
      if a.isContiguous then mkNDArray(vecxt.doublearrays.cosh(a.data), a.shape, a.strides, 0)
      else if worthCopying(a) then a.deepCopy.cosh
      else coshView(a)

    /** Element-wise cube root. */
    def cbrt: NDArray[Double] =
      if a.isContiguous then mkNDArray(vecxt.doublearrays.cbrt(a.data), a.shape, a.strides, 0)
      else if worthCopying(a) then a.deepCopy.cbrt
      else cbrtView(a)

    /** Element-wise `exp(x) - 1`, accurate near 0. */
    def expm1: NDArray[Double] =
      if a.isContiguous then mkNDArray(vecxt.doublearrays.expm1(a.data), a.shape, a.strides, 0)
      else if worthCopying(a) then a.deepCopy.expm1
      else expm1View(a)

    /** Element-wise base 10 logarithm. */
    def log10: NDArray[Double] =
      if a.isContiguous then mkNDArray(vecxt.doublearrays.log10(a.data), a.shape, a.strides, 0)
      else if worthCopying(a) then a.deepCopy.log10
      else log10View(a)

    /** Element-wise `log(1 + x)`, accurate near 0. */
    def log1p: NDArray[Double] =
      if a.isContiguous then mkNDArray(vecxt.doublearrays.log1p(a.data), a.shape, a.strides, 0)
      else if worthCopying(a) then a.deepCopy.log1p
      else log1pView(a)

    /** Limits every element to the range `floor` to `ceil`. */
    def clamp(floor: Double, ceil: Double): NDArray[Double] =
      if a.isContiguous then mkNDArray(vecxt.doublearrays.clamp(a.data)(floor, ceil), a.shape, a.strides, 0)
      else a.deepCopy.clamp(floor, ceil)

    /** The larger of each pair of elements, or NaN if either is NaN. A 0-d operand is compared with every element. */
    def maximum(b: NDArray[Double]): NDArray[Double] =
      if a.ndim == 0 && b.ndim != 0 then maximumViews(a.broadcastTo(b.shape), b)
      else if b.ndim == 0 then maximumViews(a, b.broadcastTo(a.shape))
      else
        checkSameShape("maximum", a, b)
        maximumViews(a, b)

    /** The smaller of each pair of elements, or NaN if either is NaN. A 0-d operand is compared with every element. */
    def minimum(b: NDArray[Double]): NDArray[Double] =
      if a.ndim == 0 && b.ndim != 0 then minimumViews(a.broadcastTo(b.shape), b)
      else if b.ndim == 0 then minimumViews(a, b.broadcastTo(a.shape))
      else
        checkSameShape("minimum", a, b)
        minimumViews(a, b)

    // ── In place. The array must be contiguous. ────────────────────────────

    def `abs!`: Unit =
      checkContiguous(a)
      vecxt.doublearrays.`abs!`(a.data)
    end `abs!`

    def `exp!`: Unit =
      checkContiguous(a)
      vecxt.doublearrays.`exp!`(a.data)
    end `exp!`

    def `log!`: Unit =
      checkContiguous(a)
      vecxt.doublearrays.`log!`(a.data)
    end `log!`

    def `sqrt!`: Unit =
      checkContiguous(a)
      vecxt.doublearrays.`sqrt!`(a.data)
    end `sqrt!`

    def `tanh!`: Unit =
      checkContiguous(a)
      // Deliberately scalar: see `tanh` in `NDArrayDoubleOps`.
      var i = 0
      while i < a.data.length do
        a.data(i) = Math.tanh(a.data(i))
        i += 1
      end while
    end `tanh!`

    def `sigmoid!`: Unit =
      checkContiguous(a)
      ArrayElementwise.`sigmoid!`(a.data)
    end `sigmoid!`

    def `sin!`: Unit =
      checkContiguous(a)
      vecxt.doublearrays.`sin!`(a.data)
    end `sin!`

    def `cos!`: Unit =
      checkContiguous(a)
      vecxt.doublearrays.`cos!`(a.data)
    end `cos!`

    def `tan!`: Unit =
      checkContiguous(a)
      vecxt.doublearrays.`tan!`(a.data)
    end `tan!`

    def `asin!`: Unit =
      checkContiguous(a)
      vecxt.doublearrays.`asin!`(a.data)
    end `asin!`

    def `acos!`: Unit =
      checkContiguous(a)
      vecxt.doublearrays.`acos!`(a.data)
    end `acos!`

    def `atan!`: Unit =
      checkContiguous(a)
      vecxt.doublearrays.`atan!`(a.data)
    end `atan!`

    def `sinh!`: Unit =
      checkContiguous(a)
      vecxt.doublearrays.`sinh!`(a.data)
    end `sinh!`

    def `cosh!`: Unit =
      checkContiguous(a)
      vecxt.doublearrays.`cosh!`(a.data)
    end `cosh!`

    def `cbrt!`: Unit =
      checkContiguous(a)
      vecxt.doublearrays.`cbrt!`(a.data)
    end `cbrt!`

    def `expm1!`: Unit =
      checkContiguous(a)
      vecxt.doublearrays.`expm1!`(a.data)
    end `expm1!`

    def `log10!`: Unit =
      checkContiguous(a)
      vecxt.doublearrays.`log10!`(a.data)
    end `log10!`

    def `log1p!`: Unit =
      checkContiguous(a)
      vecxt.doublearrays.`log1p!`(a.data)
    end `log1p!`

    def `clamp!`(floor: Double, ceil: Double): Unit =
      checkContiguous(a)
      vecxt.doublearrays.`clamp!`(a.data)(floor, ceil)
    end `clamp!`
  end extension
end NDArrayDoubleMath
