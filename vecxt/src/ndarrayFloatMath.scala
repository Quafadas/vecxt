package vecxt

import scala.annotation.targetName

import vecxt.NDArrayElementwise.*
import vecxt.broadcast.*
import vecxt.ndarray.*
import vecxt.ndarrayOps.deepCopy

/** The rest of the elementwise functions on `NDArray[Float]`, so that it has the same ones as `Array[Float]`.
  * Arithmetic and the most used functions are in [[NDArrayFloatOps]].
  */
object NDArrayFloatMath:
  export vecxt.NDArrayFloatMathGuards.*

  // One method for each operation, so that each has loops of its own (see `NDArrayElementwise`).
  private def tanView(a: NDArray[Float]): NDArray[Float] = map(a)(x => Math.tan(x).toFloat)
  private def asinView(a: NDArray[Float]): NDArray[Float] = map(a)(x => Math.asin(x).toFloat)
  private def acosView(a: NDArray[Float]): NDArray[Float] = map(a)(x => Math.acos(x).toFloat)
  private def sinhView(a: NDArray[Float]): NDArray[Float] = map(a)(x => Math.sinh(x).toFloat)
  private def coshView(a: NDArray[Float]): NDArray[Float] = map(a)(x => Math.cosh(x).toFloat)
  private def cbrtView(a: NDArray[Float]): NDArray[Float] = map(a)(x => Math.cbrt(x).toFloat)
  private def expm1View(a: NDArray[Float]): NDArray[Float] = map(a)(x => Math.expm1(x).toFloat)
  private def log10View(a: NDArray[Float]): NDArray[Float] = map(a)(x => Math.log10(x).toFloat)
  private def log1pView(a: NDArray[Float]): NDArray[Float] = map(a)(x => Math.log1p(x).toFloat)
  private def maximumViews(a: NDArray[Float], b: NDArray[Float]): NDArray[Float] =
    zip(a, b)((x, px, sx, y, py, sy, out, po, len) => run(x, px, sx, y, py, sy, out, po, 0, len)(Math.max(_, _)))
  private def minimumViews(a: NDArray[Float], b: NDArray[Float]): NDArray[Float] =
    zip(a, b)((x, px, sx, y, py, sy, out, po, len) => run(x, px, sx, y, py, sy, out, po, 0, len)(Math.min(_, _)))

  private def checkContiguous(a: NDArray[Float]): Unit =
    if !a.isContiguous then throw InvalidNDArray("In-place ops require a contiguous NDArray")

  private def checkSameShape(op: String, a: NDArray[Float], b: NDArray[Float]): Unit =
    if !sameShape(a.shape, b.shape) then
      throw ShapeMismatchException(
        s"$op requires same shape: [${a.shape.mkString(",")}] vs [${b.shape.mkString(",")}]. " +
          "Use broadcastTo or broadcastPair to align shapes first."
      )

  extension (a: NDArray[Float])

    /** Element-wise negation, as `neg`. */
    @targetName("ndFloatUnaryMinus")
    def unary_- : NDArray[Float] = NDArrayFloatOps.neg(a)

    /** Element-wise tangent. */
    @targetName("ndFloatTan")
    def tan: NDArray[Float] =
      if a.isContiguous then mkNDArray(vecxt.floatarrays.tan(a.data), a.shape, a.strides, 0)
      else if worthCopying(a) then a.deepCopy.tan
      else tanView(a)

    /** Element-wise arc sine. */
    @targetName("ndFloatAsin")
    def asin: NDArray[Float] =
      if a.isContiguous then mkNDArray(vecxt.floatarrays.asin(a.data), a.shape, a.strides, 0)
      else if worthCopying(a) then a.deepCopy.asin
      else asinView(a)

    /** Element-wise arc cosine. */
    @targetName("ndFloatAcos")
    def acos: NDArray[Float] =
      if a.isContiguous then mkNDArray(vecxt.floatarrays.acos(a.data), a.shape, a.strides, 0)
      else if worthCopying(a) then a.deepCopy.acos
      else acosView(a)

    /** Element-wise hyperbolic sine. */
    @targetName("ndFloatSinh")
    def sinh: NDArray[Float] =
      if a.isContiguous then mkNDArray(vecxt.floatarrays.sinh(a.data), a.shape, a.strides, 0)
      else if worthCopying(a) then a.deepCopy.sinh
      else sinhView(a)

    /** Element-wise hyperbolic cosine. */
    @targetName("ndFloatCosh")
    def cosh: NDArray[Float] =
      if a.isContiguous then mkNDArray(vecxt.floatarrays.cosh(a.data), a.shape, a.strides, 0)
      else if worthCopying(a) then a.deepCopy.cosh
      else coshView(a)

    /** Element-wise cube root. */
    @targetName("ndFloatCbrt")
    def cbrt: NDArray[Float] =
      if a.isContiguous then mkNDArray(vecxt.floatarrays.cbrt(a.data), a.shape, a.strides, 0)
      else if worthCopying(a) then a.deepCopy.cbrt
      else cbrtView(a)

    /** Element-wise `exp(x) - 1`, accurate near 0. */
    @targetName("ndFloatExpm1")
    def expm1: NDArray[Float] =
      if a.isContiguous then mkNDArray(vecxt.floatarrays.expm1(a.data), a.shape, a.strides, 0)
      else if worthCopying(a) then a.deepCopy.expm1
      else expm1View(a)

    /** Element-wise base 10 logarithm. */
    @targetName("ndFloatLog10")
    def log10: NDArray[Float] =
      if a.isContiguous then mkNDArray(vecxt.floatarrays.log10(a.data), a.shape, a.strides, 0)
      else if worthCopying(a) then a.deepCopy.log10
      else log10View(a)

    /** Element-wise `log(1 + x)`, accurate near 0. */
    @targetName("ndFloatLog1p")
    def log1p: NDArray[Float] =
      if a.isContiguous then mkNDArray(vecxt.floatarrays.log1p(a.data), a.shape, a.strides, 0)
      else if worthCopying(a) then a.deepCopy.log1p
      else log1pView(a)

    /** Limits every element to the range `floor` to `ceil`. If either is NaN, so is every element. */
    @targetName("ndFloatClamp")
    def clamp(floor: Float, ceil: Float): NDArray[Float] =
      if a.isContiguous then mkNDArray(vecxt.floatarrays.clamp(a.data)(floor, ceil), a.shape, a.strides, 0)
      else a.deepCopy.clamp(floor, ceil)

    /** The larger of each pair of elements, or NaN if either is NaN. A 0-d operand is compared with every element. */
    @targetName("ndFloatMaximum")
    def maximum(b: NDArray[Float]): NDArray[Float] =
      if a.ndim == 0 && b.ndim != 0 then maximumViews(a.broadcastTo(b.shape), b)
      else if b.ndim == 0 then maximumViews(a, b.broadcastTo(a.shape))
      else
        checkSameShape("maximum", a, b)
        maximumViews(a, b)

    /** The smaller of each pair of elements, or NaN if either is NaN. A 0-d operand is compared with every element. */
    @targetName("ndFloatMinimum")
    def minimum(b: NDArray[Float]): NDArray[Float] =
      if a.ndim == 0 && b.ndim != 0 then minimumViews(a.broadcastTo(b.shape), b)
      else if b.ndim == 0 then minimumViews(a, b.broadcastTo(a.shape))
      else
        checkSameShape("minimum", a, b)
        minimumViews(a, b)

    // ── In place. The array must be contiguous. ────────────────────────────

    @targetName("ndFloatAbsInPlace")
    def `abs!`: Unit =
      checkContiguous(a)
      vecxt.floatarrays.`abs!`(a.data)
    end `abs!`

    @targetName("ndFloatExpInPlace")
    def `exp!`: Unit =
      checkContiguous(a)
      vecxt.floatarrays.`exp!`(a.data)
    end `exp!`

    @targetName("ndFloatLogInPlace")
    def `log!`: Unit =
      checkContiguous(a)
      vecxt.floatarrays.`log!`(a.data)
    end `log!`

    @targetName("ndFloatSqrtInPlace")
    def `sqrt!`: Unit =
      checkContiguous(a)
      vecxt.floatarrays.`sqrt!`(a.data)
    end `sqrt!`

    @targetName("ndFloatTanhInPlace")
    def `tanh!`: Unit =
      checkContiguous(a)
      vecxt.floatarrays.`tanh!`(a.data)
    end `tanh!`

    @targetName("ndFloatSigmoidInPlace")
    def `sigmoid!`: Unit =
      checkContiguous(a)
      ArrayElementwise.`sigmoid!`(a.data)
    end `sigmoid!`

    @targetName("ndFloatSinInPlace")
    def `sin!`: Unit =
      checkContiguous(a)
      vecxt.floatarrays.`sin!`(a.data)
    end `sin!`

    @targetName("ndFloatCosInPlace")
    def `cos!`: Unit =
      checkContiguous(a)
      vecxt.floatarrays.`cos!`(a.data)
    end `cos!`

    @targetName("ndFloatTanInPlace")
    def `tan!`: Unit =
      checkContiguous(a)
      vecxt.floatarrays.`tan!`(a.data)
    end `tan!`

    @targetName("ndFloatAsinInPlace")
    def `asin!`: Unit =
      checkContiguous(a)
      vecxt.floatarrays.`asin!`(a.data)
    end `asin!`

    @targetName("ndFloatAcosInPlace")
    def `acos!`: Unit =
      checkContiguous(a)
      vecxt.floatarrays.`acos!`(a.data)
    end `acos!`

    @targetName("ndFloatAtanInPlace")
    def `atan!`: Unit =
      checkContiguous(a)
      vecxt.floatarrays.`atan!`(a.data)
    end `atan!`

    @targetName("ndFloatSinhInPlace")
    def `sinh!`: Unit =
      checkContiguous(a)
      vecxt.floatarrays.`sinh!`(a.data)
    end `sinh!`

    @targetName("ndFloatCoshInPlace")
    def `cosh!`: Unit =
      checkContiguous(a)
      vecxt.floatarrays.`cosh!`(a.data)
    end `cosh!`

    @targetName("ndFloatCbrtInPlace")
    def `cbrt!`: Unit =
      checkContiguous(a)
      vecxt.floatarrays.`cbrt!`(a.data)
    end `cbrt!`

    @targetName("ndFloatExpm1InPlace")
    def `expm1!`: Unit =
      checkContiguous(a)
      vecxt.floatarrays.`expm1!`(a.data)
    end `expm1!`

    @targetName("ndFloatLog10InPlace")
    def `log10!`: Unit =
      checkContiguous(a)
      vecxt.floatarrays.`log10!`(a.data)
    end `log10!`

    @targetName("ndFloatLog1pInPlace")
    def `log1p!`: Unit =
      checkContiguous(a)
      vecxt.floatarrays.`log1p!`(a.data)
    end `log1p!`

    @targetName("ndFloatClampInPlace")
    def `clamp!`(floor: Float, ceil: Float): Unit =
      checkContiguous(a)
      vecxt.floatarrays.`clamp!`(a.data)(floor, ceil)
    end `clamp!`
  end extension
end NDArrayFloatMath
