package vecxt

import scala.reflect.ClassTag
import scala.scalanative.unsafe.*

import org.ekrich.blas.unsafe.*

import vecxt.BooleanArrays.trues
import vecxt.matrix.Matrix

/** Arithmetic, elementwise functions, statistics and comparisons for `Array[Float]`, as extension methods.
  *
  * `import vecxt.all.*` brings them into scope. These conventions hold throughout:
  *
  *   - A name ending in `!`, or an operator ending in `=` such as `+=`, changes the array in place and returns nothing.
  *     The comparisons, such as `>=` and `=:=`, are the exceptions. Every other method returns a new array and leaves
  *     its arguments alone.
  *   - Operators between two arrays need equal lengths, and throw [[VectorDimensionMismatch]] otherwise.
  *   - NaN never causes an exception. Arithmetic passes it on, and a method that treats it differently says so.
  *
  * Reductions such as [[sum]] accumulate in `Double` and round to `Float` once, at the end. The JVM accumulates in
  * `Float`, so its last digits can differ. [[dot]] and [[norm]] call BLAS in single precision.
  *
  * {{{
  * val v = Array[Float](1, 2, 3)
  * v * 2f + 1f // => [3.0, 5.0, 7.0]
  * v += 10f
  * v // => [11.0, 12.0, 13.0]
  * v.mean // => 12.0
  * }}}
  */
object floatarrays:
  // export vecxt.JsNativeFloatArrays.*

  extension (f: Float)
    /** Divides the scalar by each element. Division by zero gives an infinity, or NaN for `0f / 0f`.
      *
      * The scalar must be a `Float`: `6 / v` does not compile, although the array on the left accepts an `Int` literal.
      *
      * {{{
      * 6f / Array[Float](1, 2, 0) // => [6.0, 3.0, Infinity]
      * }}}
      */
    def /(arr: Array[Float]) =
      val out = new Array[Float](arr.length)
      var i = 0

      while i < arr.length do
        out(i) = f / arr(i)
        i = i + 1
      end while
      out
    end /

    /** Adds the scalar to each element. The same as `arr + f`.
      *
      * {{{
      * 10f + Array[Float](1, 2, 3) // => [11.0, 12.0, 13.0]
      * }}}
      */
    def +(arr: Array[Float]) =
      val out = new Array[Float](arr.length)
      var i = 0

      while i < arr.length do
        out(i) = f + arr(i)
        i = i + 1
      end while
      out
    end +

    /** Subtracts each element from the scalar.
      *
      * {{{
      * 10f - Array[Float](1, 2, 3) // => [9.0, 8.0, 7.0]
      * }}}
      */
    def -(arr: Array[Float]) =
      val out = new Array[Float](arr.length)
      var i = 0

      while i < arr.length do
        out(i) = f - arr(i)
        i = i + 1
      end while
      out
    end -

    /** Multiplies each element by the scalar. The same as `arr * f`.
      *
      * The scalar must be a `Float`: `2 * v` does not compile, although the array on the left accepts an `Int` literal.
      *
      * {{{
      * 2f * Array[Float](1, 2, 3) // => [2.0, 4.0, 6.0]
      * }}}
      */
    def *(arr: Array[Float]) =
      val out = new Array[Float](arr.length)
      var i = 0

      while i < arr.length do
        out(i) = f * arr(i)
        i = i + 1
      end while
      out
    end *

  end extension

  extension (vec: Array[Float])

    /** Raises every element below `min` to `min`, so that `min` is the smallest value left.
      *
      * A NaN element stays NaN, and a NaN `min` makes every element NaN.
      *
      * {{{
      * Array[Float](1, 5, 3).clampMin(2f) // => [2.0, 5.0, 3.0]
      * }}}
      */
    def clampMin(min: Float): Array[Float] =
      val n = vec.length
      val res = Array.ofDim[Float](n)

      var i = 0
      while i < n do
        res(i) = math.max(vec(i), min)
        i += 1
      end while
      res
    end clampMin

    /** Raises every element below `min` to `min`, in place. The JVM calls this `minClamp!`. See [[clampMin]] for NaN.
      *
      * {{{
      * val v = Array[Float](1, 5, 3)
      * v.`clampMin!`(2f)
      * v // => [2.0, 5.0, 3.0]
      * }}}
      */
    def `clampMin!`(min: Float): Unit =
      var i = 0
      while i < vec.length do
        vec(i) = math.max(vec(i), min)
        i += 1
      end while
    end `clampMin!`

    /** The same as [[clampMax]]: the argument is the largest value allowed.
      *
      * {{{
      * Array[Float](1, 5, 3).maxClamp(4f) // => [1.0, 4.0, 3.0]
      * }}}
      */
    def maxClamp(max: Float): Array[Float] = clampMax(max)

    /** The same as [[clampMin]]: the argument is the smallest value allowed.
      *
      * {{{
      * Array[Float](1, 5, 3).minClamp(2f) // => [2.0, 5.0, 3.0]
      * }}}
      */
    def minClamp(min: Float): Array[Float] = clampMin(min)

    /** Lowers every element above `max` to `max`, so that `max` is the largest value left.
      *
      * A NaN element stays NaN, and a NaN `max` makes every element NaN.
      *
      * {{{
      * Array[Float](1, 5, 3).clampMax(4f) // => [1.0, 4.0, 3.0]
      * }}}
      */
    def clampMax(max: Float): Array[Float] =
      val n = vec.length
      val res = Array.ofDim[Float](n)

      var i = 0
      while i < n do
        res(i) = math.min(vec(i), max)
        i += 1
      end while
      res
    end clampMax

    /** Lowers every element above `max` to `max`, in place. The JVM calls this `maxClamp!`. See [[clampMax]] for NaN.
      *
      * {{{
      * val v = Array[Float](1, 5, 3)
      * v.`clampMax!`(4f)
      * v // => [1.0, 4.0, 3.0]
      * }}}
      */
    def `clampMax!`(max: Float): Unit =
      var i = 0
      while i < vec.length do
        vec(i) = math.min(vec(i), max)
        i += 1
      end while
    end `clampMax!`

    /** Limits every element to the range from `min` to `max`, both included.
      *
      * `min` must not be greater than `max`. This is not checked, and every element then becomes `max`. A NaN element
      * stays NaN, and a NaN bound makes every element NaN.
      *
      * {{{
      * Array[Float](1, 5, 3).clamp(2f, 4f) // => [2.0, 4.0, 3.0]
      * }}}
      */
    def clamp(min: Float, max: Float): Array[Float] =
      val n = vec.length
      val res = Array.ofDim[Float](n)

      var i = 0
      while i < n do
        res(i) = math.min(math.max(vec(i), min), max)
        i += 1
      end while
      res
    end clamp

    /** Limits every element to the range from `min` to `max`, in place. See [[clamp]] for NaN and for bounds in the
      * wrong order.
      *
      * {{{
      * val v = Array[Float](1, 5, 3)
      * v.`clamp!`(2f, 4f)
      * v // => [2.0, 4.0, 3.0]
      * }}}
      */
    def `clamp!`(min: Float, max: Float): Unit =
      var i = 0
      while i < vec.length do
        vec(i) = math.min(math.max(vec(i), min), max)
        i += 1
      end while
    end `clamp!`

    /** Index of the maximum element (first occurrence), or -1 if empty. NaN follows numpy: the index of the first NaN.
      *
      * {{{
      * Array[Float](1, 5, 5, 1).argmax // => 1
      * Array[Float](1, 5, Float.NaN).argmax // => 2
      * Array.empty[Float].argmax // => -1
      * }}}
      */
    def argmax: Int =
      val n = vec.length
      if n == 0 then return -1
      end if
      var bestIdx = 0
      var bestVal = Float.NegativeInfinity
      var i = 0
      while i < n do
        val x = vec(i)
        if !(x <= bestVal) then // a strictly better value, or NaN
          if x != x then return i
          end if
          bestVal = x
          bestIdx = i
        end if
        i += 1
      end while
      bestIdx
    end argmax

    /** Index of the minimum element (first occurrence), or -1 if empty. NaN follows numpy: the index of the first NaN.
      *
      * {{{
      * Array[Float](1, 5, 5, 1).argmin // => 0
      * Array[Float](1, 5, Float.NaN).argmin // => 2
      * Array.empty[Float].argmin // => -1
      * }}}
      */
    def argmin: Int =
      val n = vec.length
      if n == 0 then return -1
      end if
      var bestIdx = 0
      var bestVal = Float.PositiveInfinity
      var i = 0
      while i < n do
        val x = vec(i)
        if !(x >= bestVal) then // a strictly better value, or NaN
          if x != x then return i
          end if
          bestVal = x
          bestIdx = i
        end if
        i += 1
      end while
      bestIdx
    end argmin

    /** The smallest element. The kernel behind [[min]], with the same results. On this platform it is a scalar loop,
      * despite the name.
      *
      * {{{
      * Array[Float](4, 1, 3).minSIMD // => 1.0
      * }}}
      */
    def minSIMD: Float = FloatExtrema.min(vec)

    /** The largest element. The kernel behind [[max]], with the same results. On this platform it is a scalar loop,
      * despite the name.
      *
      * {{{
      * Array[Float](1, 5, 3).maxSIMD // => 5.0
      * }}}
      */
    def maxSIMD: Float = FloatExtrema.max(vec)

    /** The smallest element. NaN if any element is NaN, and positive infinity if the array is empty.
      *
      * {{{
      * Array[Float](4, 1, 3).min // => 1.0
      * Array[Float](1, Float.NaN).min // => NaN
      * Array.empty[Float].min // => Infinity
      * }}}
      */
    def min: Float = minSIMD

    /** The largest element. NaN if any element is NaN, and negative infinity if the array is empty.
      *
      * {{{
      * Array[Float](1, 5, 3).max // => 5.0
      * Array[Float](1, Float.NaN).max // => NaN
      * Array.empty[Float].max // => -Infinity
      * }}}
      */
    def max: Float = maxSIMD

    /** The sum of the elements. The kernel behind [[sum]], with the same results. On this platform it is a scalar loop,
      * despite the name.
      *
      * {{{
      * Array[Float](1, 2, 3).sumSIMD // => 6.0
      * }}}
      */
    def sumSIMD: Float = JsNativeReductions.sumF(vec).toFloat

    /** The sum of the elements, or 0 if the array is empty.
      *
      * The additions are in `Double`, and the total is rounded to `Float` once. The JVM adds in `Float`, so it can lose
      * small elements next to a large total.
      *
      * {{{
      * Array[Float](1, 2, 3).sum // => 6.0
      * Array[Float](16777216f, 1, 1).sum == 16777218f // => true
      * }}}
      */
    def sum: Float = sumSIMD

    /** The product of the elements, or 1 if the array is empty.
      *
      * The multiplications are in `Double`, and the result is rounded to `Float` once. vecxt does not define `product`
      * for `Array[Float]` on this platform, so `vec.product` is the slower method of the Scala standard library. That
      * one multiplies in `Float`, and can overflow part way.
      *
      * {{{
      * Array[Float](2, 3, 4).productSIMD // => 24.0
      * Array[Float](1e30f, 1e30f, 1e-30f, 1e-30f).productSIMD // => 1.0
      * Array[Float](1e30f, 1e30f, 1e-30f, 1e-30f).product // => Infinity
      * }}}
      */
    def productSIMD: Float = JsNativeReductions.productF(vec).toFloat

    // inline def product: Float = productSIMD

    /** Raises each element to `power`, in place. See `**` for the special cases.
      *
      * {{{
      * val v = Array[Float](1, 2, 3)
      * v.`**!`(2f)
      * v // => [1.0, 4.0, 9.0]
      * }}}
      */
    def `**!`(power: Float): Unit = PowerKernel(vec, power, vec)

    /** Raises each element to `power`.
      *
      * A power of 0 gives 1 for every element, NaN included. A negative element with a fractional power gives NaN.
      * Powers 0, 1, 2 and 3 avoid the general power function, so they are much cheaper than the others.
      *
      * `**` has the same precedence as `*` and groups to the left, so `2f * v ** 2f` is `(2f * v) ** 2f`. Write
      * `2f * (v ** 2f)`.
      *
      * {{{
      * val v = Array[Float](1, 2, 3)
      * v ** 2f // => [1.0, 4.0, 9.0]
      * 2f * (v ** 2f) // => [2.0, 8.0, 18.0]
      * 2f * v ** 2f // => [4.0, 16.0, 36.0]
      * Array[Float](-8, Float.NaN) ** 0f // => [1.0, 1.0]
      * }}}
      */
    def **(power: Float): Array[Float] =
      val out = new Array[Float](vec.length)
      PowerKernel(vec, power, out)
      out
    end **

    /** Replaces each element `x` with `x * multiply + add`, in place. See [[fma]] for how it rounds.
      *
      * {{{
      * val v = Array[Float](1, 2, 3)
      * v.`fma!`(2f, 10f)
      * v // => [12.0, 14.0, 16.0]
      * }}}
      */
    def `fma!`(multiply: Float, add: Float): Unit =
      var i = 0
      while i < vec.length do
        vec(i) = (vec(i) * multiply + add)
        i += 1
      end while
    end `fma!`

    /** Returns `x * multiply + add` for each element `x`.
      *
      * The product is rounded before the addition, so this is not a fused multiply-add. The JVM rounds once, so the
      * last digit can differ there.
      *
      * {{{
      * Array[Float](1, 2, 3).fma(2f, 10f) // => [12.0, 14.0, 16.0]
      * Array[Float](3).fma(1f / 3f, -1f).head == 0f // => true
      * }}}
      */
    def fma(multiply: Float, add: Float): Array[Float] =
      val newVec = Array.ofDim[Float](vec.length)
      var i = 0
      while i < vec.length do
        newVec(i) = (vec(i) * multiply + add)
        i += 1
      end while
      newVec
    end fma

    /** Applies `op` in `Double` to each element and rounds the result to `Float`, into a new array. */
    private inline def applyUnaryOp(inline op: Double => Double): Array[Float] =
      val newVec = Array.ofDim[Float](vec.length)
      var i = 0
      while i < vec.length do
        newVec(i) = op(vec(i).toDouble).toFloat
        i += 1
      end while
      newVec
    end applyUnaryOp

    /** As `applyUnaryOp`, but overwrites `vec`. */
    private inline def applyUnaryOpInPlace(inline op: Double => Double): Unit =
      var i = 0
      while i < vec.length do
        vec(i) = op(vec(i).toDouble).toFloat
        i += 1
      end while
    end applyUnaryOpInPlace

    /** Returns the absolute value of each element.
      *
      * {{{
      * Array[Float](-3, 0, 2).abs // => [3.0, 0.0, 2.0]
      * }}}
      */
    def abs: Array[Float] =
      val newVec = Array.ofDim[Float](vec.length)
      var i = 0
      while i < vec.length do
        newVec(i) = Math.abs(vec(i))
        i += 1
      end while
      newVec
    end abs

    /** Replaces each element with its absolute value, in place. See [[abs]].
      *
      * {{{
      * val v = Array[Float](-3, 0, 2)
      * v.`abs!`
      * v // => [3.0, 0.0, 2.0]
      * }}}
      */
    def `abs!`: Unit =
      var i = 0
      while i < vec.length do
        vec(i) = Math.abs(vec(i))
        i += 1
      end while
    end `abs!`

    /** Returns `e` raised to each element. It overflows to infinity from about 88.7. To add up exponentials, use
      * [[logSumExp]], which does not.
      *
      * {{{
      * Array[Float](0, 100).exp // => [1.0, Infinity]
      * }}}
      */
    def exp: Array[Float] =
      applyUnaryOp(Math.exp)

    /** Replaces each element with `e` raised to it, in place. See [[exp]].
      *
      * {{{
      * val v = Array[Float](0, 100)
      * v.`exp!`
      * v // => [1.0, Infinity]
      * }}}
      */
    def `exp!`: Unit =
      applyUnaryOpInPlace(Math.exp)

    /** Returns `exp(x) - 1` for each element `x`. It is accurate near zero, where subtracting 1 from [[exp]] loses
      * every digit.
      *
      * {{{
      * Array[Float](0, -100).expm1 // => [0.0, -1.0]
      * Array[Float](1e-10f).expm1.head == 1e-10f // => true
      * Array[Float](1e-10f).exp - 1f // => [0.0]
      * }}}
      */
    def expm1: Array[Float] =
      applyUnaryOp(Math.expm1)

    /** Replaces each element `x` with `exp(x) - 1`, in place. See [[expm1]].
      *
      * {{{
      * val v = Array[Float](0, -100)
      * v.`expm1!`
      * v // => [0.0, -1.0]
      * }}}
      */
    def `expm1!`: Unit =
      applyUnaryOpInPlace(Math.expm1)

    /** Returns the natural logarithm of each element. Zero gives negative infinity, and a negative value gives NaN.
      *
      * {{{
      * Array[Float](1, 0, -1).log // => [0.0, -Infinity, NaN]
      * }}}
      */
    def log: Array[Float] =
      applyUnaryOp(Math.log)

    /** Replaces each element with its natural logarithm, in place. See [[log]].
      *
      * {{{
      * val v = Array[Float](1, 0, -1)
      * v.`log!`
      * v // => [0.0, -Infinity, NaN]
      * }}}
      */
    def `log!`: Unit =
      applyUnaryOpInPlace(Math.log)

    /** Returns the base 10 logarithm of each element. Zero gives negative infinity, and a negative value gives NaN.
      *
      * {{{
      * Array[Float](1, 100, 0).log10 // => [0.0, 2.0, -Infinity]
      * }}}
      */
    def log10: Array[Float] =
      applyUnaryOp(Math.log10)

    /** Replaces each element with its base 10 logarithm, in place. See [[log10]].
      *
      * {{{
      * val v = Array[Float](1, 100, 0)
      * v.`log10!`
      * v // => [0.0, 2.0, -Infinity]
      * }}}
      */
    def `log10!`: Unit =
      applyUnaryOpInPlace(Math.log10)

    /** Returns `log(1 + x)`, the natural logarithm, for each element `x`. It is accurate near zero, where adding 1
      * first loses digits. -1 gives negative infinity, and anything less gives NaN.
      *
      * {{{
      * Array[Float](0, -1, -2).log1p // => [0.0, -Infinity, NaN]
      * Array[Float](1e-10f).log1p.head == 1e-10f // => true
      * }}}
      */
    def log1p: Array[Float] =
      applyUnaryOp(Math.log1p)

    /** Replaces each element `x` with `log(1 + x)`, in place. See [[log1p]].
      *
      * {{{
      * val v = Array[Float](0, -1, -2)
      * v.`log1p!`
      * v // => [0.0, -Infinity, NaN]
      * }}}
      */
    def `log1p!`: Unit =
      applyUnaryOpInPlace(Math.log1p)

    /** Returns the square root of each element. A negative value gives NaN.
      *
      * {{{
      * Array[Float](4, 9, -1).sqrt // => [2.0, 3.0, NaN]
      * }}}
      */
    def sqrt: Array[Float] =
      applyUnaryOp(Math.sqrt)

    /** Replaces each element with its square root, in place. See [[sqrt]].
      *
      * {{{
      * val v = Array[Float](4, 9, -1)
      * v.`sqrt!`
      * v // => [2.0, 3.0, NaN]
      * }}}
      */
    def `sqrt!`: Unit =
      applyUnaryOpInPlace(Math.sqrt)

    /** Returns the cube root of each element. Negative values are allowed, unlike `** (1f / 3f)`, which gives NaN for
      * them.
      *
      * {{{
      * Array[Float](-8, 27).cbrt // => [-2.0, 3.0]
      * }}}
      */
    def cbrt: Array[Float] =
      applyUnaryOp(Math.cbrt)

    /** Replaces each element with its cube root, in place. See [[cbrt]].
      *
      * {{{
      * val v = Array[Float](-8, 27)
      * v.`cbrt!`
      * v // => [-2.0, 3.0]
      * }}}
      */
    def `cbrt!`: Unit =
      applyUnaryOpInPlace(Math.cbrt)

    /** Returns the sine of each element, taken in radians.
      *
      * {{{
      * Array[Float](0, (Math.PI / 2).toFloat).sin // => [0.0, 1.0]
      * }}}
      */
    def sin: Array[Float] =
      applyUnaryOp(Math.sin)

    /** Replaces each element with its sine, taken in radians, in place. See [[sin]].
      *
      * {{{
      * val v = Array[Float](0, (Math.PI / 2).toFloat)
      * v.`sin!`
      * v // => [0.0, 1.0]
      * }}}
      */
    def `sin!`: Unit =
      applyUnaryOpInPlace(Math.sin)

    /** Returns the hyperbolic sine of each element. It overflows to infinity from about 89.4.
      *
      * {{{
      * Array[Float](0, 100).sinh // => [0.0, Infinity]
      * }}}
      */
    def sinh: Array[Float] =
      applyUnaryOp(Math.sinh)

    /** Replaces each element with its hyperbolic sine, in place. See [[sinh]].
      *
      * {{{
      * val v = Array[Float](0, 100)
      * v.`sinh!`
      * v // => [0.0, Infinity]
      * }}}
      */
    def `sinh!`: Unit =
      applyUnaryOpInPlace(Math.sinh)

    /** Returns the cosine of each element, taken in radians.
      *
      * {{{
      * Array[Float](0, Math.PI.toFloat).cos // => [1.0, -1.0]
      * }}}
      */
    def cos: Array[Float] =
      applyUnaryOp(Math.cos)

    /** Replaces each element with its cosine, taken in radians, in place. See [[cos]].
      *
      * {{{
      * val v = Array[Float](0, Math.PI.toFloat)
      * v.`cos!`
      * v // => [1.0, -1.0]
      * }}}
      */
    def `cos!`: Unit =
      applyUnaryOpInPlace(Math.cos)

    /** Returns the hyperbolic cosine of each element. It overflows to infinity from about 89.4.
      *
      * {{{
      * Array[Float](0, 100).cosh // => [1.0, Infinity]
      * }}}
      */
    def cosh: Array[Float] =
      applyUnaryOp(Math.cosh)

    /** Replaces each element with its hyperbolic cosine, in place. See [[cosh]].
      *
      * {{{
      * val v = Array[Float](0, 100)
      * v.`cosh!`
      * v // => [1.0, Infinity]
      * }}}
      */
    def `cosh!`: Unit =
      applyUnaryOpInPlace(Math.cosh)

    /** Returns the tangent of each element, taken in radians.
      *
      * {{{
      * Array[Float](0, (Math.PI / 4).toFloat).tan // => [0.0, 1.0]
      * }}}
      */
    def tan: Array[Float] =
      applyUnaryOp(Math.tan)

    /** Replaces each element with its tangent, taken in radians, in place. See [[tan]].
      *
      * {{{
      * val v = Array[Float](0, (Math.PI / 4).toFloat)
      * v.`tan!`
      * v // => [0.0, 1.0]
      * }}}
      */
    def `tan!`: Unit =
      applyUnaryOpInPlace(Math.tan)

    /** Returns the hyperbolic tangent of each element, between -1 and 1.
      *
      * {{{
      * Array[Float](0, 100, -100).tanh // => [0.0, 1.0, -1.0]
      * }}}
      */
    def tanh: Array[Float] =
      applyUnaryOp(Math.tanh)

    /** Replaces each element with its hyperbolic tangent, between -1 and 1, in place. See [[tanh]].
      *
      * {{{
      * val v = Array[Float](0, 100, -100)
      * v.`tanh!`
      * v // => [0.0, 1.0, -1.0]
      * }}}
      */
    def `tanh!`: Unit =
      applyUnaryOpInPlace(Math.tanh)

    /** Returns the arc sine of each element, in radians from -π/2 to π/2. Values outside -1 to 1 give NaN.
      *
      * {{{
      * Array[Float](0, 2).asin // => [0.0, NaN]
      * Array[Float](1).asin.head == (Math.PI / 2).toFloat // => true
      * }}}
      */
    def asin: Array[Float] =
      applyUnaryOp(Math.asin)

    /** Replaces each element with its arc sine, in radians from -π/2 to π/2, in place. See [[asin]].
      *
      * {{{
      * val v = Array[Float](0, 2)
      * v.`asin!`
      * v // => [0.0, NaN]
      * }}}
      */
    def `asin!`: Unit =
      applyUnaryOpInPlace(Math.asin)

    /** Returns the arc cosine of each element, in radians from 0 to π. Values outside -1 to 1 give NaN.
      *
      * {{{
      * Array[Float](1, 2).acos // => [0.0, NaN]
      * Array[Float](-1).acos.head == Math.PI.toFloat // => true
      * }}}
      */
    def acos: Array[Float] =
      applyUnaryOp(Math.acos)

    /** Replaces each element with its arc cosine, in radians from 0 to π, in place. See [[acos]].
      *
      * {{{
      * val v = Array[Float](1, 2)
      * v.`acos!`
      * v // => [0.0, NaN]
      * }}}
      */
    def `acos!`: Unit =
      applyUnaryOpInPlace(Math.acos)

    /** Returns the arc tangent of each element, in radians from -π/2 to π/2.
      *
      * {{{
      * Array[Float](0).atan // => [0.0]
      * Array[Float](Float.PositiveInfinity).atan.head == (Math.PI / 2).toFloat // => true
      * }}}
      */
    def atan: Array[Float] =
      applyUnaryOp(Math.atan)

    /** Replaces each element with its arc tangent, in radians from -π/2 to π/2, in place. See [[atan]].
      *
      * {{{
      * val v = Array[Float](0)
      * v.`atan!`
      * v // => [0.0]
      * }}}
      */
    def `atan!`: Unit =
      applyUnaryOpInPlace(Math.atan)

    /** Returns the negative of each element. The prefix applies before `**`, so `-v ** 2f` is `(-v) ** 2f`.
      *
      * {{{
      * -Array[Float](1, -2, 3) // => [-1.0, 2.0, -3.0]
      * }}}
      */
    def unary_- : Array[Float] =
      val newVec = Array.ofDim[Float](vec.length)
      var i = 0
      while i < vec.length do
        newVec(i) = -vec(i)
        i += 1
      end while
      newVec
    end unary_-

    /** Negates each element in place.
      *
      * {{{
      * val v = Array[Float](1, -2, 3)
      * v.`-!`
      * v // => [-1.0, 2.0, -3.0]
      * }}}
      */
    def `-!`: Unit =
      var i = 0
      while i < vec.length do
        vec(i) = -vec(i)
        i += 1
      end while
    end `-!`

    /** Divides this array by the other, element by element. Division by zero gives an infinity, or NaN for `0f / 0f`.
      *
      * {{{
      * Array[Float](1, 6, 0) / Array[Float](2, 0, 0) // => [0.5, Infinity, NaN]
      * Array[Float](1, 2, 3) / Array[Float](4, 5) // throws VectorDimensionMismatch
      * }}}
      *
      * @throws vecxt.VectorDimensionMismatch
      *   if the lengths differ
      */
    def /(d: Array[Float]): Array[Float] =
      dimCheck(vec, d)
      val n = vec.length
      val res = Array.ofDim[Float](n)
      var i = 0
      while i < n do
        res(i) = vec(i) / d(i)
        i += 1
      end while
      res
    end /

    /** Divides two arrays element by element. The same as `vec / d`.
      *
      * {{{
      * Array[Float](1, 6, 9) /:/ Array[Float](2, 3, 4) // => [0.5, 2.0, 2.25]
      * }}}
      *
      * @throws vecxt.VectorDimensionMismatch
      *   if the lengths differ
      */
    def /:/(d: Array[Float]): Array[Float] =
      dimCheck(vec, d)
      val n = vec.length
      val res = Array.ofDim[Float](n)
      var i = 0
      while i < n do
        res(i) = vec(i) / d(i)
        i += 1
      end while
      res
    end /:/

    /** Divides this array by the other, element by element, in place.
      *
      * {{{
      * val v = Array[Float](1, 6, 9)
      * v /= Array[Float](2, 3, 4)
      * v // => [0.5, 2.0, 2.25]
      * }}}
      *
      * @throws vecxt.VectorDimensionMismatch
      *   if the lengths differ
      */
    def /=(d: Array[Float]): Unit =
      dimCheck(vec, d)
      val n = vec.length
      var i = 0
      while i < n do
        vec(i) = vec(i) / d(i)
        i += 1
      end while
    end /=

    /** Multiplies two arrays element by element. For the dot product, use [[dot]].
      *
      * {{{
      * Array[Float](1, 2, 3) * Array[Float](4, 5, 6) // => [4.0, 10.0, 18.0]
      * Array[Float](1, 2, 3) * Array[Float](4, 5) // throws VectorDimensionMismatch
      * }}}
      *
      * @throws vecxt.VectorDimensionMismatch
      *   if the lengths differ
      */
    def *(d: Array[Float]): Array[Float] =
      dimCheck(vec, d)
      val out = new Array[Float](vec.length)
      var i = 0
      while i < vec.length do
        out(i) = vec(i) * d(i)
        i = i + 1
      end while
      out
    end *

    /** Multiplies two arrays element by element. The same as `vec * d`.
      *
      * {{{
      * Array[Float](1, 2, 3) *:* Array[Float](4, 5, 6) // => [4.0, 10.0, 18.0]
      * }}}
      *
      * @throws vecxt.VectorDimensionMismatch
      *   if the lengths differ
      */
    def *:*(d: Array[Float]): Array[Float] =
      dimCheck(vec, d)
      val out = new Array[Float](vec.length)
      var i = 0
      while i < vec.length do
        out(i) = vec(i) * d(i)
        i = i + 1
      end while
      out
    end *:*

    /** Multiplies this array by the other, element by element, in place.
      *
      * {{{
      * val v = Array[Float](1, 2, 3)
      * v *= Array[Float](4, 5, 6)
      * v // => [4.0, 10.0, 18.0]
      * }}}
      *
      * @throws vecxt.VectorDimensionMismatch
      *   if the lengths differ
      */
    def *=(d: Array[Float]): Unit =
      dimCheck(vec, d)
      var i = 0
      while i < vec.length do
        vec(i) = vec(i) * d(i)
        i = i + 1
      end while
    end *=

    // inline def *(d: Float): Array[Float] =
    //   val n = vec.length
    //   val res = Array.ofDim[Float](n)
    //   var i = 0
    //   while i < n do
    //     res(i) = vec(i) * d
    //     i += 1
    //   end while
    //   res
    // end *

    // inline def /(d: Float): Array[Float] =
    //   val n = vec.length
    //   val res = Array.ofDim[Float](n)
    //   var i = 0
    //   while i < n do
    //     res(i) = vec(i) / d
    //     i += 1
    //   end while
    //   res
    // end /

    /** For each position, the product of all the other elements.
      *
      * It does not divide, so zeros are handled correctly. It works in `Float` and makes two passes, one from each end.
      *
      * {{{
      * Array[Float](2, 3, 4).productExceptSelf // => [12.0, 8.0, 6.0]
      * Array[Float](2, 0, 4).productExceptSelf // => [0.0, 8.0, 0.0]
      * Array[Float](5).productExceptSelf // => [1.0]
      * Array.empty[Float].productExceptSelf // throws ArrayIndexOutOfBoundsException
      * }}}
      *
      * @throws java.lang.ArrayIndexOutOfBoundsException
      *   if the array is empty
      */
    def productExceptSelf: Array[Float] =
      val n = vec.length
      val left = Array.ofDim[Float](n)
      val right = Array.ofDim[Float](n)
      val result = Array.ofDim[Float](n)

      left(0) = 1.0f
      right(n - 1) = 1.0f

      var i = 1
      while i < n do
        left(i) = vec(i - 1) * left(i - 1)
        i += 1
      end while

      i = n - 2
      while i >= 0 do
        right(i) = vec(i + 1) * right(i + 1)
        i -= 1
      end while

      i = 0
      while i < n do
        result(i) = left(i) * right(i)
        i += 1
      end while

      result
    end productExceptSelf

    /** The natural logarithm of the sum of the exponentials of the elements, `log(Σ exp(x))`, without the overflow of
      * computing it directly.
      *
      * It subtracts the maximum before taking the exponentials, and adds it back at the end:
      * `max(x) + log(Σ exp(x - max(x)))`.
      *
      * An empty array gives negative infinity. Currently the result is NaN when the maximum is infinite, that is when
      * any element is positive infinity or every element is negative infinity.
      *
      * {{{
      * val v = Array[Float](0, 200)
      * v.exp.sum // => Infinity
      * v.logSumExp // => 200.0
      * Array[Float](0, 0).logSumExp == Math.log(2).toFloat // => true
      * }}}
      */
    def logSumExp: Float =
      val maxVal = vec.max
      var sumExp = 0.0
      var i = 0
      while i < vec.length do
        sumExp += Math.exp((vec(i) - maxVal).toDouble)
        i += 1
      end while
      (maxVal + Math.log(sumExp)).toFloat
    end logSumExp

    /** The outer product: a matrix whose element `(i, j)` is `vec(i) * other(j)`. Its rows follow this array, and its
      * columns follow `other`.
      *
      * {{{
      * val m = Array[Float](1, 2).outer(Array[Float](3, 4, 5))
      * m // => [[3.0, 4.0, 5.0], [6.0, 8.0, 10.0]]
      * m.shape // => (2, 3)
      * }}}
      */
    def outer(other: Array[Float])(using ClassTag[Float]): Matrix[Float] =
      val n = vec.length
      val m = other.length
      val out: Array[Float] = Array.ofDim[Float](n * m)

      var i = 0
      while i < n do
        var j = 0
        while j < m do
          out(j * n + i) = vec(i) * other(j)
          j = j + 1
        end while
        i = i + 1
      end while
      Matrix[Float](out, (n, m))
    end outer

    /** Marks the elements equal to `num`. Nothing equals NaN, not even NaN itself.
      *
      * {{{
      * val v = Array[Float](1, 2, 3, Float.NaN)
      * v =:= 2f // => [false, true, false, false]
      * }}}
      */
    def =:=(num: Float): Array[Boolean] =
      logicalIdx((a, b) => a == b, num)

    /** Marks the elements not equal to `num`. NaN is not equal to anything, so it is marked.
      *
      * Scala treats `!:=` as an assignment operator, which binds more loosely than `&&` and `||`, so put it in
      * parentheses when combining masks.
      *
      * {{{
      * val v = Array[Float](1, 2, 3, Float.NaN)
      * v !:= 2f // => [true, false, true, true]
      * (v !:= 2f) && (v < 3f) // => [true, false, false, false]
      * }}}
      */
    def !:=(num: Float): Array[Boolean] =
      logicalIdx((a, b) => a != b, num)

    /** Marks the elements less than `num`. NaN is never marked.
      *
      * Combine masks with `&&` and `||`.
      *
      * {{{
      * val v = Array[Float](1, 2, 3, Float.NaN)
      * v < 2f // => [true, false, false, false]
      * (v < 2f) || (v > 2f) // => [true, false, true, false]
      * }}}
      */
    def <(num: Float): Array[Boolean] =
      logicalIdx((a, b) => a < b, num)

    /** Marks the elements less than or equal to `num`. NaN is never marked.
      *
      * {{{
      * val v = Array[Float](1, 2, 3, Float.NaN)
      * v <= 2f // => [true, true, false, false]
      * }}}
      */
    def <=(num: Float): Array[Boolean] =
      logicalIdx((a, b) => a <= b, num)

    /** Marks the elements greater than `num`. NaN is never marked.
      *
      * {{{
      * val v = Array[Float](1, 2, 3, Float.NaN)
      * v > 2f // => [false, false, true, false]
      * }}}
      */
    def >(num: Float): Array[Boolean] =
      logicalIdx((a, b) => a > b, num)

    /** Marks the elements greater than or equal to `num`. NaN is never marked.
      *
      * {{{
      * val v = Array[Float](1, 2, 3, Float.NaN)
      * v >= 2f // => [false, true, true, false]
      * }}}
      */
    def >=(num: Float): Array[Boolean] =
      logicalIdx((a, b) => a >= b, num)

    /** Marks the elements for which `op(element, num)` is true. It is the kernel of the comparison operators, and is
      * expanded at every call. Only JS and Native have it.
      *
      * {{{
      * Array[Float](1, 5, 3).logicalIdx((a, b) => a * 2f > b, 4f) // => [false, true, true]
      * }}}
      */
    inline def logicalIdx(
        inline op: (Float, Float) => Boolean,
        inline num: Float
    ): Array[Boolean] =
      val n = vec.length
      val idx = new Array[Boolean](n)
      if n > 0 then
        // Stores every result instead of branching on it, so random data costs no mispredictions. Reads and writes
        // through pointers because the bounds checks would cost more than the comparison.
        val in = vec.at(0)
        val out = idx.at(0)
        var i = 0
        while i < n do
          !(out + i) = op(!(in + i), num)
          i = i + 1
        end while
      end if
      idx
    end logicalIdx

    /** The running totals: element `i` is the sum of elements 0 to `i`.
      *
      * The total is kept in `Float`, on every platform, so its last element can differ slightly from [[sum]]. A NaN
      * makes every later total NaN.
      *
      * {{{
      * Array[Float](1, 2, 4).cumsum // => [1.0, 3.0, 7.0]
      * Array[Float](1, Float.NaN, 4).cumsum // => [1.0, NaN, NaN]
      * }}}
      */
    def cumsum: Array[Float] =
      val out = vec.clone()
      out.`cumsum!`
      out
    end cumsum

    /** Replaces each element with the running total up to and including it, in place. See [[cumsum]].
      *
      * {{{
      * val v = Array[Float](1, 2, 4)
      * v.`cumsum!`
      * v // => [1.0, 3.0, 7.0]
      * }}}
      */
    def `cumsum!`: Unit =
      var i = 1
      while i < vec.length do
        vec(i) = vec(i - 1) + vec(i)
        i = i + 1
      end while
    end `cumsum!`

    /** The first element, followed by the difference between each element and the one before it. It undoes [[cumsum]],
      * up to rounding.
      *
      * {{{
      * Array[Float](5, 7, 4).increments // => [5.0, 2.0, -3.0]
      * Array[Float](5, 2, -3).cumsum // => [5.0, 7.0, 4.0]
      * Array.empty[Float].increments // throws ArrayIndexOutOfBoundsException
      * }}}
      *
      * @throws java.lang.ArrayIndexOutOfBoundsException
      *   if the array is empty
      */
    def increments: Array[Float] =
      val out = new Array[Float](vec.length)
      out(0) = vec(0)
      var i = 1
      while i < vec.length do
        out(i) = vec(i) - vec(i - 1)
        i = i + 1
      end while
      out
    end increments

  end extension

  extension (vec: Array[Float])

    /** Selects the elements whose position is `true` in `index`, in order, into a new array. The JVM does not have this
      * method.
      *
      * The lengths are not checked. Elements beyond the end of a shorter `index` are left out. A `true` beyond the end
      * of `vec` throws an `ArrayIndexOutOfBoundsException`.
      *
      * {{{
      * val v = Array[Float](1, 5, 3)
      * v(Array(true, false, true)) // => [1.0, 3.0]
      * v(v > 2f) // => [5.0, 3.0]
      * }}}
      */
    def apply(index: Array[Boolean]): Array[Float] =
      val truely = index.trues
      val newVec = Array.ofDim[Float](truely)
      var j = 0
      for i <- 0 until index.length do
        if index(i) then
          newVec(j) = vec(i)
          j += 1
      end for
      newVec
    end apply

    /** The arithmetic mean, or NaN if the array is empty.
      *
      * It is [[sum]] divided by the length. The sum is rounded to `Float` before the division.
      *
      * {{{
      * Array[Float](1, 2, 6).mean // => 3.0
      * Array.empty[Float].mean // => NaN
      * }}}
      */
    def mean: Float =
      (vec.sum / vec.length).toFloat
    end mean

    /** The population variance, which divides by `n`. For the sample variance, pass `VarianceMode.Sample`. An empty
      * array gives NaN.
      *
      * The mean and the deviations are computed in `Double`, so the result is accurate even when the mean is large
      * compared with the spread.
      *
      * {{{
      * Array[Float](1, 3, 5, 7).variance // => 5.0
      * Array[Float](1e8f, 1e8f + 8f, 1e8f + 16f).variance.round // => 43
      * }}}
      */
    def variance: Float = variance(VarianceMode.Population)

    /** The variance, where `mode` chooses between dividing by `n` (`Population`) and by `n - 1` (`Sample`).
      *
      * The sample variance of a single element is NaN.
      *
      * {{{
      * val v = Array[Float](1, 3, 5)
      * v.variance(VarianceMode.Sample) // => 4.0
      * Array[Float](1, 3, 5, 7).variance(VarianceMode.Population) // => 5.0
      * Array[Float](1).variance(VarianceMode.Sample) // => NaN
      * }}}
      */
    def variance(mode: VarianceMode): Float =
      meanAndVariance(mode).variance
    end variance

    /** The mean and the population variance, which divides by `n`. Read them as `.mean` and `.variance`.
      *
      * It costs the same as [[variance]] alone. See [[variance]] for its accuracy.
      *
      * {{{
      * val mv = Array[Float](1, 3, 5, 7).meanAndVariance
      * mv.mean // => 4.0
      * mv.variance // => 5.0
      * }}}
      */
    def meanAndVariance: MeanAndVarianceF =
      meanAndVariance(VarianceMode.Population)

    /** The mean and the variance, where `mode` chooses between dividing by `n` (`Population`) and by `n - 1`
      * (`Sample`).
      *
      * {{{
      * val mv = Array[Float](1, 3, 5).meanAndVariance(VarianceMode.Sample)
      * mv.mean // => 3.0
      * mv.variance // => 4.0
      * }}}
      */
    def meanAndVariance(mode: VarianceMode): MeanAndVarianceF =
      JsNativeReductions.meanAndVarianceF(vec, mode)

    /** The population standard deviation: the square root of [[variance]], which divides by `n`.
      *
      * {{{
      * Array[Float](2, 4, 4, 4, 5, 5, 7, 9).std // => 2.0
      * }}}
      */
    def std: Float = std(VarianceMode.Population)

    /** The standard deviation, where `mode` chooses between dividing by `n` (`Population`) and by `n - 1` (`Sample`).
      *
      * {{{
      * Array[Float](1, 3, 5).std(VarianceMode.Sample) // => 2.0
      * }}}
      */
    def std(mode: VarianceMode): Float =
      Math.sqrt(vec.variance(mode).toDouble).toFloat

    /** The same as [[std]]: the population standard deviation.
      *
      * {{{
      * Array[Float](2, 4, 4, 4, 5, 5, 7, 9).stdDev // => 2.0
      * }}}
      */
    def stdDev: Float = stdDev(VarianceMode.Population)

    /** The same as [[std]] with a `mode`.
      *
      * {{{
      * Array[Float](1, 3, 5).stdDev(VarianceMode.Sample) // => 2.0
      * }}}
      */
    def stdDev(mode: VarianceMode): Float = std(mode)

    /** The Euclidean (L2) norm: the square root of the sum of the squares. An empty array gives 0.
      *
      * It does not overflow part way, so it is finite whenever the norm itself fits in a `Float`.
      *
      * {{{
      * Array[Float](3, 4).norm // => 5.0
      * Array[Float](3e30f, 4e30f).norm.isInfinite // => false
      * }}}
      */
    // An empty array has no element 0 to point at.
    def norm: Float = if vec.length == 0 then 0.0f else blas.cblas_snrm2(vec.length, vec.at(0), 1)

    /** The dot product: the sum of the products of matching elements.
      *
      * It is computed in single precision by BLAS on every platform.
      *
      * On Native, empty arrays currently throw an `ArrayIndexOutOfBoundsException`.
      *
      * {{{
      * Array[Float](1, 2, 3).dot(Array[Float](4, 5, 6)) // => 32.0
      * Array[Float](1, 2, 3).dot(Array[Float](4, 5)) // throws VectorDimensionMismatch
      * }}}
      *
      * @throws vecxt.VectorDimensionMismatch
      *   if the lengths differ
      */
    def dot(v1: Array[Float]): Float =
      dimCheck(vec, v1)
      blas.cblas_sdot(vec.length, vec.at(0), 1, v1.at(0), 1)
    end dot

    /** Subtracts the other array, element by element.
      *
      * On Native, empty arrays currently throw an `ArrayIndexOutOfBoundsException`.
      *
      * {{{
      * val v = Array[Float](1, 2, 3)
      * v - Array[Float](10, 20, 40) // => [-9.0, -18.0, -37.0]
      * v - Array[Float](10, 20) // throws VectorDimensionMismatch
      * }}}
      *
      * @throws vecxt.VectorDimensionMismatch
      *   if the lengths differ
      */
    def -(vec2: Array[Float]): Array[Float] =
      val out = vec.clone
      out -= vec2
      out
    end -

    /** Subtracts the other array from this one, in place.
      *
      * On Native, empty arrays currently throw an `ArrayIndexOutOfBoundsException`.
      *
      * {{{
      * val v = Array[Float](1, 2, 3)
      * v -= Array[Float](10, 20, 40)
      * v // => [-9.0, -18.0, -37.0]
      * }}}
      *
      * @throws vecxt.VectorDimensionMismatch
      *   if the lengths differ
      */
    def -=(vec2: Array[Float]): Unit =
      dimCheck(vec, vec2)
      blas.cblas_saxpy(vec.length, -1.0f, vec2.at(0), 1, vec.at(0), 1)
    end -=

    /** Adds two arrays, element by element.
      *
      * On Native, empty arrays currently throw an `ArrayIndexOutOfBoundsException`.
      *
      * {{{
      * val v = Array[Float](1, 2, 3)
      * v + Array[Float](10, 20, 40) // => [11.0, 22.0, 43.0]
      * v + Array[Float](10, 20) // throws VectorDimensionMismatch
      * }}}
      *
      * @throws vecxt.VectorDimensionMismatch
      *   if the lengths differ
      */
    def +(vec2: Array[Float]): Array[Float] =
      val out = vec.clone
      out += vec2
      out
    end +

    /** Adds the other array to this one, in place. `v += v` doubles `v`.
      *
      * On Native, empty arrays currently throw an `ArrayIndexOutOfBoundsException`.
      *
      * {{{
      * val v = Array[Float](1, 2, 3)
      * v += Array[Float](10, 20, 40)
      * v // => [11.0, 22.0, 43.0]
      * }}}
      *
      * @throws vecxt.VectorDimensionMismatch
      *   if the lengths differ
      */
    def +=(vec2: Array[Float]): Unit =
      dimCheck(vec, vec2)
      blas.cblas_saxpy(vec.length, 1.0f, vec2.at(0), 1, vec.at(0), 1)
    end +=

    /** Adds the scalar to each element. The same as `vec + d`.
      *
      * {{{
      * Array[Float](1, 2, 3) +:+ 10f // => [11.0, 12.0, 13.0]
      * }}}
      */
    def +:+(d: Float): Array[Float] =
      val out = vec.clone
      out +:+= d
      out
    end +:+

    /** Adds the scalar to each element, in place. The same as the scalar `+=`.
      *
      * {{{
      * val v = Array[Float](1, 2, 3)
      * v +:+= 10f
      * v // => [11.0, 12.0, 13.0]
      * }}}
      */
    def +:+=(d: Float): Unit =
      var i = 0
      while i < vec.length do
        vec(i) = vec(i) + d
        i = i + 1
      end while
    end +:+=

    /** Subtracts the scalar from each element.
      *
      * {{{
      * Array[Float](1, 2, 3) - 10f // => [-9.0, -8.0, -7.0]
      * }}}
      */
    def -(d: Float): Array[Float] =
      val out = vec.clone()
      out -= d
      out
    end -

    /** Subtracts the scalar from each element, in place.
      *
      * {{{
      * val v = Array[Float](1, 2, 3)
      * v -= 10f
      * v // => [-9.0, -8.0, -7.0]
      * }}}
      */
    def -=(d: Float): Unit =
      var i = 0
      while i < vec.length do
        vec(i) = vec(i) - d
        i = i + 1
      end while
    end -=

    /** Adds the scalar to each element.
      *
      * {{{
      * Array[Float](1, 2, 3) + 10f // => [11.0, 12.0, 13.0]
      * }}}
      */
    def +(d: Float): Array[Float] =
      val out = vec.clone()
      out += d
      out
    end +

    /** Adds the scalar to each element, in place.
      *
      * {{{
      * val v = Array[Float](1, 2, 3)
      * v += 10f
      * v // => [11.0, 12.0, 13.0]
      * }}}
      */
    def +=(d: Float): Unit =
      var i = 0
      while i < vec.length do
        vec(i) = vec(i) + d
        i = i + 1
      end while
    end +=

    /** Multiplies each element by the scalar, in place.
      *
      * On Native, an empty array currently throws an `ArrayIndexOutOfBoundsException`.
      *
      * {{{
      * val v = Array[Float](1, 2, 3)
      * v *= 2f
      * v // => [2.0, 4.0, 6.0]
      * }}}
      */
    def *=(d: Float): Unit =
      blas.cblas_sscal(vec.length, d, vec.at(0), 1)
    end *=

    /** Multiplies each element by the scalar.
      *
      * On Native, an empty array currently throws an `ArrayIndexOutOfBoundsException`.
      *
      * {{{
      * Array[Float](1, 2, 3) * 2f // => [2.0, 4.0, 6.0]
      * }}}
      */
    def *(d: Float): Array[Float] =
      val out = vec.clone
      out *= d
      out
    end *

    /** Divides each element by the scalar, in place.
      *
      * {{{
      * val v = Array[Float](1, 2, 3)
      * v /= 4f
      * v // => [0.25, 0.5, 0.75]
      * }}}
      *
      * True division, as on the JVM and JS. `cblas_sscal(1 / d)` multiplied by a rounded reciprocal, which rounds twice
      * and differed from `x / d` by an ulp on about a third of inputs for `d = 3`.
      */
    def /=(d: Float): Unit =
      var i = 0
      while i < vec.length do
        vec(i) = vec(i) / d
        i += 1
      end while
    end /=

    /** Divides each element by the scalar. Division by zero gives an infinity, or NaN for a zero element.
      *
      * {{{
      * Array[Float](1, 2, 3) / 4f // => [0.25, 0.5, 0.75]
      * }}}
      */
    def /(d: Float): Array[Float] =
      val out = vec.clone
      out /= d
      out
    end /

    /** Pearson's correlation coefficient, between -1 and 1 up to rounding. NaN if either array is constant, is empty,
      * or contains NaN.
      *
      * {{{
      * val v = Array[Float](1, 2, 3)
      * v.pearsonCorrelationCoefficient(Array[Float](20, 40, 60)) // => 1.0
      * v.pearsonCorrelationCoefficient(Array[Float](3, 2, 1)) // => -1.0
      * v.pearsonCorrelationCoefficient(Array[Float](7, 7, 7)) // => NaN
      * }}}
      *
      * It is computed in `Double` and rounded to `Float` at the end.
      *
      * @throws vecxt.VectorDimensionMismatch
      *   if the lengths differ
      */
    def pearsonCorrelationCoefficient(thatVector: Array[Float]): Float =
      dimCheck(vec, thatVector)
      JsNativeReductions.pearsonF(vec, thatVector).toFloat
    end pearsonCorrelationCoefficient

    /** Spearman's rank correlation: [[pearsonCorrelationCoefficient]] of the [[elementRanks]] of both arrays. It is 1
      * for any increasing relation, linear or not.
      *
      * Tied elements share their average rank. NaN does not give NaN: it ranks above every number, so remove NaNs
      * first. A constant array gives NaN.
      *
      * {{{
      * val v = Array[Float](1, 2, 3)
      * v.spearmansRankCorrelation(Array[Float](1, 10, 1000)) // => 1.0
      * v.spearmansRankCorrelation(Array[Float](1, Float.NaN, 3)) // => 0.5
      * }}}
      *
      * @throws vecxt.VectorDimensionMismatch
      *   if the lengths differ
      */
    def spearmansRankCorrelation(thatVector: Array[Float]): Float =
      dimCheck(vec, thatVector)
      val theseRanks = vec.elementRanks
      val thoseRanks = thatVector.elementRanks
      theseRanks.pearsonCorrelationCoefficient(thoseRanks)
    end spearmansRankCorrelation

    /** The same as [[pearsonCorrelationCoefficient]].
      *
      * {{{
      * Array[Float](1, 2, 3).corr(Array[Float](20, 40, 60)) // => 1.0
      * }}}
      *
      * @throws vecxt.VectorDimensionMismatch
      *   if the lengths differ
      */
    def corr(thatVector: Array[Float]): Float =
      pearsonCorrelationCoefficient(thatVector)

    /** The rank of each element, where 1 is the smallest. Tied elements share the average of the ranks they span.
      *
      * NaNs rank above every number and are not tied with each other: they rank in the order they appear. -0.0 and 0.0
      * are tied.
      *
      * {{{
      * Array[Float](10, 30, 20, 10).elementRanks // => [1.5, 4.0, 3.0, 1.5]
      * Array[Float](Float.NaN, 1, Float.NaN).elementRanks // => [2.0, 1.0, 3.0]
      * }}}
      */
    def elementRanks: Array[Float] = ElementRanks(vec)

    /** The sample covariance of two arrays.
      *
      * It divides by `n - 1`, whereas [[variance]] divides by `n` unless told otherwise. A single element gives NaN.
      *
      * Currently the lengths are not checked. If `thatVector` is longer, the result is wrong, because its mean includes
      * the extra elements. If it is shorter, an `ArrayIndexOutOfBoundsException` is thrown.
      *
      * {{{
      * val v = Array[Float](1, 3, 5)
      * v.covariance(Array[Float](2, 4, 9)) // => 7.0
      * v.covariance(v) == v.variance(VarianceMode.Sample) // => true
      * }}}
      */
    def covariance(thatVector: Array[Float]): Float =
      (JsNativeReductions.sumCrossDevF(vec, vec.mean, thatVector, thatVector.mean) / (vec.length - 1)).toFloat
    end covariance

    /** Sets an element to 0, in place, wherever the element of `other` at the same position satisfies
      * `other(i) op threshold`.
      *
      * `op` must be written out, as in `ComparisonOp.LT`: it is resolved at compile time. Where `other` is NaN the
      * comparison is false, except for `NE`.
      *
      * {{{
      * val v = Array[Float](1, 2, 3)
      * val other = Array[Float](5, -1, 0)
      * v.`zeroWhere!`(other, 0f, ComparisonOp.LE)
      * v // => [1.0, 0.0, 0.0]
      * }}}
      *
      * @throws java.lang.AssertionError
      *   if the lengths differ
      */
    inline def `zeroWhere!`(
        other: Array[Float],
        threshold: Float,
        inline op: ComparisonOp
    ): Unit =
      assert(vec.length == other.length)
      var i = 0
      while i < vec.length do
        val hit = inline op match
          case ComparisonOp.LE => other(i) <= threshold
          case ComparisonOp.LT => other(i) < threshold
          case ComparisonOp.GE => other(i) >= threshold
          case ComparisonOp.GT => other(i) > threshold
          case ComparisonOp.EQ => other(i) == threshold
          case ComparisonOp.NE => other(i) != threshold
        if hit then vec(i) = 0.0f
        end if
        i += 1
      end while
    end `zeroWhere!`

    /** Returns a copy with 0 wherever the element of `other` at the same position satisfies `other(i) op threshold`.
      *
      * `op` must be written out, as in `ComparisonOp.LT`: it is resolved at compile time. Where `other` is NaN the
      * comparison is false, except for `NE`.
      *
      * {{{
      * val v = Array[Float](1, 2, 3)
      * val other = Array[Float](5, -1, 0)
      * v.zeroWhere(other, 0f, ComparisonOp.LE) // => [1.0, 0.0, 0.0]
      * v.zeroWhere(v, 2f, ComparisonOp.GT) // => [1.0, 2.0, 0.0]
      * v.zeroWhere(Array[Float](5), 0f, ComparisonOp.LE) // throws AssertionError
      * }}}
      *
      * @throws java.lang.AssertionError
      *   if the lengths differ
      */
    inline def zeroWhere(
        other: Array[Float],
        threshold: Float,
        inline op: ComparisonOp
    ): Array[Float] =
      val out = vec.clone()
      out.`zeroWhere!`(other, threshold, op)
      out
    end zeroWhere

  end extension

  extension (vec: Array[Array[Double]])
    /** Adds the rows together, giving one total per column.
      *
      * The accumulation is in `Double`. The width is taken from the first row: extra elements in a longer row are
      * silently ignored. No rows gives an empty array.
      *
      * {{{
      * val rows = Array(Array(1.0, 2.0, 3.0), Array(10.0, 20.0, 30.0))
      * rows.horizontalSum // => [11.0, 22.0, 33.0]
      * Array.empty[Array[Double]].horizontalSum // => []
      * }}}
      *
      * @throws java.lang.ArrayIndexOutOfBoundsException
      *   if a row is shorter than the first
      */
    def horizontalSum: Array[Double] =
      // No rows means no row to take a width from (`vec.head` would throw); the sum of nothing is empty.
      if vec.length == 0 then return new Array[Double](0)
      end if
      val out = new Array[Double](vec.head.length)
      var i = 0
      while i < vec.head.length do
        var sum = 0.0
        var j = 0
        while j < vec.length do
          sum += vec(j)(i)
          // pprint.pprintln(s"j : $j i : $i vecij : ${vec(j)(i)}  out : ${out(i)} sum : $sum")
          j = j + 1
        end while
        out(i) = sum
        i = i + 1
      end while
      out
  end extension

end floatarrays
