package vecxt

import scala.reflect.ClassTag
import scala.scalanative.unsafe.*

import org.ekrich.blas.unsafe.*

import vecxt.BooleanArrays.trues
import vecxt.matrix.Matrix

/** Operations on `Array[Double]`, used through `import vecxt.all.*`.
  *
  * {{{
  * val a = Array(1.0, 2.0, 3.0)
  * val b = Array(4.0, 5.0, 6.0)
  * a + b // => [5.0, 7.0, 9.0]
  * 2.0 * a - 1.0 // => [1.0, 3.0, 5.0]
  * a.dot(b) // => 32.0
  * a.mask(a > 1.0) // => [2.0, 3.0]
  * }}}
  *
  * An operation returns a new array and leaves its arguments alone, unless its name ends in `!` or `=`, or is
  * `multInPlace`. Those change the array they are called on, which every other reference to that array will see. The
  * comparisons, such as `>=` and `=:=`, are the exception: they return a mask. Two arrays must have the same length, or
  * most operations throw a `VectorDimensionMismatch`.
  *
  * This is the Scala Native implementation, which uses the system BLAS for some operations. Some of those currently
  * throw for an empty array, as noted on each.
  */
object doublearrays:

  /** `length` evenly spaced values from `a` to `b`, both ends included. `b` may be less than `a`.
    *
    * {{{
    * linspace(0.0, 1.0, 5) // => [0.0, 0.25, 0.5, 0.75, 1.0]
    * linspace(3.0, 1.0, 3) // => [3.0, 2.0, 1.0]
    * linspace(0.0, 1.0).length // => 100
    * linspace(1.0, 5.0, 1)(0).isNaN // => true
    * }}}
    *
    * Caveats: the last element is computed as `a + increment * (length - 1)`, so rounding can leave it slightly
    * different from `b`. If `length` is 1, the only element is currently NaN. The JVM returns `b` and `a` exactly in
    * these cases.
    *
    * {{{
    * linspace(0.0, 1.0, 50).last == 1.0 // => false
    * }}}
    *
    * @param length
    *   the number of values, not the step between them. Zero or less gives an empty array.
    */
  def linspace(a: Double, b: Double, length: Int = 100): Array[Double] =
    val increment = (b - a) / (length - 1)
    Array.tabulate[Double](length)(i => a + increment * i)
  end linspace

  extension (d: Double)
    /** Divides the scalar by each element, into a new array. Dividing by zero follows IEEE, giving an infinity or NaN.
      *
      * {{{
      * 6.0 / Array(1.0, 2.0, 4.0) // => [6.0, 3.0, 1.5]
      * 1.0 / Array(0.0, 2.0) // => [Infinity, 0.5]
      * }}}
      */
    def /(arr: Array[Double]) =
      val out = new Array[Double](arr.length)
      var i = 0

      while i < arr.length do
        out(i) = d / arr(i)
        i = i + 1
      end while
      out
    end /

    /** Adds the scalar to each element, into a new array.
      *
      * {{{
      * 1.0 + Array(1.0, 2.0) // => [2.0, 3.0]
      * }}}
      */
    def +(arr: Array[Double]) =
      val out = new Array[Double](arr.length)
      var i = 0

      while i < arr.length do
        out(i) = d + arr(i)
        i = i + 1
      end while
      out
    end +

    /** Subtracts each element from the scalar, into a new array.
      *
      * {{{
      * 10.0 - Array(1.0, 2.0) // => [9.0, 8.0]
      * }}}
      */
    def -(arr: Array[Double]) =
      val out = new Array[Double](arr.length)
      var i = 0

      while i < arr.length do
        out(i) = d - arr(i)
        i = i + 1
      end while
      out
    end -

    /** Multiplies each element by the scalar, into a new array.
      *
      * {{{
      * 2.0 * Array(1.0, 2.0) // => [2.0, 4.0]
      * }}}
      */
    def *(arr: Array[Double]) =
      val out = new Array[Double](arr.length)
      var i = 0

      while i < arr.length do
        out(i) = d * arr(i)
        i = i + 1
      end while
      out
    end *

  end extension

  extension (vec: Array[Double])

    /** Limits each element to a minimum, into a new array: a smaller element is replaced by the bound.
      *
      * {{{
      * Array(1.0, 8.0, 3.0).clampMin(2.0) // => [2.0, 8.0, 3.0]
      * }}}
      *
      * A NaN element stays NaN. A NaN bound makes every element NaN.
      */
    def clampMin(min: Double): Array[Double] =
      val n = vec.length
      val res = Array.ofDim[Double](n)

      var i = 0
      while i < n do
        res(i) = Math.max(vec(i), min)
        i += 1
      end while
      res
    end clampMin

    /** Limits each element to a minimum, in place. The JVM has this as `minClamp!` instead.
      *
      * {{{
      * val a = Array(1.0, 8.0, 3.0)
      * a.`clampMin!`(2.0)
      * a // => [2.0, 8.0, 3.0]
      * }}}
      */
    def `clampMin!`(min: Double): Unit =
      var i = 0
      while i < vec.length do
        vec(i) = Math.max(vec(i), min)
        i += 1
      end while
    end `clampMin!`

    /** The same as [[clampMax]].
      *
      * {{{
      * Array(1.0, 8.0, 3.0).maxClamp(5.0) // => [1.0, 5.0, 3.0]
      * }}}
      */
    def maxClamp(max: Double): Array[Double] = clampMax(max)

    /** The same as [[clampMin]].
      *
      * {{{
      * Array(1.0, 8.0, 3.0).minClamp(2.0) // => [2.0, 8.0, 3.0]
      * }}}
      */
    def minClamp(min: Double): Array[Double] = clampMin(min)

    /** Limits each element to a maximum, into a new array: a larger element is replaced by the bound.
      *
      * {{{
      * Array(1.0, 8.0, 3.0).clampMax(5.0) // => [1.0, 5.0, 3.0]
      * }}}
      *
      * A NaN element stays NaN. A NaN bound makes every element NaN.
      */
    def clampMax(max: Double): Array[Double] =
      val n = vec.length
      val res = Array.ofDim[Double](n)

      var i = 0
      while i < n do
        res(i) = Math.min(vec(i), max)
        i += 1
      end while
      res
    end clampMax

    /** Limits each element to a maximum, in place. The JVM has this as `maxClamp!` instead.
      *
      * {{{
      * val a = Array(1.0, 8.0, 3.0)
      * a.`clampMax!`(5.0)
      * a // => [1.0, 5.0, 3.0]
      * }}}
      */
    def `clampMax!`(max: Double): Unit =
      var i = 0
      while i < vec.length do
        vec(i) = Math.min(vec(i), max)
        i += 1
      end while
    end `clampMax!`

    /** Limits each element to a range, into a new array. The lower bound comes first.
      *
      * {{{
      * Array(1.0, 8.0, 3.0).clamp(2.0, 4.0) // => [2.0, 4.0, 3.0]
      * }}}
      *
      * A NaN element stays NaN. The bounds are not checked. If the lower exceeds the upper, every element becomes the
      * upper bound. If either is NaN, every element becomes NaN.
      */
    def clamp(min: Double, max: Double): Array[Double] =
      val n = vec.length
      val res = Array.ofDim[Double](n)

      var i = 0
      while i < n do
        res(i) = Math.min(Math.max(vec(i), min), max)
        i += 1
      end while
      res
    end clamp

    /** Limits each element to a range, in place. The lower bound comes first. See [[clamp]] for what is not checked.
      *
      * {{{
      * val a = Array(1.0, 8.0, 3.0)
      * a.`clamp!`(2.0, 4.0)
      * a // => [2.0, 4.0, 3.0]
      * }}}
      */
    def `clamp!`(min: Double, max: Double): Unit =
      var i = 0
      while i < vec.length do
        vec(i) = Math.min(Math.max(vec(i), min), max)
        i += 1
      end while
    end `clamp!`

    /** The index of the largest element, or the first of them if there are several. An empty array gives -1.
      *
      * {{{
      * Array(3.0, 9.0, 9.0, 4.0).argmax // => 1
      * Array(3.0, Double.NaN, 9.0).argmax // => 1
      * Array.empty[Double].argmax // => -1
      * }}}
      *
      * NaN follows numpy: if there is one, the result is the index of the first.
      */
    def argmax: Int =
      val n = vec.length
      if n == 0 then return -1
      end if
      var bestIdx = 0
      var bestVal = Double.NegativeInfinity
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

    /** The index of the smallest element, or the first of them if there are several. An empty array gives -1.
      *
      * {{{
      * Array(3.0, 9.0, 9.0, 4.0).argmin // => 0
      * Array(3.0, Double.NaN, 9.0).argmin // => 1
      * Array.empty[Double].argmin // => -1
      * }}}
      *
      * NaN follows numpy: if there is one, the result is the index of the first.
      */
    def argmin: Int =
      val n = vec.length
      if n == 0 then return -1
      end if
      var bestIdx = 0
      var bestVal = Double.PositiveInfinity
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

    /** Raises each element to `power`, in place. [[**]] returns a new array instead.
      *
      * {{{
      * val a = Array(1.0, 2.0, 3.0)
      * a.`**!`(2.0)
      * a // => [1.0, 4.0, 9.0]
      * }}}
      */
    def `**!`(power: Double): Unit = PowerKernel(vec, power, vec)

    /** Raises each element to `power`, into a new array.
      *
      * {{{
      * val a = Array(1.0, 2.0, 3.0)
      * a ** 2.0 // => [1.0, 4.0, 9.0]
      * Array(-8.0) ** 0.5 // => [NaN]
      * }}}
      *
      * Caveat: in Scala, `**` has the same precedence as `*`, and both group from the left. Put the power in
      * parentheses.
      *
      * {{{
      * val a = Array(1.0, 2.0, 3.0)
      * 2.0 * a ** 2.0 // => [4.0, 16.0, 36.0]
      * 2.0 * (a ** 2.0) // => [2.0, 8.0, 18.0]
      * }}}
      *
      * A negative element gives NaN unless `power` is an integer. Any element to the power 0 is 1, including NaN.
      */
    def **(power: Double): Array[Double] =
      val out = new Array[Double](vec.length)
      PowerKernel(vec, power, out)
      out
    end **

    /** Replaces each element `x` with `x * multiply + add`, in place. See [[fma]] for rounding.
      *
      * {{{
      * val a = Array(1.0, 2.0)
      * a.`fma!`(10.0, 0.5)
      * a // => [10.5, 20.5]
      * }}}
      */
    def `fma!`(multiply: Double, add: Double): Unit =
      var i = 0
      while i < vec.length do
        vec(i) = vec(i) * multiply + add
        i += 1
      end while
    end `fma!`

    /** `x * multiply + add` for each element `x`, into a new array.
      *
      * {{{
      * Array(1.0, 2.0).fma(10.0, 0.5) // => [10.5, 20.5]
      * }}}
      *
      * It rounds twice, after the multiplication and after the addition. The JVM rounds once (a fused multiply-add), so
      * the last digit can differ there.
      */
    def `fma`(multiply: Double, add: Double): Array[Double] =
      val newVec = Array.ofDim[Double](vec.length)
      var i = 0
      while i < vec.length do
        newVec(i) = vec(i) * multiply + add
        i += 1
      end while
      newVec
    end `fma`

    /** A new array holding `e` raised to the power of each element.
      *
      * {{{
      * Array(0.0, Double.NegativeInfinity).exp // => [1.0, 0.0]
      * }}}
      *
      * An element above about 709.78 overflows to infinity. See [[logSumExp]] for summing exponentials safely.
      */
    def exp: Array[Double] =
      applyUnaryOp(Math.exp)

    /** Replaces each element with `e` raised to the power of that element, in place. [[exp]] returns a new array
      * instead.
      *
      * {{{
      * val a = Array(0.0, Double.NegativeInfinity)
      * a.`exp!`
      * a // => [1.0, 0.0]
      * }}}
      */
    def `exp!`: Unit =
      applyUnaryOpInPlace(Math.exp)

    /** A new array holding the natural logarithm of each element.
      *
      * {{{
      * Array(1.0, 0.0, -1.0).log // => [0.0, -Infinity, NaN]
      * }}}
      *
      * Zero gives negative infinity, and a negative element gives NaN.
      */
    def log: Array[Double] =
      applyUnaryOp(Math.log)

    /** Replaces each element with its natural logarithm, in place. [[log]] returns a new array instead.
      *
      * {{{
      * val a = Array(1.0, 0.0, -1.0)
      * a.`log!`
      * a // => [0.0, -Infinity, NaN]
      * }}}
      */
    def `log!`: Unit =
      applyUnaryOpInPlace(Math.log)

    /** A new array holding the square root of each element.
      *
      * {{{
      * Array(9.0, -1.0).sqrt // => [3.0, NaN]
      * }}}
      *
      * A negative element gives NaN.
      */
    def sqrt: Array[Double] =
      applyUnaryOp(Math.sqrt)

    /** Replaces each element with its square root, in place. [[sqrt]] returns a new array instead.
      *
      * {{{
      * val a = Array(9.0, -1.0)
      * a.`sqrt!`
      * a // => [3.0, NaN]
      * }}}
      */
    def `sqrt!`: Unit =
      applyUnaryOpInPlace(Math.sqrt)

    /** A new array holding the cube root of each element.
      *
      * {{{
      * Array(8.0, -27.0).cbrt // => [2.0, -3.0]
      * }}}
      *
      * Unlike `a ** (1.0 / 3.0)`, this is defined for negative elements.
      */
    def cbrt: Array[Double] =
      applyUnaryOp(Math.cbrt)

    /** Replaces each element with its cube root, in place. [[cbrt]] returns a new array instead.
      *
      * {{{
      * val a = Array(8.0, -27.0)
      * a.`cbrt!`
      * a // => [2.0, -3.0]
      * }}}
      */
    def `cbrt!`: Unit =
      applyUnaryOpInPlace(Math.cbrt)

    /** A new array holding the sine of each element.
      *
      * {{{
      * Array(0.0).sin // => [0.0]
      * }}}
      *
      * The elements are angles in radians.
      */
    def sin: Array[Double] =
      applyUnaryOp(Math.sin)

    /** Replaces each element with its sine, in place. [[sin]] returns a new array instead.
      *
      * {{{
      * val a = Array(0.0)
      * a.`sin!`
      * a // => [0.0]
      * }}}
      */
    def `sin!`: Unit =
      applyUnaryOpInPlace(Math.sin)

    /** A new array holding the cosine of each element.
      *
      * {{{
      * Array(0.0).cos // => [1.0]
      * }}}
      *
      * The elements are angles in radians.
      */
    def cos: Array[Double] =
      applyUnaryOp(Math.cos)

    /** Replaces each element with its cosine, in place. [[cos]] returns a new array instead.
      *
      * {{{
      * val a = Array(0.0)
      * a.`cos!`
      * a // => [1.0]
      * }}}
      */
    def `cos!`: Unit =
      applyUnaryOpInPlace(Math.cos)

    /** A new array holding the tangent of each element.
      *
      * {{{
      * Array(0.0).tan // => [0.0]
      * }}}
      *
      * The elements are angles in radians.
      */
    def tan: Array[Double] =
      applyUnaryOp(Math.tan)

    /** Replaces each element with its tangent, in place. [[tan]] returns a new array instead.
      *
      * {{{
      * val a = Array(0.0)
      * a.`tan!`
      * a // => [0.0]
      * }}}
      */
    def `tan!`: Unit =
      applyUnaryOpInPlace(Math.tan)

    /** A new array holding the arc sine of each element, in radians.
      *
      * {{{
      * Array(0.0, 2.0).asin // => [0.0, NaN]
      * }}}
      *
      * An element outside -1 to 1 gives NaN.
      */
    def asin: Array[Double] =
      applyUnaryOp(Math.asin)

    /** Replaces each element with its arc sine, in radians, in place. [[asin]] returns a new array instead.
      *
      * {{{
      * val a = Array(0.0, 2.0)
      * a.`asin!`
      * a // => [0.0, NaN]
      * }}}
      */
    def `asin!`: Unit =
      applyUnaryOpInPlace(Math.asin)

    /** A new array holding the arc cosine of each element, in radians.
      *
      * {{{
      * Array(1.0).acos // => [0.0]
      * }}}
      *
      * An element outside -1 to 1 gives NaN.
      */
    def acos: Array[Double] =
      applyUnaryOp(Math.acos)

    /** Replaces each element with its arc cosine, in radians, in place. [[acos]] returns a new array instead.
      *
      * {{{
      * val a = Array(1.0)
      * a.`acos!`
      * a // => [0.0]
      * }}}
      */
    def `acos!`: Unit =
      applyUnaryOpInPlace(Math.acos)

    /** A new array holding the arc tangent of each element, in radians.
      *
      * {{{
      * Array(0.0).atan // => [0.0]
      * }}}
      */
    def atan: Array[Double] =
      applyUnaryOp(Math.atan)

    /** Replaces each element with its arc tangent, in radians, in place. [[atan]] returns a new array instead.
      *
      * {{{
      * val a = Array(0.0)
      * a.`atan!`
      * a // => [0.0]
      * }}}
      */
    def `atan!`: Unit =
      applyUnaryOpInPlace(Math.atan)

    /** A new array holding the hyperbolic sine of each element.
      *
      * {{{
      * Array(0.0).sinh // => [0.0]
      * }}}
      */
    def sinh: Array[Double] =
      applyUnaryOp(Math.sinh)

    /** Replaces each element with its hyperbolic sine, in place. [[sinh]] returns a new array instead.
      *
      * {{{
      * val a = Array(0.0)
      * a.`sinh!`
      * a // => [0.0]
      * }}}
      */
    def `sinh!`: Unit =
      applyUnaryOpInPlace(Math.sinh)

    /** A new array holding the hyperbolic cosine of each element.
      *
      * {{{
      * Array(0.0).cosh // => [1.0]
      * }}}
      */
    def cosh: Array[Double] =
      applyUnaryOp(Math.cosh)

    /** Replaces each element with its hyperbolic cosine, in place. [[cosh]] returns a new array instead.
      *
      * {{{
      * val a = Array(0.0)
      * a.`cosh!`
      * a // => [1.0]
      * }}}
      */
    def `cosh!`: Unit =
      applyUnaryOpInPlace(Math.cosh)

    /** A new array holding the hyperbolic tangent of each element.
      *
      * {{{
      * Array(0.0, Double.PositiveInfinity).tanh // => [0.0, 1.0]
      * }}}
      */
    def tanh: Array[Double] =
      applyUnaryOp(Math.tanh)

    /** Replaces each element with its hyperbolic tangent, in place. [[tanh]] returns a new array instead.
      *
      * {{{
      * val a = Array(0.0, Double.PositiveInfinity)
      * a.`tanh!`
      * a // => [0.0, 1.0]
      * }}}
      */
    def `tanh!`: Unit =
      applyUnaryOpInPlace(Math.tanh)

    /** A new array holding `e` raised to the power of each element, minus one.
      *
      * {{{
      * Array(0.0).expm1 // => [0.0]
      * }}}
      *
      * More accurate than `a.exp - 1.0` for elements close to zero.
      */
    def expm1: Array[Double] =
      applyUnaryOp(Math.expm1)

    /** Replaces each element with `e` raised to its power, minus one, in place. [[expm1]] returns a new array instead.
      *
      * {{{
      * val a = Array(0.0)
      * a.`expm1!`
      * a // => [0.0]
      * }}}
      */
    def `expm1!`: Unit =
      applyUnaryOpInPlace(Math.expm1)

    /** A new array holding the base 10 logarithm of each element.
      *
      * {{{
      * Array(1000.0, 1.0).log10 // => [3.0, 0.0]
      * }}}
      */
    def log10: Array[Double] =
      applyUnaryOp(Math.log10)

    /** Replaces each element with its base 10 logarithm, in place. [[log10]] returns a new array instead.
      *
      * {{{
      * val a = Array(1000.0, 1.0)
      * a.`log10!`
      * a // => [3.0, 0.0]
      * }}}
      */
    def `log10!`: Unit =
      applyUnaryOpInPlace(Math.log10)

    /** A new array holding the natural logarithm of one plus each element.
      *
      * {{{
      * Array(0.0).log1p // => [0.0]
      * }}}
      *
      * More accurate than `(a + 1.0).log` for elements close to zero.
      */
    def log1p: Array[Double] =
      applyUnaryOp(Math.log1p)

    /** Replaces each element with the natural logarithm of one plus that element, in place. [[log1p]] returns a new
      * array instead.
      *
      * {{{
      * val a = Array(0.0)
      * a.`log1p!`
      * a // => [0.0]
      * }}}
      */
    def `log1p!`: Unit =
      applyUnaryOpInPlace(Math.log1p)

    /** A new array holding the absolute value of each element.
      *
      * {{{
      * Array(-1.5, 2.0).abs // => [1.5, 2.0]
      * }}}
      */
    def abs: Array[Double] =
      applyUnaryOp(Math.abs)

    /** Replaces each element with its absolute value, in place. [[abs]] returns a new array instead.
      *
      * {{{
      * val a = Array(-1.5, 2.0)
      * a.`abs!`
      * a // => [1.5, 2.0]
      * }}}
      */
    def `abs!`: Unit =
      applyUnaryOpInPlace(Math.abs)

    /** Negates each element, into a new array. Prefer the prefix form `-a`, which also exists on the JVM; this does
      * not.
      *
      * {{{
      * Array(1.0, -2.0).- // => [-1.0, 2.0]
      * }}}
      */
    def - : Array[Double] =
      applyUnaryOp(-_)

    /** Negates each element, in place.
      *
      * {{{
      * val a = Array(1.0, -2.0)
      * a.`-!`
      * a // => [-1.0, 2.0]
      * }}}
      */
    def `-!`: Unit =
      applyUnaryOpInPlace(-_)

    /** Applies `op` to every element, into a new array. Inline, so that `op` does not become a closure call. */
    private inline def applyUnaryOp(inline op: Double => Double): Array[Double] =
      val newVec = Array.ofDim[Double](vec.length)
      var i = 0
      while i < vec.length do
        newVec(i) = op(vec(i))
        i += 1
      end while
      newVec
    end applyUnaryOp

    /** Applies `op` to every element in place. Inline, so that `op` does not become a closure call. */
    private inline def applyUnaryOpInPlace(inline op: Double => Double): Unit =
      var i = 0
      while i < vec.length do
        vec(i) = op(vec(i))
        i += 1
      end while
    end applyUnaryOpInPlace

    /** Divides by an array, element by element, into a new array.
      *
      * {{{
      * Array(5.0, 8.0) / Array(1.0, 2.0) // => [5.0, 4.0]
      * Array(5.0, 8.0) / Array(1.0) // throws VectorDimensionMismatch
      * }}}
      *
      * Dividing by zero follows IEEE, giving an infinity or NaN.
      *
      * @throws vecxt.VectorDimensionMismatch
      *   if the arrays differ in length
      */
    def /(d: Array[Double]): Array[Double] =
      dimCheck(vec, d)
      val n = vec.length
      val res = Array.ofDim[Double](n)
      var i = 0
      while i < n do
        res(i) = vec(i) / d(i)
        i += 1
      end while
      res
    end /

    /** For each element, the product of all the others. It does not divide, so zeros are handled correctly.
      *
      * {{{
      * Array(2.0, 3.0, 4.0).productExceptSelf // => [12.0, 8.0, 6.0]
      * Array(0.0, 2.0, 3.0).productExceptSelf // => [6.0, 0.0, 0.0]
      * }}}
      *
      * It takes linear time. An empty array currently throws an `ArrayIndexOutOfBoundsException`.
      */
    def productExceptSelf: Array[Double] =
      val n = vec.length
      val left = Array.ofDim[Double](n)
      val right = Array.ofDim[Double](n)
      val result = Array.ofDim[Double](n)

      left(0) = 1.0
      right(n - 1) = 1.0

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

    /** The logarithm of the sum of the exponentials, `log(sum(exp(x_i)))`, without overflowing or underflowing on the
      * way.
      *
      * {{{
      * Array(0.0, 0.0).logSumExp == math.log(2.0) // => true
      * Array(1000.0, 1000.0).exp.sum // => Infinity
      * Array(1000.0, 1000.0).logSumExp.round // => 1001
      * }}}
      *
      * It subtracts the largest element before taking exponentials: `max(x) + log(sum(exp(x_i - max(x))))`. An empty
      * array gives negative infinity.
      *
      * Caveat: the result is currently NaN if an element is positive infinity, or if every element is negative
      * infinity. They should give positive and negative infinity.
      *
      * {{{
      * Array(Double.PositiveInfinity, 1.0).logSumExp.isNaN // => true
      * }}}
      */
    def logSumExp: Double =
      val maxVal = vec.max
      var sumExp = 0.0
      var i = 0
      while i < vec.length do
        sumExp += Math.exp(vec(i) - maxVal)
        i += 1
      end while
      maxVal + Math.log(sumExp)
    end logSumExp

    /** Multiplies two arrays, element by element, into a new array.
      *
      * {{{
      * Array(5.0, 8.0) * Array(1.0, 2.0) // => [5.0, 16.0]
      * Array(5.0, 8.0) * Array(1.0) // throws VectorDimensionMismatch
      * }}}
      *
      * This is not the dot product: see [[dot]].
      *
      * @throws vecxt.VectorDimensionMismatch
      *   if the arrays differ in length
      */
    def *(d: Array[Double]): Array[Double] =
      dimCheck(vec, d)
      val n = vec.length
      val res = Array.ofDim[Double](n)

      var i = 0
      while i < n do
        res(i) = vec(i) * d(i)
        i += 1
      end while
      res
    end *

    /** Multiplies two arrays, element by element, into a new array. The same as `*`.
      *
      * {{{
      * Array(5.0, 8.0) *:* Array(1.0, 2.0) // => [5.0, 16.0]
      * }}}
      *
      * @throws vecxt.VectorDimensionMismatch
      *   if the arrays differ in length
      */
    def *:*(d: Array[Double]): Array[Double] = vec.*(d)

    /** Multiplies this array by another, element by element, in place. The same as `*=`.
      *
      * {{{
      * val a = Array(5.0, 8.0)
      * a *:*= Array(1.0, 2.0)
      * a // => [5.0, 16.0]
      * }}}
      *
      * @throws vecxt.VectorDimensionMismatch
      *   if the arrays differ in length
      */
    def *:*=(d: Array[Double]): Unit = vec.*=(d)

    /** Multiplies this array by another, element by element, in place.
      *
      * {{{
      * val a = Array(5.0, 8.0)
      * a *= Array(1.0, 2.0)
      * a // => [5.0, 16.0]
      * }}}
      *
      * @throws vecxt.VectorDimensionMismatch
      *   if the arrays differ in length
      */
    def *=(d: Array[Double]): Unit =
      dimCheck(vec, d)
      val n = vec.length

      var i = 0
      while i < n do
        vec(i) = vec(i) * d(i)
        i += 1
      end while
    end *=

    /** The outer product: a matrix whose element `(i, j)` is `vec(i) * other(j)`. It has a row for each element of this
      * array and a column for each element of `other`, which may differ in length.
      *
      * {{{
      * val m = Array(1.0, 2.0).outer(Array(10.0, 20.0, 30.0))
      * m // => [[10.0, 20.0, 30.0], [20.0, 40.0, 60.0]]
      * m.shape // => (2, 3)
      * }}}
      */
    def outer(other: Array[Double])(using ClassTag[Double]): Matrix[Double] =
      val n = vec.length
      val m = other.length
      val out: Array[Double] = Array.ofDim[Double](n * m)

      var i = 0
      while i < n do
        var j = 0
        while j < m do
          out(j * n + i) = vec(i) * other(j)
          j = j + 1
        end while
        i = i + 1
      end while
      Matrix[Double](out, (n, m))
    end outer

    /** Whether each element is equal to `num`, as a mask.
      *
      * {{{
      * Array(1.0, 2.0, 3.0) =:= 2.0 // => [false, true, false]
      * }}}
      *
      * The comparison is exact, and NaN is not equal to itself. `==` on arrays is different: it asks whether they are
      * the same object.
      */
    def =:=(num: Double): Array[Boolean] =
      logicalIdx((a, b) => a == b, num)

    /** Whether each element differs from `num`, as a mask.
      *
      * {{{
      * Array(1.0, 2.0, 3.0) !:= 2.0 // => [true, false, true]
      * }}}
      *
      * NaN differs from everything, including NaN.
      *
      * Caveat: Scala treats an operator that ends in `=` as an assignment, with the lowest precedence of all. So
      * `a !:= 2.0 && m` means `a !:= (2.0 && m)`, which does not compile. Use parentheses.
      *
      * {{{
      * val a = Array(1.0, 2.0, 3.0)
      * (a !:= 2.0) && (a < 3.0) // => [true, false, false]
      * }}}
      */
    def !:=(num: Double): Array[Boolean] =
      logicalIdx((a, b) => a != b, num)

    /** Whether each element is less than `num`, as a mask.
      *
      * {{{
      * Array(1.0, 2.0, 3.0) < 2.0 // => [true, false, false]
      * }}}
      *
      * A comparison with NaN is false. Combine masks with `&&` and `||`, and select elements with `mask`.
      *
      * {{{
      * val a = Array(1.0, 2.0, 3.0)
      * a.mask(a > 1.0 && a < 3.0) // => [2.0]
      * }}}
      */
    def <(num: Double): Array[Boolean] =
      logicalIdx((a, b) => a < b, num)

    /** Whether each element is less than or equal to `num`, as a mask.
      *
      * {{{
      * Array(1.0, 2.0, 3.0) <= 2.0 // => [true, true, false]
      * }}}
      */
    def <=(num: Double): Array[Boolean] =
      logicalIdx((a, b) => a <= b, num)

    /** Whether each element is greater than `num`, as a mask.
      *
      * {{{
      * Array(1.0, 2.0, 3.0) > 2.0 // => [false, false, true]
      * }}}
      */
    def >(num: Double): Array[Boolean] =
      logicalIdx((a, b) => a > b, num)

    /** Whether each element is greater than or equal to `num`, as a mask.
      *
      * {{{
      * Array(1.0, 2.0, 3.0) >= 2.0 // => [false, true, true]
      * }}}
      */
    def >=(num: Double): Array[Boolean] =
      logicalIdx((a, b) => a >= b, num)

    /** Tests each element against `num` with `op`, giving a mask. The comparison operators are built on this. It is not
      * available on the JVM.
      *
      * {{{
      * Array(1.0, 2.0, 3.0).logicalIdx((x, n) => x == n, 2.0) // => [false, true, false]
      * }}}
      */
    inline def logicalIdx(
        inline op: (Double, Double) => Boolean,
        inline num: Double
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
  end extension

  extension (vec: Array[Boolean])
    // inline def trues: Int =
    //   var sum = 0
    //   for i <- 0 until vec.length do if vec(i) then sum = sum + 1
    //   end for
    //   sum
    // end trues

    /** Whether both masks are true at each position, as a new mask.
      *
      * {{{
      * Array(true, true, false) && Array(true, false, false) // => [true, false, false]
      * }}}
      *
      * Caveat: the lengths are not checked. The extra elements of a longer `thatIdx` are ignored, and a shorter one
      * throws an `ArrayIndexOutOfBoundsException`.
      */
    def &&(thatIdx: Array[Boolean]): Array[Boolean] = BooleanWords.and(vec, thatIdx)

    /** Whether either of the two masks is true at each position, as a new mask.
      *
      * {{{
      * Array(true, true, false) || Array(true, false, false) // => [true, true, false]
      * }}}
      *
      * Caveat: the lengths are not checked. The extra elements of a longer `thatIdx` are ignored, and a shorter one
      * throws an `ArrayIndexOutOfBoundsException`.
      */
    def ||(thatIdx: Array[Boolean]): Array[Boolean] = BooleanWords.or(vec, thatIdx)

    // def copy: Array[Boolean] =
    //   val copyOfThisVector: Array[Boolean] = new Array[Boolean](vec.length)
    //   var i = 0
    //   while i < vec.length do
    //     copyOfThisVector(i) = vec(i)
    //     i = i + 1
    //   end while
    //   copyOfThisVector
    // end copy
  end extension

  extension [A: ClassTag](vec: Array[A])

    /** The elements at which the mask is true, in order, for an array of any type.
      *
      * {{{
      * Array("a", "b", "c")(Array(true, false, true)) // => [a, c]
      * }}}
      *
      * Caveat: the lengths are currently not checked. A shorter mask leaves out the remaining elements, and a longer
      * one throws an `ArrayIndexOutOfBoundsException` if it is true beyond the end. `a.mask(index)` checks, and works
      * on every platform.
      *
      * {{{
      * Array(1.0, 2.0, 3.0)(Array(true, false)) // => [1.0]
      * Array(1.0, 2.0, 3.0).mask(Array(true, false)) // throws VectorDimensionMismatch
      * }}}
      */
    def apply(index: Array[Boolean]): Array[A] =
      val truely = index.trues
      val newVec = Array.ofDim[A](truely)
      var j = 0
      for i <- 0 until index.length do
        // println(s"i: $i  || j: $j || ${index(i)} ${vec(i)} ")
        if index(i) then
          newVec(j) = vec(i)
          j += 1
      end for
      newVec
    end apply
  end extension

  extension (vec: Array[Double])

    /** The elements at which the mask is true, in order.
      *
      * {{{
      * val a = Array(1.0, 2.0, 3.0)
      * a(Array(true, false, true)) // => [1.0, 3.0]
      * a(a > 1.0) // => [2.0, 3.0]
      * }}}
      *
      * Caveat: the lengths are currently not checked, as they are on JS. A shorter mask leaves out the remaining
      * elements, and a longer one throws an `ArrayIndexOutOfBoundsException` if it is true beyond the end. Use
      * `a.mask(index)`, which checks, and which also works on every platform.
      *
      * {{{
      * Array(1.0, 2.0, 3.0)(Array(true, false)) // => [1.0]
      * }}}
      */
    def apply(index: Array[Boolean]) =
      val trues = index.trues
      val newVec = new Array[Double](trues)
      var j = 0
      for i <- 0 until index.length do
        // println(s"i: $i  || j: $j || ${index(i)} ${vec(i)} ")
        if index(i) then
          newVec(j) = vec(i)
          j += 1
      end for
      newVec
    end apply

    /** The same as [[min]].
      *
      * {{{
      * Array(1.0, 3.0, 2.0).minSIMD // => 1.0
      * }}}
      */
    def minSIMD: Double = JsNativeReductions.min(vec)

    /** The same as [[max]].
      *
      * {{{
      * Array(1.0, 3.0, 2.0).maxSIMD // => 3.0
      * }}}
      */
    def maxSIMD: Double = JsNativeReductions.max(vec)

    // Without these, `vec.max` falls back to `ArrayOps.max`, which throws on an empty array and differs from the JVM.
    /** The smallest element. If any element is NaN, the result is NaN.
      *
      * {{{
      * Array(1.0, 3.0, 2.0).min // => 1.0
      * Array(1.0, Double.NaN).min.isNaN // => true
      * Array.empty[Double].min // => Infinity
      * }}}
      *
      * An empty array gives positive infinity, where the standard library would throw. [[argmin]] gives the position.
      */
    def min: Double = minSIMD

    /** The largest element. If any element is NaN, the result is NaN.
      *
      * {{{
      * Array(1.0, 3.0, 2.0).max // => 3.0
      * Array(1.0, Double.NaN).max.isNaN // => true
      * Array.empty[Double].max // => -Infinity
      * }}}
      *
      * An empty array gives negative infinity, where the standard library would throw. [[argmax]] gives the position.
      */
    def max: Double = maxSIMD

    /** The product of the elements. One for an empty array.
      *
      * {{{
      * Array(2.0, 3.0, 4.0).product // => 24.0
      * }}}
      *
      * Long products overflow to infinity or underflow to zero easily: `a.log.sum` is the safer form for positive
      * elements.
      */
    def product: Double = JsNativeReductions.product(vec)

    /** The same as [[product]]. The name exists for compatibility with the JVM.
      *
      * {{{
      * Array(2.0, 3.0, 4.0).productSIMD // => 24.0
      * }}}
      */
    def productSIMD: Double = product

    /** The difference between each element and the one before it. The first element is kept as it is, so the result has
      * the same length, and [[cumsum]] undoes it, apart from rounding.
      *
      * {{{
      * val a = Array(1.0, 4.0, 9.0)
      * a.increments // => [1.0, 3.0, 5.0]
      * a.increments.cumsum // => [1.0, 4.0, 9.0]
      * }}}
      *
      * An empty array currently throws an `ArrayIndexOutOfBoundsException`.
      */
    def increments: Array[Double] =
      val out = new Array[Double](vec.length)
      out(0) = vec(0)
      var i = 1
      while i < vec.length do
        out(i) = vec(i) - vec(i - 1)
        i = i + 1
      end while
      out
    end increments

    /** The Pearson correlation coefficient of two arrays, from -1 to 1. It measures how close to linear their
      * relationship is.
      *
      * {{{
      * val x = Array(1.0, 2.0, 3.0)
      * x.pearsonCorrelationCoefficient(Array(2.0, 4.0, 6.0)) // => 1.0
      * x.pearsonCorrelationCoefficient(Array(6.0, 4.0, 2.0)) // => -1.0
      * x.pearsonCorrelationCoefficient(Array(1.0, 1.0, 1.0)).isNaN // => true
      * }}}
      *
      * The result is NaN if either array is constant, has fewer than two elements, or contains NaN. [[corr]] is a
      * shorter name for this.
      *
      * @throws vecxt.VectorDimensionMismatch
      *   if the arrays differ in length
      */
    def pearsonCorrelationCoefficient(thatVector: Array[Double]): Double =
      dimCheck(vec, thatVector)
      JsNativeReductions.pearson(vec, thatVector)
    end pearsonCorrelationCoefficient

    /** Spearman's rank correlation: the Pearson correlation of the [[elementRanks]]. It is 1 for any increasing
      * relationship, linear or not.
      *
      * {{{
      * val x = Array(1.0, 2.0, 3.0)
      * x.spearmansRankCorrelation(Array(1.0, 10.0, 1000.0)) // => 1.0
      * }}}
      *
      * Caveat: NaN does not propagate. It is ranked above every other value, so the result looks valid.
      *
      * {{{
      * Array(1.0, Double.NaN, 3.0).spearmansRankCorrelation(Array(1.0, 2.0, 3.0)) // => 0.5
      * }}}
      *
      * @throws vecxt.VectorDimensionMismatch
      *   if the arrays differ in length
      */
    def spearmansRankCorrelation(thatVector: Array[Double]): Double =
      dimCheck(vec, thatVector)
      val theseRanks = vec.elementRanks
      val thoseRanks = thatVector.elementRanks
      theseRanks.pearsonCorrelationCoefficient(thoseRanks)
    end spearmansRankCorrelation

    // An alias - pearson is the most commonly requested type of correlation
    /** The Pearson correlation of two arrays. A shorter name for [[pearsonCorrelationCoefficient]].
      *
      * {{{
      * Array(1.0, 2.0, 3.0).corr(Array(2.0, 4.0, 6.0)) // => 1.0
      * }}}
      *
      * @throws vecxt.VectorDimensionMismatch
      *   if the arrays differ in length
      */
    def corr(thatVector: Array[Double]): Double =
      pearsonCorrelationCoefficient(thatVector)

    /** The rank of each element, counting from 1 for the smallest. Equal elements share the average of their ranks.
      *
      * {{{
      * Array(10.0, 30.0, 20.0, 20.0).elementRanks // => [1.0, 4.0, 2.5, 2.5]
      * }}}
      *
      * NaNs rank above everything else, in the order that they appear. To sort, use `argsort` instead.
      */
    def elementRanks: Array[Double] = ElementRanks(vec)

    /** The population variance, which divides by `n`. NumPy has the same default; R and pandas divide by `n - 1`.
      *
      * {{{
      * val a = Array(2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0)
      * a.variance // => 4.0
      * }}}
      *
      * An empty array gives NaN. Use `variance(VarianceMode.Sample)` to divide by `n - 1`.
      */
    def variance: Double = variance(VarianceMode.Population)

    /** The variance, dividing by `n` for `Population` or by `n - 1` for `Sample`.
      *
      * {{{
      * val a = Array(1.0, 2.0, 3.0)
      * a.variance(VarianceMode.Sample) // => 1.0
      * Array(1.0, 3.0).variance(VarianceMode.Population) // => 1.0
      * Array(1.0).variance(VarianceMode.Sample).isNaN // => true
      * }}}
      *
      * An empty array gives NaN, and so does the sample variance of a single element.
      */
    def variance(mode: VarianceMode): Double =
      meanAndVariance(mode).variance
    end variance

    /** The population standard deviation, which divides by `n`.
      *
      * {{{
      * val a = Array(2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0)
      * a.std // => 2.0
      * }}}
      */
    def std: Double = std(VarianceMode.Population)

    /** The standard deviation: the square root of [[variance]] in the same mode.
      *
      * {{{
      * Array(1.0, 2.0, 3.0).std(VarianceMode.Sample) // => 1.0
      * }}}
      */
    def std(mode: VarianceMode): Double =
      Math.sqrt(vec.variance(mode))

    /** The population standard deviation. The same as [[std]].
      *
      * {{{
      * val a = Array(2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0)
      * a.stdDev // => 2.0
      * }}}
      */
    def stdDev: Double = stdDev(VarianceMode.Population)

    /** The same as `std(mode)`.
      *
      * {{{
      * Array(1.0, 2.0, 3.0).stdDev(VarianceMode.Sample) // => 1.0
      * }}}
      */
    def stdDev(mode: VarianceMode): Double = std(mode)

    /** The mean and the population variance. This costs less than asking for the two separately, because the variance
      * needs the mean.
      *
      * {{{
      * val mv = Array(1.0, 3.0).meanAndVariance
      * mv.mean // => 2.0
      * mv.variance // => 1.0
      * }}}
      *
      * The result is a class rather than a tuple, so `val (m, v) = ...` does not work.
      */
    def meanAndVariance: MeanAndVariance =
      meanAndVariance(VarianceMode.Population)

    /** The mean and the variance, dividing by `n` for `Population` or by `n - 1` for `Sample`.
      *
      * {{{
      * Array(1.0, 2.0, 3.0).meanAndVariance(VarianceMode.Sample).variance // => 1.0
      * }}}
      */
    def meanAndVariance(mode: VarianceMode): MeanAndVariance =
      JsNativeReductions.meanAndVariance(vec, mode)

    /** The arithmetic mean. NaN for an empty array.
      *
      * {{{
      * Array(1.0, 2.0, 6.0).mean // => 3.0
      * }}}
      */
    def mean: Double = vec.sumSIMD / vec.length

    /** The same as [[sum]]. The name exists for compatibility with the JVM.
      *
      * {{{
      * Array(1.0, 2.0, 3.5).sumSIMD // => 6.5
      * }}}
      */
    def sumSIMD: Double = sum

    /** Exists only on the JVM: here, a call does not compile. Slice the array instead, which copies the segment.
      *
      * {{{
      * Array(1.0, 3.0, 5.0, 7.0).slice(1, 3).sumSIMD // => 8.0
      * }}}
      */
    inline def sumSIMD(from: Int, len: Int): Double =
      scala.compiletime.error(
        "sumSIMD(from, len) is JVM-only (vecxt.jvm doublearrays). Use the whole-array sumSIMD, or slice the array first."
      )

    /** The sum of the elements. Zero for an empty array.
      *
      * {{{
      * Array(1.0, 2.0, 3.5).sum // => 6.5
      * }}}
      *
      * The elements are not added in strictly left to right order, so the last digit can differ from that of a simple
      * loop, and between platforms.
      */
    def sum: Double = JsNativeReductions.sum(vec)

    /** Replaces each element with the sum of the elements up to and including it, in place.
      *
      * {{{
      * val a = Array(1.0, 2.0, 3.0)
      * a.`cumsum!`
      * a // => [1.0, 3.0, 6.0]
      * }}}
      */
    def `cumsum!`: Unit =
      var i = 1
      while i < vec.length do
        vec(i) = vec(i - 1) + vec(i)
        i = i + 1
      end while
    end `cumsum!`

    /** The running total: element `i` is the sum of the elements up to and including `i`. [[increments]] undoes it.
      *
      * {{{
      * Array(1.0, 2.0, 3.0).cumsum // => [1.0, 3.0, 6.0]
      * }}}
      */
    def cumsum: Array[Double] =
      val out = vec.clone
      out.`cumsum!`
      out
    end cumsum

    /** Negates each element, into a new array.
      *
      * {{{
      * -Array(1.0, -2.0) // => [-1.0, 2.0]
      * }}}
      *
      * Caveat: this binds more tightly than any operator, so `-a ** 2.0` is `(-a) ** 2.0`.
      *
      * {{{
      * -Array(1.0, 2.0) ** 2.0 // => [1.0, 4.0]
      * }}}
      */
    def unary_- : Array[Double] =
      val newVec = Array.ofDim[Double](vec.length)
      var i = 0
      while i < vec.length do
        newVec(i) = -vec(i)
        i += 1
      end while
      newVec
    end unary_-

    // An empty array has no element 0 to point at.
    /** The Euclidean norm: the square root of the sum of the squares. Zero for an empty array.
      *
      * {{{
      * Array(3.0, 4.0).norm // => 5.0
      * }}}
      *
      * It is scaled to avoid overflow. On the JVM and JS, a norm above about 1e154 overflows to infinity.
      */
    def norm: Double = if vec.length == 0 then 0.0 else blas.cblas_dnrm2(vec.length, vec.at(0), 1)

    /** Exists only on the JVM: here, a call does not compile. Slice the array instead, which copies the segment.
      *
      * {{{
      * Array(1.0, 3.0, 4.0, 9.0).slice(1, 3).norm // => 5.0
      * }}}
      */
    inline def norm(from: Int, len: Int): Double =
      scala.compiletime.error(
        "norm(from, len) is JVM-only (vecxt.jvm doublearrays). Use the whole-array norm, or slice the array first."
      )

    /** The dot product: the sum of the products of matching elements.
      *
      * {{{
      * Array(1.0, 2.0, 3.0).dot(Array(4.0, 5.0, 6.0)) // => 32.0
      * Array(1.0, 2.0).dot(Array(1.0)) // throws VectorDimensionMismatch
      * }}}
      *
      * Caveat: on Scala Native this currently throws an `ArrayIndexOutOfBoundsException` for an empty array. The JVM
      * and JS give zero.
      *
      * {{{
      * Array.empty[Double].dot(Array.empty[Double]) // throws ArrayIndexOutOfBoundsException
      * }}}
      *
      * @throws vecxt.VectorDimensionMismatch
      *   if the arrays differ in length
      */
    def dot(v1: Array[Double]): Double =
      dimCheck(vec, v1)
      blas.cblas_ddot(vec.length, vec.at(0), 1, v1.at(0), 1)
    end dot

    /** Subtracts an array, element by element, into a new array.
      *
      * {{{
      * Array(5.0, 8.0) - Array(1.0, 2.0) // => [4.0, 6.0]
      * Array(5.0, 8.0) - Array(1.0) // throws VectorDimensionMismatch
      * }}}
      *
      * Caveat: on Scala Native this currently throws an `ArrayIndexOutOfBoundsException` for an empty array. The JVM
      * and JS accept one.
      *
      * @throws vecxt.VectorDimensionMismatch
      *   if the arrays differ in length
      */
    def -(vec2: Array[Double]): Array[Double] =
      val out = vec.clone
      out -= vec2
      out
    end -

    /** Subtracts an array from this one, element by element, in place.
      *
      * {{{
      * val a = Array(5.0, 8.0)
      * a -= Array(1.0, 2.0)
      * a // => [4.0, 6.0]
      * }}}
      *
      * Caveat: on Scala Native this currently throws an `ArrayIndexOutOfBoundsException` for an empty array. The JVM
      * and JS accept one.
      *
      * @throws vecxt.VectorDimensionMismatch
      *   if the arrays differ in length
      */
    def -=(vec2: Array[Double]): Unit =
      dimCheck(vec, vec2)
      blas.cblas_daxpy(vec.length, -1.0, vec2.at(0), 1, vec.at(0), 1)
    end -=

    /** Adds two arrays, element by element, into a new array.
      *
      * {{{
      * Array(5.0, 8.0) + Array(1.0, 2.0) // => [6.0, 10.0]
      * Array(5.0, 8.0) + Array(1.0) // throws VectorDimensionMismatch
      * }}}
      *
      * This is arithmetic, not concatenation, which is `++`.
      *
      * Caveat: on Scala Native this currently throws an `ArrayIndexOutOfBoundsException` for an empty array. The JVM
      * and JS accept one.
      *
      * @throws vecxt.VectorDimensionMismatch
      *   if the arrays differ in length
      */
    def +(vec2: Array[Double]): Array[Double] =
      val out = vec.clone
      out += vec2
      out
    end +

    /** Adds an array to this one, element by element, in place.
      *
      * {{{
      * val a = Array(5.0, 8.0)
      * a += Array(1.0, 2.0)
      * a // => [6.0, 10.0]
      * }}}
      *
      * Caveat: on Scala Native this currently throws an `ArrayIndexOutOfBoundsException` for an empty array. The JVM
      * and JS accept one.
      *
      * @throws vecxt.VectorDimensionMismatch
      *   if the arrays differ in length
      */
    def +=(vec2: Array[Double]): Unit =
      dimCheck(vec, vec2)
      blas.cblas_daxpy(vec.length, 1.0, vec2.at(0), 1, vec.at(0), 1)
    end +=

    /** Adds a scalar to each element, into a new array. The same as `+`.
      *
      * {{{
      * Array(5.0, 8.0) +:+ 2.0 // => [7.0, 10.0]
      * }}}
      */
    def +:+(d: Double): Array[Double] =
      val out = vec.clone
      out +:+= d
      out
    end +:+

    /** Adds a scalar to each element, in place. The same as `+=`.
      *
      * {{{
      * val a = Array(5.0, 8.0)
      * a +:+= 2.0
      * a // => [7.0, 10.0]
      * }}}
      */
    def +:+=(d: Double): Unit =
      var i = 0
      while i < vec.length do
        vec(i) = vec(i) + d
        i = i + 1
      end while
    end +:+=

    /** Adds two arrays, element by element, into a new array. The same as `+`.
      *
      * {{{
      * Array(5.0, 8.0).add(Array(1.0, 2.0)) // => [6.0, 10.0]
      * }}}
      *
      * Caveat: on Scala Native this currently throws an `ArrayIndexOutOfBoundsException` for an empty array. The JVM
      * and JS accept one.
      *
      * @throws vecxt.VectorDimensionMismatch
      *   if the arrays differ in length
      */
    def add(d: Array[Double]): Array[Double] = vec + d

    /** Multiplies each element by a scalar, in place. The same as `*=`.
      *
      * {{{
      * val a = Array(5.0, 8.0)
      * a.multInPlace(2.0)
      * a // => [10.0, 16.0]
      * }}}
      *
      * Caveat: on Scala Native this currently throws an `ArrayIndexOutOfBoundsException` for an empty array. The JVM
      * and JS accept one.
      */
    def multInPlace(d: Double): Unit = vec *= d

    /** Exists only on the JVM: here, a call does not compile. Loop over the indices instead.
      *
      * {{{
      * val a = Array(5.0, 8.0, 9.0)
      * for i <- 1 until 3 do a(i) = a(i) * 2.0
      * a // => [5.0, 16.0, 18.0]
      * }}}
      */
    inline def multInPlace(d: Double, from: Int, len: Int): Unit =
      scala.compiletime.error(
        "multInPlace(d, from, len) is JVM-only (vecxt.jvm doublearrays). Use the whole-array multInPlace, or slice the array first."
      )

    /** Subtracts a scalar from each element, into a new array.
      *
      * {{{
      * Array(5.0, 8.0) - 2.0 // => [3.0, 6.0]
      * }}}
      */
    def -(d: Double): Array[Double] =
      val out = vec.clone()
      out -= d
      out
    end -

    /** Exists only on the JVM: here, a call does not compile. Slice the array instead, which copies the segment.
      *
      * {{{
      * Array(5.0, 8.0, 9.0).slice(1, 3) - 1.0 // => [7.0, 8.0]
      * }}}
      */
    inline def -(d: Double, from: Int, len: Int, dest: Array[Double], destFrom: Int): Unit =
      scala.compiletime.error(
        "-(d, from, len, dest, destFrom) is JVM-only (vecxt.jvm doublearrays). Use the whole-array -, or slice the array first."
      )

    /** Subtracts a scalar from each element, in place.
      *
      * {{{
      * val a = Array(5.0, 8.0)
      * a -= 2.0
      * a // => [3.0, 6.0]
      * }}}
      */
    def -=(d: Double): Unit =
      var i = 0
      while i < vec.length do
        vec(i) = vec(i) - d
        i = i + 1
      end while
    end -=

    /** Adds a scalar to each element, into a new array.
      *
      * {{{
      * Array(5.0, 8.0) + 2.0 // => [7.0, 10.0]
      * }}}
      */
    def +(d: Double): Array[Double] =
      val out = vec.clone()
      out += d
      out
    end +

    /** Exists only on the JVM: here, a call does not compile. Slice the array instead, which copies the segment.
      *
      * {{{
      * Array(5.0, 8.0, 9.0).slice(1, 3) + 1.0 // => [9.0, 10.0]
      * }}}
      */
    inline def +(d: Double, from: Int, len: Int, dest: Array[Double], destFrom: Int): Unit =
      scala.compiletime.error(
        "+(d, from, len, dest, destFrom) is JVM-only (vecxt.jvm doublearrays). Use the whole-array +, or slice the array first."
      )

    /** Adds a scalar to each element, in place.
      *
      * {{{
      * val a = Array(5.0, 8.0)
      * a += 2.0
      * a // => [7.0, 10.0]
      * }}}
      */
    def +=(d: Double): Unit =
      var i = 0
      while i < vec.length do
        vec(i) = vec(i) + d
        i = i + 1
      end while
    end +=

    /** Multiplies each element by a scalar, in place.
      *
      * {{{
      * val a = Array(5.0, 8.0)
      * a *= 2.0
      * a // => [10.0, 16.0]
      * }}}
      *
      * Caveat: on Scala Native this currently throws an `ArrayIndexOutOfBoundsException` for an empty array. The JVM
      * and JS accept one.
      */
    def *=(d: Double): Unit =
      blas.cblas_dscal(vec.length, d, vec.at(0), 1)
    end *=

    /** Exists only on the JVM: here, a call does not compile. Loop over the indices instead.
      *
      * {{{
      * val a = Array(5.0, 8.0, 9.0)
      * for i <- 1 until 3 do a(i) = a(i) * 2.0
      * a // => [5.0, 16.0, 18.0]
      * }}}
      */
    inline def *=(d: Double, from: Int, len: Int): Unit =
      scala.compiletime.error(
        "*=(d, from, len) is JVM-only (vecxt.jvm doublearrays). Use the whole-array *=, or slice the array first."
      )

    /** Multiplies each element by a scalar, into a new array.
      *
      * {{{
      * Array(5.0, 8.0) * 2.0 // => [10.0, 16.0]
      * }}}
      *
      * Caveat: on Scala Native this currently throws an `ArrayIndexOutOfBoundsException` for an empty array. The JVM
      * and JS accept one.
      */
    def *(d: Double): Array[Double] =
      val out = vec.clone
      out *= d
      out
    end *

    /** Divides each element by a scalar, in place.
      *
      * {{{
      * val a = Array(5.0, 8.0)
      * a /= 2.0
      * a // => [2.5, 4.0]
      * }}}
      *
      * It returns nothing. On the JVM and JS it returns this same array, so code that uses the result does not compile
      * here.
      */
    def /=(d: Double): Unit =
      var i = 0
      while i < vec.length do
        vec(i) = vec(i) / d
        i = i + 1
      end while
    end /=

    /** Exists only on the JVM: here, a call does not compile. Loop over the indices instead.
      *
      * {{{
      * val a = Array(5.0, 8.0, 9.0)
      * for i <- 1 until 3 do a(i) = a(i) / 2.0
      * a // => [5.0, 4.0, 4.5]
      * }}}
      */
    inline def /=(d: Double, from: Int, len: Int): Unit =
      scala.compiletime.error(
        "/=(d, from, len) is JVM-only (vecxt.jvm doublearrays). Use the whole-array /=, or slice the array first."
      )

    /** Divides each element by a scalar, into a new array.
      *
      * {{{
      * Array(5.0, 8.0) / 2.0 // => [2.5, 4.0]
      * }}}
      */
    def /(d: Double) =
      val out = vec.clone
      out /= d
      out
    end /

    /** Exists only on the JVM: here, a call does not compile. Slice the array instead, which copies the segment.
      *
      * {{{
      * Array(5.0, 8.0, 9.0).slice(1, 3) / 2.0 // => [4.0, 4.5]
      * }}}
      */
    inline def /(d: Double, from: Int, len: Int, dest: Array[Double], destFrom: Int): Unit =
      scala.compiletime.error(
        "/(d, from, len, dest, destFrom) is JVM-only (vecxt.jvm doublearrays). Use the whole-array /, or slice the array first."
      )

    /** The sample covariance, which divides by `n - 1`.
      *
      * {{{
      * Array(1.0, 2.0, 3.0).covariance(Array(2.0, 4.0, 6.0)) // => 2.0
      * }}}
      *
      * Caveats: [[variance]] divides by `n` by default, so `a.covariance(a)` equals `a.variance(VarianceMode.Sample)`
      * and not `a.variance`. The lengths are currently not checked: extra elements of a longer `thatVector` still
      * change its mean, so the result is wrong, and a shorter one throws an `IndexOutOfBoundsException`.
      *
      * {{{
      * val a = Array(1.0, 2.0, 3.0)
      * a.covariance(a) // => 1.0
      * a.variance == a.covariance(a) // => false
      * }}}
      */
    def covariance(thatVector: Array[Double]): Double =
      JsNativeReductions.sumCrossDev(vec, vec.mean, thatVector, thatVector.mean) / (vec.length - 1)
    end covariance

    // def max: Double = vec(blas.cblas_idamax(vec.length, vec.at(0), 1)) // No JS version

    /** Sets an element to zero, in place, wherever `op` holds between the matching element of `other` and `threshold`.
      *
      * {{{
      * val a = Array(1.0, 2.0, 3.0)
      * a.`zeroWhere!`(Array(5.0, -5.0, 0.0), 0.0, ComparisonOp.LE)
      * a // => [1.0, 0.0, 0.0]
      * }}}
      *
      * The test is on `other`, not on this array: pass the array itself to test its own elements. NaN satisfies only
      * `NE`.
      *
      * @param op
      *   the comparison, which must be written literally at the call, e.g. `ComparisonOp.LE`
      * @throws java.lang.AssertionError
      *   if the arrays differ in length
      */
    inline def `zeroWhere!`(
        other: Array[Double],
        threshold: Double,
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
        if hit then vec(i) = 0.0
        end if
        i += 1
      end while
    end `zeroWhere!`

    /** A copy of this array, with zero wherever `op` holds between the matching element of `other` and `threshold`.
      *
      * {{{
      * val a = Array(1.0, 2.0, 3.0)
      * a.zeroWhere(a, 2.0, ComparisonOp.LT) // => [0.0, 2.0, 3.0]
      * a.zeroWhere(Array(1.0), 2.0, ComparisonOp.LT) // throws AssertionError
      * }}}
      *
      * @param op
      *   the comparison, which must be written literally at the call, e.g. `ComparisonOp.LT`
      * @throws java.lang.AssertionError
      *   if the arrays differ in length
      */
    inline def zeroWhere(
        other: Array[Double],
        threshold: Double,
        inline op: ComparisonOp
    ): Array[Double] =
      val out = vec.clone()
      out.`zeroWhere!`(other, threshold, op)
      out
    end zeroWhere

  end extension

end doublearrays
