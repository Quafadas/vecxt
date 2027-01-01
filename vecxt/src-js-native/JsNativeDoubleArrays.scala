package vecxt
import scala.math.Ordering
import scala.reflect.ClassTag

import vecxt.matrix.Matrix

// These use project panama (SIMD) on the JVM, so need own JS native implementation
/** Plain loops over `Array[Double]`, for the platforms without the JVM's Vector API.
  *
  * Nothing in the library extends this trait. `vecxt.all` exports the `doublearrays` object of each platform instead,
  * which has the same methods and more, so prefer that. They agree except on NaN in [[argmax]] and [[argmin]].
  *
  * {{{
  * object fromTrait extends vecxt.JsNativeDoubleArrays
  * fromTrait.linspace(0.0, 1.0, 3) // => [0.0, 0.5, 1.0]
  * fromTrait.clampMax(Array(1.0, 5.0))(2.0) // => [1.0, 2.0]
  * }}}
  */
trait JsNativeDoubleArrays:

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

  // extension [@specialized(Double, Int) A: Numeric](m: Matrix[A])
  //   inline def >=(d: A): Matrix[Boolean] =
  //     Matrix[Boolean](m.raw >= d, m.shape)

  //   inline def >(d: A): Matrix[Boolean] =
  //     Matrix[Boolean](m.raw > d, m.shape)

  //   inline def <=(d: A): Matrix[Boolean] =
  //     Matrix[Boolean](m.raw <= d, m.shape)

  //   inline def <(d: A): Matrix[Boolean] =
  //     Matrix[Boolean](m.raw < d, m.shape)
  // end extension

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
      * Array.empty[Double].argmax // => -1
      * }}}
      *
      * Caveat: NaN is handled differently from `vecxt.all`, which gives the index of the first NaN. Here a NaN is
      * skipped, unless it comes first, when the result is 0.
      *
      * {{{
      * object fromTrait extends vecxt.JsNativeDoubleArrays
      * fromTrait.argmax(Array(3.0, Double.NaN, 9.0)) // => 2
      * fromTrait.argmax(Array(Double.NaN, 9.0)) // => 0
      * Array(3.0, Double.NaN, 9.0).argmax // => 1
      * }}}
      */
    def argmax: Int =
      val n = vec.length
      if n == 0 then -1 // Handle empty array case
      else
        var maxIdx = 0
        var maxVal = vec(0)
        var i = 1
        while i < n do
          if vec(i) > maxVal then
            maxVal = vec(i)
            maxIdx = i
          end if
          i += 1
        end while
        maxIdx
      end if
    end argmax

    /** The index of the smallest element, or the first of them if there are several. An empty array gives -1.
      *
      * {{{
      * Array(3.0, 9.0, 9.0, 4.0).argmin // => 0
      * Array.empty[Double].argmin // => -1
      * }}}
      *
      * Caveat: NaN is handled differently from `vecxt.all`, which gives the index of the first NaN. Here a NaN is
      * skipped, unless it comes first, when the result is 0.
      *
      * {{{
      * object fromTrait extends vecxt.JsNativeDoubleArrays
      * fromTrait.argmin(Array(3.0, Double.NaN, 9.0)) // => 0
      * fromTrait.argmin(Array(Double.NaN, 9.0)) // => 0
      * Array(3.0, Double.NaN, 9.0).argmin // => 1
      * }}}
      */
    def argmin: Int =
      val n = vec.length
      if n == 0 then -1 // Handle empty array case
      else

        var minIdx = 0
        var minVal = vec(0)
        var i = 1
        while i < n do
          if vec(i) < minVal then
            minVal = vec(i)
            minIdx = i
          end if
          i += 1
        end while
        minIdx
      end if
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
      * It takes linear time. An empty array is not supported, and is undefined behaviour on JS. On Native it currently
      * throws an `ArrayIndexOutOfBoundsException`.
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
      val maxVal = JsNativeReductions.max(vec)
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
      * This is not the dot product.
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

      var i = 0
      while i < n do
        if op(vec(i), num) then idx(i) = true
        end if
        i = i + 1
      end while
      idx
    end logicalIdx
  end extension

  //   extension [@specialized(Double, Int) A: Numeric](vec: Array[A])

  //   inline def <(num: A)(using inline o: Ordering[A]): Array[Boolean] =
  //     logicalIdx((a: A, b: A) => o.lt(a, b), num)

  //   inline def <=(num: A)(using inline o: Ordering[A]): Array[Boolean] =
  //     logicalIdx((a: A, b: A) => o.lteq(a, b), num)

  //   inline def >(num: A)(using inline o: Ordering[A]): Array[Boolean] =
  //     logicalIdx((a: A, b: A) => o.gt(a, b), num)

  //   inline def >=(num: A)(using inline o: Ordering[A]): Array[Boolean] =
  //     logicalIdx((a: A, b: A) => o.gteq(a, b), num)

  //   inline def logicalIdx(
  //       inline op: (A, A) => Boolean,
  //       inline num: A
  //   ): Array[Boolean] =
  //     val n = vec.length
  //     val idx = new Array[Boolean](n)

  //     var i = 0
  //     while i < n do
  //       if op(vec(i), num) then idx(i) = true
  //       end if
  //       i = i + 1
  //     end while
  //     idx
  //   end logicalIdx
  // end extension

end JsNativeDoubleArrays
