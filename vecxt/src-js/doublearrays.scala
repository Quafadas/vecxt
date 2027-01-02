package vecxt
import scala.reflect.ClassTag
import scala.scalajs.js
import scala.scalajs.js.typedarray.Float64Array

import vecxt.matrix.Matrix

object arrayUtil:
  extension [A](d: Array[A]) def printArr: String = d.mkString("[", ",", "]")
  end extension

end arrayUtil

object doublearrays:

  @js.native
  trait JsArrayFacade extends js.Object:
    def fill[A](a: A): Unit = js.native
  end JsArrayFacade

  extension [A](v: js.Array[A]) inline def fill(a: A): Unit = v.asInstanceOf[JsArrayFacade].fill(a)
  end extension
  extension (vec: Array[Boolean])
    // inline def trues: Int =
    //   var sum = 0
    //   for i <- 0 until vec.length do if vec(i) then sum = sum + 1
    //   end for
    //   sum
    // end trues

    def &&(thatIdx: Array[Boolean]): Array[Boolean] =
      dimCheck(vec, thatIdx)
      val result = Array.ofDim[Boolean](vec.length)
      for i <- 0 until vec.length do result(i) = vec(i) && thatIdx(i)
      end for
      result
    end &&

    def ||(thatIdx: Array[Boolean]): Array[Boolean] =
      dimCheck(vec, thatIdx)
      val result = Array.ofDim[Boolean](vec.length)
      for i <- 0 until vec.length do result(i) = vec(i) || thatIdx(i)
      end for
      result
    end ||
  end extension

  /** Generates a vector of linearly spaced values between a and b (inclusive). The returned vector will have length
    * elements, defaulting to 100. If length is 1, the only element is a.
    */
  def linspace(a: Double, b: Double, length: Int = 100): Array[Double] =
    val increment = (b - a) / (length - 1)
    Array.tabulate[Double](length) { i =>
      // Both ends exactly: the last is not subject to rounding, and `increment` is not finite if `length` is 1.
      if i == 0 then a
      else if i == length - 1 then b
      else a + increment * i
    }
  end linspace

  extension (d: Double)
    def /(arr: Array[Double]) =
      val out = new Array[Double](arr.length)
      var i = 0

      while i < arr.length do
        out(i) = d / arr(i)
        i = i + 1
      end while
      out
    end /

    def +(arr: Array[Double]) =
      val out = new Array[Double](arr.length)
      var i = 0

      while i < arr.length do
        out(i) = d + arr(i)
        i = i + 1
      end while
      out
    end +

    def -(arr: Array[Double]) =
      val out = new Array[Double](arr.length)
      var i = 0

      while i < arr.length do
        out(i) = d - arr(i)
        i = i + 1
      end while
      out
    end -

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

    def `clampMin!`(min: Double): Unit =
      var i = 0
      while i < vec.length do
        vec(i) = Math.max(vec(i), min)
        i += 1
      end while
    end `clampMin!`

    /** Limits each element to a minimum, in place. The same as `clampMin!`.
      *
      * {{{
      * val a = Array(1.0, 8.0, 3.0)
      * a.`minClamp!`(2.0)
      * a // => [2.0, 8.0, 3.0]
      * }}}
      */
    def `minClamp!`(min: Double): Unit = vec.`clampMin!`(min)

    def maxClamp(max: Double): Array[Double] = clampMax(max)

    def minClamp(min: Double): Array[Double] = clampMin(min)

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

    def `clampMax!`(max: Double): Unit =
      var i = 0
      while i < vec.length do
        vec(i) = Math.min(vec(i), max)
        i += 1
      end while
    end `clampMax!`

    /** Limits each element to a maximum, in place. The same as `clampMax!`.
      *
      * {{{
      * val a = Array(1.0, 8.0, 3.0)
      * a.`maxClamp!`(5.0)
      * a // => [1.0, 5.0, 3.0]
      * }}}
      */
    def `maxClamp!`(max: Double): Unit = vec.`clampMax!`(max)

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
    def `clamp!`(min: Double, max: Double): Unit =
      var i = 0
      while i < vec.length do
        vec(i) = Math.min(Math.max(vec(i), min), max)
        i += 1
      end while
    end `clamp!`

    /** Index of the maximum element (first occurrence), or -1 if empty. NaN follows numpy: the index of the first NaN.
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

    /** Index of the minimum element (first occurrence), or -1 if empty. NaN follows numpy: the index of the first NaN.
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

    def `**!`(power: Double): Unit = PowerKernel(vec, power, vec)

    def **(power: Double): Array[Double] =
      val out = new Array[Double](vec.length)
      PowerKernel(vec, power, out)
      out
    end **

    def `fma!`(multiply: Double, add: Double): Unit =
      var i = 0
      while i < vec.length do
        vec(i) = vec(i) * multiply + add
        i += 1
      end while
    end `fma!`

    def `fma`(multiply: Double, add: Double): Array[Double] =
      val newVec = Array.ofDim[Double](vec.length)
      var i = 0
      while i < vec.length do
        newVec(i) = vec(i) * multiply + add
        i += 1
      end while
      newVec
    end `fma`

    def exp: Array[Double] =
      applyUnaryOp(Math.exp)

    def `exp!`: Unit =
      applyUnaryOpInPlace(Math.exp)

    def log: Array[Double] =
      applyUnaryOp(Math.log)

    def `log!`: Unit =
      applyUnaryOpInPlace(Math.log)

    def sqrt: Array[Double] =
      applyUnaryOp(Math.sqrt)

    def `sqrt!`: Unit =
      applyUnaryOpInPlace(Math.sqrt)

    def cbrt: Array[Double] =
      applyUnaryOp(Math.cbrt)

    def `cbrt!`: Unit =
      applyUnaryOpInPlace(Math.cbrt)

    def sin: Array[Double] =
      applyUnaryOp(Math.sin)

    def `sin!`: Unit =
      applyUnaryOpInPlace(Math.sin)

    def cos: Array[Double] =
      applyUnaryOp(Math.cos)

    def `cos!`: Unit =
      applyUnaryOpInPlace(Math.cos)

    def tan: Array[Double] =
      applyUnaryOp(Math.tan)

    def `tan!`: Unit =
      applyUnaryOpInPlace(Math.tan)

    def asin: Array[Double] =
      applyUnaryOp(Math.asin)

    def `asin!`: Unit =
      applyUnaryOpInPlace(Math.asin)

    def acos: Array[Double] =
      applyUnaryOp(Math.acos)

    def `acos!`: Unit =
      applyUnaryOpInPlace(Math.acos)

    def atan: Array[Double] =
      applyUnaryOp(Math.atan)

    def `atan!`: Unit =
      applyUnaryOpInPlace(Math.atan)

    def sinh: Array[Double] =
      applyUnaryOp(Math.sinh)

    def `sinh!`: Unit =
      applyUnaryOpInPlace(Math.sinh)

    def cosh: Array[Double] =
      applyUnaryOp(Math.cosh)

    def `cosh!`: Unit =
      applyUnaryOpInPlace(Math.cosh)

    def tanh: Array[Double] =
      applyUnaryOp(Math.tanh)

    def `tanh!`: Unit =
      applyUnaryOpInPlace(Math.tanh)

    def expm1: Array[Double] =
      applyUnaryOp(Math.expm1)

    def `expm1!`: Unit =
      applyUnaryOpInPlace(Math.expm1)

    def log10: Array[Double] =
      applyUnaryOp(Math.log10)

    def `log10!`: Unit =
      applyUnaryOpInPlace(Math.log10)

    def log1p: Array[Double] =
      applyUnaryOp(Math.log1p)

    def `log1p!`: Unit =
      applyUnaryOpInPlace(Math.log1p)

    def abs: Array[Double] =
      applyUnaryOp(Math.abs)

    def `abs!`: Unit =
      applyUnaryOpInPlace(Math.abs)

    def - : Array[Double] =
      applyUnaryOp(-_)

    def `-!`: Unit =
      applyUnaryOpInPlace(-_)

    private inline def applyUnaryOp(inline op: Double => Double): Array[Double] =
      val newVec = Array.ofDim[Double](vec.length)
      var i = 0
      while i < vec.length do
        newVec(i) = op(vec(i))
        i += 1
      end while
      newVec
    end applyUnaryOp

    private inline def applyUnaryOpInPlace(inline op: Double => Double): Unit =
      var i = 0
      while i < vec.length do
        vec(i) = op(vec(i))
        i += 1
      end while
    end applyUnaryOpInPlace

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

    def productSIMD: Double = product

    def productExceptSelf: Array[Double] =
      val n = vec.length
      val left = Array.ofDim[Double](n)
      val right = Array.ofDim[Double](n)
      val result = Array.ofDim[Double](n)

      if n > 0 then
        left(0) = 1.0
        right(n - 1) = 1.0
      end if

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

    /** The formula for the logarithm of the sum of exponentials is:
      *
      * logSumExp(x) = log(sum(exp(x_i))) for i = 1 to n
      *
      * This is computed in a numerically stable way by subtracting the maximum value in the array before taking the
      * exponentials:
      *
      * logSumExp(x) = max(x) + log(sum(exp(x_i - max(x)))) for i = 1 to n
      *
      * It is positive infinity if any element is, negative infinity if every element is or the array is empty, and NaN
      * if any element is NaN.
      */
    def logSumExp: Double =
      val maxVal = vec.max
      // `inf - inf` is NaN, and the maximum is already the answer. A NaN maximum is not infinite, and propagates.
      if maxVal.isInfinite then maxVal
      else
        var sumExp = 0.0
        var i = 0
        while i < vec.length do
          sumExp += Math.exp(vec(i) - maxVal)
          i += 1
        end while
        maxVal + Math.log(sumExp)
      end if
    end logSumExp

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

    def *=(d: Array[Double]): Unit =
      dimCheck(vec, d)
      val n = vec.length

      var i = 0
      while i < n do
        vec(i) = vec(i) * d(i)
        i += 1
      end while
    end *=

    def outer(other: Array[Double]): Matrix[Double] =
      val n = vec.length
      val m = other.length
      val out = new Array[Double](n * m)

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

    def *:*(d: Array[Double]): Array[Double] = vec.*(d)

    def *:*=(d: Array[Double]): Unit = vec.*=(d)

    def =:=(num: Double): Array[Boolean] =
      logicalIdx((a, b) => a == b, num)

    def !:=(num: Double): Array[Boolean] =
      logicalIdx((a, b) => a != b, num)

    def <(num: Double): Array[Boolean] =
      logicalIdx((a, b) => a < b, num)

    def <=(num: Double): Array[Boolean] =
      logicalIdx((a, b) => a <= b, num)

    def >(num: Double): Array[Boolean] =
      logicalIdx((a, b) => a > b, num)

    def >=(num: Double): Array[Boolean] =
      logicalIdx((a, b) => a >= b, num)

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

    def toFloat64 = Float64Array.from(js.Array(vec*))

    def minSIMD: Double = JsNativeReductions.min(vec)

    def maxSIMD: Double = JsNativeReductions.max(vec)

    // Without these, `vec.max` falls back to `ArrayOps.max`, which throws on an empty array and differs from the JVM.
    def min: Double = minSIMD

    def max: Double = maxSIMD

    def increments: Array[Double] =
      val out = Array.ofDim[Double](vec.length)
      if vec.length > 0 then out(0) = vec(0)
      end if
      var i = 1
      while i < vec.length do
        out(i) = vec(i) - vec(i - 1)
        i = i + 1
      end while
      out
    end increments

    def stdDev: Double = stdDev(VarianceMode.Population)

    def stdDev(mode: VarianceMode): Double = std(mode)

    def std: Double = std(VarianceMode.Population)

    def std(mode: VarianceMode): Double =
      Math.sqrt(vec.variance(mode))

    def mean: Double = vec.sumSIMD / vec.length

    def sum: Double = JsNativeReductions.sum(vec)

    def sumSIMD: Double = sum

    inline def sumSIMD(from: Int, len: Int): Double =
      scala.compiletime.error(
        "sumSIMD(from, len) is JVM-only (vecxt.jvm doublearrays). Use the whole-array sumSIMD, or slice the array first."
      )

    def product: Double = JsNativeReductions.product(vec)

    def variance: Double = variance(VarianceMode.Population)

    def variance(mode: VarianceMode): Double =
      meanAndVariance(mode).variance
    end variance

    def meanAndVariance: MeanAndVariance =
      meanAndVariance(VarianceMode.Population)

    def meanAndVariance(mode: VarianceMode): MeanAndVariance =
      JsNativeReductions.meanAndVariance(vec, mode)

    def unary_- : Array[Double] =
      val newVec = Array.ofDim[Double](vec.length)
      var i = 0
      while i < vec.length do
        newVec(i) = -vec(i)
        i += 1
      end while
      newVec
    end unary_-

    def pearsonCorrelationCoefficient(thatVector: Array[Double]): Double =
      dimCheck(vec, thatVector)
      JsNativeReductions.pearson(vec, thatVector)
    end pearsonCorrelationCoefficient

    def spearmansRankCorrelation(thatVector: Array[Double]): Double =
      dimCheck(vec, thatVector)
      val theseRanks = vec.elementRanks
      val thoseRanks = thatVector.elementRanks
      theseRanks.pearsonCorrelationCoefficient(thoseRanks)
    end spearmansRankCorrelation

    // An alias - pearson is the most commonly requested type of correlation
    def corr(thatVector: Array[Double]): Double =
      pearsonCorrelationCoefficient(thatVector)

    def elementRanks: Array[Double] = ElementRanks(vec)

    def `cumsum!` =
      var i = 1
      while i < vec.length do
        vec(i) = vec(i - 1) + vec(i)
        i = i + 1
      end while
    end `cumsum!`

    def cumsum: Array[Double] =
      val out = vec.clone()
      out.`cumsum!`
      out
    end cumsum

    def dot(v1: Array[Double]): Double =
      dimCheck(vec, v1)

      var product = 0.0
      var i = 0;
      while i < vec.length do
        product = product + vec(i) * v1(i)
        i = i + 1
      end while
      product
    end dot

    def norm: Double =
      Math.sqrt(vec.dot(vec))
    end norm

    inline def norm(from: Int, len: Int): Double =
      scala.compiletime.error(
        "norm(from, len) is JVM-only (vecxt.jvm doublearrays). Use the whole-array norm, or slice the array first."
      )

    def +(d: Double): Array[Double] =
      val out = vec.clone()
      out += d
      out
    end +

    inline def +(d: Double, from: Int, len: Int, dest: Array[Double], destFrom: Int): Unit =
      scala.compiletime.error(
        "+(d, from, len, dest, destFrom) is JVM-only (vecxt.jvm doublearrays). Use the whole-array +, or slice the array first."
      )

    def +=(d: Double): Unit =
      var i = 0
      while i < vec.length do
        vec(i) = vec(i) + d
        i = i + 1
      end while
    end +=

    def -(d: Double): Array[Double] =
      val out = vec.clone()
      out -= d
      out
    end -

    inline def -(d: Double, from: Int, len: Int, dest: Array[Double], destFrom: Int): Unit =
      scala.compiletime.error(
        "-(d, from, len, dest, destFrom) is JVM-only (vecxt.jvm doublearrays). Use the whole-array -, or slice the array first."
      )

    def -=(d: Double): Unit =
      var i = 0
      while i < vec.length do
        vec(i) = vec(i) - d
        i = i + 1
      end while
    end -=

    def -(vec2: Array[Double]): Array[Double] =
      dimCheck(vec, vec2)
      val out = vec.clone()
      out -= vec2
      out
    end -

    def -=(vec2: Array[Double]): Unit =
      dimCheck(vec, vec2)
      var i = 0
      while i < vec.length do
        vec(i) = vec(i) - vec2(i)
        i = i + 1
      end while
    end -=

    def *=(d: Double): Unit =
      var i = 0
      while i < vec.length do
        vec(i) = vec(i) * d
        i = i + 1
      end while
    end *=

    inline def *=(d: Double, from: Int, len: Int): Unit =
      scala.compiletime.error(
        "*=(d, from, len) is JVM-only (vecxt.jvm doublearrays). Use the whole-array *=, or slice the array first."
      )

    def +(vec2: Array[Double]): Array[Double] =
      dimCheck(vec, vec2)
      val out = vec.clone()
      out += vec2
      out
    end +

    def +:+(d: Double) =
      val out = vec.clone()
      out +:+= d
      out
    end +:+

    def +:+=(d: Double): Unit =
      var i = 0
      while i < vec.length do
        vec(i) = vec(i) + d
        i = i + 1
      end while
    end +:+=

    def +=(vec2: Array[Double]): Unit =
      dimCheck(vec, vec2)
      var i = 0
      while i < vec.length do
        vec(i) = vec(i) + vec2(i)
        i = i + 1
      end while
    end +=

    def add(d: Array[Double]): Array[Double] = vec + d
    def multInPlace(d: Double): Unit = vec *= d

    inline def multInPlace(d: Double, from: Int, len: Int): Unit =
      scala.compiletime.error(
        "multInPlace(d, from, len) is JVM-only (vecxt.jvm doublearrays). Use the whole-array multInPlace, or slice the array first."
      )

    def *(d: Double): Array[Double] =
      val out = vec.clone()
      out *= d
      out
    end *

    def /=(d: Double): Unit =
      var i = 0
      while i < vec.length do
        vec(i) = vec(i) / d
        i = i + 1
      end while
    end /=

    inline def /=(d: Double, from: Int, len: Int): Unit =
      scala.compiletime.error(
        "/=(d, from, len) is JVM-only (vecxt.jvm doublearrays). Use the whole-array /=, or slice the array first."
      )

    def /(d: Double): Array[Double] =
      val out = vec.clone()
      out /= d
      out
    end /

    inline def /(d: Double, from: Int, len: Int, dest: Array[Double], destFrom: Int): Unit =
      scala.compiletime.error(
        "/(d, from, len, dest, destFrom) is JVM-only (vecxt.jvm doublearrays). Use the whole-array /, or slice the array first."
      )

    def covariance(thatVector: Array[Double]): Double =
      dimCheck(vec, thatVector)
      val cv = JsNativeReductions.sumCrossDev(vec, vec.mean, thatVector, thatVector.mean)
      cv / VarianceMode.denominator(vec.length, VarianceMode.Sample)
    end covariance

    def maxElement: Double = vec.max
    // val t = js.Math.max( vec.toArray: _* )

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
