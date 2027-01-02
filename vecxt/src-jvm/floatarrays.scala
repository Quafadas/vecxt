package vecxt

import scala.compiletime.error

import vecxt.annotations.AllocFree
import vecxt.annotations.HotPath
import vecxt.annotations.Thin
import vecxt.matrix.Matrix

import dev.ludovic.netlib.blas.JavaBLAS.getInstance as blas
import jdk.incubator.vector.FloatVector
import jdk.incubator.vector.VectorMask
import jdk.incubator.vector.VectorOperators
import jdk.incubator.vector.VectorSpecies

/** Cross compilation shim. Empty on the JVM. */
object JsNativeFloatArrays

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
  * The loops use the Vector API. Reductions such as [[sum]] accumulate in `Float`, over several partial results whose
  * number depends on the vector width of the machine. The last digits can therefore differ between machines, and from
  * JS and Native, which accumulate in `Double`. Where that matters, convert to `Array[Double]` first. [[norm]]
  * accumulates in `Double` here too.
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

  private final val spf: VectorSpecies[java.lang.Float] = FloatVector.SPECIES_PREFERRED
  private final val spfl: Int = spf.length()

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
    @HotPath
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
          // Use fma to optimize accumulation: vec(j)(i) * 1.0 + sum
          sum = Math.fma(vec(j)(i), 1.0, sum)
          // pprint.pprintln(s"j : $j i : $i vecij : ${vec(j)(i)}  out : ${out(i)} sum : $sum")
          j = j + 1
        end while
        out(i) = sum
        i = i + 1
      end while
      out
  end extension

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
      val bf = FloatVector.broadcast(spf, f)
      var i = 0
      val bound = spf.loopBound(arr.length)
      while i < bound do
        bf.div(FloatVector.fromArray(spf, arr, i)).intoArray(out, i)
        i += spfl
      end while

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
    @Thin
    def +(arr: Array[Float]): Array[Float] = arr.+(f)

    /** Subtracts each element from the scalar.
      *
      * {{{
      * 10f - Array[Float](1, 2, 3) // => [9.0, 8.0, 7.0]
      * }}}
      */
    def -(arr: Array[Float]): Array[Float] =
      val out = new Array[Float](arr.length)
      var i = 0
      val bf = FloatVector.broadcast(spf, f)
      val bound = spf.loopBound(arr.length)
      while i < bound do
        bf.sub(FloatVector.fromArray(spf, arr, i)).intoArray(out, i)
        i += spfl
      end while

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
    @Thin
    def *(arr: Array[Float]): Array[Float] = arr.*(f)

  end extension

  extension (vec: Array[Float])

    /** Applies one Vector API unary operator to every element, in place. The tail uses a masked vector, so every
      * element goes through the same operator.
      */
    private inline def unaryFloatOp(inline op: VectorOperators.Unary): Unit =
      var i = 0
      while i < spf.loopBound(vec.length) do
        FloatVector
          .fromArray(spf, vec, i)
          .lanewise(op)
          .intoArray(vec, i)
        i += spfl
      end while

      if i < vec.length then
        val mask = VectorMask.fromLong(spf, (1L << (vec.length - i)) - 1)
        FloatVector
          .fromArray(spf, vec, i, mask)
          .lanewise(op)
          .intoArray(vec, i, mask)
      end if
    end unaryFloatOp

    /** Returns the negative of each element. The prefix applies before `**`, so `-v ** 2f` is `(-v) ** 2f`.
      *
      * {{{
      * -Array[Float](1, -2, 3) // => [-1.0, 2.0, -3.0]
      * }}}
      */
    @HotPath
    def unary_- : Array[Float] =
      val out = vec.clone()
      out.unaryFloatOp(VectorOperators.NEG)
      out
    end unary_-

    /** Negates each element in place.
      *
      * {{{
      * val v = Array[Float](1, -2, 3)
      * v.`-!`
      * v // => [-1.0, 2.0, -3.0]
      * }}}
      */
    @HotPath
    @AllocFree
    def `-!`: Unit =
      unaryFloatOp(VectorOperators.NEG)

    /** Returns the absolute value of each element.
      *
      * {{{
      * Array[Float](-3, 0, 2).abs // => [3.0, 0.0, 2.0]
      * }}}
      */
    @HotPath
    def abs: Array[Float] =
      val out = vec.clone()
      out.unaryFloatOp(VectorOperators.ABS)
      out
    end abs

    /** Replaces each element with its absolute value, in place. See [[abs]].
      *
      * {{{
      * val v = Array[Float](-3, 0, 2)
      * v.`abs!`
      * v // => [3.0, 0.0, 2.0]
      * }}}
      */
    @HotPath
    @AllocFree
    def `abs!`: Unit =
      unaryFloatOp(VectorOperators.ABS)

    /** Returns the arc cosine of each element, in radians from 0 to π. Values outside -1 to 1 give NaN.
      *
      * {{{
      * Array[Float](1, 2).acos // => [0.0, NaN]
      * Array[Float](-1).acos.head == Math.PI.toFloat // => true
      * }}}
      */
    @HotPath
    def acos: Array[Float] =
      val out = vec.clone()
      out.unaryFloatOp(VectorOperators.ACOS)
      out
    end acos

    /** Replaces each element with its arc cosine, in radians from 0 to π, in place. See [[acos]].
      *
      * {{{
      * val v = Array[Float](1, 2)
      * v.`acos!`
      * v // => [0.0, NaN]
      * }}}
      */
    @HotPath
    def `acos!`: Unit =
      unaryFloatOp(VectorOperators.ACOS)

    /** Returns the arc sine of each element, in radians from -π/2 to π/2. Values outside -1 to 1 give NaN.
      *
      * {{{
      * Array[Float](0, 2).asin // => [0.0, NaN]
      * Array[Float](1).asin.head == (Math.PI / 2).toFloat // => true
      * }}}
      */
    @HotPath
    def asin: Array[Float] =
      val out = vec.clone()
      out.unaryFloatOp(VectorOperators.ASIN)
      out
    end asin

    /** Replaces each element with its arc sine, in radians from -π/2 to π/2, in place. See [[asin]].
      *
      * {{{
      * val v = Array[Float](0, 2)
      * v.`asin!`
      * v // => [0.0, NaN]
      * }}}
      */
    @HotPath
    def `asin!`: Unit =
      unaryFloatOp(VectorOperators.ASIN)

    /** Returns the arc tangent of each element, in radians from -π/2 to π/2.
      *
      * {{{
      * Array[Float](0).atan // => [0.0]
      * Array[Float](Float.PositiveInfinity).atan.head == (Math.PI / 2).toFloat // => true
      * }}}
      */
    @HotPath
    def atan: Array[Float] =
      val out = vec.clone()
      out.unaryFloatOp(VectorOperators.ATAN)
      out
    end atan

    /** Replaces each element with its arc tangent, in radians from -π/2 to π/2, in place. See [[atan]].
      *
      * {{{
      * val v = Array[Float](0)
      * v.`atan!`
      * v // => [0.0]
      * }}}
      */
    @HotPath
    def `atan!`: Unit =
      unaryFloatOp(VectorOperators.ATAN)

    /** Returns the cube root of each element. Negative values are allowed, unlike `** (1f / 3f)`, which gives NaN for
      * them.
      *
      * {{{
      * Array[Float](-8, 27).cbrt // => [-2.0, 3.0]
      * }}}
      */
    @HotPath
    def cbrt: Array[Float] =
      val out = vec.clone()
      out.unaryFloatOp(VectorOperators.CBRT)
      out
    end cbrt

    /** Replaces each element with its cube root, in place. See [[cbrt]].
      *
      * {{{
      * val v = Array[Float](-8, 27)
      * v.`cbrt!`
      * v // => [-2.0, 3.0]
      * }}}
      */
    @HotPath
    def `cbrt!`: Unit =
      unaryFloatOp(VectorOperators.CBRT)

    /** Returns the cosine of each element, taken in radians.
      *
      * {{{
      * Array[Float](0, Math.PI.toFloat).cos // => [1.0, -1.0]
      * }}}
      */
    @HotPath
    def cos: Array[Float] =
      val out = vec.clone()
      out.unaryFloatOp(VectorOperators.COS)
      out
    end cos

    /** Replaces each element with its cosine, taken in radians, in place. See [[cos]].
      *
      * {{{
      * val v = Array[Float](0, Math.PI.toFloat)
      * v.`cos!`
      * v // => [1.0, -1.0]
      * }}}
      */
    @HotPath
    def `cos!`: Unit =
      unaryFloatOp(VectorOperators.COS)

    /** Returns the hyperbolic cosine of each element. It overflows to infinity from about 89.4.
      *
      * {{{
      * Array[Float](0, 100).cosh // => [1.0, Infinity]
      * }}}
      */
    @HotPath
    def cosh: Array[Float] =
      val out = vec.clone()
      out.unaryFloatOp(VectorOperators.COSH)
      out
    end cosh

    /** Replaces each element with its hyperbolic cosine, in place. See [[cosh]].
      *
      * {{{
      * val v = Array[Float](0, 100)
      * v.`cosh!`
      * v // => [1.0, Infinity]
      * }}}
      */
    @HotPath
    def `cosh!`: Unit =
      unaryFloatOp(VectorOperators.COSH)

    /** Returns `e` raised to each element. It overflows to infinity from about 88.7. To add up exponentials, use
      * [[logSumExp]], which does not.
      *
      * {{{
      * Array[Float](0, 100).exp // => [1.0, Infinity]
      * }}}
      */
    @HotPath
    def exp: Array[Float] =
      val out = vec.clone()
      out.unaryFloatOp(VectorOperators.EXP)
      out
    end exp

    /** Replaces each element with `e` raised to it, in place. See [[exp]].
      *
      * {{{
      * val v = Array[Float](0, 100)
      * v.`exp!`
      * v // => [1.0, Infinity]
      * }}}
      */
    @HotPath
    def `exp!`: Unit =
      unaryFloatOp(VectorOperators.EXP)

    /** Returns `exp(x) - 1` for each element `x`. It is accurate near zero, where subtracting 1 from [[exp]] loses
      * every digit.
      *
      * {{{
      * Array[Float](0, -100).expm1 // => [0.0, -1.0]
      * Array[Float](1e-10f).expm1.head == 1e-10f // => true
      * Array[Float](1e-10f).exp - 1f // => [0.0]
      * }}}
      */
    @HotPath
    def expm1: Array[Float] =
      val out = vec.clone()
      out.unaryFloatOp(VectorOperators.EXPM1)
      out
    end expm1

    /** Replaces each element `x` with `exp(x) - 1`, in place. See [[expm1]].
      *
      * {{{
      * val v = Array[Float](0, -100)
      * v.`expm1!`
      * v // => [0.0, -1.0]
      * }}}
      */
    @HotPath
    def `expm1!`: Unit =
      unaryFloatOp(VectorOperators.EXPM1)

    /** Returns the natural logarithm of each element. Zero gives negative infinity, and a negative value gives NaN.
      *
      * {{{
      * Array[Float](1, 0, -1).log // => [0.0, -Infinity, NaN]
      * }}}
      */
    @HotPath
    def log: Array[Float] =
      val out = vec.clone()
      out.unaryFloatOp(VectorOperators.LOG)
      out
    end log

    /** Replaces each element with its natural logarithm, in place. See [[log]].
      *
      * {{{
      * val v = Array[Float](1, 0, -1)
      * v.`log!`
      * v // => [0.0, -Infinity, NaN]
      * }}}
      */
    @HotPath
    def `log!`: Unit =
      unaryFloatOp(VectorOperators.LOG)

    /** Returns the base 10 logarithm of each element. Zero gives negative infinity, and a negative value gives NaN.
      *
      * {{{
      * Array[Float](1, 100, 0).log10 // => [0.0, 2.0, -Infinity]
      * }}}
      */
    @HotPath
    def log10: Array[Float] =
      val out = vec.clone()
      out.unaryFloatOp(VectorOperators.LOG10)
      out
    end log10

    /** Replaces each element with its base 10 logarithm, in place. See [[log10]].
      *
      * {{{
      * val v = Array[Float](1, 100, 0)
      * v.`log10!`
      * v // => [0.0, 2.0, -Infinity]
      * }}}
      */
    @HotPath
    def `log10!`: Unit =
      unaryFloatOp(VectorOperators.LOG10)

    /** Returns `log(1 + x)`, the natural logarithm, for each element `x`. It is accurate near zero, where adding 1
      * first loses digits. -1 gives negative infinity, and anything less gives NaN.
      *
      * {{{
      * Array[Float](0, -1, -2).log1p // => [0.0, -Infinity, NaN]
      * Array[Float](1e-10f).log1p.head == 1e-10f // => true
      * }}}
      */
    @HotPath
    def log1p: Array[Float] =
      val out = vec.clone()
      out.unaryFloatOp(VectorOperators.LOG1P)
      out
    end log1p

    /** Replaces each element `x` with `log(1 + x)`, in place. See [[log1p]].
      *
      * {{{
      * val v = Array[Float](0, -1, -2)
      * v.`log1p!`
      * v // => [0.0, -Infinity, NaN]
      * }}}
      */
    @HotPath
    def `log1p!`: Unit =
      unaryFloatOp(VectorOperators.LOG1P)

    /** Returns the square root of each element. A negative value gives NaN.
      *
      * {{{
      * Array[Float](4, 9, -1).sqrt // => [2.0, 3.0, NaN]
      * }}}
      */
    @HotPath
    def sqrt: Array[Float] =
      val out = vec.clone()
      out.unaryFloatOp(VectorOperators.SQRT)
      out
    end sqrt

    /** Replaces each element with its square root, in place. See [[sqrt]].
      *
      * {{{
      * val v = Array[Float](4, 9, -1)
      * v.`sqrt!`
      * v // => [2.0, 3.0, NaN]
      * }}}
      */
    @HotPath
    def `sqrt!`: Unit =
      unaryFloatOp(VectorOperators.SQRT)

    /** Returns the sine of each element, taken in radians.
      *
      * {{{
      * Array[Float](0, (Math.PI / 2).toFloat).sin // => [0.0, 1.0]
      * }}}
      */
    @HotPath
    def sin: Array[Float] =
      val out = vec.clone()
      out.unaryFloatOp(VectorOperators.SIN)
      out
    end sin

    /** Replaces each element with its sine, taken in radians, in place. See [[sin]].
      *
      * {{{
      * val v = Array[Float](0, (Math.PI / 2).toFloat)
      * v.`sin!`
      * v // => [0.0, 1.0]
      * }}}
      */
    @HotPath
    def `sin!`: Unit =
      unaryFloatOp(VectorOperators.SIN)

    /** Returns the hyperbolic sine of each element. It overflows to infinity from about 89.4.
      *
      * {{{
      * Array[Float](0, 100).sinh // => [0.0, Infinity]
      * }}}
      */
    @HotPath
    def sinh: Array[Float] =
      val out = vec.clone()
      out.unaryFloatOp(VectorOperators.SINH)
      out
    end sinh

    /** Replaces each element with its hyperbolic sine, in place. See [[sinh]].
      *
      * {{{
      * val v = Array[Float](0, 100)
      * v.`sinh!`
      * v // => [0.0, Infinity]
      * }}}
      */
    @HotPath
    def `sinh!`: Unit =
      unaryFloatOp(VectorOperators.SINH)

    /** Returns the tangent of each element, taken in radians.
      *
      * {{{
      * Array[Float](0, (Math.PI / 4).toFloat).tan // => [0.0, 1.0]
      * }}}
      */
    @HotPath
    def tan: Array[Float] =
      val out = vec.clone()
      out.unaryFloatOp(VectorOperators.TAN)
      out
    end tan

    /** Replaces each element with its tangent, taken in radians, in place. See [[tan]].
      *
      * {{{
      * val v = Array[Float](0, (Math.PI / 4).toFloat)
      * v.`tan!`
      * v // => [0.0, 1.0]
      * }}}
      */
    @HotPath
    def `tan!`: Unit =
      unaryFloatOp(VectorOperators.TAN)

    /** Returns the hyperbolic tangent of each element, between -1 and 1.
      *
      * {{{
      * Array[Float](0, 100, -100).tanh // => [0.0, 1.0, -1.0]
      * }}}
      */
    // Not accelerated by the JDK on ARM (as of 25), so slower than a scalar loop: see `NDArray[Double].tanh`.
    @HotPath
    def tanh: Array[Float] =
      val out = vec.clone()
      out.unaryFloatOp(VectorOperators.TANH)
      out
    end tanh

    /** Replaces each element with its hyperbolic tangent, between -1 and 1, in place. See [[tanh]].
      *
      * {{{
      * val v = Array[Float](0, 100, -100)
      * v.`tanh!`
      * v // => [0.0, 1.0, -1.0]
      * }}}
      */
    @HotPath
    def `tanh!`: Unit =
      unaryFloatOp(VectorOperators.TANH)

    /** Raises each element to `power`, in place. See `**` for the special cases.
      *
      * {{{
      * val v = Array[Float](1, 2, 3)
      * v.`**!`(2f)
      * v // => [1.0, 4.0, 9.0]
      * }}}
      *
      * Exponents 0 to 3 are far cheaper by multiplication than through `POW`.
      *
      * 0.5 is not `sqrt`: they differ at -∞ and at -0.0.
      */
    @HotPath
    def `**!`(power: Float): Unit =
      if power == 2.0f then squareInPlace
      else if power == 3.0f then cubeInPlace
      else if power == 0.0f then java.util.Arrays.fill(vec, 1.0f) // NaN too, as in `Math.pow`
      else if power != 1.0f then powInPlace(power)
    end `**!`

    /** Replaces each element `x` with `x * x`. */
    private def squareInPlace: Unit =
      var i = 0
      val bound = spf.loopBound(vec.length)
      while i < bound do
        val v = FloatVector.fromArray(spf, vec, i)
        v.mul(v).intoArray(vec, i)
        i += spfl
      end while
      while i < vec.length do
        vec(i) = vec(i) * vec(i)
        i += 1
      end while
    end squareInPlace

    /** Replaces each element `x` with `x * x * x`. */
    private def cubeInPlace: Unit =
      var i = 0
      val bound = spf.loopBound(vec.length)
      while i < bound do
        val v = FloatVector.fromArray(spf, vec, i)
        v.mul(v).mul(v).intoArray(vec, i)
        i += spfl
      end while
      while i < vec.length do
        vec(i) = vec(i) * vec(i) * vec(i)
        i += 1
      end while
    end cubeInPlace

    /** Replaces each element with its power through `POW`, for any exponent. The tail uses `Math.pow`. */
    private def powInPlace(power: Float): Unit =
      var i = 0
      val bp = FloatVector.broadcast(spf, power)
      val bound = spf.loopBound(vec.length)
      while i < bound do
        FloatVector
          .fromArray(spf, vec, i)
          .lanewise(VectorOperators.POW, bp)
          .intoArray(vec, i)
        i += spfl
      end while

      while i < vec.length do
        vec(i) = Math.pow(vec(i).toDouble, power.toDouble).toFloat
        i += 1
      end while
    end powInPlace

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
    @Thin
    def **(power: Float): Array[Float] =
      val out = vec.clone()
      out.`**!`(power)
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
    @HotPath
    @AllocFree
    def `fma!`(multiply: Float, add: Float): Unit =
      var i = 0
      val bound = spf.loopBound(vec.length)
      while i < bound do
        FloatVector
          .fromArray(spf, vec, i)
          .fma(multiply, add)
          .intoArray(vec, i)
        i += spfl
      end while

      while i < vec.length do
        vec(i) = Math.fma(vec(i), multiply, add)
        i = i + 1
      end while
    end `fma!`

    /** Returns `x * multiply + add` for each element `x`.
      *
      * The result is rounded once, by a fused multiply-add. JS and Native round the product first, so the last digit
      * can differ there.
      *
      * {{{
      * Array[Float](1, 2, 3).fma(2f, 10f) // => [12.0, 14.0, 16.0]
      * Array[Float](3).fma(1f / 3f, -1f).head == 0f // => false
      * }}}
      */
    @Thin
    def fma(multiply: Float, add: Float): Array[Float] =
      val out = vec.clone()
      out `fma!` (multiply, add)
      out
    end fma

    /** Raises every element below `floor` to `floor`, so that `floor` is the smallest value left.
      *
      * A NaN element stays NaN, and a NaN `floor` makes every element NaN.
      *
      * {{{
      * Array[Float](1, 5, 3).clampMin(2f) // => [2.0, 5.0, 3.0]
      * }}}
      */
    @Thin
    def clampMin(floor: Float): Array[Float] =
      val out = vec.clone
      out.`minClamp!`(floor)
      out
    end clampMin

    /** The same as [[clampMin]]: the argument is the smallest value allowed.
      *
      * {{{
      * Array[Float](1, 5, 3).minClamp(2f) // => [2.0, 5.0, 3.0]
      * }}}
      */
    @Thin
    def minClamp(floor: Float): Array[Float] =
      val out = vec.clone
      out.`minClamp!`(floor)
      out
    end minClamp

    /** Raises every element below `floor` to `floor`, in place. JS and Native call this `clampMin!`. See [[clampMin]]
      * for NaN.
      *
      * {{{
      * val v = Array[Float](1, 5, 3)
      * v.`minClamp!`(2f)
      * v // => [2.0, 5.0, 3.0]
      * }}}
      *
      * The one place `clampFloatOp!` expands for `LT`; see the `doublearrays` twin of `maxClamp!`.
      */
    @HotPath
    def `minClamp!`(floor: Float): Unit =
      vec.`clampFloatOp!`(VectorOperators.LT, floor)

    /** Lowers every element above `ceil` to `ceil`, so that `ceil` is the largest value left.
      *
      * A NaN element stays NaN, and a NaN `ceil` makes every element NaN.
      *
      * {{{
      * Array[Float](1, 5, 3).clampMax(4f) // => [1.0, 4.0, 3.0]
      * }}}
      */
    @Thin
    def clampMax(ceil: Float): Array[Float] =
      val out = vec.clone
      out.`maxClamp!`(ceil)
      out
    end clampMax

    /** The same as [[clampMax]]: the argument is the largest value allowed.
      *
      * {{{
      * Array[Float](1, 5, 3).maxClamp(4f) // => [1.0, 4.0, 3.0]
      * }}}
      */
    @Thin
    def maxClamp(ceil: Float): Array[Float] =
      val out = vec.clone
      out.`maxClamp!`(ceil)
      out
    end maxClamp

    /** Lowers every element above `ceil` to `ceil`, in place. JS and Native call this `clampMax!`. See [[clampMax]] for
      * NaN.
      *
      * {{{
      * val v = Array[Float](1, 5, 3)
      * v.`maxClamp!`(4f)
      * v // => [1.0, 4.0, 3.0]
      * }}}
      *
      * The one place `clampFloatOp!` expands for `GT`. The operator is written literally, so the `inline op match`
      * still reduces and the Vector API still sees a constant.
      */
    @HotPath
    def `maxClamp!`(ceil: Float): Unit =
      vec.`clampFloatOp!`(VectorOperators.GT, ceil)

    /** Replaces each element for which `op(element, initial)` holds with `initial`. `op` must be a literal `LT` or
      * `GT`; anything else is a compile error.
      */
    private inline def `clampFloatOp!`(inline op: VectorOperators.Comparison, inline initial: Float): Unit =
      // A NaN bound gives NaN, as in NumPy. The vector comparison is false for it, so it would ignore the bound.
      if initial != initial then java.util.Arrays.fill(vec, Float.NaN)
      else
        var i = 0
        val vecAcc = FloatVector.broadcast(spf, initial)
        val n = vec.length
        val bound = spf.loopBound(n)

        while i < bound do
          val values = FloatVector.fromArray(spf, vec, i)
          val mask = values.compare(op, initial)
          values.blend(vecAcc, mask).intoArray(vec, i)
          i += spfl
        end while

        while i < n do
          vec(i) = inline op match
            case VectorOperators.LT => Math.max(initial, vec(i))
            case VectorOperators.GT => Math.min(initial, vec(i))
            case _                  => error("clampFloatOp! only supports VectorOperators.LT and VectorOperators.GT")
          i += 1
        end while
      end if
    end `clampFloatOp!`

    /** Limits every element to the range from `floor` to `ceil`, in place. See [[clamp]] for NaN and for bounds in the
      * wrong order.
      *
      * {{{
      * val v = Array[Float](1, 5, 3)
      * v.`clamp!`(2f, 4f)
      * v // => [2.0, 4.0, 3.0]
      * }}}
      */
    @HotPath
    @AllocFree
    def `clamp!`(floor: Float, ceil: Float): Unit =
      // A NaN bound gives NaN, as in NumPy. The comparisons below are false for it, so they would ignore that bound.
      if floor != floor || ceil != ceil then java.util.Arrays.fill(vec, Float.NaN)
      else
        var i = 0
        val vecCeil = FloatVector.broadcast(spf, ceil)
        val vecFloor = FloatVector.broadcast(spf, floor)

        val bound = spf.loopBound(vec.length)
        while i < bound do
          val values = FloatVector.fromArray(spf, vec, i)
          // The ceiling is compared with the raised values, so that it wins if `floor` is above it, as in NumPy.
          val raised = values.blend(vecFloor, values.compare(VectorOperators.LT, vecFloor))
          // Blend in registers and store once. Masked stores have no NEON instruction: on aarch64 C2 fell back to the
          // Java implementation, allocating every iteration (~86 KB/op on the D1 audit's array).
          raised.blend(vecCeil, raised.compare(VectorOperators.GT, vecCeil)).intoArray(vec, i)
          i += spfl
        end while

        while i < vec.length do
          val raised = if vec(i) < floor then floor else vec(i)
          vec(i) = if raised > ceil then ceil else raised
          i += 1
        end while
      end if
    end `clamp!`

    /** Limits every element to the range from `floor` to `ceil`, both included.
      *
      * If `floor` is greater than `ceil`, every element becomes `ceil`, as in NumPy. A NaN element stays NaN, and a NaN
      * bound makes every element NaN.
      *
      * {{{
      * Array[Float](1, 5, 3).clamp(2f, 4f) // => [2.0, 4.0, 3.0]
      * Array[Float](1, 5, 3).clamp(4f, 2f) // => [2.0, 2.0, 2.0]
      * }}}
      */
    @Thin
    def clamp(floor: Float, ceil: Float): Array[Float] =
      val out = vec.clone
      out.`clamp!`(floor, ceil)
      out
    end clamp

    /** Index of the maximum element (first occurrence), or -1 if empty. NaN follows numpy: the index of the first NaN.
      *
      * {{{
      * Array[Float](1, 5, 5, 1).argmax // => 1
      * Array[Float](1, 5, Float.NaN).argmax // => 2
      * Array.empty[Float].argmax // => -1
      * }}}
      */
    @HotPath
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
    @HotPath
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

    /** MAX / MIN over four independent vector accumulators; see the `doublearrays` twin. */
    private inline def reduceFloatOp(inline op: VectorOperators.Binary, inline initial: Float): Float =
      val sp = spf
      val l = spfl
      val n = vec.length
      val step = 4 * l
      val bound4 = n - (n % step)
      var a0 = FloatVector.broadcast(sp, initial)
      var a1 = FloatVector.broadcast(sp, initial)
      var a2 = FloatVector.broadcast(sp, initial)
      var a3 = FloatVector.broadcast(sp, initial)
      var i = 0

      while i < bound4 do
        a0 = a0.lanewise(op, FloatVector.fromArray(sp, vec, i))
        a1 = a1.lanewise(op, FloatVector.fromArray(sp, vec, i + l))
        a2 = a2.lanewise(op, FloatVector.fromArray(sp, vec, i + 2 * l))
        a3 = a3.lanewise(op, FloatVector.fromArray(sp, vec, i + 3 * l))
        i += step
      end while

      // No single-vector loop: see the `doublearrays` twin. The scalar tail covers at most `4 * l - 1` elements.
      var result =
        a0.lanewise(op, a1).lanewise(op, a2.lanewise(op, a3)).reduceLanes(op.asInstanceOf[VectorOperators.Associative])

      while i < n do
        result = inline op match
          case VectorOperators.MAX => Math.max(result, vec(i))
          case VectorOperators.MIN => Math.min(result, vec(i))
          case _                   => error("reduceOp supports MAX and MIN only")
        i += 1
      end while

      result
    end reduceFloatOp

    /** The largest element. NaN if any element is NaN, and negative infinity if the array is empty.
      *
      * {{{
      * Array[Float](1, 5, 3).max // => 5.0
      * Array[Float](1, Float.NaN).max // => NaN
      * Array.empty[Float].max // => -Infinity
      * }}}
      */
    @Thin
    def max: Float = maxSIMD

    /** The smallest element. NaN if any element is NaN, and positive infinity if the array is empty.
      *
      * {{{
      * Array[Float](4, 1, 3).min // => 1.0
      * Array[Float](1, Float.NaN).min // => NaN
      * Array.empty[Float].min // => Infinity
      * }}}
      */
    @Thin
    def min: Float = minSIMD

    /** The largest element. The kernel behind [[max]], with the same results.
      *
      * {{{
      * Array[Float](1, 5, 3).maxSIMD // => 5.0
      * }}}
      */
    // Not `inline`: see the `doublearrays` twin.
    def maxSIMD: Float =
      reduceFloatOp(VectorOperators.MAX, Float.NegativeInfinity)

    /** The smallest element. The kernel behind [[min]], with the same results.
      *
      * {{{
      * Array[Float](4, 1, 3).minSIMD // => 1.0
      * }}}
      */
    def minSIMD: Float =
      reduceFloatOp(VectorOperators.MIN, Float.PositiveInfinity)

    /** The sum of the elements. The kernel behind [[sum]], with the same results.
      *
      * {{{
      * Array[Float](1, 2, 3).sumSIMD // => 6.0
      * }}}
      *
      * Four independent accumulators: with one, every add waits on the previous result and the loop runs at FP-add
      * latency rather than issue rate. See the `doublearrays` twin.
      */
    @HotPath
    @AllocFree
    def sumSIMD: Float =
      val sp = spf
      val l = spfl
      val n = vec.length
      val step = 4 * l
      val bound4 = n - (n % step)
      var a0 = FloatVector.zero(sp)
      var a1 = FloatVector.zero(sp)
      var a2 = FloatVector.zero(sp)
      var a3 = FloatVector.zero(sp)
      var i: Int = 0

      while i < bound4 do
        a0 = a0.add(FloatVector.fromArray(sp, vec, i))
        a1 = a1.add(FloatVector.fromArray(sp, vec, i + l))
        a2 = a2.add(FloatVector.fromArray(sp, vec, i + 2 * l))
        a3 = a3.add(FloatVector.fromArray(sp, vec, i + 3 * l))
        i += step
      end while

      val bound = sp.loopBound(n)
      while i < bound do
        a0 = a0.add(FloatVector.fromArray(sp, vec, i))
        i += l
      end while

      var temp = a0.add(a1).add(a2.add(a3)).reduceLanes(VectorOperators.ADD)
      while i < n do
        temp += vec(i)
        i += 1
      end while
      temp
    end sumSIMD

    /** The sum of the elements, or 0 if the array is empty.
      *
      * The additions are in `Float`, so small elements can be lost next to a large total, and a partial sum can
      * overflow. JS and Native add in `Double`. Use an `Array[Double]` for a long sum that must be accurate.
      *
      * {{{
      * Array[Float](1, 2, 3).sum // => 6.0
      * Array[Float](16777216f, 1, 1).sum == 16777218f // => false
      * }}}
      */
    @Thin
    def sum: Float = sumSIMD

    /** The product of the elements. The kernel behind [[product]], with the same results.
      *
      * {{{
      * Array[Float](2, 3, 4).productSIMD // => 24.0
      * }}}
      *
      * Four independent accumulators; see the `doublearrays` twin, including the note on overflow.
      */
    @HotPath
    @AllocFree
    def productSIMD: Float =
      val sp = spf
      val l = spfl
      val n = vec.length
      val step = 4 * l
      val bound4 = n - (n % step)
      var a0 = FloatVector.broadcast(sp, 1.0f)
      var a1 = FloatVector.broadcast(sp, 1.0f)
      var a2 = FloatVector.broadcast(sp, 1.0f)
      var a3 = FloatVector.broadcast(sp, 1.0f)
      var i: Int = 0

      while i < bound4 do
        a0 = a0.mul(FloatVector.fromArray(sp, vec, i))
        a1 = a1.mul(FloatVector.fromArray(sp, vec, i + l))
        a2 = a2.mul(FloatVector.fromArray(sp, vec, i + 2 * l))
        a3 = a3.mul(FloatVector.fromArray(sp, vec, i + 3 * l))
        i += step
      end while

      val bound = sp.loopBound(n)
      while i < bound do
        a0 = a0.mul(FloatVector.fromArray(sp, vec, i))
        i += l
      end while

      var temp = a0.mul(a1).mul(a2.mul(a3)).reduceLanes(VectorOperators.MUL)
      while i < n do
        temp *= vec(i)
        i += 1
      end while
      temp
    end productSIMD

    /** The product of the elements, or 1 if the array is empty.
      *
      * The multiplications are in `Float`, in an order that depends on the vector width. A partial product can overflow
      * or underflow even where the final result would fit.
      *
      * {{{
      * Array[Float](2, 3, 4).product // => 24.0
      * Array.empty[Float].product // => 1.0
      * }}}
      */
    @Thin
    def product: Float = productSIMD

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
      val leftProducts = new Array[Float](n)
      val rightProducts = new Array[Float](n)

      leftProducts(0) = 1.0f
      rightProducts(n - 1) = 1.0f

      var i = 1
      var j = n - 2
      while i < n do
        leftProducts(i) = leftProducts(i - 1) * vec(i - 1)
        rightProducts(j) = rightProducts(j + 1) * vec(j + 1)
        i += 1
        j -= 1
      end while

      i = 0
      val bound = spf.loopBound(vec.length)
      while i < bound do
        FloatVector
          .fromArray(spf, leftProducts, i)
          .mul(FloatVector.fromArray(spf, rightProducts, i))
          .intoArray(leftProducts, i)
        i += spfl
      end while

      while i < vec.length do
        leftProducts(i) = leftProducts(i) * rightProducts(i)
        i = i + 1
      end while

      leftProducts
    end productExceptSelf

    /** The arithmetic mean, or NaN if the array is empty.
      *
      * It is [[sum]] divided by the length, and the sum is in `Float`. The mean of a long array, or of large values, is
      * therefore less accurate than `Float` can express.
      *
      * {{{
      * Array[Float](1, 2, 6).mean // => 3.0
      * Array.empty[Float].mean // => NaN
      * }}}
      */
    @Thin
    def mean: Float = vec.sumSIMD / vec.length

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
    @Thin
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
    @Thin
    def meanAndVariance(mode: VarianceMode): MeanAndVarianceF =
      meanAndVarianceTwoPass(mode)
    end meanAndVariance

    /** The kernel behind [[meanAndVariance]], with the same results.
      *
      * {{{
      * Array[Float](1, 3, 5).meanAndVarianceTwoPass(VarianceMode.Sample).variance // => 4.0
      * }}}
      *
      * Two-pass variance. The squared-deviation pass keeps four independent FMA accumulators, for the latency reason
      * given on the `doublearrays` twin.
      */
    def meanAndVarianceTwoPass(mode: VarianceMode): MeanAndVarianceF =
      val μ = vec.mean.toDouble
      val sp = spf
      val l = spfl
      val n = vec.length
      val μVec = FloatVector.broadcast(sp, μ.toFloat)
      var a0 = FloatVector.zero(sp)
      var a1 = FloatVector.zero(sp)
      var a2 = FloatVector.zero(sp)
      var a3 = FloatVector.zero(sp)
      var i = 0
      val step = 4 * l
      val bound4 = n - (n % step)

      while i < bound4 do
        val d0 = FloatVector.fromArray(sp, vec, i).sub(μVec)
        val d1 = FloatVector.fromArray(sp, vec, i + l).sub(μVec)
        val d2 = FloatVector.fromArray(sp, vec, i + 2 * l).sub(μVec)
        val d3 = FloatVector.fromArray(sp, vec, i + 3 * l).sub(μVec)
        a0 = d0.fma(d0, a0)
        a1 = d1.fma(d1, a1)
        a2 = d2.fma(d2, a2)
        a3 = d3.fma(d3, a3)
        i += step
      end while

      var sumSqDiff = a0.add(a1).add(a2.add(a3)).reduceLanes(VectorOperators.ADD).toDouble

      while i < n do
        val diff = vec(i).toDouble - μ
        sumSqDiff += diff * diff
        i += 1
      end while

      MeanAndVarianceF(μ.toFloat, (sumSqDiff / VarianceMode.denominator(n, mode)).toFloat)
    end meanAndVarianceTwoPass

    /** The population variance, which divides by `n`. For the sample variance, pass `VarianceMode.Sample`. An empty
      * array gives NaN.
      *
      * Currently the mean is computed in `Float`, and its error enters every deviation. The result can be far too large
      * when the mean is large compared with the spread, or the array is long. Convert to `Array[Double]` in those
      * cases.
      *
      * {{{
      * Array[Float](1, 3, 5, 7).variance // => 5.0
      * }}}
      */
    @Thin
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
    @Thin
    def variance(mode: VarianceMode): Float =
      meanAndVariance(mode).variance
    end variance

    /** The population standard deviation: the square root of [[variance]], which divides by `n`.
      *
      * {{{
      * Array[Float](2, 4, 4, 4, 5, 5, 7, 9).std // => 2.0
      * }}}
      */
    @Thin
    def std: Float = std(VarianceMode.Population)

    /** The standard deviation, where `mode` chooses between dividing by `n` (`Population`) and by `n - 1` (`Sample`).
      *
      * {{{
      * Array[Float](1, 3, 5).std(VarianceMode.Sample) // => 2.0
      * }}}
      */
    @Thin
    def std(mode: VarianceMode): Float =
      Math.sqrt(vec.variance(mode).toDouble).toFloat

    /** The same as [[std]]: the population standard deviation.
      *
      * {{{
      * Array[Float](2, 4, 4, 4, 5, 5, 7, 9).stdDev // => 2.0
      * }}}
      */
    @Thin
    def stdDev: Float = stdDev(VarianceMode.Population)

    /** The same as [[std]] with a `mode`.
      *
      * {{{
      * Array[Float](1, 3, 5).stdDev(VarianceMode.Sample) // => 2.0
      * }}}
      */
    @Thin
    def stdDev(mode: VarianceMode): Float = std(mode)

    /** The dot product: the sum of the products of matching elements.
      *
      * It is computed in single precision by BLAS on every platform.
      *
      * {{{
      * Array[Float](1, 2, 3).dot(Array[Float](4, 5, 6)) // => 32.0
      * Array[Float](1, 2, 3).dot(Array[Float](4, 5)) // throws VectorDimensionMismatch
      * }}}
      *
      * `@Thin` rather than `@HotPath`, and not `@AllocFree`. See the doublearrays twin for the reasoning: the
      * per-element loop is inside netlib's `sdot`, not here, and whether that third-party code allocates has never been
      * measured.
      *
      * @throws vecxt.VectorDimensionMismatch
      *   if the lengths differ
      */
    @Thin
    def dot(v1: Array[Float]): Float =
      dimCheck(vec, v1)
      blas.sdot(vec.length, vec, 1, v1, 1)
    end dot

    /** The Euclidean (L2) norm: the square root of the sum of the squares. An empty array gives 0.
      *
      * The squares are added up in `Double`, so the result is finite whenever the norm itself fits in a `Float`.
      *
      * {{{
      * Array[Float](3, 4).norm // => 5.0
      * Array[Float](3e30f, 4e30f).norm.isInfinite // => false
      * }}}
      *
      * Not BLAS's `snrm2`, which adds the squares up in `Float`. That is a few ns faster for short arrays, but takes
      * twice as long for large ones.
      */
    @Thin
    def norm: Float = Math.sqrt(RunReductions.sumSqDev(vec, 0, vec.length, 1, 0.0)).toFloat

    /** The first element, followed by the difference between each element and the one before it. It undoes [[cumsum]],
      * up to rounding.
      *
      * {{{
      * Array[Float](5, 7, 4).increments // => [5.0, 2.0, -3.0]
      * Array[Float](5, 2, -3).cumsum // => [5.0, 7.0, 4.0]
      * Array.empty[Float].increments // => []
      * }}}
      */
    @HotPath
    def increments: Array[Float] =
      val out = new Array[Float](vec.length)

      var i = 1
      val bound = spf.loopBound(vec.length - 2)
      while i < bound do
        FloatVector
          .fromArray(spf, vec, i)
          .sub(FloatVector.fromArray(spf, vec, i - 1))
          .intoArray(out, i)
        i += spfl
      end while

      while i < vec.length do
        out(i) = vec(i) - vec(i - 1)
        i = i + 1
      end while
      if vec.length > 0 then out(0) = vec(0)
      end if
      out
    end increments

    /** Replaces each element with the running total up to and including it, in place. See [[cumsum]].
      *
      * {{{
      * val v = Array[Float](1, 2, 4)
      * v.`cumsum!`
      * v // => [1.0, 3.0, 7.0]
      * }}}
      *
      * A prefix sum carries a dependency, so it cannot be vectorised and there is no Vector API here at all. That makes
      * this `@AllocFree` unconditional rather than contingent on C2 applying intrinsics — see the doublearrays twin.
      */
    @HotPath
    @AllocFree
    def `cumsum!`: Unit =
      var i = 1
      while i < vec.length do
        vec(i) = vec(i - 1) + vec(i)
        i = i + 1
      end while
    end `cumsum!`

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
    @Thin
    def cumsum: Array[Float] =
      val out = vec.clone()
      out.`cumsum!`
      out
    end cumsum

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
      var sumExpVec = FloatVector.zero(spf)
      var i = 0

      val bound = spf.loopBound(vec.length)
      while i < bound do
        val vecSegment = FloatVector.fromArray(spf, vec, i)
        val expSegment = vecSegment.sub(maxVal).lanewise(VectorOperators.EXP)
        sumExpVec = sumExpVec.add(expSegment)
        i += spfl
      end while

      var sumExp = sumExpVec.reduceLanes(VectorOperators.ADD).toDouble

      while i < vec.length do
        sumExp += Math.exp((vec(i) - maxVal).toDouble)
        i += 1
      end while

      (maxVal + Math.log(sumExp)).toFloat
    end logSumExp

    /** Subtracts the other array, element by element.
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
    @Thin
    def -(vec2: Array[Float]): Array[Float] =
      dimCheck(vec, vec2)
      val out = vec.clone
      out -= vec2
      out
    end -

    /** Subtracts the other array from this one, in place.
      *
      * {{{
      * val v = Array[Float](1, 2, 3)
      * v -= Array[Float](10, 20, 40)
      * v // => [-9.0, -18.0, -37.0]
      * }}}
      *
      * Asymmetric with the scalar overload, which is `@HotPath @AllocFree`: that one is a hand-written Vector API loop,
      * this one delegates to `saxpy`. Same name, different implementations, different annotations.
      *
      * @throws vecxt.VectorDimensionMismatch
      *   if the lengths differ
      */
    @Thin
    def -=(vec2: Array[Float]): Unit =
      dimCheck(vec, vec2)
      blas.saxpy(vec.length, -1.0f, vec2, 1, vec, 1)
    end -=

    /** Adds two arrays, element by element.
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
    @Thin
    def +(vec2: Array[Float]): Array[Float] =
      dimCheck(vec, vec2)
      val out = vec.clone
      out += vec2
      out
    end +

    /** Adds the other array to this one, in place. `v += v` doubles `v`.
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
    @HotPath
    @AllocFree
    def +=(vec2: Array[Float]): Unit =
      dimCheck(vec, vec2)
      blas.saxpy(vec.length, 1.0f, vec2, 1, vec, 1)
    end +=

    /** Adds the scalar to each element. The same as `vec + d`.
      *
      * {{{
      * Array[Float](1, 2, 3) +:+ 10f // => [11.0, 12.0, 13.0]
      * }}}
      */
    @Thin
    def +:+(d: Float): Array[Float] =
      val out = vec.clone
      out +:+= d
      out
    end +:+

    /** An alias of the scalar `+=`; see the `doublearrays` twin.
      *
      * {{{
      * val v = Array[Float](1, 2, 3)
      * v +:+= 10f
      * v // => [11.0, 12.0, 13.0]
      * }}}
      */
    @Thin
    def +:+=(d: Float): Unit = vec += d

    /** Adds the scalar to each element.
      *
      * {{{
      * Array[Float](1, 2, 3) + 10f // => [11.0, 12.0, 13.0]
      * }}}
      */
    def +(d: Float): Array[Float] =
      val out = new Array[Float](vec.length)
      val inc = FloatVector.broadcast(spf, d)
      var i = 0
      val bound = spf.loopBound(vec.length)
      while i < bound do
        FloatVector
          .fromArray(spf, vec, i)
          .add(inc)
          .intoArray(out, i)
        i += spfl
      end while

      while i < vec.length do
        out(i) = vec(i) + d
        i = i + 1
      end while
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
    @HotPath
    @AllocFree
    def +=(d: Float): Unit =
      val inc = FloatVector.broadcast(spf, d)
      var i = 0
      val bound = spf.loopBound(vec.length)
      while i < bound do
        FloatVector
          .fromArray(spf, vec, i)
          .add(inc)
          .intoArray(vec, i)
        i += spfl
      end while

      while i < vec.length do
        vec(i) = vec(i) + d
        i = i + 1
      end while
    end +=

    /** Subtracts the scalar from each element.
      *
      * {{{
      * Array[Float](1, 2, 3) - 10f // => [-9.0, -8.0, -7.0]
      * }}}
      */
    def -(d: Float): Array[Float] =
      val out = new Array[Float](vec.length)
      val inc = FloatVector.broadcast(spf, d)
      var i = 0
      val bound = spf.loopBound(vec.length)
      while i < bound do
        FloatVector
          .fromArray(spf, vec, i)
          .sub(inc)
          .intoArray(out, i)
        i += spfl
      end while

      while i < vec.length do
        out(i) = vec(i) - d
        i = i + 1
      end while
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
    @HotPath
    @AllocFree
    def -=(d: Float): Unit =
      val inc = FloatVector.broadcast(spf, d)
      var i = 0
      val bound = spf.loopBound(vec.length)
      while i < bound do
        FloatVector
          .fromArray(spf, vec, i)
          .sub(inc)
          .intoArray(vec, i)
        i += spfl
      end while

      while i < vec.length do
        vec(i) = vec(i) - d
        i = i + 1
      end while
    end -=

    /** Multiplies two arrays element by element. The same as `vec * d`.
      *
      * {{{
      * Array[Float](1, 2, 3) *:* Array[Float](4, 5, 6) // => [4.0, 10.0, 18.0]
      * }}}
      *
      * @throws vecxt.VectorDimensionMismatch
      *   if the lengths differ
      */
    @Thin
    def *:*(d: Array[Float]): Array[Float] = vec * d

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
      val bound = spf.loopBound(vec.length)
      while i < bound do
        FloatVector
          .fromArray(spf, vec, i)
          .mul(FloatVector.fromArray(spf, d, i))
          .intoArray(out, i)
        i += spfl
      end while

      while i < vec.length do
        out(i) = vec(i) * d(i)
        i = i + 1
      end while
      out
    end *

    // inline def *=(d: Float): Unit =
    //   var i = 0
    //   while i < spf.loopBound(vec.length) do
    //     FloatVector
    //       .fromArray(spf, vec, i)
    //       .mul(d)
    //       .intoArray(vec, i)
    //     i += spfl
    //   end while

    //   while i < vec.length do
    //     vec(i) = vec(i) * d
    //     i = i + 1
    //   end while
    // end *=

    // inline def *(d: Float): Unit =
    //   vec.clone().tap(_ *= d)
    // end *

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
    @HotPath
    @AllocFree
    def *=(d: Array[Float]): Unit =
      dimCheck(vec, d)
      var i = 0
      val bound = spf.loopBound(vec.length)
      while i < bound do
        FloatVector
          .fromArray(spf, vec, i)
          .mul(FloatVector.fromArray(spf, d, i))
          .intoArray(vec, i)
        i += spfl
      end while

      while i < vec.length do
        vec(i) = vec(i) * d(i)
        i = i + 1
      end while
    end *=

    /** Divides two arrays element by element. The same as `vec / d`.
      *
      * {{{
      * Array[Float](1, 6, 9) /:/ Array[Float](2, 3, 4) // => [0.5, 2.0, 2.25]
      * }}}
      *
      * @throws vecxt.VectorDimensionMismatch
      *   if the lengths differ
      */
    @Thin
    def /:/(d: Array[Float]): Array[Float] = vec / d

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
      val out = new Array[Float](vec.length)
      var i = 0
      val bound = spf.loopBound(vec.length)
      while i < bound do
        FloatVector
          .fromArray(spf, vec, i)
          .div(FloatVector.fromArray(spf, d, i))
          .intoArray(out, i)
        i += spfl
      end while

      while i < vec.length do
        out(i) = vec(i) / d(i)
        i = i + 1
      end while
      out
    end /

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
      ElementwiseRuns.divide(vec, 0, 1, d, 0, 1, vec, 0, vec.length)
    end /=

    /** Divides each element by the scalar, in place.
      *
      * {{{
      * val v = Array[Float](1, 2, 3)
      * v /= 4f
      * v // => [0.25, 0.5, 0.75]
      * }}}
      *
      * True division, as `/=` on `Array[Double]` and on JS. This was `sscal(1 / d)`: multiplying by a rounded
      * reciprocal rounds twice, and differed from `x / d` by an ulp on about a third of inputs for `d = 3`.
      */
    @HotPath
    def /=(d: Float): Unit =
      val broadcast = FloatVector.broadcast(spf, d)
      val n = vec.length
      val bound = spf.loopBound(n)
      var i = 0
      while i < bound do
        FloatVector.fromArray(spf, vec, i).div(broadcast).intoArray(vec, i)
        i += spfl
      end while

      while i < n do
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
    @Thin
    def /(d: Float): Array[Float] =
      val out = vec.clone
      out /= d
      out
    end /

    /** Multiplies each element by the scalar, in place.
      *
      * {{{
      * val v = Array[Float](1, 2, 3)
      * v *= 2f
      * v // => [2.0, 4.0, 6.0]
      * }}}
      */
    @HotPath
    @AllocFree
    def *=(d: Float): Unit =
      var i = 0
      val bound = spf.loopBound(vec.length)
      while i < bound do
        FloatVector
          .fromArray(spf, vec, i)
          .mul(FloatVector.broadcast(spf, d))
          .intoArray(vec, i)
        i += spfl
      end while

      while i < vec.length do
        vec(i) *= d
        i += 1
      end while
    end *=

    /** Multiplies each element by the scalar.
      *
      * {{{
      * Array[Float](1, 2, 3) * 2f // => [2.0, 4.0, 6.0]
      * }}}
      */
    @Thin
    def *(d: Float): Array[Float] =
      val out = vec.clone
      out *= d
      out
    end *

    /** Marks the elements equal to `num`. Nothing equals NaN, not even NaN itself.
      *
      * {{{
      * val v = Array[Float](1, 2, 3, Float.NaN)
      * v =:= 2f // => [false, true, false, false]
      * }}}
      */
    @HotPath
    def =:=(num: Float): Array[Boolean] =
      logicalFloatIdx(VectorOperators.EQ, num)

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
    @HotPath
    def !:=(num: Float): Array[Boolean] =
      logicalFloatIdx(VectorOperators.NE, num)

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
    @HotPath
    def <(num: Float): Array[Boolean] =
      logicalFloatIdx(VectorOperators.LT, num)

    /** Marks the elements less than or equal to `num`. NaN is never marked.
      *
      * {{{
      * val v = Array[Float](1, 2, 3, Float.NaN)
      * v <= 2f // => [true, true, false, false]
      * }}}
      */
    @HotPath
    def <=(num: Float): Array[Boolean] =
      logicalFloatIdx(VectorOperators.LE, num)

    /** Marks the elements greater than `num`. NaN is never marked.
      *
      * {{{
      * val v = Array[Float](1, 2, 3, Float.NaN)
      * v > 2f // => [false, false, true, false]
      * }}}
      */
    @HotPath
    def >(num: Float): Array[Boolean] =
      logicalFloatIdx(VectorOperators.GT, num)

    /** Marks the elements greater than or equal to `num`. NaN is never marked.
      *
      * {{{
      * val v = Array[Float](1, 2, 3, Float.NaN)
      * v >= 2f // => [false, true, true, false]
      * }}}
      */
    @HotPath
    def >=(num: Float): Array[Boolean] =
      logicalFloatIdx(VectorOperators.GE, num)

    /** Compares every element with `num`. `op` must be a literal `EQ`, `NE`, `LT`, `LE`, `GT` or `GE`; anything else is
      * a compile error.
      */
    private inline def logicalFloatIdx(
        inline op: VectorOperators.Comparison,
        num: Float
    ): Array[Boolean] =
      val idx = new Array[Boolean](vec.length)
      var i = 0
      val bound = spf.loopBound(vec.length)

      while i < bound do
        FloatVector.fromArray(spf, vec, i).compare(op, num).intoArray(idx, i)
        i += spfl
      end while

      inline op match
        case VectorOperators.EQ =>
          while i < vec.length do
            idx(i) = vec(i) == num
            i += 1
          end while
        case VectorOperators.NE =>
          while i < vec.length do
            idx(i) = vec(i) != num
            i += 1
          end while
        case VectorOperators.LT =>
          while i < vec.length do
            idx(i) = vec(i) < num
            i += 1
          end while

        case VectorOperators.LE =>
          while i < vec.length do
            idx(i) = vec(i) <= num
            i += 1
          end while

        case VectorOperators.GT =>
          while i < vec.length do
            idx(i) = vec(i) > num
            i += 1
          end while

        case VectorOperators.GE =>
          while i < vec.length do
            idx(i) = vec(i) >= num
            i += 1
          end while
        case _ => error("this method supports EQ, NE, LT, LE, GT, GE only")
      end match

      idx
    end logicalFloatIdx

    /** Sample covariance, two-pass, with four independent FMA accumulators in the cross-product pass.
      *
      * It divides by `n - 1`, whereas [[variance]] divides by `n` unless told otherwise. Fewer than two elements give
      * NaN.
      *
      * Currently the means and the deviations are in `Float`, so the result can be far off when a mean is large
      * compared with the spread. Convert to `Array[Double]` in that case.
      *
      * {{{
      * val v = Array[Float](1, 3, 5)
      * v.covariance(Array[Float](2, 4, 9)) // => 7.0
      * v.covariance(v) == v.variance(VarianceMode.Sample) // => true
      * v.covariance(Array[Float](2, 4)) // throws VectorDimensionMismatch
      * }}}
      *
      * @throws vecxt.VectorDimensionMismatch
      *   if the lengths differ
      */
    def covariance(thatVector: Array[Float]): Float =
      dimCheck(vec, thatVector)
      val μThis = vec.mean
      val μThat = thatVector.mean
      val sp = spf
      val l = spfl
      val n = vec.length
      val μA = FloatVector.broadcast(sp, μThis)
      val μB = FloatVector.broadcast(sp, μThat)
      var a0 = FloatVector.zero(sp)
      var a1 = FloatVector.zero(sp)
      var a2 = FloatVector.zero(sp)
      var a3 = FloatVector.zero(sp)
      var i = 0
      val step = 4 * l
      val bound4 = n - (n % step)

      while i < bound4 do
        a0 = FloatVector.fromArray(sp, vec, i).sub(μA).fma(FloatVector.fromArray(sp, thatVector, i).sub(μB), a0)
        a1 = FloatVector
          .fromArray(sp, vec, i + l)
          .sub(μA)
          .fma(FloatVector.fromArray(sp, thatVector, i + l).sub(μB), a1)
        a2 = FloatVector
          .fromArray(sp, vec, i + 2 * l)
          .sub(μA)
          .fma(FloatVector.fromArray(sp, thatVector, i + 2 * l).sub(μB), a2)
        a3 = FloatVector
          .fromArray(sp, vec, i + 3 * l)
          .sub(μA)
          .fma(FloatVector.fromArray(sp, thatVector, i + 3 * l).sub(μB), a3)
        i += step
      end while

      var cv = a0.add(a1).add(a2.add(a3)).reduceLanes(VectorOperators.ADD).toDouble
      while i < n do
        cv += (vec(i) - μThis) * (thatVector(i) - μThat)
        i += 1
      end while

      (cv / VarianceMode.denominator(n, VarianceMode.Sample)).toFloat
    end covariance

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
      * Pearson's r, two-pass, in `Double`; see the `doublearrays` twin for why two-pass.
      *
      * The means are accumulated in `Double` too: a `Float`-precision mean at an offset of 1e8 is off by more than the
      * spread of the data, which would undo the centring. The deviation sums keep two independent sets of three
      * accumulators (six chains).
      *
      * @throws vecxt.VectorDimensionMismatch
      *   if the lengths differ
      */
    def pearsonCorrelationCoefficient(thatVector: Array[Float]): Float =
      dimCheck(vec, thatVector)
      val n = vec.length
      val bound2 = n - (n % 2)
      var sx0 = 0.0
      var sx1 = 0.0
      var sy0 = 0.0
      var sy1 = 0.0
      var i = 0
      while i < bound2 do
        sx0 += vec(i)
        sx1 += vec(i + 1)
        sy0 += thatVector(i)
        sy1 += thatVector(i + 1)
        i += 2
      end while
      if i < n then
        sx0 += vec(i)
        sy0 += thatVector(i)
      end if
      val μx = (sx0 + sx1) / n
      val μy = (sy0 + sy1) / n

      var xy0 = 0.0
      var xx0 = 0.0
      var yy0 = 0.0
      var xy1 = 0.0
      var xx1 = 0.0
      var yy1 = 0.0
      i = 0
      while i < bound2 do
        val dx0 = vec(i) - μx
        val dy0 = thatVector(i) - μy
        val dx1 = vec(i + 1) - μx
        val dy1 = thatVector(i + 1) - μy
        xy0 = Math.fma(dx0, dy0, xy0)
        xx0 = Math.fma(dx0, dx0, xx0)
        yy0 = Math.fma(dy0, dy0, yy0)
        xy1 = Math.fma(dx1, dy1, xy1)
        xx1 = Math.fma(dx1, dx1, xx1)
        yy1 = Math.fma(dy1, dy1, yy1)
        i += 2
      end while
      if i < n then
        val dx = vec(i) - μx
        val dy = thatVector(i) - μy
        xy0 = Math.fma(dx, dy, xy0)
        xx0 = Math.fma(dx, dx, xx0)
        yy0 = Math.fma(dy, dy, yy0)
      end if

      ((xy0 + xy1) / Math.sqrt((xx0 + xx1) * (yy0 + yy1))).toFloat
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
    @Thin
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

    /** The outer product: a matrix whose element `(i, j)` is `vec(i) * other(j)`. Its rows follow this array, and its
      * columns follow `other`.
      *
      * {{{
      * val m = Array[Float](1, 2).outer(Array[Float](3, 4, 5))
      * m // => [[3.0, 4.0, 5.0], [6.0, 8.0, 10.0]]
      * m.shape // => (2, 3)
      * }}}
      */
    def outer(other: Array[Float]): Matrix[Float] =
      val n = vec.length
      val m = other.length
      val out = new Array[Float](n * m)

      var j = 0
      while j < m do
        var i = 0
        val tmp = FloatVector.broadcast(spf, other(j))
        val bound = spf.loopBound(n)
        while i < bound do
          FloatVector.fromArray(spf, vec, i).mul(tmp).intoArray(out, j * n + i)
          i = i + spfl
        end while

        while i < n do
          out(j * n + i) = vec(i) * other(j)
          i = i + 1
        end while
        j = j + 1
      end while
      Matrix(out, (n, m))
    end outer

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
      val zero = FloatVector.zero(spf)
      val thresh = FloatVector.broadcast(spf, threshold)
      var i = 0

      while i < spf.loopBound(vec.length) do
        val values = FloatVector.fromArray(spf, vec, i)
        val cmp = FloatVector.fromArray(spf, other, i)
        val mask = inline op match
          case ComparisonOp.LE => cmp.compare(VectorOperators.LE, thresh)
          case ComparisonOp.LT => cmp.compare(VectorOperators.LT, thresh)
          case ComparisonOp.GE => cmp.compare(VectorOperators.GE, thresh)
          case ComparisonOp.GT => cmp.compare(VectorOperators.GT, thresh)
          case ComparisonOp.EQ => cmp.compare(VectorOperators.EQ, thresh)
          case ComparisonOp.NE => cmp.compare(VectorOperators.NE, thresh)
        values.blend(zero, mask).intoArray(vec, i)
        i += spfl
      end while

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
end floatarrays
