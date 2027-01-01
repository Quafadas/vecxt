package vecxt

import scala.reflect.ClassTag

import vecxt.annotations.AllocFree
import vecxt.annotations.HotPath
import vecxt.annotations.Thin
import vecxt.matrix.Matrix

import dev.ludovic.netlib.blas.JavaBLAS.getInstance as blas
import jdk.incubator.vector.ByteVector
import jdk.incubator.vector.DoubleVector
import jdk.incubator.vector.IntVector
import jdk.incubator.vector.VectorMask
import jdk.incubator.vector.VectorOperators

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
  * This is the JVM implementation, which uses the Vector API, and BLAS for some operations. Vector `exp`, `log` and
  * similar functions can differ from `Math`, and so from JS and Native, in the last digit.
  */
object doublearrays:

  /** The vector shape used for `Int`: the one that the JVM prefers on this CPU, which is usually the widest. */
  final val spi = IntVector.SPECIES_PREFERRED

  /** The vector shape used for `Double`: the one that the JVM prefers on this CPU, which is usually the widest. */
  final val spd = DoubleVector.SPECIES_PREFERRED

  /** The vector shape used for `Byte`: the one that the JVM prefers on this CPU, which is usually the widest. */
  final val spb = ByteVector.SPECIES_PREFERRED

  /** The number of `Double`s in a vector, e.g. 2 on ARM NEON and 4 on AVX2. */
  final val spdl = spd.length()

  /** The number of `Byte`s in a vector. */
  final val spbl = spb.length()

  /** The number of `Int`s in a vector. */
  final val spil = spi.length()

  /** The vector 0, 1, 2, ..., with one element per lane. Used by [[fillLinspace]]. */
  final val iota: DoubleVector = DoubleVector.fromArray(spd, Array.tabulate(spdl)(_.toDouble), 0)

  /** Fills `dest` with evenly spaced values from `a` to `b`, both ends included. [[linspace]] allocates the array for
    * you.
    *
    * {{{
    * val dest = new Array[Double](3)
    * fillLinspace(dest, 1.0, 2.0)
    * dest // => [1.0, 1.5, 2.0]
    * }}}
    *
    * An array of length 1 gets `a`, and an empty one is left alone. The last element is exactly `b`.
    *
    * Zero-allocation: fills a caller-owned buffer.
    *
    * @param dest
    *   the array to overwrite. Its length sets the number of values.
    */
  @HotPath
  @AllocFree
  def fillLinspace(dest: Array[Double], a: Double, b: Double): Unit =
    val n = dest.length
    if n == 1 then dest(0) = a
    else if n > 1 then
      val increment = (b - a) / (n - 1)
      val step = iota.mul(increment) // loop-invariant: [0, inc, 2*inc, ...]
      val bound = spd.loopBound(n)

      var i = 0
      while i < bound do
        step.add(a + increment * i).intoArray(dest, i)
        i += spdl
      end while

      while i < n do
        dest(i) = a + increment * i
        i += 1
      end while

      dest(n - 1) = b // exact endpoint, not a * (n-1) rounding artefact
    end if
  end fillLinspace

  /** `length` evenly spaced values from `a` to `b`, both ends included. `b` may be less than `a`.
    *
    * {{{
    * linspace(0.0, 1.0, 5) // => [0.0, 0.25, 0.5, 0.75, 1.0]
    * linspace(3.0, 1.0, 3) // => [3.0, 2.0, 1.0]
    * linspace(0.0, 1.0).length // => 100
    * linspace(1.0, 5.0, 1) // => [1.0]
    * }}}
    *
    * The last element is exactly `b`. The other platforms can miss it by rounding. If `length` is 1, the result is `a`.
    *
    * @param length
    *   the number of values, not the step between them
    * @throws java.lang.NegativeArraySizeException
    *   if `length` is negative
    */
  @Thin
  def linspace(a: Double, b: Double, length: Int = 100): Array[Double] =
    val out = new Array[Double](length)
    fillLinspace(out, a, b)
    out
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
      val bound = spd.loopBound(arr.length)
      var i = 0
      while i < bound do
        DoubleVector.broadcast(spd, d).div(DoubleVector.fromArray(spd, arr, i)).intoArray(out, i)
        i += spdl
      end while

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
    @Thin
    def +(arr: Array[Double]): Array[Double] = arr.+(d)

    /** Subtracts each element from the scalar, into a new array.
      *
      * {{{
      * 10.0 - Array(1.0, 2.0) // => [9.0, 8.0]
      * }}}
      */
    def -(arr: Array[Double]): Array[Double] =
      val out = new Array[Double](arr.length)
      var i = 0
      val bd = DoubleVector.broadcast(spd, d)
      val bound = spd.loopBound(arr.length)
      while i < bound do
        bd.sub(DoubleVector.fromArray(spd, arr, i)).intoArray(out, i)
        i += spdl
      end while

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
    @Thin
    def *(arr: Array[Double]): Array[Double] = arr.*(d)

  end extension

  extension (vec: Array[Double])

    // Why there is no `a(mask)` here, unlike on JS and Native (`a.mask(index)` works everywhere). Apparently, left packing
    // is hard problem in SIMD land.
    // https://stackoverflow.com/questions/79025873/selecting-values-from-java-simd-doublevector

    // inline def apply(index: Array[Boolean]): Array[Double] =
    //   dimCheck(vec, index)
    //   val newVec: Array[Double] = new Array[Double](index.length)
    //   val out = new Array[Double](vec.length)
    //   val sp = Matrix.doubleSpecies
    //   val l = sp.length()

    //   var i = 0
    //   var j = 0
    //   while i < sp.loopBound(vec.length) do
    //     println(s"i: $i  || j: $j")
    //     val mask = VectorMask.fromArray[java.lang.Double](sp, index, i)

    //     val vals = DoubleVector
    //       .fromArray(sp, vec, i)

    //     // val selected = vals.selectFrom(vals, mask)

    //     println(s"mask: ${mask.toArray().print}")
    //     println(s"vals: ${vals.toArray().print}")
    //     vals.intoArray(newVec, j, mask)
    //     println(newVec.print)

    //     i += l
    //     j = j + mask.trueCount()

    //   end while

    //   while i < vec.length do
    //     if index(i) then
    //       newVec(j) = vec(i)
    //       j += 1
    //     end if
    //     i += 1
    //   end while

    //   newVec

    // end apply
    /** Applies a Vector API operator to every element in place. The tail shorter than a vector goes through the same
      * operator under a mask, so that an element's result does not depend on its position.
      */
    private inline def unaryOp(inline op: VectorOperators.Unary): Unit =
      var i = 0
      val bound = spd.loopBound(vec.length)
      while i < bound do
        DoubleVector
          .fromArray(spd, vec, i)
          .lanewise(op)
          .intoArray(vec, i)
        i += spdl
      end while

      if i < vec.length then
        val mask = VectorMask.fromLong(spd, (1L << (vec.length - i)) - 1)
        DoubleVector
          .fromArray(spd, vec, i, mask)
          .lanewise(op)
          .intoArray(vec, i, mask)
      end if
    end unaryOp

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
    @HotPath
    def unary_- : Array[Double] =
      val out = vec.clone()
      out.unaryOp(VectorOperators.NEG)
      out
    end unary_-

    /** Negates each element, in place.
      *
      * {{{
      * val a = Array(1.0, -2.0)
      * a.`-!`
      * a // => [-1.0, 2.0]
      * }}}
      */
    @HotPath
    @AllocFree
    def -! : Unit =
      unaryOp(VectorOperators.NEG)

    /** A new array holding the absolute value of each element.
      *
      * {{{
      * Array(-1.5, 2.0).abs // => [1.5, 2.0]
      * }}}
      */
    @HotPath
    def abs: Array[Double] =
      val out = vec.clone()
      out.unaryOp(VectorOperators.ABS)
      out
    end abs

    /** Replaces each element with its absolute value, in place. [[abs]] returns a new array instead.
      *
      * {{{
      * val a = Array(-1.5, 2.0)
      * a.`abs!`
      * a // => [1.5, 2.0]
      * }}}
      */
    @HotPath
    @AllocFree
    def `abs!`: Unit =
      unaryOp(VectorOperators.ABS)

    /** A new array holding the arc cosine of each element, in radians.
      *
      * {{{
      * Array(1.0).acos // => [0.0]
      * }}}
      *
      * An element outside -1 to 1 gives NaN.
      */
    @HotPath
    def acos: Array[Double] =
      val out = vec.clone()
      out.unaryOp(VectorOperators.ACOS)
      out
    end acos

    /** Replaces each element with its arc cosine, in radians, in place. [[acos]] returns a new array instead.
      *
      * {{{
      * val a = Array(1.0)
      * a.`acos!`
      * a // => [0.0]
      * }}}
      */
    @HotPath
    def `acos!`: Unit =
      unaryOp(VectorOperators.ACOS)

    /** A new array holding the arc sine of each element, in radians.
      *
      * {{{
      * Array(0.0, 2.0).asin // => [0.0, NaN]
      * }}}
      *
      * An element outside -1 to 1 gives NaN.
      */
    @HotPath
    def asin: Array[Double] =
      val out = vec.clone()
      out.unaryOp(VectorOperators.ASIN)
      out
    end asin

    /** Replaces each element with its arc sine, in radians, in place. [[asin]] returns a new array instead.
      *
      * {{{
      * val a = Array(0.0, 2.0)
      * a.`asin!`
      * a // => [0.0, NaN]
      * }}}
      */
    @HotPath
    def `asin!`: Unit =
      unaryOp(VectorOperators.ASIN)

    /** A new array holding the arc tangent of each element, in radians.
      *
      * {{{
      * Array(0.0).atan // => [0.0]
      * }}}
      */
    @HotPath
    def atan: Array[Double] =
      val out = vec.clone()
      out.unaryOp(VectorOperators.ATAN)
      out
    end atan

    /** Replaces each element with its arc tangent, in radians, in place. [[atan]] returns a new array instead.
      *
      * {{{
      * val a = Array(0.0)
      * a.`atan!`
      * a // => [0.0]
      * }}}
      */
    @HotPath
    def `atan!`: Unit =
      unaryOp(VectorOperators.ATAN)

    /** A new array holding the cube root of each element.
      *
      * {{{
      * Array(8.0, -27.0).cbrt // => [2.0, -3.0]
      * }}}
      *
      * Unlike `a ** (1.0 / 3.0)`, this is defined for negative elements.
      */
    @HotPath
    def cbrt: Array[Double] =
      val out = vec.clone()
      out.unaryOp(VectorOperators.CBRT)
      out
    end cbrt

    /** Replaces each element with its cube root, in place. [[cbrt]] returns a new array instead.
      *
      * {{{
      * val a = Array(8.0, -27.0)
      * a.`cbrt!`
      * a // => [2.0, -3.0]
      * }}}
      */
    @HotPath
    def `cbrt!`: Unit =
      unaryOp(VectorOperators.CBRT)

    /** A new array holding the cosine of each element.
      *
      * {{{
      * Array(0.0).cos // => [1.0]
      * }}}
      *
      * The elements are angles in radians.
      */
    @HotPath
    def cos: Array[Double] =
      val out = vec.clone()
      out.unaryOp(VectorOperators.COS)
      out
    end cos

    /** Replaces each element with its cosine, in place. [[cos]] returns a new array instead.
      *
      * {{{
      * val a = Array(0.0)
      * a.`cos!`
      * a // => [1.0]
      * }}}
      */
    @HotPath
    def `cos!`: Unit =
      unaryOp(VectorOperators.COS)

    /** A new array holding the hyperbolic cosine of each element.
      *
      * {{{
      * Array(0.0).cosh // => [1.0]
      * }}}
      */
    @HotPath
    def cosh: Array[Double] =
      val out = vec.clone()
      out.unaryOp(VectorOperators.COSH)
      out
    end cosh

    /** Replaces each element with its hyperbolic cosine, in place. [[cosh]] returns a new array instead.
      *
      * {{{
      * val a = Array(0.0)
      * a.`cosh!`
      * a // => [1.0]
      * }}}
      */
    @HotPath
    def `cosh!`: Unit =
      unaryOp(VectorOperators.COSH)

    /** A new array holding `e` raised to the power of each element.
      *
      * {{{
      * Array(0.0, Double.NegativeInfinity).exp // => [1.0, 0.0]
      * }}}
      *
      * An element above about 709.78 overflows to infinity. See [[logSumExp]] for summing exponentials safely.
      */
    @HotPath
    def exp: Array[Double] =
      val out = vec.clone()
      out.unaryOp(VectorOperators.EXP)
      out
    end exp

    /** Replaces each element with `e` raised to the power of that element, in place. [[exp]] returns a new array
      * instead.
      *
      * {{{
      * val a = Array(0.0, Double.NegativeInfinity)
      * a.`exp!`
      * a // => [1.0, 0.0]
      * }}}
      */
    @HotPath
    def `exp!`: Unit =
      unaryOp(VectorOperators.EXP)

    /** A new array holding `e` raised to the power of each element, minus one.
      *
      * {{{
      * Array(0.0).expm1 // => [0.0]
      * }}}
      *
      * More accurate than `a.exp - 1.0` for elements close to zero.
      */
    @HotPath
    def expm1: Array[Double] =
      val out = vec.clone()
      out.unaryOp(VectorOperators.EXPM1)
      out
    end expm1

    /** Replaces each element with `e` raised to its power, minus one, in place. [[expm1]] returns a new array instead.
      *
      * {{{
      * val a = Array(0.0)
      * a.`expm1!`
      * a // => [0.0]
      * }}}
      */
    @HotPath
    def `expm1!`: Unit =
      unaryOp(VectorOperators.EXPM1)

    /** A new array holding the natural logarithm of each element.
      *
      * {{{
      * Array(1.0, 0.0, -1.0).log // => [0.0, -Infinity, NaN]
      * }}}
      *
      * Zero gives negative infinity, and a negative element gives NaN.
      */
    @HotPath
    def log: Array[Double] =
      val out = vec.clone()
      out.unaryOp(VectorOperators.LOG)
      out
    end log

    /** Replaces each element with its natural logarithm, in place. [[log]] returns a new array instead.
      *
      * {{{
      * val a = Array(1.0, 0.0, -1.0)
      * a.`log!`
      * a // => [0.0, -Infinity, NaN]
      * }}}
      */
    @HotPath
    def `log!`: Unit =
      unaryOp(VectorOperators.LOG)

    /** A new array holding the base 10 logarithm of each element.
      *
      * {{{
      * Array(1000.0, 1.0).log10 // => [3.0, 0.0]
      * }}}
      */
    @HotPath
    def log10: Array[Double] =
      val out = vec.clone()
      out.unaryOp(VectorOperators.LOG10)
      out
    end log10

    /** Replaces each element with its base 10 logarithm, in place. [[log10]] returns a new array instead.
      *
      * {{{
      * val a = Array(1000.0, 1.0)
      * a.`log10!`
      * a // => [3.0, 0.0]
      * }}}
      */
    @HotPath
    def `log10!`: Unit =
      unaryOp(VectorOperators.LOG10)

    /** A new array holding the natural logarithm of one plus each element.
      *
      * {{{
      * Array(0.0).log1p // => [0.0]
      * }}}
      *
      * More accurate than `(a + 1.0).log` for elements close to zero.
      */
    @HotPath
    def log1p: Array[Double] =
      val out = vec.clone()
      out.unaryOp(VectorOperators.LOG1P)
      out
    end log1p

    /** Replaces each element with the natural logarithm of one plus that element, in place. [[log1p]] returns a new
      * array instead.
      *
      * {{{
      * val a = Array(0.0)
      * a.`log1p!`
      * a // => [0.0]
      * }}}
      */
    @HotPath
    def `log1p!`: Unit =
      unaryOp(VectorOperators.LOG1P)

    /** A new array holding the square root of each element.
      *
      * {{{
      * Array(9.0, -1.0).sqrt // => [3.0, NaN]
      * }}}
      *
      * A negative element gives NaN.
      */
    @HotPath
    def sqrt: Array[Double] =
      val out = vec.clone()
      out.unaryOp(VectorOperators.SQRT)
      out
    end sqrt

    /** Replaces each element with its square root, in place. [[sqrt]] returns a new array instead.
      *
      * {{{
      * val a = Array(9.0, -1.0)
      * a.`sqrt!`
      * a // => [3.0, NaN]
      * }}}
      */
    @HotPath
    def `sqrt!`: Unit =
      unaryOp(VectorOperators.SQRT)

    /** A new array holding the sine of each element.
      *
      * {{{
      * Array(0.0).sin // => [0.0]
      * }}}
      *
      * The elements are angles in radians.
      */
    @HotPath
    def sin: Array[Double] =
      val out = vec.clone()
      out.unaryOp(VectorOperators.SIN)
      out
    end sin

    /** Replaces each element with its sine, in place. [[sin]] returns a new array instead.
      *
      * {{{
      * val a = Array(0.0)
      * a.`sin!`
      * a // => [0.0]
      * }}}
      */
    @HotPath
    def `sin!`: Unit =
      unaryOp(VectorOperators.SIN)

    /** A new array holding the hyperbolic sine of each element.
      *
      * {{{
      * Array(0.0).sinh // => [0.0]
      * }}}
      */
    @HotPath
    def sinh: Array[Double] =
      val out = vec.clone()
      out.unaryOp(VectorOperators.SINH)
      out
    end sinh

    /** Replaces each element with its hyperbolic sine, in place. [[sinh]] returns a new array instead.
      *
      * {{{
      * val a = Array(0.0)
      * a.`sinh!`
      * a // => [0.0]
      * }}}
      */
    @HotPath
    def `sinh!`: Unit =
      unaryOp(VectorOperators.SINH)

    /** Replaces each element with its tangent, in place. [[tan]] returns a new array instead.
      *
      * {{{
      * val a = Array(0.0)
      * a.`tan!`
      * a // => [0.0]
      * }}}
      */
    @HotPath
    def `tan!`: Unit =
      unaryOp(VectorOperators.TAN)

    /** A new array holding the tangent of each element.
      *
      * {{{
      * Array(0.0).tan // => [0.0]
      * }}}
      *
      * The elements are angles in radians.
      */
    @HotPath
    def tan: Array[Double] =
      val out = vec.clone()
      out.unaryOp(VectorOperators.TAN)
      out
    end tan

    /** Replaces each element with its hyperbolic tangent, in place. [[tanh]] returns a new array instead.
      *
      * {{{
      * val a = Array(0.0, Double.PositiveInfinity)
      * a.`tanh!`
      * a // => [0.0, 1.0]
      * }}}
      */
    @HotPath
    def `tanh!`: Unit =
      unaryOp(VectorOperators.TANH)

    // Not accelerated by the JDK on ARM (as of 25), so slower than a scalar loop: see `NDArray[Double].tanh`.
    /** A new array holding the hyperbolic tangent of each element.
      *
      * {{{
      * Array(0.0, Double.PositiveInfinity).tanh // => [0.0, 1.0]
      * }}}
      */
    @HotPath
    def tanh: Array[Double] =
      val out = vec.clone()
      out.unaryOp(VectorOperators.TANH)
      out
    end tanh

    /** Raises each element to `power`, in place. [[**]] returns a new array instead.
      *
      * {{{
      * val a = Array(1.0, 2.0, 3.0)
      * a.`**!`(2.0)
      * a // => [1.0, 4.0, 9.0]
      * }}}
      *
      * Exponents 0 to 3 are far cheaper by multiplication than through `POW`.
      *
      * 0.5 is not `sqrt`: they differ at -∞ and at -0.0.
      */
    @HotPath
    def `**!`(power: Double): Unit =
      if power == 2.0 then squareInPlace
      else if power == 3.0 then cubeInPlace
      else if power == 0.0 then java.util.Arrays.fill(vec, 1.0) // NaN too, as in `Math.pow`
      else if power != 1.0 then powInPlace(power)
    end `**!`

    /** Replaces each element with its square. */
    private def squareInPlace: Unit =
      var i = 0
      val bound = spd.loopBound(vec.length)
      while i < bound do
        val v = DoubleVector.fromArray(spd, vec, i)
        v.mul(v).intoArray(vec, i)
        i += spdl
      end while
      while i < vec.length do
        vec(i) = vec(i) * vec(i)
        i += 1
      end while
    end squareInPlace

    /** Replaces each element with its cube. */
    private def cubeInPlace: Unit =
      var i = 0
      val bound = spd.loopBound(vec.length)
      while i < bound do
        val v = DoubleVector.fromArray(spd, vec, i)
        v.mul(v).mul(v).intoArray(vec, i)
        i += spdl
      end while
      while i < vec.length do
        vec(i) = vec(i) * vec(i) * vec(i)
        i += 1
      end while
    end cubeInPlace

    /** Raises each element to `power`, for the exponents that `**!` does not handle by multiplication. */
    private def powInPlace(power: Double): Unit =
      var i = 0
      val bp = DoubleVector.broadcast(spd, power)
      val bound = spd.loopBound(vec.length)
      while i < bound do
        DoubleVector
          .fromArray(spd, vec, i)
          .lanewise(VectorOperators.POW, bp)
          .intoArray(vec, i)
        i += spdl
      end while

      while i < vec.length do
        vec(i) = Math.pow(vec(i), power)
        i += 1
      end while
    end powInPlace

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
    @Thin
    def **(power: Double): Array[Double] =
      val out = vec.clone()
      out.`**!`(power)
      out
    end **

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
    @HotPath
    def increments: Array[Double] =
      val out = new Array[Double](vec.length)
      val bound = spd.loopBound(vec.length - 2)
      var i = 1
      while i < bound do
        DoubleVector
          .fromArray(spd, vec, i)
          .sub(DoubleVector.fromArray(spd, vec, i - 1))
          .intoArray(out, i)
        i += spdl
      end while

      while i < vec.length do
        out(i) = vec(i) - vec(i - 1)
        i = i + 1
      end while
      out(0) = vec(0)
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
      * Pearson's r, two-pass: centre on the means, then sum the deviation products.
      *
      * This replaced the one-pass `n·Σxy − Σx·Σy` form, which subtracts two nearly equal large numbers whenever the
      * mean is large relative to the spread: at an offset of 1e6 it was wrong in the third digit, and at 1e8 the
      * variance term cancelled below zero and the result was NaN. The second pass keeps the three sums in two
      * independent sets (six dependency chains), so it is also faster than the scalar one-pass loop.
      *
      * @throws vecxt.VectorDimensionMismatch
      *   if the arrays differ in length
      */
    def pearsonCorrelationCoefficient(thatVector: Array[Double]): Double =
      dimCheck(vec, thatVector)
      val μx = vec.mean
      val μy = thatVector.mean
      val sp = spd
      val l = spdl
      val n = vec.length
      val mx = DoubleVector.broadcast(sp, μx)
      val my = DoubleVector.broadcast(sp, μy)
      var xy0 = DoubleVector.zero(sp)
      var xx0 = DoubleVector.zero(sp)
      var yy0 = DoubleVector.zero(sp)
      var xy1 = DoubleVector.zero(sp)
      var xx1 = DoubleVector.zero(sp)
      var yy1 = DoubleVector.zero(sp)
      var i = 0
      val step = 2 * l
      val bound2 = n - (n % step)

      while i < bound2 do
        val dx0 = DoubleVector.fromArray(sp, vec, i).sub(mx)
        val dy0 = DoubleVector.fromArray(sp, thatVector, i).sub(my)
        val dx1 = DoubleVector.fromArray(sp, vec, i + l).sub(mx)
        val dy1 = DoubleVector.fromArray(sp, thatVector, i + l).sub(my)
        xy0 = dx0.fma(dy0, xy0)
        xx0 = dx0.fma(dx0, xx0)
        yy0 = dy0.fma(dy0, yy0)
        xy1 = dx1.fma(dy1, xy1)
        xx1 = dx1.fma(dx1, xx1)
        yy1 = dy1.fma(dy1, yy1)
        i += step
      end while

      var sxy = xy0.add(xy1).reduceLanes(VectorOperators.ADD)
      var sxx = xx0.add(xx1).reduceLanes(VectorOperators.ADD)
      var syy = yy0.add(yy1).reduceLanes(VectorOperators.ADD)
      while i < n do
        val dx = vec(i) - μx
        val dy = thatVector(i) - μy
        sxy = Math.fma(dx, dy, sxy)
        sxx = Math.fma(dx, dx, sxx)
        syy = Math.fma(dy, dy, syy)
        i += 1
      end while

      sxy / Math.sqrt(sxx * syy)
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
    @Thin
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
      val out = new Array[Double](n * m)

      var j = 0
      while j < m do
        var i = 0
        val tmp = DoubleVector.broadcast(spd, other(j))
        val bound = spd.loopBound(n)
        while i < bound do
          DoubleVector.fromArray(spd, vec, i).mul(tmp).intoArray(out, j * n + i)
          i = i + spdl
        end while

        while i < n do
          out(j * n + i) = vec(i) * other(j)
          i = i + 1
        end while
        j = j + 1
      end while
      Matrix(out, (n, m))
    end outer

    /** The population variance, which divides by `n`. NumPy has the same default; R and pandas divide by `n - 1`.
      *
      * {{{
      * val a = Array(2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0)
      * a.variance // => 4.0
      * }}}
      *
      * An empty array gives NaN. Use `variance(VarianceMode.Sample)` to divide by `n - 1`.
      */
    @Thin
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
      *
      * `@Thin` again, and the history is the point.
      *
      * This was annotated `@Thin`, C3 measured it at 37 bytes against a 35-byte `MaxInlineSize`, and the annotation
      * came off with a note that ~30 of those bytes were the cost of destructuring a named tuple: reading one field out
      * of `(mean: Double, variance: Double)` meant an unbox out of a `Tuple2`. The same note guessed that the
      * allocation was the more interesting half and left it to check D1.
      *
      * D1 answered both. `variance(mode)` allocated **zero** bytes/op — the pair is dead here, so escape analysis
      * scalarizes it — while a caller that actually reads the pair allocated 59.33 bytes/op. So the tuple was never
      * costing this method anything at runtime; it was costing it 37 bytes of bytecode, and costing every real caller
      * of `meanAndVariance` an object per call.
      *
      * [[vecxt.MeanAndVariance]] replaced the tuple for the second reason and fixes this one as a side effect: a field
      * read off a `final class` with primitive fields is an `invokevirtual`, not an unbox. `@AllocFree` records the
      * measured zero so a future restructuring that lets the result escape is caught rather than discovered.
      *
      * ==What the `@AllocFree` here is load-bearing on==
      *
      * The zero depends on C2 inlining `meanAndVarianceTwoPass` into this method, because that is where the
      * `MeanAndVariance` is constructed and escape analysis only runs after C2's own inlining. A `LogCompilation` run
      * puts that method at 1688 bytes of machine code — 68% of `InlineSmallCode` (2500), the budget above which C2
      * declines to inline an already-compiled callee. Nothing measures that number, and nothing will: check D2 would
      * have, and was deliberately not built (see `jitAudit/package.mill`).
      *
      * So if `meanAndVarianceTwoPass` grows past the limit, the pair starts escaping, and the symptom is D1 failing on
      * *this* method with a message about allocation rather than about inlining. That indirection is the accepted cost
      * of not building D2. If it happens, look at the callee's compiled size before looking at anything here.
      *
      * ==And then it happened==
      *
      * Giving `sumSIMD` and the squared-deviation pass four independent accumulators each (≈4x on a single thread, see
      * `benchmark/src/SumBenchmark.scala`) made both unrolled loops large enough that `meanAndVarianceTwoPass`, with
      * them inlined, no longer fit `InlineSmallCode`. D1 failed here at 32 bytes/op, as predicted above.
      *
      * Rather than shrink the kernels back to fit a budget nothing measures, this method no longer builds the pair: it
      * calls the two passes directly and returns a primitive. The `@AllocFree` now holds without depending on any
      * callee's compiled size.
      */
    @AllocFree
    def variance(mode: VarianceMode): Double =
      vec.sumSqDev(vec.mean) / VarianceMode.denominator(vec.length, mode)
    end variance

    /** The population standard deviation, which divides by `n`.
      *
      * {{{
      * val a = Array(2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0)
      * a.std // => 2.0
      * }}}
      */
    @Thin
    def std: Double = std(VarianceMode.Population)

    /** The standard deviation: the square root of [[variance]] in the same mode.
      *
      * {{{
      * Array(1.0, 2.0, 3.0).std(VarianceMode.Sample) // => 1.0
      * }}}
      */
    @Thin
    def std(mode: VarianceMode): Double =
      Math.sqrt(vec.variance(mode))

    /** The population standard deviation. The same as [[std]].
      *
      * {{{
      * val a = Array(2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0)
      * a.stdDev // => 2.0
      * }}}
      */
    @Thin
    def stdDev: Double = stdDev(VarianceMode.Population)

    /** The same as `std(mode)`.
      *
      * {{{
      * Array(1.0, 2.0, 3.0).stdDev(VarianceMode.Sample) // => 1.0
      * }}}
      */
    @Thin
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
    @Thin
    def meanAndVariance: MeanAndVariance =
      meanAndVariance(VarianceMode.Population)

    /** The mean and the variance, dividing by `n` for `Population` or by `n - 1` for `Sample`.
      *
      * {{{
      * Array(1.0, 2.0, 3.0).meanAndVariance(VarianceMode.Sample).variance // => 1.0
      * }}}
      */
    @Thin
    def meanAndVariance(mode: VarianceMode): MeanAndVariance =
      meanAndVarianceTwoPass(mode)
    end meanAndVariance

    /** Not used, and currently wrong: the count `j` starts at 1 before any element is seen, so each lane divides by one
      * too many. For 1, 2, 3, 4 it gives a mean of 1.67 on two lanes. Use [[meanAndVariance]].
      *
      * True SIMD-optimized Welford's algorithm for computing mean and variance.
      *
      * Each SIMD lane maintains independent Welford accumulators (n, mean, M2). Lanes process strided elements: lane 0
      * gets [0,4,8,...], lane 1 gets [1,5,9,...], etc. At the end, all lanes are merged using the parallel Welford
      * merge formula:
      *
      * δ = meanB - meanA n = nA + nB mean = meanA + δ * nB / n M2 = M2A + M2B + δ² * nA * nB / n
      *
      * This algorimth is crushed by the simple two pass SIMD version.
      *
      * 231] Benchmark (len) Mode Cnt Score Error Units 231] VarianceBenchmark.var_simd_twopass 1000 thrpt 3 1087302.435
      * ± 16013.286 ops/s 231] VarianceBenchmark.var_simd_twopass 100000 thrpt 3 9578.869 ± 334.606 ops/s 231]
      * VarianceBenchmark.var_simd_welford 1000 thrpt 3 436244.559 ± 6158.585 ops/s 231]
      * VarianceBenchmark.var_simd_welford 100000 thrpt 3 4187.715 ± 203.266 ops/s
      */
    private def meanAndVarianceWelfordSIMD(mode: VarianceMode): MeanAndVariance =
      if vec.length == 0 then MeanAndVariance(0.0, 0.0)
      else
        // Per-lane accumulators
        var laneMeans = DoubleVector.zero(spd)
        var delta = DoubleVector.zero(spd)
        var delta2 = DoubleVector.zero(spd)
        var laneM2 = DoubleVector.zero(spd)

        var i = 0
        var j: Double = 1
        // ALl lanes will have processed J elements at the end of this loop
        val bound = spd.loopBound(vec.length)
        while i < bound do
          j = j + 1
          val values = DoubleVector.fromArray(spd, vec, i)
          delta = values.sub(laneMeans) // Use current mean
          laneMeans = laneMeans.add(delta.div(DoubleVector.broadcast(spd, j)))
          delta2 = values.sub(laneMeans) // Use updated mean
          laneM2 = laneM2.add(delta.mul(delta2))
          i += spdl
        end while

        // val laneSumA = laneSum.toArray()
        val laneMean = laneMeans.toArray()
        val laneM2A = laneM2.toArray()
        // Merge all lanes
        var globalN = j
        var globalMean = laneMean(0)
        var globalM2 = laneM2A(0)

        var lane = 1
        while lane < spdl do
          val delta = laneMean(lane) - globalMean
          val newN = globalN + j
          globalMean = globalMean + delta * j / newN
          globalM2 = globalM2 + laneM2A(lane) + delta * delta * globalN * j / newN
          globalN = newN

          lane += 1
        end while

        // Process tail elements
        while i < vec.length do
          val n = globalN + 1
          val delta = vec(i) - globalMean
          globalMean += delta / n
          val delta2 = vec(i) - globalMean
          globalM2 += delta * delta2
          globalN = n
          i += 1
        end while

        val denom = mode match
          case VarianceMode.Population => vec.length.toDouble
          case VarianceMode.Sample     => (vec.length - 1).toDouble

        MeanAndVariance(globalMean, globalM2 / denom)
      end if
    end meanAndVarianceWelfordSIMD

    /** The same as `meanAndVariance(mode)`, which calls this.
      *
      * {{{
      * Array(1.0, 3.0).meanAndVarianceTwoPass(VarianceMode.Population).mean // => 2.0
      * }}}
      *
      * Two-pass variance: the first pass computes the mean, the second the sum of squared deviations ([[sumSqDev]]).
      * This is the default behind [[meanAndVariance]]. `variance(mode)` calls the two passes itself rather than going
      * through here; see the note there.
      */
    def meanAndVarianceTwoPass(mode: VarianceMode): MeanAndVariance =
      val μ = vec.mean
      MeanAndVariance(μ, vec.sumSqDev(μ) / VarianceMode.denominator(vec.length, mode))
    end meanAndVarianceTwoPass

    /** Sum of squared deviations from `μ`, the second pass of [[meanAndVarianceTwoPass]].
      *
      * Four independent FMA accumulators: with one, every FMA waits on the previous result, so the loop runs at FMA
      * latency (~4 cycles) rather than issue rate; four chains measured ~4x faster on a single thread (see
      * `benchmark/src/VarianceBenchmark.scala`). The changed association order moves results by summation-order noise
      * only.
      *
      * No single-vector loop between the unrolled body and the scalar tail, unlike `sumSIMD`: the tail takes up to
      * `4 * spdl - 1` elements instead. With that loop, `variance(mode)` (which inlines this and `sumSIMD` into one
      * compilation) left one `DoubleVector` per call unscalarized in jitAudit's D1, but only after D1's earlier kernels
      * had run. Standalone it measured zero either way. Without the loop it measures zero in both.
      */
    @HotPath
    @AllocFree
    private[vecxt] def sumSqDev(μ: Double): Double =
      // Module fields read once into locals: each `spd` / `spdl` use is otherwise a getter call, and those bytes
      // alone put this kernel over FreqInlineSize.
      val sp = spd
      val l = spdl
      val n = vec.length
      val μVec = DoubleVector.broadcast(sp, μ)
      var a0 = DoubleVector.zero(sp)
      var a1 = DoubleVector.zero(sp)
      var a2 = DoubleVector.zero(sp)
      var a3 = DoubleVector.zero(sp)

      var i = 0
      val step = 4 * l
      val bound4 = n - (n % step)
      while i < bound4 do
        val d0 = DoubleVector.fromArray(sp, vec, i).sub(μVec)
        val d1 = DoubleVector.fromArray(sp, vec, i + l).sub(μVec)
        val d2 = DoubleVector.fromArray(sp, vec, i + 2 * l).sub(μVec)
        val d3 = DoubleVector.fromArray(sp, vec, i + 3 * l).sub(μVec)
        a0 = d0.fma(d0, a0)
        a1 = d1.fma(d1, a1)
        a2 = d2.fma(d2, a2)
        a3 = d3.fma(d3, a3)
        i += step
      end while

      var t = a0.add(a1).add(a2.add(a3)).reduceLanes(VectorOperators.ADD)
      while i < n do
        val d = vec(i) - μ
        t = Math.fma(d, d, t)
        i += 1
      end while
      t
    end sumSqDev

    /** The arithmetic mean. NaN for an empty array.
      *
      * {{{
      * Array(1.0, 2.0, 6.0).mean // => 3.0
      * }}}
      */
    @Thin
    def mean: Double = vec.sumSIMD / vec.length

    /** The sum of the elements. Zero for an empty array.
      *
      * {{{
      * Array(1.0, 2.0, 3.5).sum // => 6.5
      * }}}
      *
      * The elements are not added in strictly left to right order, so the last digit can differ from that of a simple
      * loop, and between platforms.
      */
    @Thin
    def sum: Double = sumSIMD

    /** The same as [[sum]], which calls this.
      *
      * {{{
      * Array(1.0, 2.0, 3.5).sumSIMD // => 6.5
      * }}}
      *
      * Four independent accumulators: with one, every add waits on the previous result and the loop runs at FP-add
      * latency rather than issue rate. Four chains measured ~4x faster than one (see
      * `benchmark/src/SumBenchmark.scala`, single thread). Eight were faster still on 2-lane NEON while in cache, but
      * put the kernel over C2's `FreqInlineSize` (checked by `bytecodeAudit`). The changed association order moves
      * results by summation-order noise only.
      */
    @HotPath
    @AllocFree
    def sumSIMD: Double =
      val n = vec.length
      val step = 4 * spdl
      val bound4 = n - (n % step)
      var a0 = DoubleVector.zero(spd)
      var a1 = DoubleVector.zero(spd)
      var a2 = DoubleVector.zero(spd)
      var a3 = DoubleVector.zero(spd)
      var i: Int = 0

      while i < bound4 do
        a0 = a0.add(DoubleVector.fromArray(spd, vec, i))
        a1 = a1.add(DoubleVector.fromArray(spd, vec, i + spdl))
        a2 = a2.add(DoubleVector.fromArray(spd, vec, i + 2 * spdl))
        a3 = a3.add(DoubleVector.fromArray(spd, vec, i + 3 * spdl))
        i += step
      end while

      val bound = spd.loopBound(n)
      while i < bound do
        a0 = a0.add(DoubleVector.fromArray(spd, vec, i))
        i += spdl
      end while

      var temp = a0.add(a1).add(a2.add(a3)).reduceLanes(VectorOperators.ADD)
      while i < n do
        temp += vec(i)
        i += 1
      end while
      temp
    end sumSIMD

    /** The sum of `len` elements, starting at index `from`.
      *
      * {{{
      * Array(1.0, 3.0, 5.0, 7.0).sumSIMD(1, 2) // => 8.0
      * }}}
      *
      * A segment that runs past the end of the array throws an `IndexOutOfBoundsException`.
      *
      * This overload exists only on the JVM: elsewhere a call does not compile.
      *
      * Segment overload of [[sumSIMD]]: sums `len` elements starting at `from`. Whole-array `sumSIMD` above is now a
      * thin forwarder in spirit — kept separate (rather than rewritten to call this) since it is
      * `@HotPath`/`@AllocFree` audited and must stay a self-contained kernel; this overload follows the identical
      * vector-body/scalar-tail shape so both stay in lockstep.
      *
      * @param len
      *   the number of elements, not the end index
      */
    @HotPath
    @AllocFree
    def sumSIMD(from: Int, len: Int): Double =
      val end = from + len
      val step = 4 * spdl
      val bound4 = from + (len - (len % step))
      var a0 = DoubleVector.zero(spd)
      var a1 = DoubleVector.zero(spd)
      var a2 = DoubleVector.zero(spd)
      var a3 = DoubleVector.zero(spd)
      var i: Int = from

      while i < bound4 do
        a0 = a0.add(DoubleVector.fromArray(spd, vec, i))
        a1 = a1.add(DoubleVector.fromArray(spd, vec, i + spdl))
        a2 = a2.add(DoubleVector.fromArray(spd, vec, i + 2 * spdl))
        a3 = a3.add(DoubleVector.fromArray(spd, vec, i + 3 * spdl))
        i += step
      end while

      val bound = from + spd.loopBound(len)
      while i < bound do
        a0 = a0.add(DoubleVector.fromArray(spd, vec, i))
        i += spdl
      end while

      var temp = a0.add(a1).add(a2.add(a3)).reduceLanes(VectorOperators.ADD)
      while i < end do
        temp += vec(i)
        i += 1
      end while
      temp
    end sumSIMD

    /** The product of the elements. One for an empty array.
      *
      * {{{
      * Array(2.0, 3.0, 4.0).product // => 24.0
      * }}}
      *
      * Long products overflow to infinity or underflow to zero easily: `a.log.sum` is the safer form for positive
      * elements.
      */
    @Thin
    def product: Double = productSIMD

    /** The same as [[product]], which calls this.
      *
      * {{{
      * Array(2.0, 3.0, 4.0).productSIMD // => 24.0
      * }}}
      *
      * Four independent accumulators, for the same latency reason as [[sumSIMD]]. The lanes already form independent
      * partial products, so splitting them further changes where an intermediate can overflow or underflow only in the
      * same way the SIMD lanes already do; it cannot change a finite, in-range result beyond rounding.
      */
    @HotPath
    @AllocFree
    def productSIMD: Double =
      val sp = spd
      val l = spdl
      val n = vec.length
      val step = 4 * l
      val bound4 = n - (n % step)
      var a0 = DoubleVector.broadcast(sp, 1.0)
      var a1 = DoubleVector.broadcast(sp, 1.0)
      var a2 = DoubleVector.broadcast(sp, 1.0)
      var a3 = DoubleVector.broadcast(sp, 1.0)
      var i: Int = 0

      while i < bound4 do
        a0 = a0.mul(DoubleVector.fromArray(sp, vec, i))
        a1 = a1.mul(DoubleVector.fromArray(sp, vec, i + l))
        a2 = a2.mul(DoubleVector.fromArray(sp, vec, i + 2 * l))
        a3 = a3.mul(DoubleVector.fromArray(sp, vec, i + 3 * l))
        i += step
      end while

      val bound = sp.loopBound(n)
      while i < bound do
        a0 = a0.mul(DoubleVector.fromArray(sp, vec, i))
        i += l
      end while

      var temp = a0.mul(a1).mul(a2.mul(a3)).reduceLanes(VectorOperators.MUL)
      while i < n do
        temp *= vec(i)
        i += 1
      end while
      temp
    end productSIMD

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
      val leftProducts = new Array[Double](n)
      val rightProducts = new Array[Double](n)

      leftProducts(0) = 1.0
      rightProducts(n - 1) = 1.0

      var i = 1
      var j = n - 2
      while i < n do
        leftProducts(i) = leftProducts(i - 1) * vec(i - 1)
        rightProducts(j) = rightProducts(j + 1) * vec(j + 1)
        i += 1
        j -= 1
      end while

      i = 0
      val bound = spd.loopBound(vec.length)
      while i < bound do
        DoubleVector
          .fromArray(spd, leftProducts, i)
          .mul(DoubleVector.fromArray(spd, rightProducts, i))
          .intoArray(leftProducts, i)
        i += spdl
      end while

      while i < vec.length do
        leftProducts(i) = leftProducts(i) * rightProducts(i)
        i = i + 1
      end while

      leftProducts
    end productExceptSelf

    /** MAX / MIN over four independent vector accumulators, for the same latency reason as [[sumSIMD]]. Java's MAX /
      * MIN must order NaN and -0.0, so each step is several instructions on the dependency chain. Neither rounds, so
      * the result is identical to a single accumulator's.
      */
    private inline def reduceOp(inline op: VectorOperators.Binary, inline initial: Double): Double =
      val sp = spd
      val l = spdl
      val n = vec.length
      val step = 4 * l
      val bound4 = n - (n % step)
      var a0 = DoubleVector.broadcast(sp, initial)
      var a1 = DoubleVector.broadcast(sp, initial)
      var a2 = DoubleVector.broadcast(sp, initial)
      var a3 = DoubleVector.broadcast(sp, initial)
      var i = 0

      while i < bound4 do
        a0 = a0.lanewise(op, DoubleVector.fromArray(sp, vec, i))
        a1 = a1.lanewise(op, DoubleVector.fromArray(sp, vec, i + l))
        a2 = a2.lanewise(op, DoubleVector.fromArray(sp, vec, i + 2 * l))
        a3 = a3.lanewise(op, DoubleVector.fromArray(sp, vec, i + 3 * l))
        i += step
      end while

      // No single-vector loop here (unlike `sumSIMD`): a second loop writing `a0` gives C2 a phi it fails to
      // scalarise in the OSR-compiled steady state, so every iteration boxed a DoubleVector (double max at 64k ran at a
      // sixth of its non-OSR speed, with ~20x the young GCs). The scalar tail covers at most `4 * l - 1` elements.
      var result =
        a0.lanewise(op, a1).lanewise(op, a2.lanewise(op, a3)).reduceLanes(op.asInstanceOf[VectorOperators.Associative])

      while i < n do
        result = inline op match
          case VectorOperators.MAX => Math.max(result, vec(i))
          case VectorOperators.MIN => Math.min(result, vec(i))
          case _                   => scala.compiletime.error("reduceOp supports MAX and MIN only")
        i += 1
      end while

      result
    end reduceOp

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
    @Thin
    def max: Double = maxSIMD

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
    @Thin
    def min: Double = minSIMD

    // Not `inline`: the compile-time constant is the operator, which `reduceOp` takes inline; these two need not copy
    // the whole loop into every caller.
    /** The same as [[max]], which calls this.
      *
      * {{{
      * Array(1.0, 3.0, 2.0).maxSIMD // => 3.0
      * }}}
      */
    def maxSIMD: Double =
      reduceOp(VectorOperators.MAX, Double.NegativeInfinity)

    /** The same as [[min]], which calls this.
      *
      * {{{
      * Array(1.0, 3.0, 2.0).minSIMD // => 1.0
      * }}}
      */
    def minSIMD: Double =
      reduceOp(VectorOperators.MIN, Double.PositiveInfinity)

    /** Replaces the elements for which `op` holds against `initial` with `initial`, in place. `op` is `LT` for a lower
      * bound or `GT` for an upper one.
      *
      * Precondition: `initial` is not NaN. The vector loop would ignore it, but the scalar tail would write it.
      */
    private inline def `clampOp!`(inline op: VectorOperators.Comparison, inline initial: Double): Unit =
      var i = 0
      val vecAcc = DoubleVector.broadcast(spd, initial)
      val n = vec.length
      val bound = spd.loopBound(n)

      while i < bound do
        val values = DoubleVector.fromArray(spd, vec, i)
        val mask = values.compare(op, initial)
        values.blend(vecAcc, mask).intoArray(vec, i)
        i += spdl
      end while

      while i < n do
        vec(i) = inline op match
          case VectorOperators.LT => Math.max(initial, vec(i))
          case VectorOperators.GT => Math.min(initial, vec(i))
          case _                  => scala.compiletime.error("clampOp! supports LT and GT only")
        i += 1
      end while

    end `clampOp!`

    /** Limits each element to a maximum, into a new array: a larger element is replaced by the bound.
      *
      * {{{
      * Array(1.0, 8.0, 3.0).clampMax(5.0) // => [1.0, 5.0, 3.0]
      * }}}
      *
      * A NaN element stays NaN. The bound must not be NaN. That is not checked, and currently the result then depends
      * on an element's position.
      */
    @Thin
    def clampMax(ceil: Double): Array[Double] =
      val out = vec.clone
      out.`maxClamp!`(ceil)
      out
    end clampMax

    /** The same as [[clampMax]].
      *
      * {{{
      * Array(1.0, 8.0, 3.0).maxClamp(5.0) // => [1.0, 5.0, 3.0]
      * }}}
      */
    @Thin
    def maxClamp(ceil: Double): Array[Double] =
      val out = vec.clone
      out.`maxClamp!`(ceil)
      out
    end maxClamp

    /** Limits each element to a maximum, in place. JS and Native have this as `clampMax!` instead.
      *
      * {{{
      * val a = Array(1.0, 8.0, 3.0)
      * a.`maxClamp!`(5.0)
      * a // => [1.0, 5.0, 3.0]
      * }}}
      *
      * The one place `clampOp!` expands for `GT`. The operator is written literally here, so the `inline op match`
      * still reduces and the Vector API still sees a constant; `clampMax` and `maxClamp` call this rather than each
      * carrying their own copy of the loop.
      */
    @HotPath
    def `maxClamp!`(ceil: Double): Unit =
      vec.`clampOp!`(VectorOperators.GT, ceil)

    /** Limits each element to a minimum, into a new array: a smaller element is replaced by the bound.
      *
      * {{{
      * Array(1.0, 8.0, 3.0).clampMin(2.0) // => [2.0, 8.0, 3.0]
      * }}}
      *
      * A NaN element stays NaN. The bound must not be NaN. That is not checked, and currently the result then depends
      * on an element's position.
      */
    @Thin
    def clampMin(floor: Double): Array[Double] =
      val out = vec.clone
      out.`minClamp!`(floor)
      out
    end clampMin

    /** The same as [[clampMin]].
      *
      * {{{
      * Array(1.0, 8.0, 3.0).minClamp(2.0) // => [2.0, 8.0, 3.0]
      * }}}
      */
    @Thin
    def minClamp(floor: Double): Array[Double] =
      val out = vec.clone
      out.`minClamp!`(floor)
      out
    end minClamp

    /** Limits each element to a minimum, in place. JS and Native have this as `clampMin!` instead.
      *
      * {{{
      * val a = Array(1.0, 8.0, 3.0)
      * a.`minClamp!`(2.0)
      * a // => [2.0, 8.0, 3.0]
      * }}}
      *
      * The one place `clampOp!` expands for `LT`; see `maxClamp!`.
      */
    @HotPath
    def `minClamp!`(floor: Double): Unit =
      vec.`clampOp!`(VectorOperators.LT, floor)

    /** Limits each element to a range, in place. The lower bound comes first. See [[clamp]] for what is not checked.
      *
      * {{{
      * val a = Array(1.0, 8.0, 3.0)
      * a.`clamp!`(2.0, 4.0)
      * a // => [2.0, 4.0, 3.0]
      * }}}
      */
    @HotPath
    @AllocFree
    def `clamp!`(floor: Double, ceil: Double): Unit =
      var i = 0
      var vecCeil = DoubleVector.broadcast(spd, ceil)
      var vecFloor = DoubleVector.broadcast(spd, floor)
      val bound = spd.loopBound(vec.length)

      while i < bound do
        val values = DoubleVector.fromArray(spd, vec, i)
        val maskGt = values.compare(VectorOperators.GT, vecCeil)
        val maskLt = values.compare(VectorOperators.LT, vecFloor)
        // Blend in registers and store once. Masked stores have no NEON instruction: on aarch64 C2 fell back to the
        // Java implementation, allocating every iteration (~86 KB/op on the D1 audit's array).
        values.blend(vecCeil, maskGt).blend(vecFloor, maskLt).intoArray(vec, i)
        i += spdl
      end while

      while i < vec.length do
        vec(i) = if vec(i) > ceil then ceil else if vec(i) < floor then floor else vec(i)
        i += 1
      end while

    end `clamp!`

    /** Limits each element to a range, into a new array. The lower bound comes first.
      *
      * {{{
      * Array(1.0, 8.0, 3.0).clamp(2.0, 4.0) // => [2.0, 4.0, 3.0]
      * }}}
      *
      * A NaN element stays NaN. Neither bound may be NaN, and the lower one must not exceed the upper. That is not
      * checked, and currently the result then depends on an element's position.
      */
    @Thin
    def clamp(floor: Double, ceil: Double): Array[Double] =
      val out = vec.clone
      out.`clamp!`(floor, ceil)
      out
    end clamp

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
      var sumExpVec = DoubleVector.zero(spd)
      var i = 0
      val bound = spd.loopBound(vec.length)

      while i < bound do
        val vecSegment = DoubleVector.fromArray(spd, vec, i)
        val expSegment = vecSegment.sub(maxVal).lanewise(VectorOperators.EXP)
        sumExpVec = sumExpVec.add(expSegment)
        i += spdl
      end while

      var sumExp = sumExpVec.reduceLanes(VectorOperators.ADD)

      while i < vec.length do
        sumExp += Math.exp(vec(i) - maxVal)
        i += 1
      end while

      maxVal + Math.log(sumExp)
    end logSumExp

    /** Replaces each element with the sum of the elements up to and including it, in place.
      *
      * {{{
      * val a = Array(1.0, 2.0, 3.0)
      * a.`cumsum!`
      * a // => [1.0, 3.0, 6.0]
      * }}}
      *
      * The one kernel in this file whose `@AllocFree` does not depend on intrinsification.
      *
      * A prefix sum carries a dependency — `vec(i)` needs the value just written to `vec(i - 1)` — so it cannot be
      * vectorised and there is no Vector API here at all. Nothing to intrinsify, therefore nothing whose failure to
      * intrinsify could leave a `DoubleVector` on the heap. Every other `@AllocFree` in this file is contingent on C2
      * applying `VectorSupport` intrinsics; this one is true because the body allocates nothing, full stop.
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

    /** The running total: element `i` is the sum of the elements up to and including `i`. [[increments]] undoes it.
      *
      * {{{
      * Array(1.0, 2.0, 3.0).cumsum // => [1.0, 3.0, 6.0]
      * }}}
      */
    @Thin
    def cumsum: Array[Double] =
      val out = vec.clone()
      out.`cumsum!`
      out
    end cumsum

    /** The dot product: the sum of the products of matching elements.
      *
      * {{{
      * Array(1.0, 2.0, 3.0).dot(Array(4.0, 5.0, 6.0)) // => 32.0
      * Array(1.0, 2.0).dot(Array(1.0)) // throws VectorDimensionMismatch
      * }}}
      *
      * `@Thin`, not `@HotPath`, and the distinction is the annotation's own wording.
      *
      * `@HotPath` describes "code that runs once per element". The per-element loop here is inside netlib's `ddot`, not
      * in this method — what this method does is name the operation and dispatch to it, which is exactly `@Thin`'s
      * definition. C3's no-backward-branch assertion is satisfied for the same reason, and would fail if someone ever
      * open-coded the loop back into it, which is the right outcome.
      *
      * Not `@AllocFree`. `blas` is `JavaBLAS.getInstance`, so this is a call into a third-party pure-Java
      * implementation. Whether it allocates is not visible from here and has never been measured, and the annotation
      * exists to record measurements rather than expectations — the two that turned out to be false (`**!`, and
      * `intarrays.dot`) were both applied by inspection. Same for `norm` and the array-argument `-=` below.
      *
      * @throws vecxt.VectorDimensionMismatch
      *   if the arrays differ in length
      */
    @Thin
    def dot(v1: Array[Double]): Double =
      dimCheck(vec, v1)
      blas.ddot(vec.length, vec, 1, v1, 1)
    end dot

    /** The Euclidean norm: the square root of the sum of the squares. Zero for an empty array.
      *
      * {{{
      * Array(3.0, 4.0).norm // => 5.0
      * }}}
      *
      * Caveat: the elements are squared on the way, so a norm above about 1e154 overflows to infinity, and one below
      * about 1e-162 becomes zero. Native does not have this limit.
      *
      * {{{
      * Array(1e200, 1e200).norm // => Infinity
      * }}}
      */
    @Thin
    def norm: Double = blas.dnrm2(vec.length, vec, 1)

    /** The Euclidean norm of `len` elements, starting at index `from`.
      *
      * {{{
      * Array(1.0, 3.0, 4.0, 9.0).norm(1, 2) // => 5.0
      * Array(1.0, 3.0).norm(1, 2) // throws IndexOutOfBoundsException
      * }}}
      *
      * This overload exists only on the JVM: elsewhere a call does not compile.
      *
      * Segment overload of [[norm]]: computes the Euclidean norm of `len` elements starting at `from`, without
      * materialising the segment into its own array. Unlocks SIMD (via BLAS) for a strided view whose unit-stride axis
      * exposes contiguous column/row segments — see `Layout.contiguousSegments`.
      *
      * @param len
      *   the number of elements, not the end index
      */
    @Thin
    def norm(from: Int, len: Int): Double = blas.dnrm2(len, vec, from, 1)

    /** Subtracts an array, element by element, into a new array.
      *
      * {{{
      * Array(5.0, 8.0) - Array(1.0, 2.0) // => [4.0, 6.0]
      * Array(5.0, 8.0) - Array(1.0) // throws VectorDimensionMismatch
      * }}}
      *
      * @throws vecxt.VectorDimensionMismatch
      *   if the arrays differ in length
      */
    @Thin
    def -(vec2: Array[Double]): Array[Double] =
      dimCheck(vec, vec2)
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
      * Note the asymmetry with the scalar overload below, which is `@HotPath @AllocFree`: that one is a hand-written
      * Vector API loop, this one delegates the whole operation to `daxpy`. Same name, different implementations, so
      * different annotations. Not an inconsistency to tidy up.
      *
      * @throws vecxt.VectorDimensionMismatch
      *   if the arrays differ in length
      */
    @Thin
    def -=(vec2: Array[Double]): Unit =
      dimCheck(vec, vec2)
      blas.daxpy(vec.length, -1.0, vec2, 1, vec, 1)
    end -=

    /** Adds two arrays, element by element, into a new array. The same as `+`.
      *
      * {{{
      * Array(5.0, 8.0).add(Array(1.0, 2.0)) // => [6.0, 10.0]
      * }}}
      *
      * @throws vecxt.VectorDimensionMismatch
      *   if the arrays differ in length
      */
    @Thin
    def add(d: Array[Double]): Array[Double] = vec + d

    /** Adds a scalar to each element, into a new array.
      *
      * {{{
      * Array(5.0, 8.0) + 2.0 // => [7.0, 10.0]
      * }}}
      */
    def +(d: Double): Array[Double] =
      val out = new Array[Double](vec.length)
      val inc = DoubleVector.broadcast(spd, d)
      var i = 0
      val bound = spd.loopBound(vec.length)
      while i < bound do
        DoubleVector
          .fromArray(spd, vec, i)
          .add(inc)
          .intoArray(out, i)
        i += spdl
      end while

      while i < vec.length do
        out(i) = vec(i) + d
        i = i + 1
      end while
      out
    end +

    /** Adds `d` to `len` elements starting at index `from`, and writes the results into `dest` starting at `destFrom`.
      *
      * {{{
      * val dest = new Array[Double](3)
      * Array(5.0, 8.0, 9.0).+(1.0, 1, 2, dest, 1)
      * dest // => [0.0, 9.0, 10.0]
      * }}}
      *
      * `dest` may be this same array if `destFrom` equals `from`. Do not let the two ranges overlap in any other way:
      * elements could be overwritten before they are read. This overload exists only on the JVM: elsewhere a call does
      * not compile.
      *
      * Segment overload of [[+]]: reads `len` elements starting at `from`, adds `d`, and writes the result into `dest`
      * starting at `destFrom`. Lets a caller (e.g. a strided `Matrix` view whose unit-stride axis exposes contiguous
      * column/row segments) route each segment through this SIMD kernel directly into its final position in a freshly
      * allocated destination array, without a separate segment-materialising copy.
      */
    @HotPath
    @AllocFree
    def +(d: Double, from: Int, len: Int, dest: Array[Double], destFrom: Int): Unit =
      val shift = destFrom - from
      val inc = DoubleVector.broadcast(spd, d)
      var i = from
      val end = from + len
      val bound = from + spd.loopBound(len)
      while i < bound do
        DoubleVector
          .fromArray(spd, vec, i)
          .add(inc)
          .intoArray(dest, i + shift)
        i += spdl
      end while

      while i < end do
        dest(i + shift) = vec(i) + d
        i = i + 1
      end while
    end +

    /** Adds a scalar to each element, in place.
      *
      * {{{
      * val a = Array(5.0, 8.0)
      * a += 2.0
      * a // => [7.0, 10.0]
      * }}}
      */
    @HotPath
    @AllocFree
    def +=(d: Double): Unit =
      val inc = DoubleVector.broadcast(spd, d)
      var i = 0
      val bound = spd.loopBound(vec.length)
      while i < bound do
        DoubleVector
          .fromArray(spd, vec, i)
          .add(inc)
          .intoArray(vec, i)
        i += spdl
      end while

      while i < vec.length do
        vec(i) = vec(i) + d
        i = i + 1
      end while
    end +=

    /** Subtracts a scalar from each element, into a new array.
      *
      * {{{
      * Array(5.0, 8.0) - 2.0 // => [3.0, 6.0]
      * }}}
      */
    def -(d: Double): Array[Double] =
      val out = new Array[Double](vec.length)
      val inc = DoubleVector.broadcast(spd, d)
      var i = 0
      val bound = spd.loopBound(vec.length)
      while i < bound do
        DoubleVector
          .fromArray(spd, vec, i)
          .sub(inc)
          .intoArray(out, i)
        i += spdl
      end while

      while i < vec.length do
        out(i) = vec(i) - d
        i = i + 1
      end while
      out
    end -

    /** Subtracts `d` from `len` elements starting at index `from`, and writes the results into `dest` starting at
      * `destFrom`.
      *
      * {{{
      * val dest = new Array[Double](3)
      * Array(5.0, 8.0, 9.0).-(1.0, 1, 2, dest, 1)
      * dest // => [0.0, 7.0, 8.0]
      * }}}
      *
      * `dest` may be this same array if `destFrom` equals `from`. Do not let the two ranges overlap in any other way:
      * elements could be overwritten before they are read. This overload exists only on the JVM: elsewhere a call does
      * not compile.
      */
    @HotPath
    @AllocFree
    def -(d: Double, from: Int, len: Int, dest: Array[Double], destFrom: Int): Unit =
      val shift = destFrom - from
      val inc = DoubleVector.broadcast(spd, d)
      var i = from
      val end = from + len
      val bound = from + spd.loopBound(len)
      while i < bound do
        DoubleVector
          .fromArray(spd, vec, i)
          .sub(inc)
          .intoArray(dest, i + shift)
        i += spdl
      end while

      while i < end do
        dest(i + shift) = vec(i) - d
        i = i + 1
      end while
    end -

    /** Replaces each element `x` with `x * multiply + add`, in place. See [[fma]] for rounding.
      *
      * {{{
      * val a = Array(1.0, 2.0)
      * a.`fma!`(10.0, 0.5)
      * a // => [10.5, 20.5]
      * }}}
      */
    @HotPath
    @AllocFree
    def `fma!`(multiply: Double, add: Double): Unit =
      var i = 0
      val bound = spd.loopBound(vec.length)
      while i < bound do
        DoubleVector
          .fromArray(spd, vec, i)
          .fma(multiply, add)
          .intoArray(vec, i)
        i += spdl
      end while

      while i < vec.length do
        vec(i) = Math.fma(vec(i), multiply, add)
        i = i + 1
      end while
    end `fma!`

    /** `x * multiply + add` for each element `x`, into a new array.
      *
      * {{{
      * Array(1.0, 2.0).fma(10.0, 0.5) // => [10.5, 20.5]
      * }}}
      *
      * Each result is rounded once (a fused multiply-add). JS and Native round the product as well, so the last digit
      * can differ there.
      */
    @Thin
    def fma(multiply: Double, add: Double): Array[Double] =
      val out = vec.clone()
      out `fma!` (multiply, add)
      out
    end fma

    /** Subtracts a scalar from each element, in place.
      *
      * {{{
      * val a = Array(5.0, 8.0)
      * a -= 2.0
      * a // => [3.0, 6.0]
      * }}}
      */
    @HotPath
    @AllocFree
    def -=(d: Double): Unit =
      val inc = DoubleVector.broadcast(spd, d)
      var i = 0
      val bound = spd.loopBound(vec.length)
      while i < bound do
        DoubleVector
          .fromArray(spd, vec, i)
          .sub(inc)
          .intoArray(vec, i)
        i += spdl
      end while

      while i < vec.length do
        vec(i) = vec(i) - d
        i = i + 1
      end while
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
      * @throws vecxt.VectorDimensionMismatch
      *   if the arrays differ in length
      */
    @Thin
    def +(vec2: Array[Double]): Array[Double] =
      dimCheck(vec, vec2)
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
      * A BLAS forwarder, like the array-argument `-=`; see [[dot]] for why `@Thin` and not `@AllocFree`.
      *
      * @throws vecxt.VectorDimensionMismatch
      *   if the arrays differ in length
      */
    @Thin
    def +=(vec2: Array[Double]): Unit =
      dimCheck(vec, vec2)
      blas.daxpy(vec.length, 1.0, vec2, 1, vec, 1)
    end +=

    /** Adds a scalar to each element, into a new array. The same as `+`.
      *
      * {{{
      * Array(5.0, 8.0) +:+ 2.0 // => [7.0, 10.0]
      * }}}
      */
    @Thin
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
      *
      * An alias of the scalar `+=`. This used to be its own scalar loop; IEEE addition is the same operation in a SIMD
      * lane as in a scalar register, so forwarding changes no result and gains the vectorised kernel.
      */
    @Thin
    def +:+=(d: Double): Unit = vec += d

    /** Multiplies each element by a scalar, in place. The same as `*=`.
      *
      * {{{
      * val a = Array(5.0, 8.0)
      * a.multInPlace(2.0)
      * a // => [10.0, 16.0]
      * }}}
      */
    @Thin
    def multInPlace(d: Double): Unit = vec *= d

    /** Multiplies `len` elements by `d`, starting at index `from`, in place.
      *
      * {{{
      * val a = Array(5.0, 8.0, 9.0)
      * a.multInPlace(2.0, 1, 2)
      * a // => [5.0, 16.0, 18.0]
      * }}}
      *
      * This overload exists only on the JVM: elsewhere a call does not compile.
      */
    @Thin
    def multInPlace(d: Double, from: Int, len: Int): Unit = vec.*=(d, from, len)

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
      val out = new Array[Double](vec.length)
      var i = 0
      val bound = spd.loopBound(vec.length)
      while i < bound do
        DoubleVector
          .fromArray(spd, vec, i)
          .mul(DoubleVector.fromArray(spd, d, i))
          .intoArray(out, i)
        i += spdl
      end while

      while i < vec.length do
        out(i) = vec(i) * d(i)
        i = i + 1
      end while
      out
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
    @Thin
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
    @Thin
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
    @HotPath
    @AllocFree
    def *=(d: Array[Double]): Unit =
      dimCheck(vec, d)
      var i = 0
      val bound = spd.loopBound(vec.length)
      while i < bound do
        DoubleVector
          .fromArray(spd, vec, i)
          .mul(DoubleVector.fromArray(spd, d, i))
          .intoArray(vec, i)
        i += spdl
      end while

      while i < vec.length do
        vec(i) = vec(i) * d(i)
        i = i + 1
      end while
    end *=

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
      val out = new Array[Double](vec.length)
      var i = 0
      val bound = spd.loopBound(vec.length)
      while i < bound do
        DoubleVector
          .fromArray(spd, vec, i)
          .div(DoubleVector.fromArray(spd, d, i))
          .intoArray(out, i)
        i += spdl
      end while

      while i < vec.length do
        out(i) = vec(i) / d(i)
        i = i + 1
      end while
      out
    end /

    /** Divides each element by a scalar, in place.
      *
      * {{{
      * val a = Array(5.0, 8.0)
      * a /= 2.0
      * a // => [2.5, 4.0]
      * }}}
      *
      * It returns this same array, not a copy. On Native it returns nothing, and the other in-place operators return
      * nothing on any platform.
      */
    @HotPath
    def /=(d: Double): Array[Double] =
      val broadcast = DoubleVector.broadcast(spd, d)
      var i = 0
      val bound = spd.loopBound(vec.length)
      while i < bound do
        DoubleVector
          .fromArray(spd, vec, i)
          .div(broadcast)
          .intoArray(vec, i)
        i += spdl
      end while

      while i < vec.length do
        vec(i) = vec(i) / d
        i = i + 1
      end while
      vec
    end /=

    /** Divides `len` elements by `d`, starting at index `from`, in place.
      *
      * {{{
      * val a = Array(5.0, 8.0, 9.0)
      * a./=(2.0, 1, 2)
      * a // => [5.0, 4.0, 4.5]
      * }}}
      *
      * This overload exists only on the JVM: elsewhere a call does not compile.
      */
    @HotPath
    def /=(d: Double, from: Int, len: Int): Unit =
      val broadcast = DoubleVector.broadcast(spd, d)
      var i = from
      val end = from + len
      val bound = from + spd.loopBound(len)
      while i < bound do
        DoubleVector
          .fromArray(spd, vec, i)
          .div(broadcast)
          .intoArray(vec, i)
        i += spdl
      end while

      while i < end do
        vec(i) = vec(i) / d
        i = i + 1
      end while
    end /=

    /** Divides each element by a scalar, into a new array.
      *
      * {{{
      * Array(5.0, 8.0) / 2.0 // => [2.5, 4.0]
      * }}}
      */
    @Thin
    def /(d: Double): Array[Double] =
      val out = vec.clone
      out /= d
      out
    end /

    /** Divides `len` elements starting at index `from` by `d`, and writes the results into `dest` starting at
      * `destFrom`.
      *
      * {{{
      * val dest = new Array[Double](3)
      * Array(5.0, 8.0, 9.0)./(2.0, 1, 2, dest, 1)
      * dest // => [0.0, 4.0, 4.5]
      * }}}
      *
      * `dest` may be this same array if `destFrom` equals `from`. Do not let the two ranges overlap in any other way:
      * elements could be overwritten before they are read. This overload exists only on the JVM: elsewhere a call does
      * not compile.
      *
      * Segment overload of [[/]]: reads `len` elements starting at `from`, divides by `d`, and writes the result into
      * `dest` starting at `destFrom`. Mirrors the `(d, from, len, dest, destFrom)` shape of [[+]] and [[-]] — uses true
      * division (matching [[/=]]) rather than `blas.dscal`, since `dscal` only scales in place and cannot target a
      * separate destination array, and reciprocal-multiply would diverge from the true-division semantics used
      * everywhere else.
      */
    @HotPath
    @AllocFree
    def /(d: Double, from: Int, len: Int, dest: Array[Double], destFrom: Int): Unit =
      val shift = destFrom - from
      val broadcast = DoubleVector.broadcast(spd, d)
      var i = from
      val end = from + len
      val bound = from + spd.loopBound(len)
      while i < bound do
        DoubleVector
          .fromArray(spd, vec, i)
          .div(broadcast)
          .intoArray(dest, i + shift)
        i += spdl
      end while

      while i < end do
        dest(i + shift) = vec(i) / d
        i = i + 1
      end while
    end /

    /** Multiplies each element by a scalar, in place.
      *
      * {{{
      * val a = Array(5.0, 8.0)
      * a *= 2.0
      * a // => [10.0, 16.0]
      * }}}
      */
    @Thin
    def *=(d: Double): Unit =
      blas.dscal(vec.length, d, vec, 1)
    end *=

    /** Multiplies `len` elements by `d`, starting at index `from`, in place.
      *
      * {{{
      * val a = Array(5.0, 8.0, 9.0)
      * a.*=(2.0, 1, 2)
      * a // => [5.0, 16.0, 18.0]
      * }}}
      *
      * This overload exists only on the JVM: elsewhere a call does not compile.
      *
      * Segment overload of [[*=]]: scales `len` elements starting at `from` in place by `d`. This is what unlocks SIMD
      * (via BLAS `dscal`) for a strided matrix view whose unit-stride axis exposes contiguous segments — each segment
      * is `(offset + axisIdx * strideOfOtherAxis, contiguousLen)`.
      */
    @Thin
    def *=(d: Double, from: Int, len: Int): Unit =
      blas.dscal(len, d, vec, from, 1)
    end *=

    /** Multiplies each element by a scalar, into a new array.
      *
      * {{{
      * Array(5.0, 8.0) * 2.0 // => [10.0, 16.0]
      * }}}
      */
    @Thin
    def *(d: Double): Array[Double] =
      val out = vec.clone
      out *= d
      out
    end *

    /** Whether each element is equal to `num`, as a mask.
      *
      * {{{
      * Array(1.0, 2.0, 3.0) =:= 2.0 // => [false, true, false]
      * }}}
      *
      * The comparison is exact, and NaN is not equal to itself. `==` on arrays is different: it asks whether they are
      * the same object.
      */
    @HotPath
    def =:=(num: Double): Array[Boolean] =
      logicalIdx(VectorOperators.EQ, num)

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
    @HotPath
    def !:=(num: Double): Array[Boolean] =
      logicalIdx(VectorOperators.NE, num)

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
    @HotPath
    def <(num: Double): Array[Boolean] =
      logicalIdx(VectorOperators.LT, num)

    /** Whether each element is less than or equal to `num`, as a mask.
      *
      * {{{
      * Array(1.0, 2.0, 3.0) <= 2.0 // => [true, true, false]
      * }}}
      */
    @HotPath
    def <=(num: Double): Array[Boolean] =
      logicalIdx(VectorOperators.LE, num)

    /** Whether each element is greater than `num`, as a mask.
      *
      * {{{
      * Array(1.0, 2.0, 3.0) > 2.0 // => [false, false, true]
      * }}}
      */
    @HotPath
    def >(num: Double): Array[Boolean] =
      logicalIdx(VectorOperators.GT, num)

    /** Whether each element is greater than or equal to `num`, as a mask.
      *
      * {{{
      * Array(1.0, 2.0, 3.0) >= 2.0 // => [false, true, true]
      * }}}
      */
    @HotPath
    def >=(num: Double): Array[Boolean] =
      logicalIdx(VectorOperators.GE, num)

    /** The loop behind the comparison operators. `op` must be a literal, so that only its own scalar tail is compiled.
      */
    private inline def logicalIdx(
        inline op: VectorOperators.Comparison,
        num: Double
    ): Array[Boolean] =
      val idx = new Array[Boolean](vec.length)
      var i = 0
      val bound = spd.loopBound(vec.length)

      while i < bound do
        DoubleVector.fromArray(spd, vec, i).compare(op, num).intoArray(idx, i)
        i += spdl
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
        case _ => scala.compiletime.error("this method supports EQ, NE, LT, LE, GT, GE only")
      end match

      idx
    end logicalIdx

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
      *
      * Sample covariance, two-pass. The cross-product pass keeps four independent FMA accumulators, for the latency
      * reason given on [[sumSqDev]].
      */
    def covariance(thatVector: Array[Double]): Double =
      val μThis = vec.mean
      val μThat = thatVector.mean
      val sp = spd
      val l = spdl
      val n = vec.length
      val μA = DoubleVector.broadcast(sp, μThis)
      val μB = DoubleVector.broadcast(sp, μThat)
      var a0 = DoubleVector.zero(sp)
      var a1 = DoubleVector.zero(sp)
      var a2 = DoubleVector.zero(sp)
      var a3 = DoubleVector.zero(sp)
      var i = 0
      val step = 4 * l
      val bound4 = n - (n % step)

      while i < bound4 do
        a0 = DoubleVector
          .fromArray(sp, vec, i)
          .sub(μA)
          .fma(DoubleVector.fromArray(sp, thatVector, i).sub(μB), a0)
        a1 = DoubleVector
          .fromArray(sp, vec, i + l)
          .sub(μA)
          .fma(DoubleVector.fromArray(sp, thatVector, i + l).sub(μB), a1)
        a2 = DoubleVector
          .fromArray(sp, vec, i + 2 * l)
          .sub(μA)
          .fma(DoubleVector.fromArray(sp, thatVector, i + 2 * l).sub(μB), a2)
        a3 = DoubleVector
          .fromArray(sp, vec, i + 3 * l)
          .sub(μA)
          .fma(DoubleVector.fromArray(sp, thatVector, i + 3 * l).sub(μB), a3)
        i += step
      end while

      var cv = a0.add(a1).add(a2.add(a3)).reduceLanes(VectorOperators.ADD)
      while i < n do
        cv = Math.fma(vec(i) - μThis, thatVector(i) - μThat, cv)
        i += 1
      end while

      cv / (n - 1)
    end covariance

    /** The index of the largest element, or the first of them if there are several. An empty array gives -1.
      *
      * {{{
      * Array(3.0, 9.0, 9.0, 4.0).argmax // => 1
      * Array(3.0, Double.NaN, 9.0).argmax // => 1
      * Array.empty[Double].argmax // => -1
      * }}}
      *
      * NaN follows numpy: if there is one, the result is the index of the first.
      *
      * This method processes the array in blocks to maximize instruction-level parallelism (ILP) and minimize
      * synchronization overhead. A block is only rescanned element by element when its lanewise max could beat the
      * running max.
      *
      * https://en.algorithmica.org/hpc/algorithms/argmin/
      *
      * For small arrays, perhaps 2x slower. For larger arrays (e.g. 1000 elements, at least 2x faster). On monotone
      * data every block is rescanned, and it is slower than a scalar loop.
      */
    def argmax: Int =
      val n = vec.length
      if n == 0 then return -1
      end if
      if n == 1 then return 0
      end if

      val blockSize = spd.length() * 4
      var globalMax = Double.NegativeInfinity
      var blockWithMax = 0

      var i = 0
      val loopBound = n - (n % blockSize)
      var maxVec = DoubleVector.broadcast(spd, globalMax)

      while i < loopBound do
        val v1 = DoubleVector.fromArray(spd, vec, i)
        val v2 = DoubleVector.fromArray(spd, vec, i + spdl)
        val v3 = DoubleVector.fromArray(spd, vec, i + 2 * spdl)
        val v4 = DoubleVector.fromArray(spd, vec, i + 3 * spdl)

        // `max` propagates NaN lanewise (as Math.max does), and NOT(<=) is true for a NaN lane, so a
        // block holding a NaN is always rescanned. Testing `GT` instead would let a NaN hide a real maximum in
        // the same lane.
        val blockMax = v1.max(v2).max(v3.max(v4))
        val mask = blockMax.compare(VectorOperators.LE, maxVec).not()

        if mask.anyTrue() then // rarely executed on unsorted data
          // A NaN lane in `blockMax` means the block holds a NaN, and earlier blocks held none: return the first one.
          if blockMax.test(VectorOperators.IS_NAN).anyTrue() then
            var j = i
            while vec(j) == vec(j) do j += 1
            end while
            return j
          end if
          var j = i
          while j < i + blockSize do
            if vec(j) > globalMax then globalMax = vec(j)
            end if
            j += 1
          end while
          blockWithMax = i
          maxVec = DoubleVector.broadcast(spd, globalMax)
        end if

        i += blockSize
      end while

      while i < n do
        val x = vec(i)
        if !(x <= globalMax) then
          if x != x then return i
          end if
          globalMax = x
          blockWithMax = (i / blockSize) * blockSize
        end if
        i += 1
      end while

      // Find the first occurrence within the block holding the maximum
      var j = blockWithMax
      val searchEnd = Math.min(blockWithMax + blockSize, n)
      while j < searchEnd do
        if vec(j) == globalMax then return j
        end if
        j += 1
      end while

      blockWithMax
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
      *
      * This method processes the array in blocks to maximize instruction-level parallelism (ILP) and minimize
      * synchronization overhead. A block is only rescanned element by element when its lanewise min could beat the
      * running min.
      *
      * https://en.algorithmica.org/hpc/algorithms/argmin/
      *
      * For small arrays, perhaps 2x slower. For larger arrays (e.g. 1000 elements, at least 2x faster). On monotone
      * data every block is rescanned, and it is slower than a scalar loop.
      */
    def argmin: Int =
      val n = vec.length
      if n == 0 then return -1
      end if
      if n == 1 then return 0
      end if

      val blockSize = spd.length() * 4
      var globalMin = Double.PositiveInfinity
      var blockWithMin = 0

      var i = 0
      val loopBound = n - (n % blockSize)
      var minVec = DoubleVector.broadcast(spd, globalMin)

      while i < loopBound do
        val v1 = DoubleVector.fromArray(spd, vec, i)
        val v2 = DoubleVector.fromArray(spd, vec, i + spdl)
        val v3 = DoubleVector.fromArray(spd, vec, i + 2 * spdl)
        val v4 = DoubleVector.fromArray(spd, vec, i + 3 * spdl)

        // `min` propagates NaN lanewise (as Math.min does), and NOT(>=) is true for a NaN lane, so a
        // block holding a NaN is always rescanned. Testing `LT` instead would let a NaN hide a real minimum in
        // the same lane.
        val blockMin = v1.min(v2).min(v3.min(v4))
        val mask = blockMin.compare(VectorOperators.GE, minVec).not()

        if mask.anyTrue() then // rarely executed on unsorted data
          // A NaN lane in `blockMin` means the block holds a NaN, and earlier blocks held none: return the first one.
          if blockMin.test(VectorOperators.IS_NAN).anyTrue() then
            var j = i
            while vec(j) == vec(j) do j += 1
            end while
            return j
          end if
          var j = i
          while j < i + blockSize do
            if vec(j) < globalMin then globalMin = vec(j)
            end if
            j += 1
          end while
          blockWithMin = i
          minVec = DoubleVector.broadcast(spd, globalMin)
        end if

        i += blockSize
      end while

      while i < n do
        val x = vec(i)
        if !(x >= globalMin) then
          if x != x then return i
          end if
          globalMin = x
          blockWithMin = (i / blockSize) * blockSize
        end if
        i += 1
      end while

      // Find the first occurrence within the block holding the minimum
      var j = blockWithMin
      val searchEnd = Math.min(blockWithMin + blockSize, n)
      while j < searchEnd do
        if vec(j) == globalMin then return j
        end if
        j += 1
      end while

      blockWithMin
    end argmin

    // def max: Double =
    //   vec(blas.idamax(vec.length, vec, 1)) // No JS version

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
      val zero = DoubleVector.zero(spd)
      val thresh = DoubleVector.broadcast(spd, threshold)
      var i = 0

      while i < spd.loopBound(vec.length) do
        val values = DoubleVector.fromArray(spd, vec, i)
        val cmp = DoubleVector.fromArray(spd, other, i)
        val mask = inline op match
          case ComparisonOp.LE => cmp.compare(VectorOperators.LE, thresh)
          case ComparisonOp.LT => cmp.compare(VectorOperators.LT, thresh)
          case ComparisonOp.GE => cmp.compare(VectorOperators.GE, thresh)
          case ComparisonOp.GT => cmp.compare(VectorOperators.GT, thresh)
          case ComparisonOp.EQ => cmp.compare(VectorOperators.EQ, thresh)
          case ComparisonOp.NE => cmp.compare(VectorOperators.NE, thresh)
        values.blend(zero, mask).intoArray(vec, i)
        i += spdl
      end while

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
