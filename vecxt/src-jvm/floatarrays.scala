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

/** Cross compilation shim
  */
object JsNativeFloatArrays

object floatarrays:

  private final val spf: VectorSpecies[java.lang.Float] = FloatVector.SPECIES_PREFERRED
  private final val spfl: Int = spf.length()

  extension (vec: Array[Array[Double]])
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
    @HotPath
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

    @Thin
    def +(arr: Array[Float]): Array[Float] = arr.+(f)

    @HotPath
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

    @Thin
    def *(arr: Array[Float]): Array[Float] = arr.*(f)

  end extension

  extension (vec: Array[Float])

    /** See the `doublearrays` twin for how this handles a length which is not a multiple of the lanes. */
    private inline def unaryFloatOp(inline op: VectorOperators.Unary): Unit =
      val n = vec.length
      val last = n - spfl
      var i = 0
      if last >= 0 then
        val end = FloatVector.fromArray(spf, vec, last).lanewise(op)
        while i < last do
          FloatVector
            .fromArray(spf, vec, i)
            .lanewise(op)
            .intoArray(vec, i)
          i += spfl
        end while
        end.intoArray(vec, last)
      else
        // `lanewise` here too, as its results can differ from those of `Math` in the last bit.
        while i < n do
          vec(i) = FloatVector.broadcast(spf, vec(i)).lanewise(op).lane(0)
          i += 1
        end while
      end if
    end unaryFloatOp

    @HotPath
    def unary_- : Array[Float] =
      val out = vec.clone()
      out.unaryFloatOp(VectorOperators.NEG)
      out
    end unary_-

    @HotPath
    @AllocFree
    def `-!`: Unit =
      unaryFloatOp(VectorOperators.NEG)

    @HotPath
    def abs: Array[Float] =
      val out = vec.clone()
      out.unaryFloatOp(VectorOperators.ABS)
      out
    end abs

    @HotPath
    @AllocFree
    def `abs!`: Unit =
      unaryFloatOp(VectorOperators.ABS)

    @HotPath
    def acos: Array[Float] =
      val out = vec.clone()
      out.unaryFloatOp(VectorOperators.ACOS)
      out
    end acos

    @AllocFree
    @HotPath
    def `acos!`: Unit =
      unaryFloatOp(VectorOperators.ACOS)

    @HotPath
    def asin: Array[Float] =
      val out = vec.clone()
      out.unaryFloatOp(VectorOperators.ASIN)
      out
    end asin

    @AllocFree
    @HotPath
    def `asin!`: Unit =
      unaryFloatOp(VectorOperators.ASIN)

    @HotPath
    def atan: Array[Float] =
      val out = vec.clone()
      out.unaryFloatOp(VectorOperators.ATAN)
      out
    end atan

    @AllocFree
    @HotPath
    def `atan!`: Unit =
      unaryFloatOp(VectorOperators.ATAN)

    @HotPath
    def cbrt: Array[Float] =
      val out = vec.clone()
      out.unaryFloatOp(VectorOperators.CBRT)
      out
    end cbrt

    @AllocFree
    @HotPath
    def `cbrt!`: Unit =
      unaryFloatOp(VectorOperators.CBRT)

    @HotPath
    def cos: Array[Float] =
      val out = vec.clone()
      out.unaryFloatOp(VectorOperators.COS)
      out
    end cos

    @AllocFree
    @HotPath
    def `cos!`: Unit =
      unaryFloatOp(VectorOperators.COS)

    @HotPath
    def cosh: Array[Float] =
      val out = vec.clone()
      out.unaryFloatOp(VectorOperators.COSH)
      out
    end cosh

    @AllocFree
    @HotPath
    def `cosh!`: Unit =
      unaryFloatOp(VectorOperators.COSH)

    @HotPath
    def exp: Array[Float] =
      val out = vec.clone()
      out.unaryFloatOp(VectorOperators.EXP)
      out
    end exp

    @AllocFree
    @HotPath
    def `exp!`: Unit =
      unaryFloatOp(VectorOperators.EXP)

    @HotPath
    def expm1: Array[Float] =
      val out = vec.clone()
      out.unaryFloatOp(VectorOperators.EXPM1)
      out
    end expm1

    @AllocFree
    @HotPath
    def `expm1!`: Unit =
      unaryFloatOp(VectorOperators.EXPM1)

    @HotPath
    def log: Array[Float] =
      val out = vec.clone()
      out.unaryFloatOp(VectorOperators.LOG)
      out
    end log

    @AllocFree
    @HotPath
    def `log!`: Unit =
      unaryFloatOp(VectorOperators.LOG)

    @HotPath
    def log10: Array[Float] =
      val out = vec.clone()
      out.unaryFloatOp(VectorOperators.LOG10)
      out
    end log10

    @AllocFree
    @HotPath
    def `log10!`: Unit =
      unaryFloatOp(VectorOperators.LOG10)

    @HotPath
    def log1p: Array[Float] =
      val out = vec.clone()
      out.unaryFloatOp(VectorOperators.LOG1P)
      out
    end log1p

    @AllocFree
    @HotPath
    def `log1p!`: Unit =
      unaryFloatOp(VectorOperators.LOG1P)

    @HotPath
    def sqrt: Array[Float] =
      val out = vec.clone()
      out.unaryFloatOp(VectorOperators.SQRT)
      out
    end sqrt

    @AllocFree
    @HotPath
    def `sqrt!`: Unit =
      unaryFloatOp(VectorOperators.SQRT)

    @HotPath
    def sin: Array[Float] =
      val out = vec.clone()
      out.unaryFloatOp(VectorOperators.SIN)
      out
    end sin

    @AllocFree
    @HotPath
    def `sin!`: Unit =
      unaryFloatOp(VectorOperators.SIN)

    @HotPath
    def sinh: Array[Float] =
      val out = vec.clone()
      out.unaryFloatOp(VectorOperators.SINH)
      out
    end sinh

    @AllocFree
    @HotPath
    def `sinh!`: Unit =
      unaryFloatOp(VectorOperators.SINH)

    @HotPath
    def tan: Array[Float] =
      val out = vec.clone()
      out.unaryFloatOp(VectorOperators.TAN)
      out
    end tan

    @AllocFree
    @HotPath
    def `tan!`: Unit =
      unaryFloatOp(VectorOperators.TAN)

    // Not accelerated by the JDK on ARM (as of 25), so slower than a scalar loop: see `NDArray[Double].tanh`.
    @HotPath
    def tanh: Array[Float] =
      val out = vec.clone()
      out.unaryFloatOp(VectorOperators.TANH)
      out
    end tanh

    @HotPath
    def `tanh!`: Unit =
      unaryFloatOp(VectorOperators.TANH)

    /** Exponents 0 to 3 are far cheaper by multiplication than through `POW`.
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

    @AllocFree
    @HotPath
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

    @AllocFree
    @HotPath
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

    // Not `@AllocFree`: see the `doublearrays` twin.
    @HotPath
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

    @Thin
    def **(power: Float): Array[Float] =
      val out = vec.clone()
      out.`**!`(power)
      out
    end **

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

    @Thin
    def fma(multiply: Float, add: Float): Array[Float] =
      val out = vec.clone()
      out `fma!` (multiply, add)
      out
    end fma

    @Thin
    def clampMin(floor: Float): Array[Float] =
      val out = vec.clone
      out.`minClamp!`(floor)
      out
    end clampMin

    @Thin
    def minClamp(floor: Float): Array[Float] =
      val out = vec.clone
      out.`minClamp!`(floor)
      out
    end minClamp

    /** The one place `clampFloatOp!` expands for `LT`; see the `doublearrays` twin of [[maxClamp!]]. */
    @AllocFree
    @HotPath
    def `minClamp!`(floor: Float): Unit =
      vec.`clampFloatOp!`(VectorOperators.LT, floor)

    @Thin
    def clampMax(ceil: Float): Array[Float] =
      val out = vec.clone
      out.`maxClamp!`(ceil)
      out
    end clampMax

    @Thin
    def maxClamp(ceil: Float): Array[Float] =
      val out = vec.clone
      out.`maxClamp!`(ceil)
      out
    end maxClamp

    /** The one place `clampFloatOp!` expands for `GT`. The operator is written literally, so the `inline op match`
      * still reduces and the Vector API still sees a constant.
      */
    @AllocFree
    @HotPath
    def `maxClamp!`(ceil: Float): Unit =
      vec.`clampFloatOp!`(VectorOperators.GT, ceil)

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

    @Thin
    def clamp(floor: Float, ceil: Float): Array[Float] =
      val out = vec.clone
      out.`clamp!`(floor, ceil)
      out
    end clamp

    /** Index of the maximum element (first occurrence), or -1 if empty. NaN follows numpy: the index of the first NaN.
      */
    @AllocFree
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
      */
    @AllocFree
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

    @AllocFree
    @Thin
    def max: Float = maxSIMD

    @AllocFree
    @Thin
    def min: Float = minSIMD

    // Not `inline`: see the `doublearrays` twin.
    @AllocFree
    @HotPath
    def maxSIMD: Float =
      reduceFloatOp(VectorOperators.MAX, Float.NegativeInfinity)

    @AllocFree
    @HotPath
    def minSIMD: Float =
      reduceFloatOp(VectorOperators.MIN, Float.PositiveInfinity)

    /** Four independent accumulators: with one, every add waits on the previous result and the loop runs at FP-add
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

    @AllocFree
    @Thin
    def sum: Float = sumSIMD

    /** Four independent accumulators; see the `doublearrays` twin, including the note on overflow. */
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

    @AllocFree
    @Thin
    def product: Float = productSIMD

    @HotPath
    def productExceptSelf: Array[Float] =
      val n = vec.length
      val leftProducts = new Array[Float](n)
      val rightProducts = new Array[Float](n)

      if n > 0 then
        leftProducts(0) = 1.0f
        rightProducts(n - 1) = 1.0f
      end if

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

    @AllocFree
    @Thin
    def mean: Float = vec.sumSIMD / vec.length

    @Thin
    def meanAndVariance: MeanAndVarianceF =
      meanAndVariance(VarianceMode.Population)

    @Thin
    def meanAndVariance(mode: VarianceMode): MeanAndVarianceF =
      meanAndVarianceTwoPass(mode)
    end meanAndVariance

    /** Two-pass variance. The squared-deviation pass keeps four independent FMA accumulators, for the latency reason
      * given on the `doublearrays` twin.
      */
    def meanAndVarianceTwoPass(mode: VarianceMode): MeanAndVarianceF =
      val μ = vec.mean
      MeanAndVarianceF(μ, (vec.sumSqDev(μ.toDouble) / VarianceMode.denominator(vec.length, mode)).toFloat)
    end meanAndVarianceTwoPass

    /** Sum of squared deviations from `μ`, the second pass of [[meanAndVarianceTwoPass]]. */
    @HotPath
    @AllocFree
    private[vecxt] def sumSqDev(μ: Double): Double =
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

      sumSqDiff
    end sumSqDev

    @AllocFree
    @Thin
    def variance: Float = variance(VarianceMode.Population)

    @AllocFree
    @Thin
    def variance(mode: VarianceMode): Float =
      // Not through `meanAndVariance`, which makes an object: see the `doublearrays` twin.
      (vec.sumSqDev(vec.mean.toDouble) / VarianceMode.denominator(vec.length, mode)).toFloat
    end variance

    @AllocFree
    @Thin
    def std: Float = std(VarianceMode.Population)

    @AllocFree
    @Thin
    def std(mode: VarianceMode): Float =
      Math.sqrt(vec.variance(mode).toDouble).toFloat

    @AllocFree
    @Thin
    def stdDev: Float = stdDev(VarianceMode.Population)

    @AllocFree
    @Thin
    def stdDev(mode: VarianceMode): Float = std(mode)

    /** `@Thin` rather than `@HotPath`: see the doublearrays twin. The per-element loop is inside netlib's `sdot`, not
      * here.
      */
    @AllocFree
    @Thin
    def dot(v1: Array[Float]): Float =
      dimCheck(vec, v1)
      blas.sdot(vec.length, vec, 1, v1, 1)
    end dot

    /** The Euclidean norm. The squares are added up in `Double`, so they do not overflow. BLAS's `snrm2` adds them up
      * in `Float`. It is a few ns faster for short arrays, and takes twice as long for large ones.
      */
    @AllocFree
    @Thin
    def norm: Float = Math.sqrt(RunReductions.sumSqDev(vec, 0, vec.length, 1, 0.0)).toFloat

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

    /** A prefix sum carries a dependency, so it cannot be vectorised and there is no Vector API here at all. That makes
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

    @Thin
    def cumsum: Array[Float] =
      val out = vec.clone()
      out.`cumsum!`
      out
    end cumsum

    @AllocFree
    @HotPath
    def logSumExp: Float =
      val maxVal = vec.max
      // `inf - inf` is NaN, and the maximum is already the answer. A NaN maximum is not infinite, and propagates.
      if java.lang.Float.isInfinite(maxVal) then maxVal
      else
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
      end if
    end logSumExp

    @Thin
    def -(vec2: Array[Float]): Array[Float] =
      dimCheck(vec, vec2)
      val out = vec.clone
      out -= vec2
      out
    end -

    /** Asymmetric with the scalar overload, which is `@HotPath @AllocFree`: that one is a hand-written Vector API loop,
      * this one delegates to `saxpy`. Same name, different implementations, different annotations.
      */
    @Thin
    def -=(vec2: Array[Float]): Unit =
      dimCheck(vec, vec2)
      blas.saxpy(vec.length, -1.0f, vec2, 1, vec, 1)
    end -=

    @Thin
    def +(vec2: Array[Float]): Array[Float] =
      dimCheck(vec, vec2)
      val out = vec.clone
      out += vec2
      out
    end +

    @HotPath
    @AllocFree
    def +=(vec2: Array[Float]): Unit =
      dimCheck(vec, vec2)
      blas.saxpy(vec.length, 1.0f, vec2, 1, vec, 1)
    end +=

    @Thin
    def +:+(d: Float): Array[Float] =
      val out = vec.clone
      out +:+= d
      out
    end +:+

    /** An alias of the scalar `+=`; see the `doublearrays` twin. */
    @Thin
    def +:+=(d: Float): Unit = vec += d

    @HotPath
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

    @HotPath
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

    @Thin
    def *:*(d: Array[Float]): Array[Float] = vec * d

    @HotPath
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

    @Thin
    def /:/(d: Array[Float]): Array[Float] = vec / d

    @HotPath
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

    def /=(d: Array[Float]): Unit =
      dimCheck(vec, d)
      ElementwiseRuns.divide(vec, 0, 1, d, 0, 1, vec, 0, vec.length)
    end /=

    /** True division, as `/=` on `Array[Double]` and on JS. This was `sscal(1 / d)`: multiplying by a rounded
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

    @Thin
    def /(d: Float): Array[Float] =
      val out = vec.clone
      out /= d
      out
    end /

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

    @Thin
    def *(d: Float): Array[Float] =
      val out = vec.clone
      out *= d
      out
    end *

    @HotPath
    def =:=(num: Float): Array[Boolean] =
      logicalFloatIdx(VectorOperators.EQ, num)

    @HotPath
    def !:=(num: Float): Array[Boolean] =
      logicalFloatIdx(VectorOperators.NE, num)

    @HotPath
    def <(num: Float): Array[Boolean] =
      logicalFloatIdx(VectorOperators.LT, num)

    @HotPath
    def <=(num: Float): Array[Boolean] =
      logicalFloatIdx(VectorOperators.LE, num)

    @HotPath
    def >(num: Float): Array[Boolean] =
      logicalFloatIdx(VectorOperators.GT, num)

    @HotPath
    def >=(num: Float): Array[Boolean] =
      logicalFloatIdx(VectorOperators.GE, num)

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
      * Not `@AllocFree`, unlike the `doublearrays` twin: C2 sometimes leaves a vector per step on the heap, depending
      * on what it compiled before.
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

    /** Pearson's r, two-pass, in `Double`; see the `doublearrays` twin for why two-pass.
      *
      * The means are accumulated in `Double` too: a `Float`-precision mean at an offset of 1e8 is off by more than the
      * spread of the data, which would undo the centring. The deviation sums keep two independent sets of three
      * accumulators (six chains).
      */
    @AllocFree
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

    def spearmansRankCorrelation(thatVector: Array[Float]): Float =
      dimCheck(vec, thatVector)
      val theseRanks = vec.elementRanks
      val thoseRanks = thatVector.elementRanks
      theseRanks.pearsonCorrelationCoefficient(thoseRanks)
    end spearmansRankCorrelation

    @AllocFree
    @Thin
    def corr(thatVector: Array[Float]): Float =
      pearsonCorrelationCoefficient(thatVector)

    def elementRanks: Array[Float] = ElementRanks(vec)

    @HotPath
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
