package vecxt

import scala.annotation.targetName

import vecxt.annotations.AllocFree
import vecxt.annotations.HotPath
import vecxt.annotations.Thin

import jdk.incubator.vector.ByteVector
import jdk.incubator.vector.DoubleVector
import jdk.incubator.vector.FloatVector
import jdk.incubator.vector.IntVector
import jdk.incubator.vector.LongVector
import jdk.incubator.vector.VectorOperators
import jdk.incubator.vector.VectorShape
import jdk.incubator.vector.VectorSpecies

object intarrays:

  private final val spi: VectorSpecies[Integer] = IntVector.SPECIES_PREFERRED
  private final val spd: VectorSpecies[java.lang.Double] = DoubleVector.SPECIES_PREFERRED
  private final val spb = ByteVector.SPECIES_PREFERRED
  private final val spf = FloatVector.SPECIES_PREFERRED

  private final val spdl = spd.length()
  private final val spbl = spb.length()
  private final val spfl = spf.length()
  private final val spil: Int = spi.length()

  private final val spl: VectorSpecies[java.lang.Long] = LongVector.SPECIES_PREFERRED

  /** Int species with as many lanes as `spd` (and `spl`), so one load widens into exactly one `Double` or `Long`
    * vector: half `spd`'s bit width, e.g. 64-bit on 128-bit NEON, 128-bit on AVX2. Floored at 64 bits, the smallest
    * shape there is. Where `spd` itself is 64-bit (no usable SIMD) this species has more lanes than `spd`; the kernels
    * that load it bound their loops by its own length, so that case reads no further and only uses part 0.
    */
  private final val spiHalf: VectorSpecies[Integer] =
    VectorSpecies.of(Integer.TYPE, VectorShape.forBitSize(math.max(64, spd.vectorBitSize() / 2)))

  extension (vec: Array[Int])

    // `logicalIdx` keeps `inline` — the comparison operator has to reach C2 as a constant, and the `inline op match`
    // that picks the scalar tail is a compile error if it cannot reduce. These six do not need it: each writes its
    // operator literally at its own definition site, so the reduction still happens inside the emitted body. What
    // `inline` bought was a copy of the SIMD loop and the selected tail in every caller.
    //
    // `@HotPath`, not `@Thin`: the expanded `logicalIdx` brings a loop with it, and the budget that matters is
    // `FreqInlineSize`. No `@AllocFree` — every one of them returns a fresh `Array[Boolean]`.
    @HotPath
    def =:=(num: Array[Int]): Array[Boolean] =
      logicalIdx(VectorOperators.EQ, num)

    @HotPath
    def !:=(num: Array[Int]): Array[Boolean] =
      logicalIdx(VectorOperators.NE, num)

    @HotPath
    def <(num: Array[Int]): Array[Boolean] =
      logicalIdx(VectorOperators.LT, num)

    @HotPath
    def <=(num: Array[Int]): Array[Boolean] =
      logicalIdx(VectorOperators.LE, num)

    @HotPath
    def >(num: Array[Int]): Array[Boolean] =
      logicalIdx(VectorOperators.GT, num)

    @HotPath
    def >=(num: Array[Int]): Array[Boolean] =
      logicalIdx(VectorOperators.GE, num)

    // The named aliases are `@Thin` rather than `@HotPath`: now that the operator forms above are emitted, each of
    // these is one real call and carries no loop of its own.
    @Thin
    def gte(num: Array[Int]): Array[Boolean] = >=(num)

    @Thin
    def lte(num: Array[Int]): Array[Boolean] = <=(num)

    @Thin
    def lt(num: Array[Int]): Array[Boolean] = <(num)

    @Thin
    def gt(num: Array[Int]): Array[Boolean] = >(num)

    inline def logicalIdx(
        inline op: VectorOperators.Comparison,
        vec2: Array[Int]
    ): Array[Boolean] =
      val idx = new Array[Boolean](vec.length)
      var i = 0

      while i < spi.loopBound(vec.length) do
        IntVector.fromArray(spi, vec, i).compare(op, IntVector.fromArray(spi, vec2, i)).intoArray(idx, i)
        i += spil
      end while

      inline op match
        case VectorOperators.EQ =>
          while i < vec.length do
            idx(i) = vec(i) == vec2(i)
            i += 1
          end while
        case VectorOperators.NE =>
          while i < vec.length do
            idx(i) = vec(i) != vec2(i)
            i += 1
          end while
        case VectorOperators.LT =>
          while i < vec.length do
            idx(i) = vec(i) < vec2(i)
            i += 1
          end while

        case VectorOperators.LE =>
          while i < vec.length do
            idx(i) = vec(i) <= vec2(i)
            i += 1
          end while

        case VectorOperators.GT =>
          while i < vec.length do
            idx(i) = vec(i) > vec2(i)
            i += 1
          end while

        case VectorOperators.GE =>
          while i < vec.length do
            idx(i) = vec(i) >= vec2(i)
            i += 1
          end while
        case _ => scala.compiletime.error("this method supports EQ, NE, LT, LE, GT, GE only")
      end match

      idx
    end logicalIdx

    // The scalar-argument mirror of the block above, same reasoning throughout.
    @HotPath
    def =:=(num: Int): Array[Boolean] =
      logicalIdx(VectorOperators.EQ, num)

    @HotPath
    def !:=(num: Int): Array[Boolean] =
      logicalIdx(VectorOperators.NE, num)

    @HotPath
    def <(num: Int): Array[Boolean] =
      logicalIdx(VectorOperators.LT, num)

    @HotPath
    def <=(num: Int): Array[Boolean] =
      logicalIdx(VectorOperators.LE, num)

    @HotPath
    def >(num: Int): Array[Boolean] =
      logicalIdx(VectorOperators.GT, num)

    @HotPath
    def >=(num: Int): Array[Boolean] =
      logicalIdx(VectorOperators.GE, num)

    @Thin
    def gte(num: Int): Array[Boolean] = >=(num)

    @Thin
    def lte(num: Int): Array[Boolean] = <=(num)

    @Thin
    def lt(num: Int): Array[Boolean] = <(num)

    @Thin
    def gt(num: Int): Array[Boolean] = >(num)

    inline def logicalIdx(
        inline op: VectorOperators.Comparison,
        num: Int
    ): Array[Boolean] =
      val idx = new Array[Boolean](vec.length)
      var i = 0

      while i < spi.loopBound(vec.length) do
        IntVector.fromArray(spi, vec, i).compare(op, num).intoArray(idx, i)
        i += spil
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

    @HotPath
    def increments: Array[Int] =
      val out = new Array[Int](vec.length)
      val limit = spi.loopBound(vec.length - 2)
      // val inc = spil - 1
      // val maskInit = spi.maskAll(true).toArray()
      // maskInit(maskInit.length - 1) = false
      // val mask = VectorMask.fromArray(spi, maskInit, 0)

      var i = 1
      val bound = spi.loopBound(vec.length - 2)
      while i < bound do
        IntVector.fromArray(spi, vec, i).sub(IntVector.fromArray(spi, vec, i - 1)).intoArray(out, i)
        i += spil
      end while

      while i < vec.length do
        out(i) = vec(i) - vec(i - 1)
        i = i + 1
      end while
      out(0) = vec(0)
      out

    end increments

    @HotPath
    def countsToIdx: Array[Int] =
      var total = vec.sumSIMD
      var i = 0
      val out = new Array[Int](total)
      var j = 0
      while i < vec.length do
        val count = vec(i)
        val idx = i + 1
        var k = 0
        while k < count do
          out(j) = idx
          j += 1
          k += 1
        end while
        i += 1
      end while
      out
    end countsToIdx

    @HotPath
    @AllocFree
    def sumSIMD: Int =
      var i: Int = 0
      var acc = IntVector.zero(spi)

      val bound = spi.loopBound(vec.length)
      while i < bound do
        acc = acc.add(IntVector.fromArray(spi, vec, i))
        i += spil
      end while
      var temp = acc.reduceLanes(VectorOperators.ADD)
      // var temp = 0.0
      while i < vec.length do
        temp += vec(i)
        i += 1
      end while
      temp
    end sumSIMD

    // The statistics surface is forwarders all the way down to `meanAndVarianceTwoPass`, which was already a plain
    // `def` and does the work. `inline` on the forwarders duplicated the chain into every caller to save calls that
    // C2 makes free anyway, each one being well inside `MaxInlineSize`.
    /** Divides an exact `Long` sum ([[sumLong]]). It used to divide the `Int` [[sumSIMD]], which wraps: seven values
      * near 1e9 were enough to make the mean, and every variance centred on it, wrong by orders of magnitude.
      */
    @Thin
    def mean: Double =
      sumLong.toDouble / vec.length
    end mean

    @Thin
    def variance: Double = variance(VarianceMode.Population)

    /** Calls the two passes directly and returns a primitive, like the `doublearrays` twin, so `@AllocFree` does not
      * depend on escape analysis removing a [[vecxt.MeanAndVariance]]. See the note on `doublearrays.variance(mode)`
      * for why that matters.
      */
    @AllocFree
    def variance(mode: VarianceMode): Double =
      sumSqDev(mean) / VarianceMode.denominator(vec.length, mode)
    end variance

    @Thin
    def meanAndVariance: MeanAndVariance =
      meanAndVariance(VarianceMode.Population)

    @Thin
    def meanAndVariance(mode: VarianceMode): MeanAndVariance =
      meanAndVarianceTwoPass(mode)
    end meanAndVariance

    /** Two-pass variance: [[mean]] (exact `Long` sum), then [[sumSqDev]]. `variance(mode)` calls the two passes itself
      * rather than going through here.
      */
    def meanAndVarianceTwoPass(mode: VarianceMode): MeanAndVariance =
      val μ = mean
      MeanAndVariance(μ, sumSqDev(μ) / VarianceMode.denominator(vec.length, mode))
    end meanAndVarianceTwoPass

    /** Exact sum in `Long`: the first pass of [[mean]]. It cannot overflow for any array the JVM can allocate, since
      * 2^31 elements of magnitude at most 2^31 sum to at most 2^62.
      *
      * Ints are widened to `Long` in registers: a half-width Int load ([[spiHalf]]), `convertShape(I2L, part 0)`, so
      * each load fills one `Long` vector. Four independent accumulators. Integer addition is exact, so the result is
      * bit-identical to a sequential sum whatever the order.
      */
    @HotPath
    @AllocFree
    private[vecxt] def sumLong: Long =
      // Module fields read once into locals: each use is otherwise a getter call.
      val sL = spl
      val si = spiHalf
      val l = sL.length()
      val n = vec.length
      // The last load in an iteration starts at i + 3l and reads si.length() lanes.
      val bound = n - 3 * l - si.length()
      var a0 = LongVector.zero(sL)
      var a1 = LongVector.zero(sL)
      var a2 = LongVector.zero(sL)
      var a3 = LongVector.zero(sL)
      var i = 0
      while i <= bound do
        a0 = a0.add(IntVector.fromArray(si, vec, i).convertShape(VectorOperators.I2L, sL, 0).asInstanceOf[LongVector])
        a1 =
          a1.add(IntVector.fromArray(si, vec, i + l).convertShape(VectorOperators.I2L, sL, 0).asInstanceOf[LongVector])
        a2 = a2.add(
          IntVector.fromArray(si, vec, i + 2 * l).convertShape(VectorOperators.I2L, sL, 0).asInstanceOf[LongVector]
        )
        a3 = a3.add(
          IntVector.fromArray(si, vec, i + 3 * l).convertShape(VectorOperators.I2L, sL, 0).asInstanceOf[LongVector]
        )
        i += 4 * l
      end while
      var t = a0.add(a1).add(a2.add(a3)).reduceLanes(VectorOperators.ADD)
      while i < n do
        t += vec(i)
        i += 1
      end while
      t
    end sumLong

    /** Sum of squared deviations from `μ`, the second pass of [[meanAndVarianceTwoPass]].
      *
      * Ints are widened to `Double` in registers: a half-width Int load ([[spiHalf]]), then
      * `convertShape(I2D, part 0)`. Four independent FMA accumulators, for the latency reason given on
      * `doublearrays.sumSqDev`. It replaced a scalar kernel with four `Double` chains, and measured about 2x faster on
      * 2-lane NEON (`experiments`, `probe.intVarianceWiden`).
      *
      * Two shapes were tried and rejected:
      *   - A full-width Int load converted as parts 0 and 1 halves the loads but was no faster than scalar on NEON.
      *     Part 1 of an expanding conversion costs a lane shuffle.
      *   - The original SIMD kernel copied each group of Ints through a per-call `Array[Double]` scratch buffer. It was
      *     bound by that scalar copy, and the buffer made every call allocate.
      */
    @HotPath
    @AllocFree
    private[vecxt] def sumSqDev(μ: Double): Double =
      // Module fields read once into locals: each use is otherwise a getter call.
      val sd = spd
      val si = spiHalf
      val l = spdl
      val n = vec.length
      // The last load in an iteration starts at i + 3l and reads si.length() lanes.
      val bound = n - 3 * l - si.length()
      val μv = DoubleVector.broadcast(sd, μ)
      var a0 = DoubleVector.zero(sd)
      var a1 = DoubleVector.zero(sd)
      var a2 = DoubleVector.zero(sd)
      var a3 = DoubleVector.zero(sd)
      var i = 0
      while i <= bound do
        val d0 =
          IntVector.fromArray(si, vec, i).convertShape(VectorOperators.I2D, sd, 0).asInstanceOf[DoubleVector].sub(μv)
        val d1 =
          IntVector
            .fromArray(si, vec, i + l)
            .convertShape(VectorOperators.I2D, sd, 0)
            .asInstanceOf[DoubleVector]
            .sub(μv)
        val d2 =
          IntVector
            .fromArray(si, vec, i + 2 * l)
            .convertShape(VectorOperators.I2D, sd, 0)
            .asInstanceOf[DoubleVector]
            .sub(μv)
        val d3 =
          IntVector
            .fromArray(si, vec, i + 3 * l)
            .convertShape(VectorOperators.I2D, sd, 0)
            .asInstanceOf[DoubleVector]
            .sub(μv)
        a0 = d0.fma(d0, a0)
        a1 = d1.fma(d1, a1)
        a2 = d2.fma(d2, a2)
        a3 = d3.fma(d3, a3)
        i += 4 * l
      end while
      var t = a0.add(a1).add(a2.add(a3)).reduceLanes(VectorOperators.ADD)
      while i < n do
        val d = vec(i).toDouble - μ
        t = Math.fma(d, d, t)
        i += 1
      end while
      t
    end sumSqDev

    @Thin
    def std: Double = std(VarianceMode.Population)

    @Thin
    def std(mode: VarianceMode): Double =
      Math.sqrt(vec.variance(mode))

    @Thin
    def stdDev: Double = stdDev(VarianceMode.Population)

    @Thin
    def stdDev(mode: VarianceMode): Double = std(mode)

    /** Four independent accumulators, so consecutive multiply-adds do not wait on each other. Integer addition wraps
      * exactly, so unlike the floating point reductions the result is bit-identical to the single-accumulator one.
      */
    @HotPath
    @AllocFree
    def dot(vec2: Array[Int]): Int =
      dimCheck(vec, vec2)
      val sp = spi
      val l = spil
      val n = vec.length
      val step = 4 * l
      val bound4 = n - (n % step)
      var a0 = IntVector.zero(sp)
      var a1 = IntVector.zero(sp)
      var a2 = IntVector.zero(sp)
      var a3 = IntVector.zero(sp)
      var i = 0
      while i < bound4 do
        a0 = IntVector.fromArray(sp, vec, i).mul(IntVector.fromArray(sp, vec2, i)).add(a0)
        a1 = IntVector.fromArray(sp, vec, i + l).mul(IntVector.fromArray(sp, vec2, i + l)).add(a1)
        a2 = IntVector.fromArray(sp, vec, i + 2 * l).mul(IntVector.fromArray(sp, vec2, i + 2 * l)).add(a2)
        a3 = IntVector.fromArray(sp, vec, i + 3 * l).mul(IntVector.fromArray(sp, vec2, i + 3 * l)).add(a3)
        i += step
      end while

      var temp = a0.add(a1).add(a2.add(a3)).reduceLanes(VectorOperators.ADD)

      while i < vec.length do
        temp += vec(i) * vec2(i)
        i += 1
      end while
      temp
    end dot

    // `dimCheck` + `clone` + delegate to the annotated in-place kernel. The estimate is ~25 bytecodes, so `@Thin`
    // should hold, but this shape sits closer to `MaxInlineSize` (35) than anything else in the file — if C3 rejects
    // one of these three, the number it reports is the answer for the whole `dimCheck`-and-delegate population, not a
    // reason to put `inline` back.
    @Thin
    def -(vec2: Array[Int]): Array[Int] =
      dimCheck(vec, vec2)
      val out = vec.clone
      out -= vec2
      out
    end -

    @HotPath
    @AllocFree
    def -=(scalar: Int): Unit =
      var i = 0
      val bound = spi.loopBound(vec.length)
      while i < bound do
        IntVector
          .fromArray(spi, vec, i)
          .sub(scalar)
          .intoArray(vec, i)
        i += spil
      end while

      while i < vec.length do
        vec(i) = vec(i) - scalar
        i += 1
      end while

    end -=

    @targetName("divideByDoubleScalar")
    def /(scalar: Double): Array[Double] =
      val result = new Array[Double](vec.length)
      val scalarDoubleVec = DoubleVector.broadcast(spd, scalar)
      val tmp = new Array[Double](spdl)

      var i = 0

      val bound = spd.loopBound(vec.length)
      while i < bound do
        var lane = 0
        while lane < spdl do
          tmp(lane) = vec(i + lane).toDouble
          lane += 1
        end while

        DoubleVector
          .fromArray(spd, tmp, 0)
          .div(scalarDoubleVec)
          .intoArray(result, i)

        i += spdl
      end while

      while i < vec.length do
        result(i) = vec(i) / scalar
        i += 1
      end while

      result

    end /

    def /(scalar: Float): Array[Float] =
      val result = new Array[Float](vec.length)
      val scalarFloatVec = FloatVector.broadcast(spf, scalar)
      val tmp = new Array[Float](spfl)

      var i = 0
      val bound = spf.loopBound(vec.length)
      while i < bound do
        var lane = 0
        while lane < spfl do
          tmp(lane) = vec(i + lane).toFloat
          lane += 1
        end while

        FloatVector
          .fromArray(spf, tmp, 0)
          .div(scalarFloatVec)
          .intoArray(result, i)
        i += spfl
      end while

      while i < vec.length do
        result(i) = vec(i) / scalar
        i += 1
      end while

      result
    end /

    def *(scalar: Float): Array[Float] =
      val result = new Array[Float](vec.length)
      val scalarFloatVec = FloatVector.broadcast(spf, scalar)
      val tmp = new Array[Float](spfl)

      var i = 0

      val bound = spf.loopBound(vec.length)
      while i < bound do
        var lane = 0
        while lane < spfl do
          tmp(lane) = vec(i + lane).toFloat
          lane += 1
        end while

        FloatVector
          .fromArray(spf, tmp, 0)
          .mul(scalarFloatVec)
          .intoArray(result, i)
        i += spfl
      end while

      while i < vec.length do
        result(i) = vec(i) * scalar
        i += 1
      end while

      result
    end *

    @Thin
    def -(scalar: Int): Array[Int] =
      val out = vec.clone()
      out -= scalar
      out
    end -

    @HotPath
    @AllocFree
    def -=(vec2: Array[Int]): Unit =
      dimCheck(vec, vec2)
      var i = 0
      val bound = spi.loopBound(vec.length)
      while i < bound do
        IntVector
          .fromArray(spi, vec, i)
          .sub(IntVector.fromArray(spi, vec2, i))
          .intoArray(vec, i)
        i += spil
      end while

      while i < vec.length do
        vec(i) = vec(i) - vec2(i)
        i += 1
      end while
    end -=

    @Thin
    def +(vec2: Array[Int]): Array[Int] =
      dimCheck(vec, vec2)
      val out = vec.clone
      out += vec2
      out
    end +

    @HotPath
    @AllocFree
    def +=(vec2: Array[Int]): Unit =
      dimCheck(vec, vec2)
      var i = 0
      val bound = spi.loopBound(vec.length)
      while i < bound do
        IntVector
          .fromArray(spi, vec, i)
          .add(IntVector.fromArray(spi, vec2, i))
          .intoArray(vec, i)
        i += spil
      end while

      while i < vec.length do
        vec(i) = vec(i) + vec2(i)
        i += 1
      end while
    end +=

    @HotPath
    @AllocFree
    def minSIMD =
      var i = 0
      var acc = IntVector.broadcast(spi, Int.MaxValue)

      while i < spi.loopBound(vec.length) do
        acc = acc.min(IntVector.fromArray(spi, vec, i))
        i += spil
      end while

      var temp = acc.reduceLanes(VectorOperators.MIN)

      while i < vec.length do
        temp = Math.min(temp, vec(i))
        i += 1
      end while
      temp
    end minSIMD

    @HotPath
    @AllocFree
    def maxSIMD =
      var i = 0
      var acc = IntVector.broadcast(spi, Int.MinValue)

      while i < spi.loopBound(vec.length) do
        acc = acc.max(IntVector.fromArray(spi, vec, i))
        i += spil
      end while

      var temp = acc.reduceLanes(VectorOperators.MAX)

      while i < vec.length do
        temp = Math.max(temp, vec(i))
        i += 1
      end while
      temp
    end maxSIMD
  end extension

end intarrays
