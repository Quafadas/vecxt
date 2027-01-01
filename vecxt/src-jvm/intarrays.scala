package vecxt

import scala.annotation.targetName

import vecxt.annotations.AllocFree
import vecxt.annotations.HotPath
import vecxt.annotations.Thin

import jdk.incubator.vector.ByteVector
import jdk.incubator.vector.DoubleVector
import jdk.incubator.vector.FloatVector
import jdk.incubator.vector.IntVector
import jdk.incubator.vector.VectorOperators
import jdk.incubator.vector.VectorSpecies

/** Arithmetic, comparisons and statistics for `Array[Int]`, as extension methods. Import `vecxt.all.*` to use them.
  *
  * An operator which changes an array in place has a name ending in `=`, such as `-=`. The others return a new array.
  *
  * Comparisons return an `Array[Boolean]` with one answer for each element, which can be combined with `&&`, `||` and
  * `not`, or passed to `mask`. On arrays, `==` compares references, so use `=:=` instead.
  *
  * Caveat: `Int` results wrap on overflow, without an error. That applies to the sums, differences and dot product
  * here, but not to the mean, variance and standard deviation, which are computed in `Double`.
  *
  * {{{
  * val a = Array(4, 7, 1, 9)
  * a.mask(a > 3 && a < 9) // => [4, 7]
  * }}}
  */
object intarrays:

  private final val spi: VectorSpecies[Integer] = IntVector.SPECIES_PREFERRED
  private final val spd: VectorSpecies[java.lang.Double] = DoubleVector.SPECIES_PREFERRED
  private final val spb = ByteVector.SPECIES_PREFERRED
  private final val spf = FloatVector.SPECIES_PREFERRED

  private final val spdl = spd.length()
  private final val spbl = spb.length()
  private final val spfl = spf.length()
  private final val spil: Int = spi.length()

  extension (vec: Array[Int])

    // `logicalIdx` keeps `inline` — the comparison operator has to reach C2 as a constant, and the `inline op match`
    // that picks the scalar tail is a compile error if it cannot reduce. These six do not need it: each writes its
    // operator literally at its own definition site, so the reduction still happens inside the emitted body. What
    // `inline` bought was a copy of the SIMD loop and the selected tail in every caller.
    //
    // `@HotPath`, not `@Thin`: the expanded `logicalIdx` brings a loop with it, and the budget that matters is
    // `FreqInlineSize`. No `@AllocFree` — every one of them returns a fresh `Array[Boolean]`.
    /** Whether each pair of matching elements are equal.
      *
      * The lengths are not checked: extra elements of a longer `num` are ignored, and a shorter one throws an
      * `IndexOutOfBoundsException` on the JVM and Native, and is undefined behaviour on JS.
      *
      * {{{
      * Array(1, 5, 9) =:= Array(4, 5, 6) // => [false, true, false]
      * Array(1, 5) =:= Array(1, 5, 6) // => [true, true]
      * }}}
      */
    @HotPath
    def =:=(num: Array[Int]): Array[Boolean] =
      logicalIdx(VectorOperators.EQ, num)

    /** Whether each pair of matching elements differ. On the JVM only. It has the lowest precedence of any operator, so
      * put it in brackets before combining it.
      *
      * As with `=:=`, the lengths are not checked.
      *
      * {{{
      * Array(1, 5, 9) !:= Array(4, 5, 6) // => [true, false, true]
      * }}}
      */
    @HotPath
    def !:=(num: Array[Int]): Array[Boolean] =
      logicalIdx(VectorOperators.NE, num)

    /** Whether each element is less than the matching element of `num`. On the JVM only.
      *
      * As with `=:=`, the lengths are not checked.
      *
      * {{{
      * Array(1, 5, 9) < Array(4, 5, 6) // => [true, false, false]
      * }}}
      */
    @HotPath
    def <(num: Array[Int]): Array[Boolean] =
      logicalIdx(VectorOperators.LT, num)

    /** Whether each element is at most the matching element of `num`. On the JVM only.
      *
      * As with `=:=`, the lengths are not checked.
      *
      * {{{
      * Array(1, 5, 9) <= Array(4, 5, 6) // => [true, true, false]
      * }}}
      */
    @HotPath
    def <=(num: Array[Int]): Array[Boolean] =
      logicalIdx(VectorOperators.LE, num)

    /** Whether each element is greater than the matching element of `num`. On the JVM only.
      *
      * As with `=:=`, the lengths are not checked.
      *
      * {{{
      * Array(1, 5, 9) > Array(4, 5, 6) // => [false, false, true]
      * }}}
      */
    @HotPath
    def >(num: Array[Int]): Array[Boolean] =
      logicalIdx(VectorOperators.GT, num)

    /** Whether each element is at least the matching element of `num`. On the JVM only.
      *
      * As with `=:=`, the lengths are not checked.
      *
      * {{{
      * Array(1, 5, 9) >= Array(4, 5, 6) // => [false, true, true]
      * }}}
      */
    @HotPath
    def >=(num: Array[Int]): Array[Boolean] =
      logicalIdx(VectorOperators.GE, num)

    // The named aliases are `@Thin` rather than `@HotPath`: now that the operator forms above are emitted, each of
    // these is one real call and carries no loop of its own.
    /** The same as `>=`, by name. On the JVM only.
      *
      * {{{
      * Array(1, 5, 9).gte(Array(4, 5, 6)) // => [false, true, true]
      * }}}
      */
    @Thin
    def gte(num: Array[Int]): Array[Boolean] = >=(num)

    /** The operator for less than or equal, by name. On the JVM only.
      *
      * {{{
      * Array(1, 5, 9).lte(Array(4, 5, 6)) // => [true, true, false]
      * }}}
      */
    @Thin
    def lte(num: Array[Int]): Array[Boolean] = <=(num)

    /** The operator for less than, by name. On the JVM only.
      *
      * {{{
      * Array(1, 5, 9).lt(Array(4, 5, 6)) // => [true, false, false]
      * }}}
      */
    @Thin
    def lt(num: Array[Int]): Array[Boolean] = <(num)

    /** The same as `>`, by name. On the JVM only.
      *
      * {{{
      * Array(1, 5, 9).gt(Array(4, 5, 6)) // => [false, false, true]
      * }}}
      */
    @Thin
    def gt(num: Array[Int]): Array[Boolean] = >(num)

    /** Compares matching elements of two arrays. The loop behind the comparisons with an array, which are simpler to
      * use.
      *
      * {{{
      * import jdk.incubator.vector.VectorOperators
      * Array(1, 5, 9).logicalIdx(VectorOperators.GT, Array(4, 5, 6)) // => [false, false, true]
      * }}}
      *
      * @param op
      *   one of `EQ`, `NE`, `LT`, `LE`, `GT` and `GE`, written out at the call. Anything else does not compile.
      * @param vec2
      *   must be at least as long as this array, which is not checked
      */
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
    /** Whether each element equals `num`.
      *
      * {{{
      * Array(1, 5, 9) =:= 5 // => [false, true, false]
      * }}}
      */
    @HotPath
    def =:=(num: Int): Array[Boolean] =
      logicalIdx(VectorOperators.EQ, num)

    /** Whether each element differs from `num`. On the JVM only. It has the lowest precedence of any operator, so put
      * it in brackets before combining it.
      *
      * {{{
      * Array(1, 5, 9) !:= 5 // => [true, false, true]
      * val a = Array(1, 5, 9)
      * (a !:= 5) && (a < 9) // => [true, false, false]
      * }}}
      */
    @HotPath
    def !:=(num: Int): Array[Boolean] =
      logicalIdx(VectorOperators.NE, num)

    /** Whether each element is less than `num`.
      *
      * {{{
      * Array(1, 5, 9) < 5 // => [true, false, false]
      * }}}
      */
    @HotPath
    def <(num: Int): Array[Boolean] =
      logicalIdx(VectorOperators.LT, num)

    /** Whether each element is at most `num`.
      *
      * {{{
      * Array(1, 5, 9) <= 5 // => [true, true, false]
      * }}}
      */
    @HotPath
    def <=(num: Int): Array[Boolean] =
      logicalIdx(VectorOperators.LE, num)

    /** Whether each element is greater than `num`.
      *
      * {{{
      * Array(1, 5, 9) > 5 // => [false, false, true]
      * }}}
      */
    @HotPath
    def >(num: Int): Array[Boolean] =
      logicalIdx(VectorOperators.GT, num)

    /** Whether each element is at least `num`.
      *
      * {{{
      * Array(1, 5, 9) >= 5 // => [false, true, true]
      * }}}
      */
    @HotPath
    def >=(num: Int): Array[Boolean] =
      logicalIdx(VectorOperators.GE, num)

    /** The same as `>=`, by name. On the JVM only.
      *
      * {{{
      * Array(1, 5, 9).gte(5) // => [false, true, true]
      * }}}
      */
    @Thin
    def gte(num: Int): Array[Boolean] = >=(num)

    /** The operator for less than or equal, by name. On the JVM only.
      *
      * {{{
      * Array(1, 5, 9).lte(5) // => [true, true, false]
      * }}}
      */
    @Thin
    def lte(num: Int): Array[Boolean] = <=(num)

    /** The operator for less than, by name. On the JVM only.
      *
      * {{{
      * Array(1, 5, 9).lt(5) // => [true, false, false]
      * }}}
      */
    @Thin
    def lt(num: Int): Array[Boolean] = <(num)

    /** The same as `>`, by name. On the JVM only.
      *
      * {{{
      * Array(1, 5, 9).gt(5) // => [false, false, true]
      * }}}
      */
    @Thin
    def gt(num: Int): Array[Boolean] = >(num)

    /** Compares every element with `num`. The loop behind the comparisons with a number, which are simpler to use.
      *
      * {{{
      * import jdk.incubator.vector.VectorOperators
      * Array(1, 5, 9).logicalIdx(VectorOperators.GT, 5) // => [false, false, true]
      * }}}
      *
      * @param op
      *   one of `EQ`, `NE`, `LT`, `LE`, `GT` and `GE`, written out at the call. Anything else does not compile.
      */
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

    /** The difference between each element and the one before it. The first element is kept as it is.
      *
      * The result has the same length as the array, and its running total is the original array. Differences wrap on
      * overflow.
      *
      * Caveat: an empty array currently throws an `ArrayIndexOutOfBoundsException` on the JVM and Native, and is
      * undefined behaviour on JS.
      *
      * {{{
      * Array(3, 5, 4, 9).increments // => [3, 2, -1, 5]
      * }}}
      */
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

    /** Repeats each position, counted from one, as many times as the count found there.
      *
      * A count of zero leaves its position out. Positions start at 1, so subtract 1 before using them as array indices.
      *
      * {{{
      * Array(2, 0, 3).countsToIdx // => [1, 1, 3, 3, 3]
      * Array(2, 0, 3).countsToIdx - 1 // => [0, 0, 2, 2, 2]
      * }}}
      *
      * Caveat: the counts are not checked. A negative count, or a total too large for an `Int`, throws an
      * `ArrayIndexOutOfBoundsException` or a `NegativeArraySizeException` on the JVM and Native, and is undefined
      * behaviour on JS.
      */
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

    /** The sum of the elements, as an `Int`. Zero for an empty array. On the JVM only.
      *
      * Caveat: a total too large for an `Int` wraps, without an error. [[mean]] adds up in `Double`, so it does not.
      *
      * {{{
      * Array(1, 2, 3, 4).sumSIMD // => 10
      * Array(Int.MaxValue, 1).sumSIMD // => -2147483648
      * }}}
      */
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
    /** The arithmetic mean, as a `Double`. NaN for an empty array.
      *
      * The sum is accumulated in `Double`, so it cannot overflow, and it is exact while it is below 2^53.
      *
      * {{{
      * Array(1, 2, 4, 7).mean // => 3.5
      * Array(Int.MaxValue, Int.MaxValue).mean == Int.MaxValue.toDouble // => true
      * }}}
      */
    @Thin
    def mean: Double =
      // Not `sumSIMD`, which overflows if the sum does not fit in an `Int`.
      StridedReductions.sumInDouble(vec, 0, vec.length, 1) / vec.length
    end mean

    /** The population variance: the mean squared deviation from the mean. NaN for an empty array.
      *
      * Pass `VarianceMode.Sample` to divide by `n - 1` instead of `n`.
      *
      * {{{
      * Array(2, 4, 4, 4, 5, 5, 7, 9).variance // => 4.0
      * }}}
      */
    @Thin
    def variance: Double = variance(VarianceMode.Population)

    /** The variance, with a choice of divisor.
      *
      * {{{
      * val a = Array(1, 3, 5)
      * a.variance(VarianceMode.Sample) // => 4.0
      * a.variance(VarianceMode.Population) == 8.0 / 3.0 // => true
      * Array(5).variance(VarianceMode.Sample).isNaN // => true
      * }}}
      *
      * Caveat: for an empty array, `Sample` currently gives a zero (-0.0) instead of NaN.
      *
      * `@Thin` now that [[vecxt.MeanAndVariance]] has replaced the named tuple — see the history on
      * `doublearrays.variance(mode)`, where C3 measured the tuple-destructuring version at 37 bytes against a 35-byte
      * `MaxInlineSize`.
      *
      * Not `@AllocFree`, unlike the `doublearrays` twin. The `intarrays` copy of `meanAndVarianceTwoPass` used to
      * allocate a scratch buffer per call; it no longer does, but this path has not been measured by D1 since, so the
      * annotation waits for that measurement.
      *
      * @param mode
      *   `Population` divides by the number of elements, `n`. `Sample` divides by `n - 1`, so it gives NaN for a single
      *   element
      */
    @Thin
    def variance(mode: VarianceMode): Double =
      meanAndVariance(mode).variance

    /** The mean and the population variance together, which is cheaper than asking for each in turn.
      *
      * {{{
      * val s = Array(2, 4, 4, 4, 5, 5, 7, 9).meanAndVariance
      * s.mean // => 5.0
      * s.variance // => 4.0
      * }}}
      */
    @Thin
    def meanAndVariance: MeanAndVariance =
      meanAndVariance(VarianceMode.Population)

    /** The mean and the variance together, with a choice of divisor for the variance.
      *
      * {{{
      * val s = Array(1, 3, 5).meanAndVariance(VarianceMode.Sample)
      * s.mean // => 3.0
      * s.variance // => 4.0
      * }}}
      *
      * @param mode
      *   `Population` divides by the number of elements, `n`. `Sample` divides by `n - 1`
      */
    @Thin
    def meanAndVariance(mode: VarianceMode): MeanAndVariance =
      meanAndVarianceTwoPass(mode)
    end meanAndVariance

    /** The implementation of `meanAndVariance(mode)`, which is the name to use. This one exists on the JVM only.
      *
      * {{{
      * Array(1, 3, 5).meanAndVarianceTwoPass(VarianceMode.Sample).variance // => 4.0
      * }}}
      *
      * Two-pass variance. The squared-deviation pass is scalar with four independent `Double` accumulators.
      *
      * It replaced a SIMD loop that copied each group of Ints into a per-call `Array[Double]` scratch buffer to widen
      * them into `Double` lanes. That loop was bound by the scalar copy, not the FMA, and the buffer made every call
      * allocate. This one allocates nothing and breaks the FMA dependency chain.
      */
    def meanAndVarianceTwoPass(mode: VarianceMode): MeanAndVariance =
      val μ = vec.mean
      val n = vec.length
      val bound4 = n - (n % 4)
      var a0 = 0.0
      var a1 = 0.0
      var a2 = 0.0
      var a3 = 0.0
      var i = 0
      while i < bound4 do
        val d0 = vec(i).toDouble - μ
        val d1 = vec(i + 1).toDouble - μ
        val d2 = vec(i + 2).toDouble - μ
        val d3 = vec(i + 3).toDouble - μ
        a0 = Math.fma(d0, d0, a0)
        a1 = Math.fma(d1, d1, a1)
        a2 = Math.fma(d2, d2, a2)
        a3 = Math.fma(d3, d3, a3)
        i += 4
      end while

      var sumSqDiff = (a0 + a1) + (a2 + a3)
      while i < n do
        val diff = vec(i).toDouble - μ
        sumSqDiff = Math.fma(diff, diff, sumSqDiff)
        i += 1
      end while

      MeanAndVariance(μ, sumSqDiff / VarianceMode.denominator(n, mode))
    end meanAndVarianceTwoPass

    /** The population standard deviation: the square root of `variance`.
      *
      * {{{
      * Array(2, 4, 4, 4, 5, 5, 7, 9).std // => 2.0
      * }}}
      */
    @Thin
    def std: Double = std(VarianceMode.Population)

    /** The standard deviation, with a choice of divisor for the variance.
      *
      * {{{
      * Array(1, 3, 5).std(VarianceMode.Sample) // => 2.0
      * }}}
      *
      * @param mode
      *   `Population` divides by the number of elements, `n`. `Sample` divides by `n - 1`
      */
    @Thin
    def std(mode: VarianceMode): Double =
      Math.sqrt(vec.variance(mode))

    /** The same as `std`, the population standard deviation.
      *
      * {{{
      * Array(2, 4, 4, 4, 5, 5, 7, 9).stdDev // => 2.0
      * }}}
      */
    @Thin
    def stdDev: Double = stdDev(VarianceMode.Population)

    /** The same as `std(mode)`.
      *
      * {{{
      * Array(1, 3, 5).stdDev(VarianceMode.Sample) // => 2.0
      * }}}
      */
    @Thin
    def stdDev(mode: VarianceMode): Double = std(mode)

    /** The dot product: the sum of the products of matching elements, as an `Int`.
      *
      * Caveat: products and sums too large for an `Int` wrap, without an error.
      *
      * {{{
      * Array(1, 2, 3).dot(Array(4, 5, 6)) // => 32
      * Array(65536, 1).dot(Array(65536, 7)) // => 7
      * Array(1, 2, 3).dot(Array(4, 5)) // throws VectorDimensionMismatch
      * }}}
      *
      * Four independent accumulators, so consecutive multiply-adds do not wait on each other. Integer addition wraps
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
    /** Subtracts matching elements, into a new array. Differences wrap on overflow.
      *
      * {{{
      * Array(5, 7, 9) - Array(1, 2, 3) // => [4, 5, 6]
      * Array(5, 7, 9) - Array(1, 2) // throws VectorDimensionMismatch
      * }}}
      */
    @Thin
    def -(vec2: Array[Int]): Array[Int] =
      dimCheck(vec, vec2)
      val out = vec.clone
      out -= vec2
      out
    end -

    /** Subtracts `scalar` from every element, in place.
      *
      * {{{
      * val a = Array(5, 7, 9)
      * a -= 2
      * a // => [3, 5, 7]
      * }}}
      */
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

    /** Divides every element by `scalar`, into a new `Array[Double]`.
      *
      * This is floating point division: it does not truncate, and dividing by zero gives an infinity or NaN, not an
      * exception.
      *
      * {{{
      * Array(3, 4) / 2.0 // => [1.5, 2.0]
      * Array(1, 0, -1) / 0.0 // => [Infinity, NaN, -Infinity]
      * }}}
      */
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

    /** Divides every element by `scalar`, into a new `Array[Float]`. Dividing by zero gives an infinity or NaN.
      *
      * Caveat: dividing by an `Int` chooses this overload, so it gives `Float` values, and does not truncate as `Int`
      * division would. Each element is first rounded to the nearest `Float`, so one beyond 2^24 may change. Divide by a
      * `Double` to avoid that.
      *
      * {{{
      * Array(3, 4) / 2f // => [1.5, 2.0]
      * Array(3, 4) / 2 // => [1.5, 2.0]
      * (Array(16777217) / 1f)(0).toInt // => 16777216
      * (Array(16777217) / 1.0)(0).toInt // => 16777217
      * }}}
      */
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

    /** Multiplies every element by `scalar`, into a new `Array[Float]`.
      *
      * Caveat: this is the only product of an `Array[Int]` and a number, so multiplying by an `Int` gives `Float`
      * values too, and there is no version for a `Double` variable. Each element is first rounded to the nearest
      * `Float`, so one beyond 2^24 may change.
      *
      * {{{
      * Array(1, 2, 3) * 1.5f // => [1.5, 3.0, 4.5]
      * val doubled: Array[Float] = Array(1, 2, 3) * 2 // => [2.0, 4.0, 6.0]
      * (Array(16777217) * 1f)(0).toInt // => 16777216
      * }}}
      */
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

    /** Subtracts `scalar` from every element, into a new array.
      *
      * There is no `+` for a number: subtract its negative instead.
      *
      * {{{
      * Array(5, 7, 9) - 2 // => [3, 5, 7]
      * }}}
      */
    @Thin
    def -(scalar: Int): Array[Int] =
      val out = vec.clone()
      out -= scalar
      out
    end -

    /** Subtracts matching elements of `vec2`, in place. `vec2` is not changed.
      *
      * {{{
      * val a = Array(5, 7, 9)
      * a -= Array(1, 2, 3)
      * a // => [4, 5, 6]
      * a -= Array(1, 2) // throws VectorDimensionMismatch
      * }}}
      */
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

    /** Adds matching elements, into a new array. Sums wrap on overflow.
      *
      * {{{
      * Array(1, 2, 3) + Array(10, 20, 30) // => [11, 22, 33]
      * Array(Int.MaxValue, 1) + Array(1, 1) // => [-2147483648, 2]
      * Array(1, 2, 3) + Array(10, 20) // throws VectorDimensionMismatch
      * }}}
      */
    @Thin
    def +(vec2: Array[Int]): Array[Int] =
      dimCheck(vec, vec2)
      val out = vec.clone
      out += vec2
      out
    end +

    /** Adds matching elements of `vec2`, in place. `vec2` is not changed.
      *
      * {{{
      * val a = Array(1, 2, 3)
      * a += Array(10, 20, 30)
      * a // => [11, 22, 33]
      * a += Array(10, 20) // throws VectorDimensionMismatch
      * }}}
      */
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

    /** The smallest element.
      *
      * Caveat: an empty array gives `Int.MaxValue`, not an exception.
      *
      * {{{
      * Array(3, -1, 2).minSIMD // => -1
      * Array.empty[Int].minSIMD == Int.MaxValue // => true
      * }}}
      */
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

    /** The largest element.
      *
      * Caveat: an empty array gives `Int.MinValue`, not an exception.
      *
      * {{{
      * Array(3, -1, 2).maxSIMD // => 3
      * Array.empty[Int].maxSIMD == Int.MinValue // => true
      * }}}
      */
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
