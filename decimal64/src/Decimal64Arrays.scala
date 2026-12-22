package vecxt.decimal64

import com.github.plokhotnyuk.jsoniter_scala.decimal64.Decimal64
import jdk.incubator.vector.LongVector
import jdk.incubator.vector.VectorOperators

/** Vector API kernels over `Array[Decimal64]`.
  *
  * `Decimal64` is an opaque `Long`, so an `Array[Decimal64]` already is a `long[]` at runtime.
  *
  * Layout of a finite value whose significand is below 2^53, called "small" here: 1 sign bit, 10 exponent bits, 53
  * significand bits. Larger significands, infinities and NaNs all have the two bits of `LargeMask` set.
  */
object Decimal64Arrays:
  private final val Species = LongVector.SPECIES_PREFERRED
  private final val Lanes = Species.length()

  private final val SignMask = 0x8000000000000000L
  private final val LargeMask = 0x6000000000000000L
  private final val ExponentMask = 0x7fe0000000000000L
  private final val SignificandMask = 0x1fffffffffffffL
  private final val ExponentShift = 53

  /** Positive zero with scale 0, the canonical zero. */
  private final val Zero = 0x31c0000000000000L

  /** Keeps sums of significands far from overflow: 512 * 2^53 = 2^62. */
  private final val BlockSize = 512

  /** The largest power of 10 below 2^53 is 10^15. */
  private final val MaxRescale = 15

  /** Indexed by the distance between any two exponents: the factor to rescale a significand, and the largest
    * significand for which the product stays below 2^53. Beyond `MaxRescale` both are 0, so only zeros pass.
    */
  private final val Pow10s: Array[Long] = Array.tabulate(1024)(d => if d <= MaxRescale then pow10(d) else 0L)
  private final val RescaleLimits: Array[Long] =
    Array.tabulate(1024)(d => if d <= MaxRescale then SignificandMask / pow10(d) else 0L)

  private def pow10(n: Int): Long = (0 until n).foldLeft(1L)((p, _) => p * 10L)

  extension (xs: Array[Decimal64])
    /** The same array seen as raw bits, without copying. */
    private[decimal64] def bits: Array[Long] = xs.asInstanceOf[Array[Long]]

    /** Sum of all elements, canonized; zero for an empty array.
      *
      * Bit for bit the result of `xs.foldLeft(Decimal64.fromInt(0))(_ + _)`, including where that rounds. Blocks whose
      * elements share one exponent (e.g. a column of amounts in cents) are added with SIMD. Blocks of nearby exponents
      * (e.g. the same amounts without trailing zeros) are rescaled to the smallest one first. Blocks in which a partial
      * sum could round are added with `+`.
      */
    def sum: Decimal64 =
      val arr = xs.bits
      var acc = Zero
      var i = 0
      while i < arr.length do
        val end = Math.min(i + BlockSize, arr.length)
        acc = addBlock(acc, arr, i, end)
        i = end
      end while
      Decimal64.fromUnderlying(acc)
    end sum
  end extension

  /** `acc` plus the elements in `[from, until)`, which must not be empty nor longer than `BlockSize`. */
  private def addBlock(acc: Long, arr: Array[Long], from: Int, until: Int): Long =
    val exponent = arr(from) & ExponentMask
    if (exponent & LargeMask) == LargeMask then addBlockScalar(acc, arr, from, until)
    else
      var signedV = LongVector.zero(Species) // sum of signed significands
      var magnitudeV = LongVector.zero(Species) // sum of absolute significands
      var differenceV = LongVector.zero(Species) // exponent bits are set if any exponent differs
      val vectorEnd = from + Species.loopBound(until - from)
      var i = from
      while i < vectorEnd do
        val x = LongVector.fromArray(Species, arr, i)
        val m = x.and(SignificandMask)
        val s = x.lanewise(VectorOperators.ASHR, 63)
        signedV = signedV.add(m.lanewise(VectorOperators.XOR, s).sub(s))
        magnitudeV = magnitudeV.add(m)
        differenceV = differenceV.or(x.lanewise(VectorOperators.XOR, exponent))
        i += Lanes
      end while
      var signed = signedV.reduceLanes(VectorOperators.ADD)
      var magnitude = magnitudeV.reduceLanes(VectorOperators.ADD)
      var difference = differenceV.reduceLanes(VectorOperators.OR)
      while i < until do
        val x = arr(i)
        val m = x & SignificandMask
        val s = x >> 63
        signed += (m ^ s) - s
        magnitude += m
        difference |= x ^ exponent
        i += 1
      end while

      if (difference & ExponentMask) == 0L && isExact(acc, exponent, magnitude) then
        canonicalSum(signed + inUnitsOf(acc, exponent), exponent)
      else if magnitude > SignificandMask then addBlockScalar(acc, arr, from, until) // rescaling only increases it
      else addBlockRescaled(acc, arr, from, until)
      end if
    end if
  end addBlock

  /** As `addBlock`, for elements with different exponents: rescales them, and `acc`, to the smallest exponent. */
  private def addBlockRescaled(acc: Long, arr: Array[Long], from: Int, until: Int): Long =
    var minV = LongVector.broadcast(Species, if acc == Zero then ExponentMask else acc & ExponentMask)
    val vectorEnd = from + Species.loopBound(until - from)
    var i = from
    while i < vectorEnd do
      minV = minV.min(LongVector.fromArray(Species, arr, i).and(ExponentMask))
      i += Lanes
    end while
    var exponent = minV.reduceLanes(VectorOperators.MIN)
    while i < until do
      exponent = Math.min(exponent, arr(i) & ExponentMask)
      i += 1
    end while

    // Scalar, because it needs a table lookup and a 64-bit multiplication per lane.
    var signed = 0L
    var magnitude = 0L
    var invalid = 0L // negative if any element isn't small, or is too large to rescale
    i = from
    while i < until do
      val x = arr(i)
      val m = x & SignificandMask
      val s = x >> 63
      val distance = (((x & ExponentMask) - exponent) >>> ExponentShift).toInt
      val rescaled = m * Pow10s(distance)
      signed += (rescaled ^ s) - s
      magnitude += rescaled
      invalid |= (RescaleLimits(distance) - m) | ((x << 1) & (x << 2))
      i += 1
    end while

    // If `invalid` isn't set, then `magnitude` didn't overflow: it is at most 512 * 2^53
    if invalid >= 0L && isExact(acc, exponent, magnitude) then canonicalSum(signed + inUnitsOf(acc, exponent), exponent)
    else addBlockScalar(acc, arr, from, until)
    end if
  end addBlockRescaled

  private def canonicalSum(total: Long, exponent: Long): Long =
    Decimal64.toUnderlying(
      Decimal64.fromUnderlying((total & SignMask) | exponent | Math.abs(total)).canonize()
    )

  /** Whether elements with this exponent and this sum of absolute significands can be added to the canonical `acc` in
    * any order without rounding: every partial sum is then a multiple of 10^exponent below 2^53 units.
    */
  private def isExact(acc: Long, exponent: Long, magnitude: Long): Boolean =
    if magnitude > SignificandMask then false
    else if acc == Zero then true
    else if (acc & LargeMask) == LargeMask then false
    else
      val k = ((acc & ExponentMask) - exponent) >> ExponentShift
      k >= 0 && k <= MaxRescale && (acc & SignificandMask) <= (SignificandMask - magnitude) / Pow10s(k.toInt)

  /** Signed significand of `acc` rescaled to the given exponent. Requires `isExact`. */
  private def inUnitsOf(acc: Long, exponent: Long): Long =
    if acc == Zero then 0L
    else
      val m = (acc & SignificandMask) * Pow10s((((acc & ExponentMask) - exponent) >> ExponentShift).toInt)
      if acc < 0L then -m else m
      end if

  private def addBlockScalar(acc: Long, arr: Array[Long], from: Int, until: Int): Long =
    var sum = Decimal64.fromUnderlying(acc)
    var i = from
    while i < until do
      sum = sum + Decimal64.fromUnderlying(arr(i))
      i += 1
    end while
    Decimal64.toUnderlying(sum)
  end addBlockScalar
end Decimal64Arrays
