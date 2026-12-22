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

  /** 10^0 to 10^15 */
  private final val Pow10s: Array[Long] = Array.iterate(1L, 16)(_ * 10L)

  extension (xs: Array[Decimal64])
    /** The same array seen as raw bits, without copying. */
    private[decimal64] def bits: Array[Long] = xs.asInstanceOf[Array[Long]]

    /** Sum of all elements, canonized; zero for an empty array.
      *
      * Bit for bit the result of `xs.foldLeft(Decimal64.fromInt(0))(_ + _)`, including where that rounds. Blocks whose
      * elements share one exponent (e.g. a column of amounts in cents) and whose partial sums cannot round are added
      * with SIMD, the rest with `+`.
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
        val total = signed + inUnitsOf(acc, exponent)
        val sum = (total & SignMask) | exponent | Math.abs(total)
        Decimal64.toUnderlying(Decimal64.fromUnderlying(sum).canonize())
      else addBlockScalar(acc, arr, from, until)
      end if
    end if
  end addBlock

  /** Whether elements with this exponent and this sum of absolute significands can be added to the canonical `acc` in
    * any order without rounding: every partial sum is then a multiple of 10^exponent below 2^53 units.
    */
  private def isExact(acc: Long, exponent: Long, magnitude: Long): Boolean =
    if magnitude > SignificandMask then false
    else if acc == Zero then true
    else if (acc & LargeMask) == LargeMask then false
    else
      val k = ((acc & ExponentMask) - exponent) >> ExponentShift
      k >= 0 && k < Pow10s.length && (acc & SignificandMask) <= (SignificandMask - magnitude) / Pow10s(k.toInt)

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
