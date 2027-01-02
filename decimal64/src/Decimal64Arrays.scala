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

  /** The powers of 10 that a `Double` represents exactly. */
  private final val DoublePow10s: Array[Double] = Array.tabulate(23)(n => s"1e$n".toDouble)

  /** Exponent field of a value with scale 0. */
  private final val Bias = 398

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

    /** The greatest element by `Decimal64`'s ordering, canonized. As in that ordering, NaN is greater than anything
      * else.
      */
    def max: Decimal64 = extremum(xs, isMax = true)

    /** The least element by `Decimal64`'s ordering, canonized. As in that ordering, NaN is greater than anything else,
      * so it is returned only if there is nothing else.
      */
    def min: Decimal64 = extremum(xs, isMax = false)

    /** Sum of products. Bit for bit the result of folding `acc + x * y` from zero, including where that rounds. */
    def dot(ys: Array[Decimal64]): Decimal64 =
      require(xs.length == ys.length, s"dot needs arrays of the same length, got ${xs.length} and ${ys.length}")
      val a = xs.bits
      val b = ys.bits
      val bufferA = new Array[Long](Math.min(a.length, BlockSize))
      val bufferB = new Array[Long](bufferA.length)
      var acc = Zero
      var i = 0
      while i < a.length do
        val end = Math.min(i + BlockSize, a.length)
        acc = addProducts(acc, a, b, i, end, bufferA, bufferB)
        i = end
      end while
      Decimal64.fromUnderlying(acc)
    end dot

    /** Elementwise sum, numerically equal (`===`) to `Decimal64`'s, but not always the same bits: trailing zeros may be
      * kept, so that cents plus cents are cents (1.05 + 1.05 is 2.10, not 2.1). That avoids a search for trailing zeros
      * per element, and keeps one exponent per array, which the kernels here need to be fast. Use `canonize` on
      * elements whose bits matter.
      */
    def +(ys: Array[Decimal64]): Array[Decimal64] = addAll(xs, ys, negate = false)

    /** Elementwise difference. Keeps trailing zeros as `+` does. */
    def -(ys: Array[Decimal64]): Array[Decimal64] = addAll(xs, ys, negate = true)

    /** Elementwise numeric comparison. As for `Decimal64`, comparing with NaN is always false. */
    def <(y: Decimal64): Array[Boolean] = compareAll(xs, y, Less)
    def <=(y: Decimal64): Array[Boolean] = compareAll(xs, y, LessOrEqual)
    def >(y: Decimal64): Array[Boolean] = compareAll(xs, y, Greater)
    def >=(y: Decimal64): Array[Boolean] = compareAll(xs, y, GreaterOrEqual)

    /** The nearest `Double` to each element, the same as `Decimal64.toDouble`. */
    def toDoubleArray: Array[Double] =
      val arr = xs.bits
      val out = new Array[Double](arr.length)
      var i = 0
      while i < arr.length do
        val end = Math.min(i + BlockSize, arr.length)
        blockToDouble(arr, i, end, out)
        i = end
      end while
      out
    end toDoubleArray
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
    val exponent = minExponent(if acc == Zero then ExponentMask else acc & ExponentMask, arr, from, until)

    // Scalar, because it needs a table lookup and a 64-bit multiplication per lane.
    var signed = 0L
    var magnitude = 0L
    var invalid = 0L // negative if any element isn't small, or is too large to rescale
    var i = from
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

  /** The smallest exponent bits among the elements and `start`. */
  private def minExponent(start: Long, arr: Array[Long], from: Int, until: Int): Long =
    var minV = LongVector.broadcast(Species, start)
    val vectorEnd = from + Species.loopBound(until - from)
    var i = from
    while i < vectorEnd do
      minV = minV.min(LongVector.fromArray(Species, arr, i).and(ExponentMask))
      i += Lanes
    end while
    var least = minV.reduceLanes(VectorOperators.MIN)
    while i < until do
      least = Math.min(least, arr(i) & ExponentMask)
      i += 1
    end while
    least
  end minExponent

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

  /** Writes the block to `buffer` as signed significands of one common exponent, each below 2^53 in absolute value.
    *
    * @return
    *   the exponent bits, or -1 if the block has large or non-finite elements, or exponents too far apart
    */
  private def rescaleBlock(arr: Array[Long], from: Int, until: Int, buffer: Array[Long]): Long =
    val exponent = unpackBlock(arr, from, until, buffer)
    if exponent >= 0L then exponent else rescaleMixedBlock(arr, from, until, buffer)
    end if
  end rescaleBlock

  /** As `rescaleBlock`, but also gives up (returns -1) if the exponents differ at all. For operations that upstream
    * does about as fast as rescaling.
    */
  private def unpackBlock(arr: Array[Long], from: Int, until: Int, buffer: Array[Long]): Long =
    val n = until - from
    val exponent = arr(from) & ExponentMask
    if (exponent & LargeMask) != LargeMask then
      var differenceV = LongVector.zero(Species)
      val vectorEnd = Species.loopBound(n)
      var i = 0
      while i < vectorEnd do
        val x = LongVector.fromArray(Species, arr, from + i)
        val s = x.lanewise(VectorOperators.ASHR, 63)
        x.and(SignificandMask).lanewise(VectorOperators.XOR, s).sub(s).intoArray(buffer, i)
        differenceV = differenceV.or(x.lanewise(VectorOperators.XOR, exponent))
        i += Lanes
      end while
      var difference = differenceV.reduceLanes(VectorOperators.OR)
      while i < n do
        val x = arr(from + i)
        val s = x >> 63
        buffer(i) = ((x & SignificandMask) ^ s) - s
        difference |= x ^ exponent
        i += 1
      end while
      if (difference & ExponentMask) == 0L then exponent else -1L
      end if
    else -1L
    end if
  end unpackBlock

  private def rescaleMixedBlock(arr: Array[Long], from: Int, until: Int, buffer: Array[Long]): Long =
    val exponent = minExponent(ExponentMask, arr, from, until)
    var invalid = 0L // negative if any element isn't small, or is too large to rescale
    var i = from
    while i < until do
      val x = arr(i)
      val m = x & SignificandMask
      val s = x >> 63
      val distance = (((x & ExponentMask) - exponent) >>> ExponentShift).toInt
      buffer(i - from) = ((m * Pow10s(distance)) ^ s) - s
      invalid |= (RescaleLimits(distance) - m) | ((x << 1) & (x << 2))
      i += 1
    end while
    if invalid >= 0L then exponent else -1L
    end if
  end rescaleMixedBlock

  private def addAll(xs: Array[Decimal64], ys: Array[Decimal64], negate: Boolean): Array[Decimal64] =
    require(xs.length == ys.length, s"arrays must have the same length, got ${xs.length} and ${ys.length}")
    val a = xs.bits
    val b = ys.bits
    val out = new Array[Decimal64](a.length)
    val bufferA = new Array[Long](Math.min(a.length, BlockSize))
    val bufferB = new Array[Long](bufferA.length)
    val signOfB = if negate then SignMask else 0L
    var i = 0
    while i < a.length do
      val end = Math.min(i + BlockSize, a.length)
      val exponentA = rescaleBlock(a, i, end, bufferA)
      val exponentB = if exponentA < 0L then -1L else rescaleBlock(b, i, end, bufferB)
      val exponent = Math.min(exponentA, exponentB)
      val done = exponent >= 0L &&
        multiplyBlock(bufferA, end - i, (exponentA - exponent) >>> ExponentShift) &&
        multiplyBlock(bufferB, end - i, (exponentB - exponent) >>> ExponentShift) &&
        addBuffers(bufferA, bufferB, end - i, negate, exponent, out.bits, i)
      if !done then
        var j = i
        while j < end do
          out(j) = xs(j) + Decimal64.fromUnderlying(b(j) ^ signOfB)
          j += 1
        end while
      end if
      i = end
    end while
    out
  end addAll

  /** Multiplies by 10^distance in place.
    *
    * @return
    *   false if a result isn't below 2^53
    */
  private def multiplyBlock(buffer: Array[Long], n: Int, distance: Long): Boolean =
    if distance == 0L then true
    else
      val pow = Pow10s(distance.toInt)
      val limit = RescaleLimits(distance.toInt)
      var invalid = 0L
      var i = 0
      while i < n do
        val m = buffer(i)
        invalid |= limit - Math.abs(m)
        buffer(i) = m * pow
        i += 1
      end while
      invalid >= 0L
  end multiplyBlock

  /** Writes sums or differences with the given exponent.
    *
    * @return
    *   false if a result isn't below 2^53
    */
  private def addBuffers(
      a: Array[Long],
      b: Array[Long],
      n: Int,
      negate: Boolean,
      exponent: Long,
      out: Array[Long],
      offset: Int
  ): Boolean =
    val sign = if negate then -1L else 0L
    val limitV = LongVector.broadcast(Species, SignificandMask)
    var invalidV = LongVector.zero(Species)
    val vectorEnd = Species.loopBound(n)
    var i = 0
    while i < vectorEnd do
      val y = LongVector.fromArray(Species, b, i).lanewise(VectorOperators.XOR, sign).sub(sign)
      val sum = LongVector.fromArray(Species, a, i).add(y)
      val m = sum.abs()
      sum.and(SignMask).or(exponent).or(m).intoArray(out, offset + i)
      invalidV = invalidV.or(limitV.sub(m))
      i += Lanes
    end while
    var invalid = invalidV.reduceLanes(VectorOperators.OR)
    while i < n do
      val sum = a(i) + ((b(i) ^ sign) - sign)
      val m = Math.abs(sum)
      out(offset + i) = (sum & SignMask) | exponent | m
      invalid |= SignificandMask - m
      i += 1
    end while
    invalid >= 0L
  end addBuffers

  private def extremum(xs: Array[Decimal64], isMax: Boolean): Decimal64 =
    val arr = xs.bits
    if arr.length == 0 then throw new NoSuchElementException("no extremum of an empty array")
    end if
    val buffer = new Array[Long](Math.min(arr.length, BlockSize))
    var best = xs(0)
    var i = 0
    while i < arr.length do
      val end = Math.min(i + BlockSize, arr.length)
      val exponent = rescaleBlock(arr, i, end, buffer)
      if exponent >= 0L then
        val m = if isMax then maxOf(buffer, end - i) else minOf(buffer, end - i)
        best = pick(best, Decimal64.fromUnderlying((m & SignMask) | exponent | Math.abs(m)), isMax)
      else
        while i < end do
          best = pick(best, xs(i), isMax)
          i += 1
        end while
      end if
      i = end
    end while
    best.canonize()
  end extremum

  /** The greater or lesser of two values. Faster than `compareTo`, but `<` and `>` are false for NaNs, which are the
    * greatest values.
    */
  private def pick(best: Decimal64, x: Decimal64, isMax: Boolean): Decimal64 =
    val isBetter = if isMax then Decimal64.>(x)(best) || isNaN(x) else Decimal64.<(x)(best) || isNaN(best)
    if isBetter then x else best
    end if
  end pick

  private def isNaN(x: Decimal64): Boolean = (Decimal64.toUnderlying(x) & 0x7c00000000000000L) == 0x7c00000000000000L

  private def maxOf(buffer: Array[Long], n: Int): Long =
    var bestV = LongVector.broadcast(Species, Long.MinValue)
    val vectorEnd = Species.loopBound(n)
    var i = 0
    while i < vectorEnd do
      bestV = bestV.max(LongVector.fromArray(Species, buffer, i))
      i += Lanes
    end while
    var best = bestV.reduceLanes(VectorOperators.MAX)
    while i < n do
      best = Math.max(best, buffer(i))
      i += 1
    end while
    best
  end maxOf

  private def minOf(buffer: Array[Long], n: Int): Long =
    var bestV = LongVector.broadcast(Species, Long.MaxValue)
    val vectorEnd = Species.loopBound(n)
    var i = 0
    while i < vectorEnd do
      bestV = bestV.min(LongVector.fromArray(Species, buffer, i))
      i += Lanes
    end while
    var best = bestV.reduceLanes(VectorOperators.MIN)
    while i < n do
      best = Math.min(best, buffer(i))
      i += 1
    end while
    best
  end minOf

  private def addProducts(
      acc: Long,
      a: Array[Long],
      b: Array[Long],
      from: Int,
      until: Int,
      bufferA: Array[Long],
      bufferB: Array[Long]
  ): Long =
    val exponentA = rescaleBlock(a, from, until, bufferA)
    val exponentB = if exponentA < 0L then -1L else rescaleBlock(b, from, until, bufferB)
    val n = until - from
    // The exponent of the products, in the range of small values if they can be exact
    val e = (exponentA >> ExponentShift) + (exponentB >> ExponentShift) - Bias
    if exponentB >= 0L && e >= 0L && e < 768L && productsFit(bufferA, bufferB, n) then
      var signed = 0L
      var magnitude = 0L
      var i = 0
      while i < n do
        val product = bufferA(i) * bufferB(i)
        signed += product
        magnitude += Math.abs(product)
        i += 1
      end while
      val exponent = e << ExponentShift
      if isExact(acc, exponent, magnitude) then canonicalSum(signed + inUnitsOf(acc, exponent), exponent)
      else addProductsScalar(acc, a, b, from, until)
      end if
    else addProductsScalar(acc, a, b, from, until)
    end if
  end addProducts

  /** Whether all products are certainly below 2^53, judged by the bit lengths of the largest factors. A block's sum of
    * products is then below 2^62.
    */
  private def productsFit(a: Array[Long], b: Array[Long], n: Int): Boolean =
    var bitsA = LongVector.zero(Species)
    var bitsB = LongVector.zero(Species)
    val vectorEnd = Species.loopBound(n)
    var i = 0
    while i < vectorEnd do
      bitsA = bitsA.or(LongVector.fromArray(Species, a, i).abs())
      bitsB = bitsB.or(LongVector.fromArray(Species, b, i).abs())
      i += Lanes
    end while
    var allA = bitsA.reduceLanes(VectorOperators.OR)
    var allB = bitsB.reduceLanes(VectorOperators.OR)
    while i < n do
      allA |= Math.abs(a(i))
      allB |= Math.abs(b(i))
      i += 1
    end while
    java.lang.Long.numberOfLeadingZeros(allA) + java.lang.Long.numberOfLeadingZeros(allB) >= 128 - ExponentShift
  end productsFit

  private def addProductsScalar(acc: Long, a: Array[Long], b: Array[Long], from: Int, until: Int): Long =
    var sum = Decimal64.fromUnderlying(acc)
    var i = from
    while i < until do
      sum = sum + Decimal64.fromUnderlying(a(i)) * Decimal64.fromUnderlying(b(i))
      i += 1
    end while
    Decimal64.toUnderlying(sum)
  end addProductsScalar

  private final val Less = 0
  private final val LessOrEqual = 1
  private final val Greater = 2
  private final val GreaterOrEqual = 3

  private def compareAll(xs: Array[Decimal64], y: Decimal64, op: Int): Array[Boolean] =
    val arr = xs.bits
    val out = new Array[Boolean](arr.length)
    val buffer = new Array[Long](Math.min(arr.length, BlockSize))
    val threshold = Decimal64.toUnderlying(y.canonize())
    val isFinite = (threshold & 0x7800000000000000L) != 0x7800000000000000L
    var i = 0
    while i < arr.length do
      val end = Math.min(i + BlockSize, arr.length)
      val exponent = if isFinite then unpackBlock(arr, i, end, buffer) else -1L
      if exponent >= 0L then
        // For integers `v < y` is `v <= ceil(y) - 1`, and `v <= y` is `v <= floor(y)`; the others are their negations
        val strict = op == Less || op == GreaterOrEqual
        val bound =
          if strict then -floorInUnitsOf(threshold ^ SignMask, exponent) - 1L
          else floorInUnitsOf(threshold, exponent)
        compareBlock(buffer, end - i, bound, op == Greater || op == GreaterOrEqual, out, i)
      else
        while i < end do
          out(i) = compareOne(xs(i), y, op)
          i += 1
        end while
      end if
      i = end
    end while
    out
  end compareAll

  private def compareOne(x: Decimal64, y: Decimal64, op: Int): Boolean =
    op match
      case Less        => Decimal64.<(x)(y)
      case LessOrEqual => Decimal64.<=(x)(y)
      case Greater     => Decimal64.>(x)(y)
      case _           => Decimal64.>=(x)(y)

  /** `buffer(i) <= bound`, negated if requested. */
  private def compareBlock(
      buffer: Array[Long],
      n: Int,
      bound: Long,
      negate: Boolean,
      out: Array[Boolean],
      offset: Int
  ): Unit =
    var i = 0
    while i < n do
      out(offset + i) = (buffer(i) <= bound) != negate
      i += 1
    end while
  end compareBlock

  /** Greatest integer not above the finite, canonized `y` in units of 10^exponent, clamped to ±2^53: beyond that, all
    * rescaled significands compare the same.
    */
  private def floorInUnitsOf(y: Long, exponent: Long): Long =
    val isLarge = (y & LargeMask) == LargeMask
    val m = if isLarge then (y & 0x7ffffffffffffL) | 0x20000000000000L else y & SignificandMask
    val e = if isLarge then (y >>> 51) & 0x3ffL else (y >>> ExponentShift) & 0x3ffL
    val distance = (e - (exponent >>> ExponentShift)).toInt
    if m == 0L then 0L
    else if distance >= 0 then
      val rescaled = if m > RescaleLimits(distance) then 1L << 53 else m * Pow10s(distance)
      if y < 0L then -rescaled else rescaled
      end if
    else
      val divisor = if distance < -MaxRescale then Long.MaxValue else Pow10s(-distance)
      val signed = if y < 0L then -m else m
      Math.max(-(1L << 53), Math.min(Math.floorDiv(signed, divisor), 1L << 53))
    end if
  end floorInUnitsOf

  private def blockToDouble(arr: Array[Long], from: Int, until: Int, out: Array[Double]): Unit =
    val exponent = arr(from) & ExponentMask
    val scale = Bias - (exponent >>> ExponentShift).toInt
    // The significand and the power are exact doubles, so a single division or multiplication rounds correctly
    var done = false
    if Math.abs(scale) < DoublePow10s.length then
      val pow = DoublePow10s(Math.abs(scale))
      val divide = scale >= 0
      var differenceV = LongVector.zero(Species)
      val vectorEnd = from + Species.loopBound(until - from)
      var i = from
      while i < vectorEnd do
        val x = LongVector.fromArray(Species, arr, i)
        val m = x.and(SignificandMask).convert(VectorOperators.L2D, 0).reinterpretAsDoubles()
        val r = if divide then m.div(pow) else m.mul(pow)
        r.reinterpretAsLongs().or(x.and(SignMask)).reinterpretAsDoubles().intoArray(out, i)
        differenceV = differenceV.or(x.lanewise(VectorOperators.XOR, exponent))
        i += Lanes
      end while
      var difference = differenceV.reduceLanes(VectorOperators.OR)
      while i < until do
        val x = arr(i)
        val m = (x & SignificandMask).toDouble
        val r = if divide then m / pow else m * pow
        out(i) = if x < 0L then -r else r
        difference |= x ^ exponent
        i += 1
      end while
      done = (difference & ExponentMask) == 0L
    end if
    if !done then
      var i = from
      while i < until do
        out(i) = Decimal64.fromUnderlying(arr(i)).toDouble
        i += 1
      end while
    end if
  end blockToDouble
end Decimal64Arrays
