package vecxt.decimal64

import com.github.plokhotnyuk.jsoniter_scala.decimal64.Decimal64
import vecxt.decimal64.Decimal64Arrays.*

import java.math.BigDecimal
import scala.util.Random

class Decimal64ArraysSuite extends munit.FunSuite:

  private val maxSmall = (1L << 53) - 1L
  private val maxSignificand = 9999999999999999L

  /** Around lane counts, block boundaries, and several blocks. */
  private val lengths = (0 to 17) ++ Seq(31, 32, 33, 511, 512, 513, 1023, 1024, 1025, 2000)

  private def dec(unscaled: Long, scale: Int): Decimal64 = Decimal64.fromBigDecimal(BigDecimal.valueOf(unscaled, scale))

  private def fold(xs: Array[Decimal64]): Decimal64 =
    var acc = Decimal64.fromInt(0)
    xs.foreach(x => acc = acc + x)
    acc
  end fold

  private def assertSameBits(actual: Decimal64, expected: Decimal64, clue: => String)(using munit.Location): Unit =
    val (a, e) = (Decimal64.toUnderlying(actual), Decimal64.toUnderlying(expected))
    assert(a == e, f"$clue: $a%x, but upstream gives $e%x")
  end assertSameBits

  /** Every operation against upstream's scalar one, on arrays of many lengths. */
  private def checkAll(name: String)(gen: (Random, Int) => Decimal64): Unit =
    def arrays(seed: Int): Iterator[(Random, Array[Decimal64])] =
      val r = new Random(seed)
      for len <- lengths.iterator; _ <- Iterator.range(0, 50) yield (r, Array.tabulate(len)(i => gen(r, i)))
      end for
    end arrays

    test(s"sum: $name") {
      for (_, xs) <- arrays(42) do assertSameBits(xs.sum, fold(xs), s"length ${xs.length}")
      end for
    }
    test(s"max and min: $name") {
      for (_, xs) <- arrays(43) if xs.nonEmpty do
        val sorted = xs.sorted
        assertSameBits(xs.max, sorted.last.canonize(), s"max, length ${xs.length}")
        assertSameBits(xs.min, sorted.head.canonize(), s"min, length ${xs.length}")
      end for
    }
    test(s"dot: $name") {
      for (r, xs) <- arrays(44) do
        // Small integers, so that products can be exact, or the same kind of values
        val small = r.nextBoolean()
        val ys = Array.tabulate(xs.length)(i => if small then dec(r.nextLong(200L) - 100L, r.nextInt(2)) else gen(r, i))
        var expected = Decimal64.fromInt(0)
        for i <- xs.indices do expected = expected + xs(i) * ys(i)
        end for
        assertSameBits(xs.dot(ys), expected, s"length ${xs.length}")
      end for
    }
    test(s"elementwise + and -: $name") {
      for (r, xs) <- arrays(47) do
        val ys = r.nextInt(3) match
          case 0 => Array.tabulate(xs.length)(i => gen(r, i))
          case 1 => val scale = r.nextInt(6); Array.tabulate(xs.length)(_ => dec(r.nextLong(2000L) - 1000L, scale))
          case _ => xs.reverse
        val (sums, differences) = (xs + ys, xs - ys)
        assert(sums.length == xs.length && differences.length == xs.length)
        for i <- xs.indices do
          // `+` is upstream's here, and always canonized
          assertSameBits(sums(i).canonize(), xs(i) + ys(i), s"+, length ${xs.length}, index $i")
          assertSameBits(differences(i).canonize(), xs(i) - ys(i), s"-, length ${xs.length}, index $i")
        end for
      end for
    }
    test(s"comparisons: $name") {
      for (r, xs) <- arrays(45) do
        val near = if xs.isEmpty then dec(5, 1) else xs(r.nextInt(xs.length))
        val y = r.nextInt(5) match
          case 0 => gen(r, r.nextInt(2000))
          case 1 => near + dec(r.nextLong(3L) - 1L, r.nextInt(6)) // between, or next to, the values
          case 2 => near * dec(1L, r.nextInt(40) - 20)
          case 3 => Decimal64.fromUnderlying(r.nextLong())
          case _ => near
        def check(op: String, actual: Array[Boolean], expected: Decimal64 => Boolean): Unit =
          val i = xs.indices.indexWhere(i => actual(i) != expected(xs(i)))
          assert(actual.length == xs.length && i < 0, s"$op, length ${xs.length}, index $i")
        end check
        check("<", xs < y, x => Decimal64.<(x)(y))
        check("<=", xs <= y, x => Decimal64.<=(x)(y))
        check(">", xs > y, x => Decimal64.>(x)(y))
        check(">=", xs >= y, x => Decimal64.>=(x)(y))
      end for
    }
    test(s"toDoubleArray: $name") {
      import java.lang.Double.doubleToLongBits
      for (_, xs) <- arrays(46) do
        val actual = xs.toDoubleArray
        val i = xs.indices.indexWhere(i => doubleToLongBits(actual(i)) != doubleToLongBits(xs(i).toDouble))
        assert(actual.length == xs.length && i < 0, s"length ${xs.length}, index $i")
      end for
    }
  end checkAll

  test("max and min of an empty array, and different lengths, throw") {
    intercept[NoSuchElementException](Array.empty[Decimal64].max)
    intercept[NoSuchElementException](Array.empty[Decimal64].min)
    intercept[IllegalArgumentException](Array(dec(1, 0)).dot(Array.empty[Decimal64]))
    intercept[IllegalArgumentException](Array(dec(1, 0)) + Array.empty[Decimal64])
  }

  test("Array[Decimal64] is a long[] and is not copied") {
    val xs = Array(dec(110, 2), dec(220, 2))
    assert((xs: Any).isInstanceOf[Array[Long]])
    assert(xs.bits.asInstanceOf[AnyRef] eq xs.asInstanceOf[AnyRef])
  }

  test("empty array sums to zero") {
    assertEquals(Array.empty[Decimal64].sum.toBigDecimal, BigDecimal.ZERO)
  }

  test("elementwise + keeps cents in cents") {
    val sum = Array.fill(5)(dec(105, 2)) + Array.fill(5)(dec(105, 2))
    assertEquals(sum.map(_.toBigDecimal.toString).toSeq, Seq.fill(5)("2.10"))
  }

  test("cents sum exactly, unlike doubles") {
    val xs = Array.fill(1000)(dec(10, 2))
    assertEquals(xs.sum.toBigDecimal.compareTo(BigDecimal.valueOf(100)), 0)
    assert(Array.fill(1000)(0.1).foldLeft(0.0)(_ + _) != 100.0)
  }

  test("exact sums agree with BigDecimal") {
    val r = new Random(1)
    for len <- lengths; scale <- Seq(-369, -5, 0, 2, 398) do
      val unscaled = Array.fill(len)(r.nextLong(2000000000L) - 1000000000L)
      val expected = BigDecimal.valueOf(unscaled.foldLeft(0L)(_ + _), scale)
      assertEquals(unscaled.map(dec(_, scale)).sum.toBigDecimal.compareTo(expected), 0, s"length $len, scale $scale")
    end for
  }

  checkAll("one scale")((r, _) => dec(r.nextLong(200000000L) - 100000000L, 2))
  checkAll("canonized, so mixed exponents")((r, _) => dec(r.nextLong(200000000L) - 100000000L, 2).canonize())
  checkAll("one scale, sums cross 2^53 and round")((r, _) => dec(r.nextLong(maxSmall / 300), 2))
  checkAll("one scale, any significand")((r, _) => dec(r.nextLong(2 * maxSignificand) - maxSignificand, 2))
  checkAll("scale changes between blocks")((r, i) => dec(r.nextLong(20000000L) - 10000000L, i / 512))
  checkAll("scale changes in the other direction")((r, i) => dec(r.nextLong(20000000L) - 10000000L, 4 - i / 512))
  checkAll("blocks far apart in scale")((r, i) => dec(r.nextLong(20000L), if i / 512 % 2 == 0 then -20 else 20))
  checkAll("nearby scales, sums cross 2^53 and round")((r, _) => dec(r.nextLong(20000000000L), r.nextInt(5)))
  checkAll("rescaled significands near 2^53")((r, i) =>
    val d = r.nextInt(17)
    if i % 200 == 3 then dec(Math.max(0L, maxSmall / BigDecimal.TEN.pow(d).longValue + r.nextInt(3) - 1), 2 - d)
    else dec(0L, 2)
    end if
  )
  checkAll("nearby scales with distant zeros")((r, _) =>
    if r.nextInt(5) == 0 then dec(0L, -300) else dec(r.nextLong(2000L) - 1000L, r.nextInt(3))
  )
  checkAll("nearby scales and rare large significands")((r, _) =>
    if r.nextInt(500) == 0 then dec(maxSignificand - r.nextInt(3), 0) else dec(r.nextLong(1000L), r.nextInt(3))
  )
  for scale <- Seq(-23, -22, -21, 21, 22, 23) do
    checkAll(s"scale $scale, any small significand")((r, _) => dec(r.nextLong(2 * maxSmall) - maxSmall, scale))
  end for
  checkAll("a rare odd scale")((r, _) => dec(r.nextLong(2000000L), if r.nextInt(600) == 0 then 3 else 2))
  checkAll("only zeros, of both signs")((r, _) =>
    Decimal64.fromUnderlying(0x31a0000000000000L | (if r.nextBoolean() then Long.MinValue else 0L))
  )
  checkAll("cancellation")((r, i) => dec(if i % 2 == 0 then 12345L else -12345L, 2))
  checkAll("limits of the exponent")((r, i) => dec(r.nextLong(1000L), if i / 512 % 2 == 0 then -369 else 398))
  checkAll("rare infinities and NaNs")((r, _) =>
    r.nextInt(400) match
      case 0 => Decimal64.fromUnderlying(0x7800000000000000L)
      case 1 => Decimal64.fromUnderlying(0xf800000000000000L)
      case 2 => Decimal64.fromUnderlying(0x7c00000000000000L)
      case _ => dec(r.nextLong(1000000L), 2)
  )
  checkAll("arbitrary bits")((r, _) => Decimal64.fromUnderlying(r.nextLong()))
end Decimal64ArraysSuite
