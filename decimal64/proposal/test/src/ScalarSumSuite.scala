package vecxt.decimal64.proposal

import com.github.plokhotnyuk.jsoniter_scala.decimal64.Decimal64

import java.math.BigDecimal
import scala.util.Random

/** `Decimal64.sum` from `sum.patch` against a fold over `+`, bit for bit. */
class ScalarSumSuite extends munit.FunSuite:

  private def dec(unscaled: Long, scale: Int): Decimal64 = Decimal64.fromBigDecimal(BigDecimal.valueOf(unscaled, scale))

  private def check(name: String)(gen: (Random, Int) => Decimal64): Unit =
    test(name) {
      val r = new Random(42)
      for len <- (0 to 40) ++ Seq(100, 1000); _ <- 0 until 100 do
        val xs = Array.tabulate(len)(i => gen(r, i))
        val expected = Decimal64.toUnderlying(xs.foldLeft(Decimal64.fromInt(0))((a, b) => Decimal64.+(a)(b)))
        val actual = Decimal64.toUnderlying(Decimal64.sum(xs))
        assert(actual == expected, f"length $len: $actual%x, but the fold gives $expected%x")
      end for
    }

  private val max = 9999999999999999L

  check("one scale")((r, _) => dec(r.nextLong(200000000L) - 100000000L, 2))
  check("canonized")((r, _) => dec(r.nextLong(200000000L) - 100000000L, 2).canonize())
  check("sums round after a while")((r, _) => dec(r.nextLong(max / 20), 2))
  check("nearby scales, sums round after a while")((r, _) => dec(r.nextLong(max / 200000), r.nextInt(5)))
  check("any significand")((r, _) => dec(r.nextLong(2 * max) - max, r.nextInt(3)))
  check("sums at the limit of 16 digits")((r, i) => if i == 0 then dec(max - 3, 0) else dec(r.nextLong(3L) - 1L, 0))
  check("small sums rescaled by many digits")((r, _) => dec(r.nextLong(20L) - 10L, r.nextInt(18)))
  // 2^49 * 10^15 is a multiple of 2^64, so rescaling without a limit would wrap around to 0
  check("rescaling that would overflow to zero")((r, i) =>
    if i == 0 then dec(1L, 15) else dec(r.nextLong(16L) << 49, 0)
  )
  check("scattered scales")((r, _) => dec(r.nextLong(2000000L) - 1000000L, r.nextInt(41) - 20))
  check("limits of the exponent")((r, i) => dec(r.nextLong(1000L), if r.nextInt(10) == 0 then -369 else -360))
  check("minimal exponent")((r, i) => dec(r.nextLong(1000L) - 500L, 398 - r.nextInt(3)))
  check("zeros of any sign and scale")((r, _) =>
    Decimal64.fromUnderlying((r.nextInt(768).toLong << 53) | (if r.nextBoolean() then Long.MinValue else 0L))
  )
  check("distant zeros")((r, _) =>
    if r.nextInt(5) == 0 then dec(0L, r.nextInt(700) - 350) else dec(r.nextLong(1000L), 2)
  )
  check("rare infinities and NaNs")((r, _) =>
    r.nextInt(100) match
      case 0 => Decimal64.fromUnderlying(0x7800000000000000L)
      case 1 => Decimal64.fromUnderlying(0xf800000000000000L)
      case 2 => Decimal64.fromUnderlying(0x7c00000000000000L)
      case _ => dec(r.nextLong(1000000L), 2)
  )
  check("arbitrary bits")((r, _) => Decimal64.fromUnderlying(r.nextLong()))
end ScalarSumSuite
