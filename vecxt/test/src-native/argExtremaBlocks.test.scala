package vecxt

import all.*

/** Native `argmax` / `argmin` test four elements at a time; they must agree exactly with a one-at-a-time scan. */
class ArgExtremaBlocksSuite extends munit.FunSuite:

  private def scan[A](v: Array[A])(better: (A, A) => Boolean): Int =
    var idx = 0
    var i = 1
    while i < v.length do
      if better(v(i), v(idx)) then idx = i
      end if
      i += 1
    end while
    idx
  end scan

  private val special =
    Array(0.0, -0.0, 1.0, 2.0, -3.0, Double.NaN, Double.PositiveInfinity, Double.NegativeInfinity)

  test("agrees with a scalar scan on NaN, ties, signed zeros and infinities") {
    val rnd = new scala.util.Random(1)
    for len <- 1 to 70; _ <- 0 until 300 do
      // Half the arrays omit the infinities, which otherwise settle the answer within a few elements.
      val poolSize = if rnd.nextBoolean() then special.length else 6
      val d = Array.fill(len)(special(rnd.nextInt(poolSize)))
      val f = d.map(_.toFloat)
      assertEquals(d.argmax, scan(d)(_ > _), d.mkString("Double argmax ", ",", ""))
      assertEquals(d.argmin, scan(d)(_ < _), d.mkString("Double argmin ", ",", ""))
      assertEquals(f.argmax, scan(f)(_ > _), f.mkString("Float argmax ", ",", ""))
      assertEquals(f.argmin, scan(f)(_ < _), f.mkString("Float argmin ", ",", ""))
    end for
  }

  test("finds a single extremum, and the first of a tied pair, at every position") {
    for len <- 1 to 70; at <- 0 until len do
      val hi = new Array[Double](len)
      hi(at) = 1.0
      hi(len - 1) = 1.0
      val lo = hi.map(-_)
      assertEquals(hi.argmax, at, s"Double argmax len=$len")
      assertEquals(lo.argmin, at, s"Double argmin len=$len")
      assertEquals(hi.map(_.toFloat).argmax, at, s"Float argmax len=$len")
      assertEquals(lo.map(_.toFloat).argmin, at, s"Float argmin len=$len")
    end for
  }

end ArgExtremaBlocksSuite
