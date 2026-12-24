package vecxt

import all.*

/** Native `argmax` / `argmin` test four elements at a time; they must agree exactly with a one-at-a-time scan. */
class ArgExtremaBlocksSuite extends munit.FunSuite:

  /** The first NaN if there is one, else the first element that beats every earlier one. */
  private def scan[A](v: Array[A], isNaN: A => Boolean)(better: (A, A) => Boolean): Int =
    val firstNaN = v.indexWhere(isNaN)
    if firstNaN >= 0 then firstNaN
    else
      var idx = 0
      var i = 1
      while i < v.length do
        if better(v(i), v(idx)) then idx = i
        end if
        i += 1
      end while
      idx
    end if
  end scan

  private val special =
    Array(0.0, -0.0, 1.0, 2.0, -3.0, Double.PositiveInfinity, Double.NegativeInfinity)

  test("agrees with a scalar scan on NaN, ties, signed zeros and infinities") {
    val rnd = new scala.util.Random(1)
    for len <- 1 to 70; _ <- 0 until 300 do
      // Half the arrays omit the infinities, and half have no NaN: either settles the answer early.
      val poolSize = if rnd.nextBoolean() then special.length else 5
      val d = Array.fill(len)(special(rnd.nextInt(poolSize)))
      if rnd.nextBoolean() then d(rnd.nextInt(len)) = Double.NaN
      end if
      val f = d.map(_.toFloat)
      assertEquals(d.argmax, scan(d, _.isNaN)(_ > _), d.mkString("Double argmax ", ",", ""))
      assertEquals(d.argmin, scan(d, _.isNaN)(_ < _), d.mkString("Double argmin ", ",", ""))
      assertEquals(f.argmax, scan(f, _.isNaN)(_ > _), f.mkString("Float argmax ", ",", ""))
      assertEquals(f.argmin, scan(f, _.isNaN)(_ < _), f.mkString("Float argmin ", ",", ""))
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
