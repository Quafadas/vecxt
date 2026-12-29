package vecxt

import all.*

/** Contiguous `NDArray` extrema must match a one-at-a-time scan exactly, on every platform. */
class NDArrayExtremaSuite extends munit.FunSuite:

  /** The first NaN if there is one, else the first element that beats every earlier one. */
  private def scan(v: Array[Float])(better: (Float, Float) => Boolean): Int =
    val firstNaN = v.indexWhere(_.isNaN)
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

  private val special = Array(0.0f, -0.0f, 1.0f, 2.0f, -3.0f, Float.NaN, Float.PositiveInfinity, Float.NegativeInfinity)

  test("NDArray[Float] argmax / argmin agree with a scan on NaN, ties, signed zeros and infinities") {
    val rnd = new scala.util.Random(1)
    for len <- 1 to 70; _ <- 0 until 50 do
      val v = Array.fill(len)(special(rnd.nextInt(if rnd.nextBoolean() then 8 else 5)))
      val a = NDArray(v, Array(len))
      assertEquals(a.argmax, scan(v)(_ > _), v.mkString("argmax ", ",", ""))
      assertEquals(a.argmin, scan(v)(_ < _), v.mkString("argmin ", ",", ""))
    end for
  }

  test("NDArray[Float] argmax / argmin find the extremum at every position") {
    for len <- 1 to 70; at <- 0 until len do
      val v = new Array[Float](len)
      v(at) = 1.0f
      assertEquals(NDArray(v, Array(len)).argmax, at, s"argmax len=$len")
      assertEquals(NDArray(v.map(-_), Array(len)).argmin, at, s"argmin len=$len")
    end for
  }

  test("NDArray[Float] max / min return NaN if there is one, and agree with a scan at every length") {
    val rnd = new scala.util.Random(3)
    for len <- 1 to 70; _ <- 0 until 50 do
      val v = Array.fill(len)(special(rnd.nextInt(if rnd.nextBoolean() then 8 else 6)))
      val a = NDArray(v, Array(len))
      // `==`, not `assertEquals`: +0.0 and -0.0 tie, and either may be returned.
      val hi = v.foldLeft(Float.NegativeInfinity)(Math.max(_, _))
      val lo = v.foldLeft(Float.PositiveInfinity)(Math.min(_, _))
      assert(a.max == hi || (a.max.isNaN && hi.isNaN), v.mkString(s"max ${a.max} != $hi: ", ",", ""))
      assert(a.min == lo || (a.min.isNaN && lo.isNaN), v.mkString(s"min ${a.min} != $lo: ", ",", ""))
    end for
  }

  test("NDArray[Float] max / min find the extremum at every position") {
    for len <- 1 to 70; at <- 0 until len do
      val v = new Array[Float](len)
      v(at) = 1.0f
      assertEquals(NDArray(v, Array(len)).max, 1.0f, s"max len=$len at=$at")
      assertEquals(NDArray(v.map(-_), Array(len)).min, -1.0f, s"min len=$len at=$at")
    end for
  }

end NDArrayExtremaSuite
