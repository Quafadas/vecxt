package vecxt

import all.*

/** Contiguous `NDArray` extrema must match a one-at-a-time scan exactly, on every platform. */
class NDArrayExtremaSuite extends munit.FunSuite:

  /** Index of the first element that beats every earlier one and `seed`, or 0. */
  private def scan(v: Array[Float], seed: Float)(better: (Float, Float) => Boolean): Int =
    var idx = 0
    var best = seed
    var i = 0
    while i < v.length do
      if better(v(i), best) then
        best = v(i)
        idx = i
      end if
      i += 1
    end while
    idx
  end scan

  private val special = Array(0.0f, -0.0f, 1.0f, 2.0f, -3.0f, Float.NaN, Float.PositiveInfinity, Float.NegativeInfinity)

  test("NDArray[Float] argmax / argmin agree with a scan on NaN, ties, signed zeros and infinities") {
    val rnd = new scala.util.Random(1)
    for len <- 1 to 70; _ <- 0 until 50 do
      val v = Array.fill(len)(special(rnd.nextInt(if rnd.nextBoolean() then 8 else 6)))
      val a = NDArray(v, Array(len))
      assertEquals(a.argmax, scan(v, Float.NegativeInfinity)(_ > _), v.mkString("argmax ", ",", ""))
      assertEquals(a.argmin, scan(v, Float.PositiveInfinity)(_ < _), v.mkString("argmin ", ",", ""))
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

  test("NDArray[Float] max / min skip NaN and agree with a scan at every length") {
    val rnd = new scala.util.Random(3)
    for len <- 1 to 70; _ <- 0 until 50 do
      val v = Array.fill(len)(special(rnd.nextInt(if rnd.nextBoolean() then 8 else 6)))
      val a = NDArray(v, Array(len))
      // `==`, not `assertEquals`: +0.0 and -0.0 tie, and either may be returned.
      val hi = v.foldLeft(Float.NegativeInfinity)((acc, x) => if x > acc then x else acc)
      val lo = v.foldLeft(Float.PositiveInfinity)((acc, x) => if x < acc then x else acc)
      assert(a.max == hi, v.mkString(s"max ${a.max} != $hi: ", ",", ""))
      assert(a.min == lo, v.mkString(s"min ${a.min} != $lo: ", ",", ""))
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
