package vecxt

import munit.FunSuite

import all.*

class PowerSuite extends FunSuite:

  private val powers = Seq(-1.0, 0.0, -0.0, 0.5, 1.0, 2.0, 3.0, 4.0)
  private val inf = Double.PositiveInfinity

  /** Equal to within `tolerance` of `want`; exactly, and with the same sign of zero, if `want` is NaN, infinite or 0.
    */
  private def close(got: Double, want: Double, tolerance: Double, clue: String): Unit =
    if want.isNaN || want.isInfinite || want == 0.0 then
      assert(java.lang.Double.compare(got, want) == 0, s"$clue: got $got, want $want")
    else assertEqualsDouble(got, want, tolerance * Math.abs(want), clue)

  private def checkDouble(got: Array[Double], in: Array[Double], p: Double): Unit =
    assertEquals(got.length, in.length)
    for i <- in.indices do close(got(i), Math.pow(in(i), p), 1e-14, s"${in(i)} ** $p, i=$i of ${in.length}")
    end for
  end checkDouble

  private def checkFloat(got: Array[Float], in: Array[Float], p: Double): Unit =
    assertEquals(got.length, in.length)
    for i <- in.indices do
      close(
        got(i).toDouble,
        Math.pow(in(i).toDouble, p).toFloat.toDouble,
        1e-6,
        s"${in(i)}f ** $p, i=$i of ${in.length}"
      )
    end for
  end checkFloat

  test("** and **! match Math.pow at every tail length") {
    for n <- 0 to 35; p <- powers do
      val in = Array.tabulate(n)(i => (i - 10) * 0.37)
      val before = in.clone()
      checkDouble(in ** p, before, p)
      assertEquals(in.toSeq, before.toSeq, s"** $p changed its input")
      in.`**!`(p)
      checkDouble(in, before, p)

      val inF = before.map(_.toFloat)
      val beforeF = inF.clone()
      checkFloat(inF ** p.toFloat, beforeF, p)
      assertEquals(inF.toSeq, beforeF.toSeq, s"Float ** $p changed its input")
      inF.`**!`(p.toFloat)
      checkFloat(inF, beforeF, p)
    end for
  }

  test("** of NaN, infinities, signed zeros, overflow and underflow") {
    val special = Array(Double.NaN, inf, -inf, 0.0, -0.0, 1e200, -1e200, 1e-200, -1e-200)
    val specialF = Array(Double.NaN, inf, -inf, 0.0, -0.0, 1e30, -1e30, 1e-30, -1e-30).map(_.toFloat)
    for p <- powers do
      // Each value at every position of a SIMD vector, and in the tail.
      for shift <- special.indices do
        val in = Array.tabulate(3 * special.length + 1)(i => special((i + shift) % special.length))
        checkDouble(in ** p, in, p)
        val inF = Array.tabulate(3 * specialF.length + 1)(i => specialF((i + shift) % specialF.length))
        checkFloat(inF ** p.toFloat, inF, p)
      end for
    end for
  }

  test("** 1 returns a new array") {
    val in = Array(1.0, 2.0, 3.0)
    val out = in ** 1.0
    out(0) = 9.0
    assertEquals(in(0), 1.0)
    val inF = Array(1.0f, 2.0f, 3.0f)
    val outF = inF ** 1.0f
    outF(0) = 9.0f
    assertEquals(inF(0), 1.0f)
  }

  test("Matrix and NDArray ** of views") {
    val data = Array.tabulate(48)(i => (i - 20) * 0.37)
    val dataF = data.map(_.toFloat)
    for p <- powers do
      val m = Matrix[Double](data, 6, 8)(1 until 5, 2 until 7)
      val mp = m ** p
      val f = Matrix[Float](dataF, 6, 8)(1 until 5, 2 until 7)
      val fp = f ** p.toFloat
      for i <- 0 until 4; j <- 0 until 5 do
        close(mp(i, j), Math.pow(data(1 + i + 6 * (2 + j)), p), 1e-14, s"matrix ($i, $j) ** $p")
        close(
          fp(i, j).toDouble,
          Math.pow(dataF(1 + i + 6 * (2 + j)).toDouble, p).toFloat.toDouble,
          1e-6,
          s"float matrix ($i, $j) ** $p"
        )
      end for

      val nd = NDArray(data.clone(), Array(6, 8))
      val ndF = NDArray(dataF.clone(), Array(6, 8))
      for (a, b) <- Seq((nd, ndF), (nd.T, ndF.T), (nd.slice(0, 1, 4), ndF.slice(0, 1, 4))) do
        val ap = a ** p
        assertEquals(ap.shape.toSeq, a.shape.toSeq)
        checkDouble(ap.toArray, a.toArray, p)
        val bp = b ** p.toFloat
        assertEquals(bp.shape.toSeq, b.shape.toSeq)
        checkFloat(bp.toArray, b.toArray, p)
      end for
      assertEquals(nd.data.toSeq, data.toSeq, s"NDArray ** $p changed its input")
    end for
  }

end PowerSuite
