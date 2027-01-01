package vecxt

import vecxt.all.*
import vecxt.reinsurance.*

class TvarSuite extends munit.FunSuite:

  private val ten = Array[Double](5.0, 1.0, 4.0, 2.0, 3.0, 6.0, 10.0, 9.0, 8.0, 7.0)

  test("tail size is exact when n * (1 - alpha) is whole") {
    // alpha is written as a decimal, k / 1000, so the exact size of the tail is known in integers.
    for
      n <- Seq(1000, 10000, 1000000, 10000000, 100000000, 2000000000)
      k <- 0 until 1000
    do assertEquals(tailSize(n, k / 1000.0), n / 1000 * (1000 - k), s"n = $n, k = $k")
    end for
  }

  test("tail size rounds down, to at least one value") {
    for
      n <- 1 to 300
      k <- 0 to 1000
    do
      val exact = (n.toLong * (1000 - k) / 1000).toInt
      assertEquals(tailSize(n, k / 1000.0), math.max(1, exact), s"n = $n, k = $k")
    end for
    assertEquals(tailSize(0, 0.5), 0)
  }

  test("a large array keeps its whole tail") {
    val n = 1000000
    val v = Array.tabulate[Double](n)(i => (n - 1 - i).toDouble)
    assertEquals(v.tVarIdx(0.9).trues, 100000)
    assertEquals(v.VaR(0.9), 99999.0)
    assertEqualsDouble(v.tVar(0.9), 49999.5, 1e-6)
    assertEquals(v.VaR(0.8), 199999.0)
  }

  test("a tail of less than one value is the minimum") {
    assertEquals(ten.tVar(0.95), 1.0)
    assertEquals(ten.VaR(0.95), 1.0)
    assertEquals(ten.tVar(1.0), 1.0)
    val both = ten.tVarWithVaR(0.95)
    assertEquals(both.TVaR, 1.0)
    assertEquals(both.VaR, 1.0)
    val batch = ten.tVarWithVaRBatch(Array[Double](0.95))
    assertEquals(batch(0).TVaR, 1.0)
    assertEquals(batch(0).VaR, 1.0)
    assertEquals(ten.tVarIdx(0.95).toSeq, ten.toSeq.map(_ == 1.0))
  }

  test("alpha = 0 uses every value") {
    assertEqualsDouble(ten.tVar(0.0), 5.5, 1e-12)
    assertEquals(ten.VaR(0.0), 10.0)
    assertEquals(ten.qdep(0.0, ten), 1.0)
  }

  test("an empty array gives NaN") {
    val empty = Array.empty[Double]
    assert(empty.tVar(0.9).isNaN)
    assert(empty.VaR(0.9).isNaN)
    assert(empty.tVarWithVaR(0.9).VaR.isNaN)
    assert(empty.tVarWithVaR(0.9).TVaR.isNaN)
    assert(empty.tVarWithVaRBatch(Array[Double](0.9))(0).VaR.isNaN)
    assert(empty.qdep(0.9, empty).isNaN)
    assertEquals(empty.tVarIdx(0.9).length, 0)
  }

  test("alpha outside 0 to 1 is rejected") {
    for alpha <- Seq(95.0, 1.0000001, -0.1, Double.NaN) do
      intercept[IllegalArgumentException](ten.tVar(alpha))
      intercept[IllegalArgumentException](ten.VaR(alpha))
      intercept[IllegalArgumentException](ten.tVarWithVaR(alpha))
      intercept[IllegalArgumentException](ten.tVarWithVaRBatch(Array[Double](0.5, alpha)))
      intercept[IllegalArgumentException](ten.tVarIdx(alpha))
      intercept[IllegalArgumentException](ten.qdep(alpha, ten))
    end for
  }

  test("qdep of identical data is 1 at every alpha") {
    for k <- 0 to 100 do assertEquals(ten.qdep(k / 100.0, ten), 1.0, s"alpha = ${k / 100.0}")
    end for
  }

  test("qdep counts the shared part of the upper tail") {
    val a = Array[Double](1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0)
    val b = Array[Double](1.0, 2.0, 3.0, 10.0, 5.0, 6.0, 7.0, 8.0, 4.0, 9.0)
    assertEquals(a.qdep(0.8, b), 0.5)
    assertEquals(a.qdep(0.75, b), 0.5) // a tail of 2.5 values is cut to 2
    assertEquals(a.qdep(0.8, a * -1.0), 0.0)
  }

  test("qdep rejects arrays of different lengths") {
    intercept[VectorDimensionMismatch](ten.qdep(0.9, Array[Double](1.0, 2.0)))
  }

  test("array(mask) is array.mask(mask)") {
    val mask = Array[Boolean](true, false, true)
    assertEquals(Array[Double](1.0, 2.0, 3.0)(mask).toSeq, Seq(1.0, 3.0))
    assertEquals(Array[Float](1.0f, 2.0f, 3.0f)(mask).toSeq, Seq(1.0f, 3.0f))
    assertEquals(Array[Int](1, 2, 3)(mask).toSeq, Seq(1, 3))
    assertEquals(Array[Long](1L, 2L, 3L)(mask).toSeq, Seq(1L, 3L))
    assertEquals(Array[Double](1.0, 2.0, 3.0)(Array[Boolean](false, false, false)).length, 0)
    assertEquals(ten(ten.tVarIdx(0.8)).toSeq, Seq(1.0, 2.0))
    intercept[VectorDimensionMismatch](Array[Double](1.0, 2.0)(mask))
    intercept[VectorDimensionMismatch](Array[Float](1.0f, 2.0f)(mask))
  }

end TvarSuite
