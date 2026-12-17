package vecxt

import munit.FunSuite

import all.*

/** `genericArray` replaces `.size` and `Array.fill` on the generic construction paths (vecxt/issues/105, check C6b).
  * Every branch of its type test is exercised here, on every platform, because a missing or mis-ordered case would only
  * surface for the element type that hits it.
  */
class GenericArraySuite extends FunSuite:

  private def lengthOf[A](arr: Array[A]): Int = genericArray.length(arr)

  test("length — every array type, through an erased type parameter") {
    assertEquals(lengthOf(Array(1.0, 2.0, 3.0)), 3)
    assertEquals(lengthOf(Array(1.0f, 2.0f)), 2)
    assertEquals(lengthOf(Array(1, 2, 3, 4)), 4)
    assertEquals(lengthOf(Array(1L)), 1)
    assertEquals(lengthOf(Array(true, false)), 2)
    assertEquals(lengthOf(Array[Byte](1, 2, 3)), 3)
    assertEquals(lengthOf(Array[Short](1, 2)), 2)
    assertEquals(lengthOf(Array('a', 'b', 'c')), 3)
    assertEquals(lengthOf(Array("a", "b")), 2)
    assertEquals(lengthOf(Array(Array(1.0), Array(2.0))), 2)
    assertEquals(lengthOf(Array.empty[Double]), 0)
  }

  test("length — null is rejected rather than read as zero") {
    intercept[NullPointerException](lengthOf(null.asInstanceOf[Array[Double]]))
  }

  test("filled — the right primitive array type and contents for every element type") {
    val d = genericArray.filled(4, 2.5)
    assert(d.isInstanceOf[Array[Double]])
    assertEquals(d.toSeq, Seq.fill(4)(2.5))

    assertEquals(genericArray.filled(3, 1.5f).toSeq, Seq(1.5f, 1.5f, 1.5f))
    assertEquals(genericArray.filled(3, 7).toSeq, Seq(7, 7, 7))
    assertEquals(genericArray.filled(2, 9L).toSeq, Seq(9L, 9L))
    assertEquals(genericArray.filled(2, true).toSeq, Seq(true, true))
    assertEquals(genericArray.filled(2, 3.toByte).toSeq, Seq[Byte](3, 3))
    assertEquals(genericArray.filled(2, 4.toShort).toSeq, Seq[Short](4, 4))
    assertEquals(genericArray.filled(2, 'z').toSeq, Seq('z', 'z'))
    assertEquals(genericArray.filled(2, "s").toSeq, Seq("s", "s"))
  }

  test("filled — zero length, and a reference value is shared rather than copied (as Array.fill(n)(x) with a val)") {
    assertEquals(genericArray.filled(0, 1.0).length, 0)
    val ref = Array(1.0)
    val arr = genericArray.filled(3, ref)
    assert(arr.forall(_ eq ref))
  }

  test("Matrix.fill / zeros / ones and NDArray.fill / zeros / ones keep primitive backing arrays") {
    val m = Matrix.fill(3.0, (2, 3))
    assert(m.raw.isInstanceOf[Array[Double]])
    assertEquals(m.raw.toSeq, Seq.fill(6)(3.0))
    assertEquals(Matrix.zeros[Double]((2, 2)).raw.toSeq, Seq.fill(4)(0.0))
    assertEquals(Matrix.ones[Int]((2, 2)).raw.toSeq, Seq.fill(4)(1))

    val nd = NDArray.fill(Array(2, 2), 1.5f)
    assert(nd.data.isInstanceOf[Array[Float]])
    assertEquals(nd.data.toSeq, Seq.fill(4)(1.5f))
    assertEquals(NDArray.zeros[Double](Array(3)).data.toSeq, Seq.fill(3)(0.0))
    assertEquals(NDArray.ones[Int](Array(3)).data.toSeq, Seq.fill(3)(1))
  }

  test("constructors still reject a length mismatch with the true array length in the message") {
    val ex = intercept[IllegalArgumentException](Matrix(Array(1.0, 2.0, 3.0), Matrix.zeros[Double]((2, 2)).layout))
    assert(ex.getMessage.contains("raw array length 3"), ex.getMessage)
    intercept[InvalidNDArray](NDArray(Array(1.0, 2.0, 3.0), Array(2, 2)))
  }

end GenericArraySuite
