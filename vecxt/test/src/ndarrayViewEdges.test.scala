package vecxt

import munit.FunSuite

import all.*
import vecxt.rangeExtender.MatrixRange.*

/** Views and selections must never read past their own elements into the rest of the array they share. */
class NDArrayViewEdgesSuite extends FunSuite:

  /** The element at `i`, as a 0-d view of a longer array. */
  private def zeroD[A](a: NDArray[A], i: Int): NDArray[A] = a.slice(0, i, i + 1).squeeze

  test("a 0-d view is only its own element") {
    val v = NDArray(Array(1.0, 2.0, 3.0), Array(3))
    for i <- 0 until 3 do
      val z = zeroD(v, i)
      val x = i + 1.0
      assert(!z.isColMajor && !z.isRowMajor)
      assertEquals(z.scalar, x)
      assertEquals(List(z.sum, z.mean, z.min, z.max, z.product, z.norm), List.fill(6)(x))
      assertEquals(z.variance, 0.0)
      assertEquals(z.toArray.toList, List(x))
      assertEquals(z.flatten.data.toList, List(x))
      assertEquals(z.reshape(Array(1, 1)).data.toList, List(x))
      assertEquals((z + 1.0).data.toList, List(x + 1))
      assertEquals((z * z).data.toList, List(x * x))
      assertEquals((z > 1.5).data.toList, List(x > 1.5))
    end for
  }

  test("a 0-d view of Float, Int and Boolean arrays") {
    assertEquals(zeroD(NDArray(Array(1.0f, 2.0f), Array(2)), 0).sum, 1.0f)
    assertEquals(zeroD(NDArray(Array(1, 2), Array(2)), 0).sum, 1)
    val flags = zeroD(NDArray(Array(false, true), Array(2)), 0)
    assertEquals((flags.any, flags.countTrue), (false, 0))
    assertEquals(
      zeroD(NDArray(Array(1.0, 2.0), Array(2)), 0)(zeroD(NDArray(Array(true, true), Array(2)), 0)).data.toList,
      List(1.0)
    )
  }

  test("an in-place operation on a 0-d view leaves the rest of the array alone") {
    val data = Array(1.0, 2.0, 3.0)
    // In-place operations may refuse views, but must not write past them.
    scala.util.Try(zeroD(NDArray(data, Array(3)), 0) += 5.0)
    assertEquals(data.toList.tail, List(2.0, 3.0))
  }

  test("a 0-d array which owns its element is still contiguous") {
    val z = NDArray.scalar(4.0)
    assert(z.isColMajor && z.isRowMajor)
    assertEquals((z + 1.0).data.toList, List(5.0))
  }

  private val a = NDArray(Array.tabulate(12)(_.toDouble), Array(3, 4))

  test("a selection past the edge throws") {
    val outside =
      List[RangeExtender](0 to 3, 4 to 0 by -2, 2 to -1 by -1, 1 until 4, -1 until 2, 3 until 5, Array(0, 3), Array(-1))
    for i <- outside.indices do
      intercept[IndexOutOfBoundsException](a(outside(i), Array(0)))
      intercept[IndexOutOfBoundsException](a(outside(i), ::))
      intercept[IndexOutOfBoundsException](a.T(::, outside(i)))
    end for
  }

  test("a selection whose positions are all inside works, wherever its range ends") {
    val inside = List[RangeExtender](0 to 2, 0 until 4 by 2, 2 to 0 by -1, 2 until -1 by -1, 2 to 2, Array(2, 0))
    val want = List(List(0, 1, 2), List(0, 2), List(2, 1, 0), List(2, 1, 0), List(2), List(2, 0))
    for i <- inside.indices do assertEquals(a(inside(i), Array(1)).toArray.toList, want(i).map(_ + 3.0))
    end for
  }

  test("an empty range selects nothing") {
    assertEquals(a(1 until 1, ::).shape.toList, List(0, 4))
  }

  test("Matrix.updateInPlace past the edge throws and writes nothing") {
    val m = Matrix[Double](Array.tabulate(12)(_.toDouble), 3, 4)
    val before = m.raw.toList
    val view = m.submatrix(::, 0 until 2)
    intercept[IndexOutOfBoundsException](view.updateInPlace(::, Array(2), Array(-1.0, -2.0, -3.0)))
    intercept[IndexOutOfBoundsException](view.updateInPlace(Array(4), ::, Array(-1.0, -2.0)))
    assertEquals(m.raw.toList, before)
    view.updateInPlace(::, Array(1), Array(-1.0, -2.0, -3.0))
    assertEquals(m.raw.toList, before.patch(3, List(-1.0, -2.0, -3.0), 3))
  }
end NDArrayViewEdgesSuite
