package vecxt

import scala.reflect.ClassTag

import munit.FunSuite

import all.*

/** An in-place operation on a view that is not contiguous throws the same exception for every element type, and writes
  * nothing.
  */
class NDArrayInPlaceViewsSuite extends FunSuite:

  /** Runs each of `ops` on the first row of a 2 x 3 array, with another row of the same shape. */
  private def refused[A: ClassTag](make: Int => A)(ops: (String, (NDArray[A], NDArray[A]) => Unit)*): Unit =
    for (name, op) <- ops do
      val a = NDArray(Array.tabulate(6)(make), Array(2, 3))
      val view = a.slice(0, 0, 1)
      assert(!view.isContiguous)
      val b = NDArray(Array.tabulate(3)(make), Array(1, 3))
      intercept[InvalidNDArray](op(view, b)): Unit
      assertEquals(a.data.toList, List.tabulate(6)(make), name)
  end refused

  test("Double") {
    refused[Double](_ + 1.0)(
      "+=" -> (_ += _),
      "-=" -> (_ -= _),
      "*=" -> (_ *= _),
      "/=" -> (_ /= _),
      "+= number" -> ((a, _) => a += 2.0),
      "-= number" -> ((a, _) => a -= 2.0),
      "*= number" -> ((a, _) => a *= 2.0),
      "/= number" -> ((a, _) => a /= 2.0),
      "+= 0-d" -> ((a, _) => a += NDArray.scalar(2.0)),
      "exp!" -> ((a, _) => a.`exp!`),
      "clamp!" -> ((a, _) => a.`clamp!`(2.0, 3.0))
    )
  }

  test("Float") {
    refused[Float](_ + 1.0f)(
      "+=" -> (_ += _),
      "-=" -> (_ -= _),
      "*=" -> (_ *= _),
      "/=" -> (_ /= _),
      "+= number" -> ((a, _) => a += 2.0f),
      "-= number" -> ((a, _) => a -= 2.0f),
      "*= number" -> ((a, _) => a *= 2.0f),
      "/= number" -> ((a, _) => a /= 2.0f),
      "+= 0-d" -> ((a, _) => a += NDArray.scalar(2.0f)),
      "exp!" -> ((a, _) => a.`exp!`),
      "clamp!" -> ((a, _) => a.`clamp!`(2.0f, 3.0f))
    )
  }

  test("Int") {
    refused[Int](_ + 1)(
      "+=" -> (_ += _),
      "-=" -> (_ -= _),
      "*=" -> (_ *= _),
      "+= number" -> ((a, _) => a += 2),
      "+= 0-d" -> ((a, _) => a += NDArray.scalar(2)),
      "-= number" -> ((a, _) => a -= 2),
      "*= number" -> ((a, _) => a *= 2)
    )
  }

  test("Boolean") {
    refused[Boolean](_ % 2 == 0)("not!" -> ((a, _) => a.`not!`))
  }

  test("a mask changes the array itself, as the documentation of += says") {
    val a = NDArray(Array(1.0f, 2.0f, 3.0f), Array(3))
    a(a > 1.0f) += 10.0f
    assertEquals(a.data.toList, List(1.0f, 12.0f, 13.0f))
    a(a > 1.0f) += NDArray(Array(1.0f, 2.0f), Array(2))
    assertEquals(a.data.toList, List(1.0f, 13.0f, 15.0f))
  }
end NDArrayInPlaceViewsSuite
