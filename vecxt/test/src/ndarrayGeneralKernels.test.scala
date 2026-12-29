package vecxt

import munit.FunSuite

import all.*

/** Element-wise operations on arrays that are not stored contiguously, checked against indexing one element at a time.
  */
class NDArrayGeneralKernelsSuite extends FunSuite:

  /** Every position in this shape, the first axis varying fastest. */
  private def positions(shape: Array[Int]): Vector[Array[Int]] =
    shape.foldLeft(Vector(Array.empty[Int]))((acc, size) => Vector.tabulate(size)(i => acc.map(_ :+ i)).flatten)

  private def element[A](a: NDArray[A], at: Array[Int]): A =
    a.data(a.offset + at.zip(a.strides).map(_ * _).sum)

  /** Pairs of the same shape. No pair is contiguous in the same order, so none takes the fast path. */
  private def layouts[A: scala.reflect.ClassTag](f: Int => A): List[(String, NDArray[A], NDArray[A])] =
    def array(from: Int, shape: Int*): NDArray[A] =
      NDArray(Array.tabulate(shape.product)(i => f(from + i)), shape.toArray)
    List(
      ("vector stretched along columns", array(1, 4, 3), array(20, 4, 1).broadcastTo(Array(4, 3))),
      ("vector stretched along rows", array(1, 4, 3), array(20, 1, 3).broadcastTo(Array(4, 3))),
      ("stretched on the left", array(1, 1, 3).broadcastTo(Array(4, 3)), array(20, 4, 3)),
      ("both stretched", array(1, 4, 1).broadcastTo(Array(4, 3)), array(20, 1, 3).broadcastTo(Array(4, 3))),
      ("transposed", array(1, 3, 4).T, array(20, 4, 3)),
      ("slices of rows", array(1, 6, 3).slice(0, 1, 5), array(20, 5, 3).slice(0, 0, 4)),
      ("slice and transpose", array(1, 5, 3).slice(0, 1, 5), array(20, 3, 4).T),
      ("one row", array(1, 3, 4).slice(0, 1, 2), array(20, 2, 4).slice(0, 1, 2)),
      ("one column", array(1, 3, 4).slice(0, 1, 2).T, array(20, 2, 4).slice(0, 0, 1).T),
      ("three axes", array(1, 2, 3, 4).transpose(Array(2, 0, 1)), array(30, 1, 2, 1).broadcastTo(Array(4, 2, 3))),
      ("no elements", array(1, 0, 3), array(1, 3, 0).T)
    )
  end layouts

  private def check[A, B](name: String, a: NDArray[A], b: NDArray[A], result: NDArray[B])(f: (A, A) => B)(using
      munit.Location
  ): Unit =
    assertEquals(result.shape.toList, a.shape.toList, name)
    positions(a.shape).foreach { at =>
      assertEquals(element(result, at), f(element(a, at), element(b, at)), s"$name at ${at.mkString(", ")}")
    }
  end check

  test("NDArray[Double]") {
    layouts(_.toDouble).foreach { (name, a, b) =>
      check(s"+ $name", a, b, a + b)(_ + _)
      check(s"- $name", a, b, a - b)(_ - _)
      check(s"* $name", a, b, a * b)(_ * _)
      check(s"/ $name", a, b, a / b)(_ / _)
      check(s"< $name", a, b, a < b)(_ < _)
      check(s"=:= $name", a, b, a =:= b)(_ == _)
      check(s"> number $name", a, b, a > 5.0)((x, _) => x > 5.0)
      check(s"neg $name", a, b, a.neg)((x, _) => -x)
    }
  }

  test("NDArray[Float]") {
    layouts(_.toFloat).foreach { (name, a, b) =>
      check(s"+ $name", a, b, a + b)(_ + _)
      check(s"- $name", a, b, a - b)(_ - _)
      check(s"* $name", a, b, a * b)(_ * _)
      check(s"/ $name", a, b, a / b)(_ / _)
      check(s"< $name", a, b, a < b)(_ < _)
      check(s"> number $name", a, b, a > 5.0f)((x, _) => x > 5.0f)
      check(s"neg $name", a, b, a.neg)((x, _) => -x)
    }
  }

  test("NDArray[Int]") {
    layouts(identity).foreach { (name, a, b) =>
      check(s"+ $name", a, b, a + b)(_ + _)
      check(s"- $name", a, b, a - b)(_ - _)
      check(s"* $name", a, b, a * b)(_ * _)
      check(s"< $name", a, b, a < b)(_ < _)
      check(s"> number $name", a, b, a > 5)((x, _) => x > 5)
      check(s"neg $name", a, b, a.neg)((x, _) => -x)
    }
  }

  test("NDArray[Boolean]") {
    layouts(_ % 3 == 0).foreach { (name, a, b) =>
      check(s"&& $name", a, b, a && b)(_ && _)
      check(s"|| $name", a, b, a || b)(_ || _)
      check(s"not $name", a, b, a.not)((x, _) => !x)
    }
  }

  test("in place, with a stretched or transposed right side") {
    layouts(_.toDouble).filter((_, a, _) => a.isColMajor).foreach { (name, a, b) =>
      val before = NDArray(a.toArray, a.shape.clone())
      a += b
      check(s"+= $name", before, b, a)(_ + _)
    }
  }
end NDArrayGeneralKernelsSuite
