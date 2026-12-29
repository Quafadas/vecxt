package vecxt

import munit.FunSuite

import all.*

/** `where` with its operands in every combination of layouts, checked against choosing one element at a time. */
class NDArrayWhereLayoutsSuite extends FunSuite:

  /** The elements in column-major order. */
  private def elements[A](a: NDArray[A]): Vector[A] =
    a.shape
      .foldLeft(Vector(Vector.empty[Int]))((acc, size) => Vector.tabulate(size)(i => acc.map(_ :+ i)).flatten)
      .map(at => a.data(a.offset + at.zip(a.strides).map(_ * _).sum))

  /** The same shape, laid out in different ways. */
  private def layouts[A: scala.reflect.ClassTag](rows: Int, cols: Int)(f: Int => A): List[NDArray[A]] =
    def array(shape: Int*): NDArray[A] = NDArray(Array.tabulate(shape.product)(f), shape.toArray)
    List(
      array(rows, cols),
      array(cols, rows).T,
      array(rows + 3, cols).slice(0, 2, 2 + rows),
      array(cols + 2, rows).slice(0, 1, 1 + cols).T,
      array(rows, 1).broadcastTo(Array(rows, cols)),
      array(1, cols).broadcastTo(Array(rows, cols))
    )
  end layouts

  // Lengths around the SIMD widths, up to 16 lanes.
  private val shapes = List((1, 1), (1, 5), (5, 1), (3, 4), (8, 2), (17, 3), (33, 2))

  private inline def check[A: scala.reflect.ClassTag](inline f: Int => A): Unit =
    for (rows, cols) <- shapes do
      val s = f(1000)
      val t = f(2000)
      for c <- layouts(rows, cols)(i => (i * 7) % 5 < 2) do
        val cs = elements(c)
        for x <- layouts(rows, cols)(f) do
          val xs = elements(x)
          for y <- layouts(rows, cols)(i => f(i + 100)) do
            val ys = elements(y)
            val got = where(c, x, y)
            assert(got.isColMajor)
            assertEquals(got.data.toVector, cs.indices.map(i => if cs(i) then xs(i) else ys(i)).toVector)
          end for
          assertEquals(where(c, x, t).data.toVector, cs.zip(xs).map((b, v) => if b then v else t))
          assertEquals(where(c, s, x).data.toVector, cs.zip(xs).map((b, v) => if b then s else v))
        end for
        assertEquals(where(c, s, t).data.toVector, cs.map(b => if b then s else t))
      end for
    end for
  end check

  test("Double")(check[Double](_.toDouble))
  test("Float")(check[Float](_.toFloat))
  test("Int")(check[Int](i => i))
  test("Long")(check[Long](_.toLong))
  test("Boolean")(check[Boolean](_ % 3 == 0))
  test("String")(check[String](_.toString))

  test("three axes, permuted, sliced and stretched") {
    val c = NDArray(Array.tabulate(60)(_ % 3 == 0), Array(3, 4, 5)).transpose(Array(2, 0, 1))
    val x = NDArray(Array.tabulate(7 * 3 * 4)(_.toDouble), Array(7, 3, 4)).slice(0, 1, 6)
    val y = NDArray(Array.tabulate(3)(i => -1.0 - i), Array(1, 3, 1)).broadcastTo(Array(5, 3, 4))
    val (cs, xs, ys) = (elements(c), elements(x), elements(y))
    assertEquals(where(c, x, y).data.toVector, cs.indices.map(i => if cs(i) then xs(i) else ys(i)).toVector)
  }

  test("no elements, and 0-d") {
    val none = NDArray(Array.empty[Boolean], Array(0, 3))
    assertEquals(where(none, 1.0, 2.0).shape.toList, List(0, 3))
    val yes = NDArray(Array(false, true), Array(2)).slice(0, 1, 2).squeeze
    assertEquals(where(yes, 1.0, 2.0).data.toList, List(1.0))
  }

  test("NaN is chosen or not like any other value") {
    val c = NDArray(Array.tabulate(20)(_ % 2 == 0), Array(20))
    val nan = NDArray(Array.fill(20)(Double.NaN), Array(20))
    assertEquals(where(c, 0.0, nan).data.count(_.isNaN), 10)
    assertEquals(where(c, nan, 0.0).data.count(_.isNaN), 10)
  }

  test("the result does not share its shape with the condition") {
    val c = NDArray(Array(true, false), Array(2))
    assert(!(where(c, 1.0, 2.0).shape eq c.shape))
  }
end NDArrayWhereLayoutsSuite
