package vecxt

import scala.reflect.ClassTag

import munit.FunSuite

import all.*

/** `a(mask) = value` in every pair of layouts, checked against assigning one element at a time. */
class MaskAssignmentSuite extends FunSuite:

  // Lengths around the SIMD widths, up to 16 lanes.
  private val shapes = List((1, 1), (1, 5), (5, 1), (3, 4), (8, 2), (17, 3), (33, 2))

  private def owned[A: ClassTag](rows: Int, cols: Int)(f: Int => A): List[NDArray[A]] = List(
    NDArray(Array.tabulate(rows * cols)(f), Array(rows, cols)),
    NDArray(Array.tabulate(rows * cols)(f), Array(cols, rows)).T
  )

  private def masks(rows: Int, cols: Int): List[NDArray[Boolean]] =
    val f = (i: Int) => (i * 7) % 5 < 2
    owned(rows, cols)(f) ++ List(
      NDArray(Array.tabulate((rows + 3) * cols)(f), Array(rows + 3, cols)).slice(0, 2, 2 + rows),
      NDArray(Array.tabulate(rows)(f), Array(rows, 1)).broadcastTo(Array(rows, cols))
    )
  end masks

  private def at[A](a: NDArray[A], i: Int, j: Int): A = a.data(a.offset + i * a.strides(0) + j * a.strides(1))

  private inline def check[A: ClassTag](inline f: Int => A): Unit =
    for (rows, cols) <- shapes do
      for k <- 0 until 2; mask <- masks(rows, cols) do
        val a = owned(rows, cols)(f)(k)
        val before = owned(rows, cols)(f)(k)
        val value = f(1000)
        a(mask) = value
        for i <- 0 until rows; j <- 0 until cols do
          assertEquals(at(a, i, j), if at(mask, i, j) then value else at(before, i, j), s"$rows x $cols, $k, ($i, $j)")
        end for
      end for
    end for
  end check

  test("Double")(check[Double](_.toDouble))
  test("Float")(check[Float](_.toFloat))
  test("Int")(check[Int](i => i))
  test("Long")(check[Long](_.toLong))
  test("Boolean")(check[Boolean](_ % 3 == 0))
  test("String")(check[String](_.toString))

  test("three axes, row-major, with a permuted mask") {
    val a = NDArray(Array.tabulate(60)(_.toDouble), Array(5, 4, 3)).transpose(Array(2, 1, 0))
    val mask = NDArray(Array.tabulate(60)(_ % 3 == 0), Array(4, 5, 3)).transpose(Array(2, 0, 1))
    assert(a.isRowMajor)
    val want = where(mask, -1.0, a).toArray.toList
    a(mask) = -1.0
    assertEquals(a.toArray.toList, want)
  }

  test("a view is refused, and left alone") {
    val data = Array.tabulate(12)(_.toDouble)
    val view = NDArray(data, Array(4, 3)).slice(0, 1, 3)
    intercept[InvalidNDArray](view(NDArray.fill(Array(2, 3), true)) = -1.0)
    assertEquals(data.toList, List.tabulate(12)(_.toDouble))
  }

  test("Matrix") {
    for (rows, cols) <- shapes do
      val data = Array.tabulate(rows * cols)(_.toDouble)
      val keep = Array.tabulate(rows * cols)(i => (i * 7) % 5 < 2)
      val m = Matrix[Double](data.clone(), rows, cols)
      m(Matrix[Boolean](keep, rows, cols)) = -1.0
      assertEquals(m.raw.toList, data.indices.map(i => if keep(i) then -1.0 else data(i)).toList)
    end for
  }
end MaskAssignmentSuite
