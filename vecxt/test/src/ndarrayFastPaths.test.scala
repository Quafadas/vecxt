package vecxt

import scala.reflect.ClassTag

import munit.FunSuite

import all.*

/** Operations with a fast path for some layouts, checked one element at a time against every layout. */
class NDArrayFastPathsSuite extends FunSuite:

  private val rand = new scala.util.Random(1)

  /** Arrays of `shape` holding `f(0)`, `f(1)`, ... in column-major order, laid out in different ways. */
  private def layouts[A: ClassTag](rows: Int, cols: Int)(f: Int => A): List[(String, NDArray[A])] =
    val n = rows * cols
    val colMajor = Array.tabulate(n)(f)
    val rowMajor = Array.tabulate(n)(k => f(k / cols + (k % cols) * rows))
    // Every other element of a longer array, starting at 1, with `f(0)` in the gaps.
    val spread = Array.tabulate(2 * n + 1)(k => if k % 2 == 1 then f(k / 2) else f(0))
    List(
      "column-major" -> NDArray(colMajor, Array(rows, cols)),
      "row-major" -> NDArray(rowMajor, Array(rows, cols), Array(cols, 1)),
      "strided" -> NDArray(spread, Array(rows, cols), Array(2, 2 * rows), 1)
    )
  end layouts

  // Lengths either side of a SIMD register, with a remainder.
  private val sizes = List((1, 1), (3, 2), (5, 7), (1, 37), (37, 1), (33, 3))

  test("&& and || for every pair of layouts") {
    for (rows, cols) <- sizes do
      val x = Array.fill(rows * cols)(rand.nextBoolean())
      val y = Array.fill(rows * cols)(rand.nextBoolean())
      for (na, a) <- layouts(rows, cols)(x(_)); (nb, b) <- layouts(rows, cols)(y(_)) do
        val clue = s"$rows x $cols, $na, $nb"
        assertEquals((a && b).toArray.toList, x.zip(y).map(_ && _).toList, clue)
        assertEquals((a || b).toArray.toList, x.zip(y).map(_ || _).toList, clue)
      end for
    end for
  }

  private inline def checkMaskAssignment[A: ClassTag](value: A, f: Int => A): Unit =
    for (rows, cols) <- sizes; density <- List(0.0, 0.1, 0.5, 1.0) do
      val n = rows * cols
      val keep = Array.fill(n)(rand.nextDouble() < density)
      for (nm, mask) <- layouts(rows, cols)(keep(_)); k <- 0 until 2 do
        val (na, a) = layouts(rows, cols)(f)(k) // the contiguous ones
        a(mask) = value
        val want = List.tabulate(n)(i => if keep(i) then value else f(i))
        assertEquals(a.toArray.toList, want, s"$rows x $cols, density $density, $na, mask $nm")
      end for
    end for
  end checkMaskAssignment

  test("mask assignment for every element type and layout") {
    checkMaskAssignment[Double](-1.0, _.toDouble)
    checkMaskAssignment[Float](-1.0f, _.toFloat)
    checkMaskAssignment[Int](-1, identity)
    checkMaskAssignment[Long](-1L, _.toLong)
    checkMaskAssignment[Boolean](true, _ % 3 == 0)
    checkMaskAssignment[String]("x", _.toString)
  }

  test("mask assignment to a slice throws and writes nothing") {
    val data = Array(1.0, 2.0, 3.0, 4.0)
    val view = NDArray(data, Array(4)).slice(0, 1, 3)
    intercept[InvalidNDArray](view(NDArray(Array(true, true), Array(2))) = 0.0)
    assertEquals(data.toList, List(1.0, 2.0, 3.0, 4.0))
  }

  test("dot of views: offset, stepped, reversed and stretched") {
    def views(n: Int): List[NDArray[Double]] =
      val data = Array.fill(3 * n + 5)(rand.nextInt(20) - 10.0)
      List(
        NDArray(data.take(n), Array(n)),
        NDArray(data, Array(n), Array(1), 3),
        NDArray(data, Array(n), Array(3), 1),
        NDArray(data, Array(n), Array(-1), n),
        NDArray(data, Array(n), Array(0), 2)
      )
    end views
    for n <- List(1, 3, 4, 7, 8, 37); a <- views(n); b <- views(n) do
      // Whole numbers, so that the order of the additions does not matter.
      val want = a.toArray.zip(b.toArray).map(_ * _).sum
      assertEquals(a.dot(b), want, s"n = $n, ${a.layout}; ${b.layout}")
    end for
  }

  // ── Axes of length 1 ──────────────────────────────────────────────────────

  test("an axis of length 1 does not stop an array being contiguous") {
    val a = NDArray(Array.tabulate(6)(_.toDouble), Array(2, 3))
    for dim <- 0 to 2 do assert(a.unsqueeze(dim).isColMajor, s"unsqueeze($dim)")
    end for
    for dim <- 0 to 2 do assert(a.T.unsqueeze(dim).isRowMajor, s"T.unsqueeze($dim)")
    end for
    assert(!a.unsqueeze(1).isRowMajor)
    val column = NDArray(Array(1.0, 2.0, 3.0), Array(3, 1))
    assert(column.isColMajor && column.isRowMajor)
  }

  test("a slice of length 1 of a longer array is still not contiguous") {
    val a = NDArray(Array.tabulate(6)(_.toDouble), Array(2, 3))
    assert(!a.slice(1, 0, 1).isContiguous)
    assert(!a.slice(0, 1, 2).isContiguous)
    assertEquals(a.slice(0, 1, 2).sum, 9.0)
  }

  test("operations on arrays with axes of length 1 match the same arrays without") {
    val a = NDArray(Array.tabulate(12)(k => k * 1.5 - 4), Array(3, 4))
    val b = NDArray(Array.tabulate(12)(k => 7.0 - k), Array(3, 4))
    for
      x <- List(a, NDArray(a.T.toArray, Array(4, 3)).T); y <- List(b, NDArray(b.T.toArray, Array(4, 3)).T);
      dim <- 0 to 2
    do
      val (ux, uy) = (x.unsqueeze(dim), y.unsqueeze(dim))
      assertEquals((ux + uy).squeeze.toArray.toList, (a + b).toArray.toList)
      assertEquals((ux > uy).squeeze.toArray.toList, (a > b).toArray.toList)
      assertEquals(ux.exp.shape.toList, ux.shape.toList)
      assertEquals(ux.reshape(Array(12)).data.toList, a.data.toList)
      assertEquals((ux.sum, ux.max, ux.argmax, ux.argmin), (a.sum, a.max, a.argmax, a.argmin))
      assertEquals(ux.sum(dim).toArray.toList, a.toArray.toList)
      assertEquals(where(ux > uy, ux, uy).toArray.toList, a.data.zip(b.data).map(Math.max(_, _)).toList)
    end for
  }

end NDArrayFastPathsSuite
