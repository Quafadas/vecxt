package vecxt

import munit.FunSuite

import all.*

/** An `Array[Int]` in `a(...)` always selects positions along an axis. One element is read by its coordinates with
  * `at`.
  */
class GatherSuite extends FunSuite:

  private def v = NDArray(Array(5.0, 6.0, 7.0, 8.0), Array(4))

  /** The same elements, 5 to 8, in different layouts. */
  private def layouts: List[(String, NDArray[Double])] = List(
    "dense" -> v,
    "offset" -> NDArray(Array(0.0, 5.0, 6.0, 7.0, 8.0), Array(5))(1 to 4),
    "stepped" -> NDArray(Array(5.0, 0.0, 6.0, 0.0, 7.0, 0.0, 8.0), Array(7))(0 to 6 by 2),
    "reversed" -> NDArray(Array(8.0, 7.0, 6.0, 5.0), Array(4))(3 to 0 by -1)
  )

  test("a 1-d array is gathered from by an index array, in any layout") {
    for
      (name, a) <- layouts
      idx <- List(Array(0, 2), Array(3, 0, 0), Array(1), Array(0, 1, 2, 3), Array.empty[Int])
    do
      val want = idx.toList.map(i => 5.0 + i)
      val clue = s"$name ${idx.mkString(",")}"
      for got <- List[NDArray[Double]](a(idx), a.gather(idx)) do
        assertEquals(got.shape.toList, List(idx.length), clue)
        assertEquals(got.toArray.toList, want, clue)
        assert(!(got.data eq a.data), clue)
      end for
    end for
  }

  test("gather for other element types") {
    assertEquals(NDArray(Array(1, 2, 3), Array(3)).gather(Array(2, 0)).toArray.toList, List(3, 1))
    assertEquals(NDArray(Array(1L, 2L, 3L), Array(3)).gather(Array(2, 0)).toArray.toList, List(3L, 1L))
    assertEquals(NDArray(Array(1f, 2f, 3f), Array(3)).gather(Array(2, 0)).toArray.toList, List(3f, 1f))
    assertEquals(NDArray(Array(true, false), Array(2)).gather(Array(1, 0)).toArray.toList, List(false, true))
  }

  test("gather checks the positions and the number of axes") {
    intercept[IndexOutOfBoundsException](v.gather(Array(4)))
    intercept[IndexOutOfBoundsException](v.gather(Array(-1)))
    intercept[IndexOutOfBoundsException](v(Array(0, 4)))
    intercept[InvalidNDArray](NDArray(Array(1, 2, 3, 4), Array(2, 2)).gather(Array(0)))
  }

  test("1-d selections by Range and :: are views") {
    val a = v
    val s = a(1 to 2)
    s(0) = -1.0
    assertEquals(a(1), -1.0)
    assert(a(::).data eq a.data)
  }

  test("a 1-d selection can be assigned to, and changed in place") {
    val a = v
    a(Array(0, 2)) += 10.0
    assertEquals(a.toArray.toList, List(15.0, 6.0, 17.0, 8.0))
    a(Array(3, 0)) = NDArray(Array(1.0, 2.0), Array(2))
    assertEquals(a.toArray.toList, List(2.0, 6.0, 17.0, 1.0))
    a(1 to 2) = NDArray.scalar(0.0)
    assertEquals(a.toArray.toList, List(2.0, 0.0, 0.0, 1.0))
    intercept[vecxt.broadcast.ShapeMismatchException](a(Array(0, 2)) = NDArray(Array(1.0), Array(1)))
    // A Range gives a view, and the in-place operators need a contiguous array, as for more axes.
    intercept[InvalidNDArray](a(1 to 2) += 3.0)
    assertEquals(a.toArray.toList, List(2.0, 0.0, 0.0, 1.0))
  }

  test("at and setAt use coordinates") {
    val a = NDArray(Array.tabulate(32)(identity), Array(2, 2, 2, 2, 2))
    assertEquals(a.at(Array(1, 0, 0, 0, 1)), 17)
    a.setAt(Array(1, 0, 0, 0, 1), -1)
    assertEquals(a.data(17), -1)
    assertEquals(v.at(Array(2)), 7.0)
    val t = NDArray(Array(1, 2, 3, 4, 5, 6), Array(2, 3)).T
    t.setAt(Array(2, 1), 60)
    assertEquals(t.at(Array(2, 1)), 60)
    assertEquals(t(2, 1), 60)
    intercept[InvalidNDArray](v.at(Array(0, 2)))
    intercept[InvalidNDArray](v.setAt(Array(0, 2), 1.0))
    intercept[IndexOutOfBoundsException](v.at(Array(4)))
    intercept[IndexOutOfBoundsException](v.setAt(Array(-1), 1.0))
  }

  test("coordinates in apply do not compile as an element, and the error names at") {
    assert(compileErrors("""
      val a = NDArray(Array(1, 2, 3, 4), Array(2, 2))
      val x: Int = a(Array(1, 1))
    """).nonEmpty)
    assert(compileErrors("""
      val a = NDArray(Array(1, 2, 3, 4), Array(2, 2))
      a(Array(1, 1)) = 9
    """).nonEmpty)
    val e = intercept[InvalidNDArray](NDArray(Array(1, 2, 3, 4), Array(2, 2))(Array(1, 1)))
    assert(e.message.contains("`at`"), e.message)
  }
end GatherSuite
