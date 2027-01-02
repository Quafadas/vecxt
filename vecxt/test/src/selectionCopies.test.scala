package vecxt

import munit.FunSuite

import all.*
import vecxt.rangeExtender.RangeExtender

/** As in NumPy, `Range` and `::` give a view, and an index array or a mask a copy, whatever values are in it. */
class SelectionCopiesSuite extends FunSuite:

  private val start = List.tabulate(9)(_.toDouble)
  private def matrix = Matrix(start.toArray, 3, 3)
  private def array = NDArray(start.toArray, Array(3, 3))

  /** Every layout has its own strides and offset. */
  private def layouts: List[(String, Matrix[Double])] = List(
    "column-major" -> matrix,
    "row-major" -> matrix.transpose,
    "reversed" -> matrix(2 to 0 by -1, ::)
  )

  test("a Matrix selected by index is a copy") {
    for
      (name, _) <- layouts
      rows <- List(Array(0, 1, 2), Array(1, 2), Array(1), Array(0, 2), Array(2, 1), Array(1, 1))
    do
      val m = layouts.toMap.apply(name)
      val before = m.raw.toList
      val clue = s"$name ${rows.mkString(",")}"
      val byRow = m(rows, ::)
      val byColumn = m(::, rows)
      val both = m(rows, rows)
      val column = m(rows, 1)
      val row = m(1, rows)
      val mixed = m(rows, 0 to 1)
      assertEquals(byRow(rows.length - 1, 2), m(rows.last, 2), clue)
      assertEquals(byColumn(2, rows.length - 1), m(2, rows.last), clue)
      for s <- List(byRow, byColumn, both, column, row, mixed, m.submatrix(rows, ::)) do
        s(0, 0) = -1.0
        assertEquals(s(0, 0), -1.0, clue)
        assert(!(s.raw eq m.raw), clue)
      end for
      assertEquals(m.raw.toList, before, clue)
    end for
  }

  test("a Matrix selected by Range or :: is a view") {
    for (name, m) <- layouts do
      val views = List(m(1 to 1, ::), m(::, 0 to 2 by 2), m(2 to 0 by -1, 1 to 2), m(::, 1), m(1, ::), m(0 to 1, 2))
      for s <- views do assert(s.raw eq m.raw, name)
      end for
      val column = m(::, 1)
      column(2, 0) = -1.0
      assertEquals(m(2, 1), -1.0, name)
      val row = m(2, ::)
      row(0, 0) = -2.0
      assertEquals(m(2, 0), -2.0, name)
    end for
  }

  test("an NDArray selected by index or mask is a copy") {
    for rows <- List(Array(0, 1, 2), Array(1, 2), Array(1), Array(0, 2), Array(1, 1)) do
      val a = array
      val s = a(rows, ::)
      s(0, 0) = -1.0
      s.setAt(Array(0, 1), -1.0)
      assertEquals(s(0, 0), -1.0)
      assertEquals(s(0, 1), -1.0)
      val mixed = a(0 to 1, rows)
      mixed(0, 0) = -1.0
      assertEquals(a.data.toList, start)
    end for
    val a = array
    val s = a(a >= 0.0)
    s(0) = -1.0
    s(s > 5.0) = -2.0
    assertEquals(s.toArray.toList, List(-1.0, 1.0, 2.0, 3.0, 4.0, 5.0, -2.0, -2.0, -2.0))
    assertEquals(a.data.toList, start)

    val a3 = NDArray(Array.tabulate(8)(_.toDouble), Array(2, 2, 2))
    val s3 = a3(Array(0, 1), ::, ::)
    s3(0, 0, 0) = -1.0
    assertEquals(a3(0, 0, 0), 0.0)
    val a4 = NDArray(Array.tabulate(16)(_.toDouble), Array(2, 2, 2, 2))
    val s4 = a4(::, ::, ::, Array(0, 1))
    s4(0, 0, 0, 0) = -1.0
    assertEquals(a4(0, 0, 0, 0), 0.0)
  }

  test("an NDArray selected by Range or :: is a view") {
    val a = array
    val s = a(1 to 2, ::)
    s(0, 0) = -1.0
    assertEquals(a(1, 0), -1.0)
  }

  test("writing to part of a selection changes the selection only") {
    val m = matrix
    val s = m(Array(0, 1), ::)
    s(0 to 1, 0 to 0) = Matrix(Array(-1.0, -2.0), 2, 1)
    s(Array(0, 1), 1) += 10.0
    s(1 to 1, ::) *= 2.0
    assertEquals(s.raw.toList, List(-1.0, -4.0, 13.0, 28.0, 6.0, 14.0))
    assertEquals(m.raw.toList, start)
  }

  test("+= in one expression still changes the original, when the indices are consecutive too") {
    val m = matrix
    m(Array(1, 2), ::) += 10.0
    assertEquals(m.raw.toList, List(0.0, 11.0, 12.0, 3.0, 14.0, 15.0, 6.0, 17.0, 18.0))
    val a = array
    a(Array(1, 2), ::) += 10.0
    assertEquals(a.data.toList, m.raw.toList)
  }

  test("the type Matrix or NDArray allows changing the copy") {
    val m = matrix
    val s: Matrix[Double] = m(Array(1, 2), ::)
    s *= 3.0
    s.`sqrt!`
    assertEquals(m.raw.toList, start)
    val a = array
    val t: NDArray[Double] = a(Array(1, 2), ::)
    t *= 3.0
    assertEquals(t(0, 0), 3.0)
    assertEquals(a.data.toList, start)
  }

  test("what the selection is counts, not its static type") {
    val m = matrix
    val range: RangeExtender = 1 to 2
    val indices: RangeExtender = Array(1, 2)
    assert(m(range, ::).raw eq m.raw)
    assert(!(m(indices, ::).raw eq m.raw))
  }
end SelectionCopiesSuite
