package vecxt

import munit.FunSuite

import all.*
import vecxt.rangeExtender.MatrixRange.RangeExtender
import vecxt.rangeExtender.MatrixRange.range

/** Selecting and copying elements out of an `NDArray` or a `Matrix`, checked against reading them one at a time. */
class IndexingSuite extends FunSuite:

  /** The elements in column-major order. */
  private def elements[A](a: NDArray[A]): Vector[A] =
    a.shape
      .foldLeft(Vector(Vector.empty[Int]))((acc, size) => Vector.tabulate(size)(i => acc.map(_ :+ i)).flatten)
      .map(at => a.data(a.offset + at.zip(a.strides).map(_ * _).sum))

  private def layouts[A: scala.reflect.ClassTag](f: Int => A): List[(String, NDArray[A])] =
    def array(shape: Int*): NDArray[A] = NDArray(Array.tabulate(shape.product)(f), shape.toArray)
    // Both sides of the length at which whole runs are copied at once.
    val slices = (1 to 40).toList.flatMap { len =>
      val s = array(45, 3).slice(0, 2, 2 + len)
      List((s"slice of $len rows", s), (s"slice of $len rows, transposed", s.T))
    }
    slices ++ List(
      ("vector", array(30)),
      ("matrix", array(12, 3)),
      ("transposed", array(3, 12).T),
      ("one row", array(3, 12).slice(0, 1, 2)),
      ("one column", array(12, 3).slice(1, 1, 2)),
      ("one element", array(3, 4).slice(0, 1, 2).slice(1, 2, 3)),
      ("stretched along columns", array(12, 1).broadcastTo(Array(12, 3))),
      ("stretched along rows", array(1, 3).broadcastTo(Array(12, 3))),
      ("three axes, permuted", array(5, 7, 4).transpose(Array(2, 0, 1))),
      ("three axes, sliced", array(12, 7, 4).slice(0, 1, 11).slice(2, 1, 3)),
      ("no rows", array(0, 3)),
      ("no columns", array(3, 0).T)
    )
  end layouts

  private def checkCopies[A: scala.reflect.ClassTag](f: Int => A): Unit =
    layouts(f).foreach { (name, a) =>
      val want = elements(a)
      val copy = a.toArray
      assertEquals(copy.toVector, want, s"toArray $name")
      assertEquals(copy.getClass, a.data.getClass, s"toArray $name")
      assert(!(copy eq a.data), s"toArray must copy: $name")
      assertEquals(elements(a.flatten), want, s"flatten $name")
      // `reshape` rejects empty shapes.
      if a.numel > 0 then assertEquals(elements(a.reshape(Array(a.numel))), want, s"reshape $name")
      end if
    }

  test("toArray, flatten and reshape give column-major order in every layout") {
    checkCopies(_.toDouble)
    checkCopies(_.toFloat)
    checkCopies(identity)
    checkCopies(_.toLong)
    checkCopies(_ % 3 == 0)
    checkCopies(_.toByte)
    checkCopies(_.toShort)
    checkCopies(_.toChar)
    checkCopies(_.toString)
  }

  test("flatten of a transposed array follows the transpose, not storage order") {
    val t = NDArray(Array(1.0, 2.0, 3.0, 4.0, 5.0, 6.0), Array(2, 3)).T
    assertEquals(t.flatten.data.toList, List(1.0, 3.0, 5.0, 2.0, 4.0, 6.0))
  }

  test("0-d arrays") {
    val a = NDArray(Array(1.0, 2.0, 3.0), Array(3)).slice(0, 1, 2).squeeze
    assertEquals(a.ndim, 0)
    assertEquals(a.toArray.toList, List(2.0))
  }

  test("NDArray selection by index, range and ::") {
    def at(n: Int, s: RangeExtender): Seq[Int] = range(s, n).toSeq
    layouts(_.toDouble).filter((_, a) => a.ndim == 2 && a.numel > 0).foreach { (name, a) =>
      val (rows, cols) = (a.shape(0), a.shape(1))
      val pickRows = Array(rows - 1, 0, rows / 2, 0)
      val pickCols = Array(cols - 1, 0)
      val rowChoices = List[RangeExtender](pickRows, ::, 0 until rows, 0 until rows by 2, Array(rows - 1))
      val colChoices = List[RangeExtender](pickCols, ::, 0 until cols, 0 until cols by 2, Array(0))
      for i <- rowChoices.indices; j <- colChoices.indices do
        val r: RangeExtender = rowChoices(i)
        val c: RangeExtender = colChoices(j)
        val got = a(r, c)
        val want = for y <- at(cols, c); x <- at(rows, r) yield a(x, y)
        assertEquals(got.shape.toSeq, Seq(at(rows, r).length, at(cols, c).length), s"$name $i $j")
        assertEquals(elements(got), want.toVector, s"$name $i $j")
      end for
    }
  }

  test("Matrix selection and deepCopy") {
    val dense = Matrix(Array.tabulate(12 * 10)(_.toDouble), (12, 10))
    val view = dense(1 until 11, 2 until 9)
    val rowMajor = Matrix(Array.tabulate(12 * 10)(_.toDouble), 12, 10, 10, 1, 0)
    for (name, m) <- List(
        ("dense", dense),
        ("view", view),
        ("transposed view", view.transpose),
        ("row-major", rowMajor)
      )
    do
      def read(x: Matrix[Double]) = Vector.tabulate(x.rows, x.cols)((i, j) => x(i, j))
      for asRowMajor <- List(true, false) do
        val c = m.deepCopy(asRowMajor)
        assertEquals(read(c), read(m), s"deepCopy $name")
        assert(if asRowMajor then c.isDenseRowMajor else c.isDenseColMajor, s"deepCopy $name")
        assert(!(c.raw eq m.raw), s"deepCopy $name")
      end for
      val rowChoices = List[RangeExtender](Array(3, 0, 3), ::, 1 until 4, 0 until 5 by 2, Array(2), 4 to 1 by -1)
      val colChoices = List[RangeExtender](Array(5, 1), ::, 2 until 5, 0 until 5 by 2, Array(0))
      for i <- rowChoices.indices; j <- colChoices.indices do
        val r: RangeExtender = rowChoices(i)
        val c: RangeExtender = colChoices(j)
        val want = range(r, m.rows).toVector.map(x => range(c, m.cols).toVector.map(y => m(x, y)))
        assertEquals(read(m(r, c)), want, s"apply $name $i $j")
        assertEquals(read(m.submatrix(r, c)), want, s"submatrix $name $i $j")
      end for
    end for
  }

  test("a Matrix selection past the edge throws instead of reading another row or column") {
    val m = Matrix(Array(1.0, 2.0, 3.0, 4.0, 5.0, 6.0), (3, 2))
    val all: RangeExtender = ::
    val outside = List[RangeExtender](1 until 5, -1 until 2, Array(0, 4), Array(3))
    for i <- outside.indices do
      val rows: RangeExtender = outside(i)
      intercept[IndexOutOfBoundsException](m(rows, Array(0)))
      intercept[IndexOutOfBoundsException](m(rows, all))
      intercept[IndexOutOfBoundsException](m.transpose.apply(all, rows))
    end for
    val none = m(0 until 0, all)
    assertEquals((none.rows, none.cols), (0, 2))
  }

  test("a Matrix row, column or block is a view, not a copy") {
    val m = Matrix(Array.tabulate(12)(_.toDouble), (4, 3))
    for (name, v) <- List(
        ("column", m(::, 1)),
        ("row", m(1, ::)),
        ("block", m(1 to 2, 1 until 3))
      )
    do assert(v.raw eq m.raw, name)
    end for
    assert(!(m(Array(1, 2), ::).raw eq m.raw), "index array")
    m(::, 1)(2, 0) = 100.0
    assertEquals(m(2, 1), 100.0)
  }

  test("Boolean masks select and assign in every pair of layouts") {
    val as = layouts(_.toDouble)
    val masks = layouts(i => (i * 7) % 5 < 2)
    for
      (nameA, a) <- as
      (nameM, mask) <- masks
      if a.shape.sameElements(mask.shape)
    do
      val name = s"$nameA, mask $nameM"
      val chosen = elements(a).zip(elements(mask))
      assertEquals(a(mask).data.toVector, chosen.collect { case (x, true) => x }, name)
      if a.isContiguous && a.numel > 0 then
        val b = NDArray(a.data.clone(), a.shape.clone(), a.strides.clone(), a.offset)
        b(mask) = -1.0
        assertEquals(elements(b), chosen.map((x, keep) => if keep then -1.0 else x), name)
      end if
    end for
  }

  test("Boolean masks with everything or nothing selected") {
    val a = NDArray(Array.tabulate(12)(_.toDouble), Array(4, 3))
    assertEquals(a(NDArray(Array.fill(12)(true), Array(4, 3))).data.toList, a.data.toList)
    assertEquals(a(NDArray(Array.fill(12)(false), Array(4, 3))).numel, 0)
  }
end IndexingSuite
