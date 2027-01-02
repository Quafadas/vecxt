package vecxt

import scala.compiletime.testing.typeCheckErrors
import scala.compiletime.testing.typeChecks
import scala.reflect.ClassTag

import munit.FunSuite

import all.*
import vecxt.broadcast.ShapeMismatchException
import vecxt.rangeExtender.RangeExtender

/** `a(Array(0, 2), ::) += x`, and the other in-place operators, change `a` whether the selection is a view or a copy.
  */
class SelectionCompoundAssignmentSuite extends FunSuite:

  private val (nRows, nCols) = (5, 4)

  // Consecutive, sparse, out of order, single, empty, repeated.
  private val rowPicks =
    List(Array(1, 2, 3), Array(0, 2, 4), Array(4, 0, 3), Array(2), Array.empty[Int], Array(3, 1, 3))
  private val colPicks: List[RangeExtender] =
    List(::, 1 to 2, 3 to 0 by -2, Array(0, 1), Array(3, 0), Array(1), Array.empty[Int])

  private def positions(r: RangeExtender, size: Int): Seq[Int] = r match
    case _: ::.type    => 0 until size
    case r: Range      => r
    case a: Array[Int] => a.toSeq

  private def matrices[A: ClassTag](f: Int => A): List[Matrix[A]] = List(
    Matrix(Array.tabulate(nRows * nCols)(f), nRows, nCols),
    Matrix(Array.tabulate(nRows * nCols)(f), nCols, nRows).T,
    Matrix(Array.tabulate((nRows + 3) * (nCols + 1))(f), nRows + 3, nCols + 1).submatrix(2 to nRows + 1, 1 to nCols)
  )

  private def at[A](m: Matrix[A], i: Int, j: Int): A = m.raw(m.offset + i * m.rowStride + j * m.colStride)
  private def at[A](a: NDArray[A], i: Int, j: Int): A = a.data(a.offset + i * a.strides(0) + j * a.strides(1))

  /** Checks `act` on every layout and selection against `f(old, k)`, for the k-th selected element. */
  private def checkMatrix[A: ClassTag](make: Int => A, f: (A, Int) => A)(
      act: (Matrix[A], Array[Int], RangeExtender, Int, Int) => Unit
  ): Unit =
    for layout <- 0 until 3; rows <- rowPicks; cols <- colPicks do
      val m = matrices(make)(layout)
      val before = matrices(make)(layout)
      val raw = m.raw.toSeq
      val (r, c) = (positions(rows, nRows), positions(cols, nCols))
      val want = (for j <- 0 until nCols; i <- 0 until nRows yield (i, j) -> at(before, i, j)).toMap ++
        (for (j, jj) <- c.zipWithIndex; (i, ii) <- r.zipWithIndex
        yield (i, j) -> f(at(before, i, j), ii + jj * r.length))
      act(m, rows, cols, r.length, c.length)
      for j <- 0 until nCols; i <- 0 until nRows do
        assertEquals(at(m, i, j), want((i, j)), s"layout $layout, rows $r, cols $c, ($i, $j)")
      end for
      // Nothing outside a view is touched.
      val inside = (for j <- 0 until nCols; i <- 0 until nRows yield m.layout.linearIndex(i, j)).toSet
      m.raw.indices.filterNot(inside).foreach(k => assertEquals(m.raw(k), raw(k)))
    end for
  end checkMatrix

  private def checkNDArray[A: ClassTag](make: Int => A, f: (A, Int) => A)(
      act: (NDArray[A], Array[Int], RangeExtender, Int, Int) => Unit
  ): Unit =
    def arrays = List(
      NDArray(Array.tabulate(nRows * nCols)(make), Array(nRows, nCols)),
      NDArray(Array.tabulate(nRows * nCols)(make), Array(nCols, nRows)).T
    )
    for layout <- 0 until 2; rows <- rowPicks; cols <- colPicks do
      val a = arrays(layout)
      val before = arrays(layout)
      val (r, c) = (positions(rows, nRows), positions(cols, nCols))
      val want = (for j <- 0 until nCols; i <- 0 until nRows yield (i, j) -> at(before, i, j)).toMap ++
        (for (j, jj) <- c.zipWithIndex; (i, ii) <- r.zipWithIndex
        yield (i, j) -> f(at(before, i, j), ii + jj * r.length))
      act(a, rows, cols, r.length, c.length)
      for j <- 0 until nCols; i <- 0 until nRows do
        assertEquals(at(a, i, j), want((i, j)), s"layout $layout, rows $r, cols $c, ($i, $j)")
      end for
    end for
  end checkNDArray

  private def nd[A: ClassTag](r: Int, c: Int)(f: Int => A) = NDArray(Array.tabulate(r * c)(f), Array(r, c))

  private inline def mat[A: ClassTag](r: Int, c: Int)(f: Int => A)(inline body: Matrix[A] => Unit): Unit =
    body(Matrix(Array.tabulate(r * c)(f), r, c))

  test("the examples from the issue") {
    val a = NDArray(Array(1.0, 2.0, 3.0, 4.0, 5.0, 6.0), Array(3, 2))
    a(Array(0, 2), ::) += 10.0
    assertEquals(a.toArray.toList, List(11.0, 2.0, 13.0, 14.0, 5.0, 16.0))
    val m = Matrix(Array(1.0, 2.0, 3.0, 4.0, 5.0, 6.0), 3, 2)
    m(Array(0, 2), ::) += 10.0
    assertEquals(m.raw.toList, List(11.0, 2.0, 13.0, 14.0, 5.0, 16.0))
  }

  test("Matrix[Double] and a number") {
    checkMatrix[Double](_ + 1.0, (x, _) => x + 3.0)((m, r, c, _, _) => m(r, c) += 3.0)
    checkMatrix[Double](_ + 1.0, (x, _) => x - 3.0)((m, r, c, _, _) => m(r, c) -= 3.0)
    checkMatrix[Double](_ + 1.0, (x, _) => x * 3.0)((m, r, c, _, _) => m(r, c) *= 3.0)
    checkMatrix[Double](_ + 1.0, (x, _) => x / 4.0)((m, r, c, _, _) => m(r, c) /= 4.0)
  }

  test("Matrix[Float] and a number") {
    checkMatrix[Float](_ + 1.0f, (x, _) => x + 3.0f)((m, r, c, _, _) => m(r, c) += 3.0f)
    checkMatrix[Float](_ + 1.0f, (x, _) => x - 3.0f)((m, r, c, _, _) => m(r, c) -= 3.0f)
    checkMatrix[Float](_ + 1.0f, (x, _) => x * 3.0f)((m, r, c, _, _) => m(r, c) *= 3.0f)
    checkMatrix[Float](_ + 1.0f, (x, _) => x / 4.0f)((m, r, c, _, _) => m(r, c) /= 4.0f)
  }

  test("Matrix[Double] and a matrix") {
    checkMatrix[Double](_ + 1.0, (x, k) => x + (k + 2.0))((m, r, c, i, j) => mat(i, j)(_ + 2.0)(m(r, c) += _))
    checkMatrix[Double](_ + 1.0, (x, k) => x - (k + 2.0))((m, r, c, i, j) => mat(i, j)(_ + 2.0)(m(r, c) -= _))
    checkMatrix[Double](_ + 1.0, (x, k) => x * (k + 2.0))((m, r, c, i, j) => mat(i, j)(_ + 2.0)(m(r, c) *= _))
    checkMatrix[Double](_ + 1.0, (x, k) => x / (k + 2.0))((m, r, c, i, j) => mat(i, j)(_ + 2.0)(m(r, c) /= _))
  }

  test("Matrix[Float] and a matrix") {
    checkMatrix[Float](_ + 1f, (x, k) => x + (k + 2f))((m, r, c, i, j) => mat(i, j)(_ + 2f)(m(r, c) += _))
    checkMatrix[Float](_ + 1f, (x, k) => x - (k + 2f))((m, r, c, i, j) => mat(i, j)(_ + 2f)(m(r, c) -= _))
    checkMatrix[Float](_ + 1f, (x, k) => x * (k + 2f))((m, r, c, i, j) => mat(i, j)(_ + 2f)(m(r, c) *= _))
    checkMatrix[Float](_ + 1f, (x, k) => x / (k + 2f))((m, r, c, i, j) => mat(i, j)(_ + 2f)(m(r, c) /= _))
  }

  test("Matrix[Int]") {
    checkMatrix[Int](_ + 1, (x, _) => x + 3)((m, r, c, _, _) => m(r, c) += 3)
    checkMatrix[Int](_ + 1, (x, _) => x - 3)((m, r, c, _, _) => m(r, c) -= 3)
    checkMatrix[Int](_ + 1, (x, _) => x * 3)((m, r, c, _, _) => m(r, c) *= 3)
    checkMatrix[Int](_ + 1, (x, k) => x + (k + 2))((m, r, c, i, j) => mat(i, j)(_ + 2)(m(r, c) += _))
    checkMatrix[Int](_ + 1, (x, k) => x - (k + 2))((m, r, c, i, j) => mat(i, j)(_ + 2)(m(r, c) -= _))
    checkMatrix[Int](_ + 1, (x, k) => x * (k + 2))((m, r, c, i, j) => mat(i, j)(_ + 2)(m(r, c) *= _))
  }

  test("NDArray[Double]") {
    checkNDArray[Double](_ + 1.0, (x, _) => x + 3.0)((a, r, c, _, _) => a(r, c) += 3.0)
    checkNDArray[Double](_ + 1.0, (x, _) => x - 3.0)((a, r, c, _, _) => a(r, c) -= 3.0)
    checkNDArray[Double](_ + 1.0, (x, _) => x * 3.0)((a, r, c, _, _) => a(r, c) *= 3.0)
    checkNDArray[Double](_ + 1.0, (x, _) => x / 4.0)((a, r, c, _, _) => a(r, c) /= 4.0)
    checkNDArray[Double](_ + 1.0, (x, k) => x + (k + 2.0))((a, r, c, i, j) => a(r, c) += nd(i, j)(_ + 2.0))
    checkNDArray[Double](_ + 1.0, (x, k) => x - (k + 2.0))((a, r, c, i, j) => a(r, c) -= nd(i, j)(_ + 2.0))
    checkNDArray[Double](_ + 1.0, (x, k) => x * (k + 2.0))((a, r, c, i, j) => a(r, c) *= nd(i, j)(_ + 2.0))
    checkNDArray[Double](_ + 1.0, (x, k) => x / (k + 2.0))((a, r, c, i, j) => a(r, c) /= nd(i, j)(_ + 2.0))
  }

  test("NDArray[Float] and NDArray[Int]") {
    checkNDArray[Float](_ + 1f, (x, _) => x + 3f)((a, r, c, _, _) => a(r, c) += 3f)
    checkNDArray[Float](_ + 1f, (x, k) => x / (k + 2f))((a, r, c, i, j) => a(r, c) /= nd(i, j)(_ + 2f))
    checkNDArray[Int](_ + 1, (x, _) => x - 3)((a, r, c, _, _) => a(r, c) -= 3)
    checkNDArray[Int](_ + 1, (x, k) => x * (k + 2))((a, r, c, i, j) => a(r, c) *= nd(i, j)(_ + 2))
  }

  test("assigning values, for every kind of element") {
    checkNDArray[Double](_.toDouble, (_, k) => -k.toDouble)((a, r, c, i, j) => a(r, c) = nd(i, j)(-_.toDouble))
    checkNDArray[Float](_.toFloat, (_, k) => -k.toFloat)((a, r, c, i, j) => a(r, c) = nd(i, j)(-_.toFloat))
    checkNDArray[Int](i => i, (_, k) => -k)((a, r, c, i, j) => a(r, c) = nd(i, j)(-_))
    checkNDArray[Long](_.toLong, (_, k) => -k.toLong)((a, r, c, i, j) => a(r, c) = nd(i, j)(-_.toLong))
    checkNDArray[Boolean](_ % 3 == 0, (_, k) => k % 2 == 0)((a, r, c, i, j) => a(r, c) = nd(i, j)(_ % 2 == 0))
    checkNDArray[Byte](_.toByte, (_, k) => (-k).toByte)((a, r, c, i, j) => a(r, c) = nd(i, j)(k => (-k).toByte))
    checkNDArray[Short](_.toShort, (_, k) => (-k).toShort)((a, r, c, i, j) => a(r, c) = nd(i, j)(k => (-k).toShort))
    checkNDArray[Char](_.toChar, (_, k) => ('a' + k).toChar)((a, r, c, i, j) =>
      a(r, c) = nd(i, j)(k => ('a' + k).toChar)
    )
    checkNDArray[String](_.toString, (_, k) => s"v$k")((a, r, c, i, j) => a(r, c) = nd(i, j)(k => s"v$k"))
    checkMatrix[Int](i => i, (_, k) => -k)((m, r, c, i, j) => mat(i, j)(-_)(x => m(r, c) = x))
  }

  test("one row or column of a Matrix") {
    for m <- matrices(_.toDouble) do
      val before = m.deepCopy
      m(Array(0, 2), 1) += 10.0
      m(3, Array(0, 3)) *= 2.0
      for i <- 0 until nRows; j <- 0 until nCols do
        val old = at(before, i, j)
        val want =
          if j == 1 && (i == 0 || i == 2) then old + 10.0 else if i == 3 && (j == 0 || j == 3) then old * 2 else old
        assertEquals(at(m, i, j), want)
      end for
    end for
  }

  test("Range and :: still give views, and change the original") {
    for m <- matrices(_.toDouble) do
      val before = m.deepCopy
      val rows = m(1 to 2, ::)
      rows += 10.0
      m(::, 0) += 100.0
      m(4, ::) += 1000.0
      for i <- 0 until nRows; j <- 0 until nCols do
        val add = (if i == 1 || i == 2 then 10.0 else 0.0) + (if j == 0 then 100.0 else 0.0) +
          (if i == 4 then 1000.0 else 0.0)
        assertEquals(at(m, i, j), at(before, i, j) + add)
      end for
    end for
    val a = NDArray(Array.tabulate(6)(_.toDouble), Array(3, 2))
    assert(a(1 to 2, ::).data eq a.data)
    val all = a(::, ::)
    all += 1.0
    assertEquals(a.toArray.toList, List(1.0, 2.0, 3.0, 4.0, 5.0, 6.0))
  }

  test("a selection whose type does not say what it is") {
    val m = Matrix(Array.tabulate(9)(_.toDouble), 3, 3)
    for r <- List[RangeExtender](::, 0 to 1, Array(0, 2)) do m(r, ::) += 1.0
    end for
    assertEquals(m.raw.toList, List(3.0, 3.0, 4.0, 6.0, 6.0, 7.0, 9.0, 9.0, 10.0))
  }

  test("three and four axes") {
    val a = NDArray(Array.tabulate(24)(_.toDouble), Array(2, 3, 4))
    a(::, Array(0, 2), Array(3, 1)) += 100.0
    for i <- 0 until 2; j <- 0 until 3; k <- 0 until 4 do
      val old = (i + 2 * j + 6 * k).toDouble
      assertEquals(a(i, j, k), if j != 1 && (k == 1 || k == 3) then old + 100.0 else old)
    end for
    val b = NDArray(Array.tabulate(24)(_.toDouble), Array(2, 1, 3, 4))
    b(Array(1), ::, Array(0, 2), 0 to 1) *= 2.0
    for i <- 0 until 2; j <- 0 until 3; k <- 0 until 4 do
      val old = (i + 2 * j + 6 * k).toDouble
      assertEquals(b(i, 0, j, k), if i == 1 && j != 1 && k <= 1 then old * 2 else old)
    end for
  }

  test("values may be 0-d, or share memory with what they are assigned to") {
    val a = NDArray(Array.tabulate(6)(_.toDouble), Array(3, 2))
    a(Array(0, 2), ::) = NDArray.scalar(9.0)
    assertEquals(a.toArray.toList, List(9.0, 1.0, 9.0, 9.0, 4.0, 9.0))
    val b = NDArray(Array.tabulate(4)(_.toDouble), Array(2, 2))
    b(Array(0, 1), ::) = b.T
    assertEquals(b.toArray.toList, List(0.0, 2.0, 1.0, 3.0))
    val m = Matrix(Array.tabulate(4)(_.toDouble), 2, 2)
    m(Array(1, 0), ::) = m
    assertEquals(m.raw.toList, List(1.0, 0.0, 3.0, 2.0))
  }

  test("what does not fit throws, and changes nothing") {
    val a = NDArray(Array.tabulate(6)(_.toDouble), Array(3, 2))
    intercept[ShapeMismatchException](a(Array(0, 2), ::) = NDArray(Array(1.0, 2.0), Array(2, 1)))
    intercept[java.lang.IndexOutOfBoundsException](a(Array(0, 3), ::) += 1.0)
    intercept[InvalidNDArray](a(0 to 1, ::)(Array(0), ::) += 1.0)
    assertEquals(a.toArray.toList, List.tabulate(6)(_.toDouble))
    val m = Matrix(Array.tabulate(6)(_.toDouble), 3, 2)
    intercept[MatrixDimensionMismatch](m(Array(0, 2), ::) = Matrix(Array(1.0, 2.0), 1, 2))
    intercept[java.lang.IndexOutOfBoundsException](m(Array(0, 3), ::) += 1.0)
    assertEquals(m.raw.toList, List.tabulate(6)(_.toDouble))
  }

  test("the selection is evaluated once") {
    val m = Matrix(Array.tabulate(6)(_.toDouble), 3, 2)
    var calls = 0
    def rows =
      calls += 1; Array(0, 2)
    end rows
    m(rows, ::) += 1.0
    assertEquals(calls, 1)
  }

  test("what cannot change the original does not compile") {
    val m = Matrix(Array.tabulate(9)(_.toDouble), 3, 3)
    val f = Matrix(Array.tabulate(9)(_.toFloat), 3, 3)
    val a = NDArray(Array.tabulate(32)(_.toDouble), Array(2, 2, 2, 2, 2))
    val s = m(Array(0, 2), ::)
    val sf = f(Array(0, 2), ::)
    assert(!typeChecks("s += 1.0"))
    assert(!typeChecks("s /= s"))
    assert(!typeChecks("s += Array(1.0, 2.0, 3.0)"))
    assert(!typeChecks("sf -= Array(1.0f, 2.0f, 3.0f)"))
    assert(!typeChecks("2.0 += m(Array(0, 2), ::)"))
    assert(typeCheckErrors("2.0 *= s").exists(_.message.contains("may be a copy")))
    assert(!typeChecks("2.0f /= sf"))
    val n = Matrix(Array.tabulate(9)(identity), 3, 3)
    val sn = n(Array(0, 2), ::)
    assert(!typeChecks("sn += 1"))
    assert(!typeChecks("sn -= sn"))
    assert(!typeChecks("sn *= 2"))
    assert(typeChecks("n(0 to 1, ::) += 1"))
    assert(!typeChecks("a(Array(0), ::, ::, ::, ::) += 1.0"))
    // The same on a view or on a copy made on purpose.
    assert(typeChecks("m(0 to 1, ::) += Array(1.0, 2.0, 3.0)"))
    assert(typeChecks("2.0 *= m(0 to 1, ::)"))
    val copy = m(Array(0, 2), ::).deepCopy
    copy += 1.0
    assertEquals(m.raw.toList, List.tabulate(9)(_.toDouble))
  }

  test("a mask multiplied into a selection") {
    val m = Matrix(Array.tabulate(9)(_ + 1.0), 3, 3)
    m(Array(0, 2), ::) *:*= Matrix(Array(true, false, true, false, true, false), 2, 3)
    assertEquals(m.raw.toList, List(1.0, 2.0, 0.0, 4.0, 5.0, 0.0, 7.0, 8.0, 0.0))
    val f = Matrix(Array.tabulate(9)(_ + 1.0f), 3, 3)
    f(Array(0, 2), ::) *:*= Matrix(Array(true, false, true, false, true, false), 2, 3)
    assertEquals(f.raw.toList, List(1.0f, 2.0f, 0.0f, 4.0f, 5.0f, 0.0f, 7.0f, 8.0f, 0.0f))
  }
end SelectionCompoundAssignmentSuite
