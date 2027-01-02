package vecxt

import scala.compiletime.testing.typeChecks
import scala.reflect.ClassTag

import munit.FunSuite

import all.*
import vecxt.broadcast.ShapeMismatchException

/** `a(mask) += x` and the other in-place operators change `a`, as does `a(mask) = values`. */
class MaskCompoundAssignmentSuite extends FunSuite:

  private val shapes = List((1, 1), (1, 5), (5, 1), (3, 4), (17, 3), (0, 3), (3, 0))

  private def owned[A: ClassTag](rows: Int, cols: Int)(f: Int => A): List[NDArray[A]] = List(
    NDArray(Array.tabulate(rows * cols)(f), Array(rows, cols)),
    NDArray(Array.tabulate(rows * cols)(f), Array(cols, rows)).T
  )

  private def masks(rows: Int, cols: Int): List[NDArray[Boolean]] =
    List[Int => Boolean](i => (i * 7) % 5 < 2, _ => true, _ => false).flatMap { f =>
      // `slice` and `broadcastTo` are for arrays with elements.
      val views =
        if rows == 0 || cols == 0 then Nil
        else
          List(
            NDArray(Array.tabulate((rows + 3) * cols)(f), Array(rows + 3, cols)).slice(0, 2, 2 + rows),
            NDArray(Array.tabulate(rows)(f), Array(rows, 1)).broadcastTo(Array(rows, cols))
          )
      owned(rows, cols)(f) ++ views
    }

  private def at[A](a: NDArray[A], i: Int, j: Int): A = a.data(a.offset + i * a.strides(0) + j * a.strides(1))

  /** Applies `act` to every pair of layouts, and checks it against `f(old, k)` for the k-th selected element. */
  private def check[A: ClassTag](make: Int => A, f: (A, Int) => A)(
      act: (NDArray[A], NDArray[Boolean], Int) => Unit
  ): Unit =
    for (rows, cols) <- shapes; k <- 0 until 2; mask <- masks(rows, cols) do
      val a = owned(rows, cols)(make)(k)
      val before = owned(rows, cols)(make)(k)
      var selected = 0
      val want = for j <- 0 until cols; i <- 0 until rows
      yield
        if at(mask, i, j) then
          selected += 1
          f(at(before, i, j), selected - 1)
        else at(before, i, j)
      act(a, mask, selected)
      val got = for j <- 0 until cols; i <- 0 until rows yield at(a, i, j)
      assertEquals(got, want, s"$rows x $cols, layout $k")
    end for
  end check

  private def values[A: ClassTag](n: Int)(f: Int => A) = NDArray(Array.tabulate(n)(f), Array(n))

  test("the example from the issue") {
    val a = NDArray(Array(1.0, 2.0, 3.0), Array(3))
    a(a > 1.0) += 10.0
    assertEquals(a.toArray.toList, List(1.0, 12.0, 13.0))
  }

  test("Double and a number") {
    check[Double](_ + 1.0, (x, _) => x + 3.0)((a, m, _) => a(m) += 3.0)
    check[Double](_ + 1.0, (x, _) => x - 3.0)((a, m, _) => a(m) -= 3.0)
    check[Double](_ + 1.0, (x, _) => x * 3.0)((a, m, _) => a(m) *= 3.0)
    check[Double](_ + 1.0, (x, _) => x / 4.0)((a, m, _) => a(m) /= 4.0)
  }

  test("Double and an array") {
    check[Double](_ + 1.0, (x, k) => x + (k + 2.0))((a, m, n) => a(m) += values(n)(_ + 2.0))
    check[Double](_ + 1.0, (x, k) => x - (k + 2.0))((a, m, n) => a(m) -= values(n)(_ + 2.0))
    check[Double](_ + 1.0, (x, k) => x * (k + 2.0))((a, m, n) => a(m) *= values(n)(_ + 2.0))
    check[Double](_ + 1.0, (x, k) => x / (k + 2.0))((a, m, n) => a(m) /= values(n)(_ + 2.0))
  }

  test("Float and a number") {
    check[Float](_ + 1.0f, (x, _) => x + 3.0f)((a, m, _) => a(m) += 3.0f)
    check[Float](_ + 1.0f, (x, _) => x - 3.0f)((a, m, _) => a(m) -= 3.0f)
    check[Float](_ + 1.0f, (x, _) => x * 3.0f)((a, m, _) => a(m) *= 3.0f)
    check[Float](_ + 1.0f, (x, _) => x / 4.0f)((a, m, _) => a(m) /= 4.0f)
  }

  test("Float and an array") {
    check[Float](_ + 1.0f, (x, k) => x + (k + 2.0f))((a, m, n) => a(m) += values(n)(_ + 2.0f))
    check[Float](_ + 1.0f, (x, k) => x - (k + 2.0f))((a, m, n) => a(m) -= values(n)(_ + 2.0f))
    check[Float](_ + 1.0f, (x, k) => x * (k + 2.0f))((a, m, n) => a(m) *= values(n)(_ + 2.0f))
    check[Float](_ + 1.0f, (x, k) => x / (k + 2.0f))((a, m, n) => a(m) /= values(n)(_ + 2.0f))
  }

  test("Int and a number") {
    check[Int](_ + 1, (x, _) => x + 3)((a, m, _) => a(m) += 3)
    check[Int](_ + 1, (x, _) => x - 3)((a, m, _) => a(m) -= 3)
    check[Int](_ + 1, (x, _) => x * 3)((a, m, _) => a(m) *= 3)
    check[Int](_ + 1, (x, _) => x / 2)((a, m, _) => a(m) /= 2)
  }

  test("Int and an array") {
    check[Int](_ + 1, (x, k) => x + (k + 2))((a, m, n) => a(m) += values(n)(_ + 2))
    check[Int](_ + 1, (x, k) => x - (k + 2))((a, m, n) => a(m) -= values(n)(_ + 2))
    check[Int](_ + 1, (x, k) => x * (k + 2))((a, m, n) => a(m) *= values(n)(_ + 2))
    check[Int](_ + 1, (x, k) => x / (k + 2))((a, m, n) => a(m) /= values(n)(_ + 2))
  }

  test("a(mask) = values, for every kind of element") {
    check[Double](_.toDouble, (_, k) => -k.toDouble)((a, m, n) => a(m) = values(n)(-_.toDouble))
    check[Float](_.toFloat, (_, k) => -k.toFloat)((a, m, n) => a(m) = values(n)(-_.toFloat))
    check[Int](i => i, (_, k) => -k)((a, m, n) => a(m) = values(n)(-_))
    check[Long](_.toLong, (_, k) => -k.toLong)((a, m, n) => a(m) = values(n)(-_.toLong))
    check[Boolean](_ % 3 == 0, (_, k) => k % 2 == 0)((a, m, n) => a(m) = values(n)(_ % 2 == 0))
    check[Byte](_.toByte, (_, k) => (-k).toByte)((a, m, n) => a(m) = values(n)(k => (-k).toByte))
    check[Short](_.toShort, (_, k) => (-k).toShort)((a, m, n) => a(m) = values(n)(k => (-k).toShort))
    check[Char](_.toChar, (_, k) => ('a' + k).toChar)((a, m, n) => a(m) = values(n)(k => ('a' + k).toChar))
    check[String](_.toString, (_, k) => s"v$k")((a, m, n) => a(m) = values(n)(k => s"v$k"))
  }

  test("a(mask) selects in column-major order, in every layout") {
    for (rows, cols) <- shapes; a <- owned(rows, cols)(_.toDouble); mask <- masks(rows, cols) do
      val want = for j <- 0 until cols; i <- 0 until rows if at(mask, i, j) yield at(a, i, j)
      assertEquals(a(mask).toArray.toSeq, want: Seq[Double])
    end for
    val view = NDArray(Array.tabulate(12)(_.toDouble), Array(4, 3)).slice(0, 1, 3)
    assertEquals(view(view > 2.0).toArray.toList, List(5.0, 6.0, 9.0, 10.0))
  }

  test("values may be a strided view, 0-d, or share memory with the array") {
    val a = NDArray(Array(1.0, 2.0, 3.0, 4.0), Array(4))
    val reversed = a(3 to 0 by -1)
    a(a > 0.0) = reversed
    assertEquals(a.toArray.toList, List(4.0, 3.0, 2.0, 1.0))
    a(a > 2.0) = NDArray.scalar(0.5)
    assertEquals(a.toArray.toList, List(0.5, 0.5, 2.0, 1.0))
    a(a < 1.0) += NDArray.scalar(1.0)
    assertEquals(a.toArray.toList, List(1.5, 1.5, 2.0, 1.0))
  }

  test("an array of Boolean may be its own mask, also transposed") {
    val b = NDArray(Array(true, true, false, true), Array(2, 2))
    b(b.T) = NDArray(Array(false, false, false), Array(3))
    // b.T is [[true, true], [false, true]], so only (1, 0) keeps its value.
    assertEquals(b.toArray.toList, List(false, true, false, false))
  }

  test("0-d") {
    val a = NDArray.scalar(2.0)
    a(NDArray.scalar(true)) += 1.0
    assertEquals(a.toArray.toList, List(3.0))
  }

  test("three axes, row-major, with a permuted mask") {
    val a = NDArray(Array.tabulate(60)(_.toDouble), Array(5, 4, 3)).transpose(Array(2, 1, 0))
    val mask = NDArray(Array.tabulate(60)(_ % 3 == 0), Array(4, 5, 3)).transpose(Array(2, 0, 1))
    val want = where(mask, a + 10.0, a).toArray.toList
    a(mask) += 10.0
    assertEquals(a.toArray.toList, want)
  }

  test("the array and the mask are evaluated once") {
    val a = NDArray(Array(1.0, 2.0, 3.0), Array(3))
    var arrays, masks = 0
    def array =
      arrays += 1; a
    end array
    def mask =
      masks += 1; a > 1.0
    end mask
    array(mask) += 10.0
    assertEquals((arrays, masks), (1, 1))
    assertEquals(a.toArray.toList, List(1.0, 12.0, 13.0))
  }

  test("what does not fit throws, and changes nothing") {
    val a = NDArray(Array(1.0, 2.0, 3.0), Array(3))
    intercept[ShapeMismatchException](a(a > 1.0) = NDArray(Array(9.0), Array(1)))
    intercept[ShapeMismatchException](a(a > 1.0) = NDArray(Array(9.0, 9.0), Array(2, 1)))
    intercept[ShapeMismatchException](a(a > 1.0) += a)
    intercept[ShapeMismatchException](a(NDArray(Array(true), Array(1))) += 1.0)
    assertEquals(a.toArray.toList, List(1.0, 2.0, 3.0))

    val data = Array.tabulate(12)(_.toDouble)
    val view = NDArray(data, Array(4, 3)).slice(0, 1, 3)
    intercept[InvalidNDArray](view(view > 2.0) += 1.0)
    assertEquals(data.toList, List.tabulate(12)(_.toDouble))
  }

  test("a named copy has in-place operators only as an NDArray") {
    val a = NDArray(Array(1.0, 2.0, 3.0), Array(3))
    val named = a(a > 1.0)
    assert(!typeChecks("named += 1.0"))
    assert(!typeChecks("named -= 1.0"))
    assert(!typeChecks("named *= named"))
    assert(!typeChecks("named /= named"))
    val copy: NDArray[Double] = a(a > 1.0)
    copy += 1.0
    assertEquals(copy.toArray.toList, List(3.0, 4.0))
    assertEquals(a.toArray.toList, List(1.0, 2.0, 3.0))
  }

  test("arithmetic on empty arrays") {
    val d = Array.empty[Double]
    assertEquals(List(d + d, d - d, d * 2.0).map(_.length), List(0, 0, 0))
    val f = Array.empty[Float]
    assertEquals(List(f + f, f - f, f * 2.0f).map(_.length), List(0, 0, 0))
  }

  test("a whole number may be used for Double") {
    val a = NDArray(Array(1.0, 2.0, 3.0), Array(3))
    a(a > 1.0) = 5
    assertEquals(a.toArray.toList, List(1.0, 5.0, 5.0))
  }
end MaskCompoundAssignmentSuite
