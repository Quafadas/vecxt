package vecxt

import munit.FunSuite

import all.*

/** Operands which share memory, and sums too large for the element type. */
class NDArrayCorrectnessSuite extends FunSuite:

  // ── In-place operations where the right-hand side is a view of the left ───

  private val square = Array(1, 2, 3, 4, 5, 6, 7, 8, 9)
  private val squareT = Array(1, 4, 7, 2, 5, 8, 3, 6, 9)

  private def expected(f: (Int, Int) => Double): List[Double] =
    square.zip(squareT).map((x, y) => f(x, y)).toList

  test("in-place Double ops read all of a transposed view of the array before writing") {
    def run(op: (NDArray[Double], NDArray[Double]) => Unit): List[Double] =
      val a = NDArray(square.map(_.toDouble), Array(3, 3))
      op(a, a.T)
      a.data.toList
    end run
    assertEquals(run(_ += _), expected(_ + _))
    assertEquals(run(_ -= _), expected(_ - _))
    assertEquals(run(_ *= _), expected(_ * _))
    assertEquals(run(_ /= _), expected(_.toDouble / _))
  }

  test("in-place Float ops read all of a transposed view of the array before writing") {
    def run(op: (NDArray[Float], NDArray[Float]) => Unit): List[Float] =
      val a = NDArray(square.map(_.toFloat), Array(3, 3))
      op(a, a.T)
      a.data.toList
    end run
    assertEquals(run(_ += _), expected(_ + _).map(_.toFloat))
    assertEquals(run(_ -= _), expected(_ - _).map(_.toFloat))
    assertEquals(run(_ *= _), expected(_ * _).map(_.toFloat))
    val quotients = square.zip(squareT).map((x, y) => x.toFloat / y.toFloat)
    run(_ /= _).zip(quotients).foreach((got, want) => assertEqualsFloat(got, want, 1e-6f))
  }

  test("in-place Int ops read all of a transposed view of the array before writing") {
    def run(op: (NDArray[Int], NDArray[Int]) => Unit): List[Double] =
      val a = NDArray(square.clone(), Array(3, 3))
      op(a, a.T)
      a.data.toList.map(_.toDouble)
    end run
    assertEquals(run(_ += _), expected(_ + _))
    assertEquals(run(_ -= _), expected(_ - _))
    assertEquals(run(_ *= _), expected(_ * _))
  }

  test("subtracting an array's own first row, broadcast, from every row") {
    val a = NDArray(square.map(_.toDouble), Array(3, 3))
    a -= a.slice(0, 0, 1).broadcastTo(Array(3, 3))
    assertEquals(a.data.toList, List(0.0, 1.0, 2.0, 0.0, 1.0, 2.0, 0.0, 1.0, 2.0))
  }

  test("in-place with itself, in the same order") {
    val a = NDArray(Array(1.0, 2.0, 3.0, 4.0), Array(2, 2))
    a += a
    assertEquals(a.data.toList, List(2.0, 4.0, 6.0, 8.0))
  }

  test("a mask which is a view of the array it assigns to") {
    val a = NDArray(Array(false, true, false, false), Array(2, 2))
    a(a.T) = true
    assertEquals(a.data.toList, List(false, true, true, false))
    val b = NDArray(Array(true, true, true, true), Array(2, 2))
    b(b.T) = false
    assertEquals(b.data.toList, List(false, false, false, false))
  }

  // ── Row-major NDArray[Int], in place ──────────────────────────────────────

  test("in-place Int ops accept a row-major array, whatever the order of the other") {
    def rowMajor = NDArray(Array(1, 2, 3, 4, 5, 6), Array(2, 3), Array(3, 1))
    val sameOrder = NDArray(Array(10, 20, 30, 40, 50, 60), Array(2, 3), Array(3, 1))
    val otherOrder = NDArray(Array(10, 40, 20, 50, 30, 60), Array(2, 3))
    for b <- List(sameOrder, otherOrder) do
      val sum = rowMajor
      sum += b
      assertEquals(sum.data.toList, List(11, 22, 33, 44, 55, 66))
      val difference = rowMajor
      difference -= b
      assertEquals(difference.data.toList, List(-9, -18, -27, -36, -45, -54))
      val product = rowMajor
      product *= b
      assertEquals(product.data.toList, List(10, 40, 90, 160, 250, 360))
    end for
  }

  // ── Sums too large for the element type ───────────────────────────────────

  private val big = Int.MaxValue

  test("mean of Ints whose sum overflows") {
    val a = NDArray(Array(big, big, big, big - 2), Array(2, 2))
    assertEquals(a.mean, big - 0.5)
    assertEquals(a.T.mean, big - 0.5)
    assertEquals(a.slice(0, 0, 1).mean, big.toDouble)
    assertEquals(NDArray(Array.fill(37)(Int.MinValue), Array(37)).mean, Int.MinValue.toDouble)
  }

  test("mean and variance of an Array[Int] whose sum overflows") {
    val a = Array(big, big, big - 2, big - 2, big - 1)
    assertEquals(a.mean, big - 1.0)
    assertEqualsDouble(a.variance, 0.8, 1e-12)
  }

  test("mean(axis) of Ints whose sum overflows") {
    val a = NDArray(Array(big, big, big, big - 2), Array(2, 2))
    assertEquals(a.mean(0).data.toList, List(big.toDouble, big - 1.0))
    assertEquals(a.mean(1).data.toList, List(big.toDouble, big - 1.0))
    assertEquals(a.T.mean(0).data.toList, List(big.toDouble, big - 1.0))
  }

  test("sum(axis) and mean(axis) of Floats do not stall once the total is large") {
    // 2²⁴ + 1 is not a Float, so adding ones to 2²⁴ in Float never gets anywhere.
    val start = 16777216.0f
    val n = 1001
    val column = Array.fill(n)(1.0f)
    column(0) = start
    val a = NDArray(column ++ column, Array(n, 2))
    val want = List.fill(2)(start + 1000.0f)
    assertEquals(a.sum(0).data.toList, want)
    assertEquals(a.T.sum(1).data.toList, want)
    val wantMean = List.fill(2)(((start.toDouble + 1000.0) / n).toFloat)
    assertEquals(a.mean(0).data.toList, wantMean)
    assertEquals(a.T.mean(1).data.toList, wantMean)
  }

  test("reducing an axis of length 0 gives one element for each of the others") {
    val ints = NDArray(Array.empty[Int], Array(0, 4))
    assertEquals(ints.sum(0).data.toList, List(0, 0, 0, 0))
    assertEquals(ints.mean(0).shape.toList, List(4))
    assert(ints.mean(0).data.length == 4 && ints.mean(0).data.forall(_.isNaN))
    val floats = NDArray(Array.empty[Float], Array(0, 4))
    assertEquals(floats.sum(0).data.toList, List(0.0f, 0.0f, 0.0f, 0.0f))
    assert(floats.mean(0).data.length == 4 && floats.mean(0).data.forall(_.isNaN))
    assertEquals(floats.sum(1).data.length, 0)
  }

end NDArrayCorrectnessSuite
