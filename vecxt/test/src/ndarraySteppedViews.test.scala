package vecxt

import munit.FunSuite

import all.*

/** Ranges with a step select views. Every operation on one must agree with the same operation on a dense copy. */
class NDArraySteppedViewsSuite extends FunSuite:

  private val rows = 23
  private val cols = 18
  private def value(i: Int) = ((i * 7919) % 101 - 50) / 4.0
  private def source = NDArray(Array.tabulate(rows * cols)(value), Array(rows, cols))

  // 1 row, fewer rows than a SIMD register holds, and more.
  private val rowRanges =
    List(0 until rows by 2, rows - 1 to 0 by -1, 20 to 3 by -3, 1 until 8 by 3, 4 to 4 by 5, 2 until 19)
  private val colRanges = List(0 until cols by 3, cols - 1 to 0 by -1, 15 to 1 by -2, 5 to 5, 0 until cols)

  /** Each stepped view, transposed or not, with a copy built one element at a time. */
  private def views: List[(NDArray[Double], NDArray[Double])] =
    for
      r <- rowRanges
      c <- colRanges
      flip <- List(false, true)
    yield
      val s = source
      val v = s(r, c)
      assert(v.data eq s.data)
      val copy = NDArray((for j <- c; i <- r yield value(i + j * rows)).toArray, Array(r.length, c.length))
      if flip then (v.T, copy.T.deepCopy) else (v, copy)
      end if

  private def close(a: Double, b: Double): Unit = assertEqualsDouble(a, b, 1e-9 * (1 + math.abs(b)))
  private def same(a: NDArray[Double], b: NDArray[Double]): Unit =
    assertEquals(a.shape.toList, b.shape.toList)
    a.toArray.toList.zip(b.toArray.toList).foreach(close)
  end same

  test("elements, copies and shapes") {
    for (v, d) <- views do
      assertEquals(v.shape.toList, d.shape.toList)
      assertEquals(v.toArray.toList, d.data.toList)
      assertEquals(v.flatten.data.toList, d.data.toList)
      assertEquals(v.reshape(Array(d.numel)).data.toList, d.data.toList)
      assertEquals(v(v.shape(0) - 1, 0), d(d.shape(0) - 1, 0))
    end for
  }

  test("reductions") {
    for (v, d) <- views do
      close(v.sum, d.sum)
      close(v.mean, d.mean)
      close(v.norm, d.norm)
      close(v.variance, d.variance)
      assertEquals((v.min, v.max, v.argmax, v.argmin), (d.min, d.max, d.argmax, d.argmin))
      for axis <- 0 until 2 do
        same(v.sum(axis), d.sum(axis))
        same(v.max(axis), d.max(axis))
      end for
      val (mv, md) = (v > 0.0, d > 0.0)
      assertEquals(mv.countTrue, md.countTrue)
    end for
  }

  test("elementwise operations, where and masks") {
    for (v, d) <- views do
      same(v + 1.0, d + 1.0)
      same(v * v, d * d)
      same(v + d, d + d)
      same(d - v, d - d)
      same(v.abs, d.abs)
      same(where(v > 0.0, v, d), d)
      same(where(v > 0.0, v, 0.0), where(d > 0.0, d, 0.0))
      assertEquals(v(d > 0.0).data.toList, d(d > 0.0).data.toList)
    end for
  }

  test("matmul and dot") {
    for (v, d) <- views do
      same(v @@ v.T, d @@ d.T)
      same(v.T @@ d, d.T @@ d)
      same(d.T @@ v, d.T @@ d)
    end for
    // A broadcast operand has a stride of 0, which BLAS cannot read either.
    val wide = NDArray(Array(1.0, 2.0, 3.0), Array(3, 1)).broadcastTo(Array(3, 4))
    same(wide @@ wide.T, wide.deepCopy @@ wide.T.deepCopy)
    val x = NDArray(Array.tabulate(rows)(value), Array(rows))
    val back = x(rows - 1 to 0 by -1)
    close(back.dot(x), back.deepCopy.dot(x))
  }

  test("Float, Int and Boolean reductions") {
    val r = 21 to 0 by -3
    val f = NDArray(Array.tabulate(rows)(i => value(i).toFloat), Array(rows))(r)
    val n = NDArray(Array.tabulate(rows)(i => (i * 7) % 11), Array(rows))(r)
    val b = NDArray(Array.tabulate(rows)(i => (i * 7) % 5 < 2), Array(rows))(r)
    assertEquals((f.sum, f.max), (f.deepCopy.sum, f.deepCopy.max))
    assertEquals((n.sum, n.max, n.min), (n.deepCopy.sum, n.deepCopy.max, n.deepCopy.min))
    assertEquals((b.countTrue, b.any, b.all), (b.deepCopy.countTrue, b.deepCopy.any, b.deepCopy.all))
  }

  test("a step on a step, and on three axes") {
    val x = NDArray(Array.tabulate(20)(i => i), Array(20))
    assertEquals(x(1 until 20 by 2)(9 to 0 by -4).toArray.toList, List(19, 11, 3))
    val a = NDArray(Array.tabulate(4 * 5 * 6)(i => i), Array(4, 5, 6))
    val got = a(3 to 0 by -2, ::, 1 until 6 by 4)
    val want = for k <- List(1, 5); j <- 0 until 5; i <- List(3, 1) yield i + 4 * j + 20 * k
    assertEquals(got.toArray.toList, want)
  }

  test("writing to a stepped view changes the original, and writing to a deepCopy does not") {
    val s = source
    val v = s(0 until rows by 2, ::)
    v(1, 0) = 99.0
    assertEquals(s(2, 0), 99.0)
    val c = v.deepCopy
    assert(c.isColMajor)
    c(1, 0) = -1.0
    assertEquals((v(1, 0), s(2, 0)), (99.0, 99.0))
    val dense = s.deepCopy
    dense(0, 0) = 1234.0
    assert(s(0, 0) != 1234.0)
  }

  test("empty ranges with a step, and an index array beside a stepped range") {
    val s = source
    assertEquals(s(0 until 0 by 2, ::).shape.toList, List(0, cols))
    val g = s(4 to 0 by -2, Array(3, 1))
    assert(!(g.data eq s.data))
    assertEquals(g.toArray.toList, (for j <- List(3, 1); i <- List(4, 2, 0) yield value(i + j * rows)))
  }
end NDArraySteppedViewsSuite
