package vecxt

import all.*

/** `Matrix[Int]` products against a triple loop. */
class IntMatMulSuite extends munit.FunSuite:

  /** Entries across the whole `Int` range, so products overflow and must wrap identically on every platform. */
  private def entries(rows: Int, cols: Int, seed: Int): (Int, Int) => Int =
    val rand = new scala.util.Random(seed)
    val values = Array.fill(rows * cols)(rand.nextInt())
    (i, j) => values(i + j * rows)
  end entries

  /** The same logical matrix dense, as an offset window, and with neither stride equal to 1, in both orientations. */
  private def layouts(rows: Int, cols: Int, f: (Int, Int) => Int): List[Matrix[Int]] =
    for (rowStride, colStride, offset) <- List(
        (1, rows, 0),
        (cols, 1, 0),
        (1, rows + 2, 3),
        (cols + 2, 1, 3),
        (2, 2 * rows + 1, 1),
        (2 * cols + 1, 2, 1)
      )
    yield
      val raw = Array.fill(offset + (rows - 1) * rowStride + (cols - 1) * colStride + 1)(123456789)
      for i <- 0 until rows; j <- 0 until cols do raw(offset + i * rowStride + j * colStride) = f(i, j)
      end for
      Matrix[Int](raw, rows, cols, rowStride, colStride, offset)

  private def tripleLoop(a: Matrix[Int], b: Matrix[Int], alpha: Int, beta: Int, c0: Int): Array[Int] =
    val out = new Array[Int](a.rows * b.cols)
    for i <- 0 until a.rows; j <- 0 until b.cols do
      var s = 0
      var k = 0
      while k < a.cols do
        s += a(i, k) * b(k, j)
        k += 1
      end while
      out(i + j * a.rows) = alpha * s + beta * c0
    end for
    out
  end tripleLoop

  private def check(rows: Int, inner: Int, cols: Int, alpha: Int, beta: Int): Unit =
    val as = layouts(rows, inner, entries(rows, inner, 1))
    val bs = layouts(inner, cols, entries(inner, cols, 2))
    val expected = tripleLoop(as.head, bs.head, alpha, beta, 7)
    for a <- as; b <- bs do
      val c = Matrix[Int](Array.fill(rows * cols)(7), rows, cols)
      a.`matmulInPlace!`(b, c, alpha, beta)
      assert(c.raw.sameElements(expected), s"$rows x $inner x $cols, a: ${a.layoutString}, b: ${b.layoutString}")
    end for
  end check

  test("a product worked by hand") {
    val a = Matrix.fromRows(Array(1, 2, 3), Array(4, 5, 6))
    val b = Matrix.fromRows(Array(7, 8), Array(9, 10), Array(11, 12))
    val c = a @@ b
    assertEquals(c.shape, (2, 2))
    assertEquals(c.raw.toSeq, Seq(58, 139, 64, 154))
    assertEquals(a.matmul(b).raw.toSeq, c.raw.toSeq)
  }

  test("every small shape, in every layout") {
    val sizes = List(1, 2, 3, 4, 5, 8, 9)
    for rows <- sizes; inner <- sizes; cols <- sizes do check(rows, inner, cols, 1, 0)
    end for
  }

  // Either side of a tile edge for 128, 256 and 512 bit vectors (12, 24 and 48 rows by 4 columns).
  test("shapes around the SIMD tile size, in every layout") {
    for rows <- List(11, 12, 13, 24, 25, 47, 48, 49); cols <- List(3, 4, 5, 9); inner <- List(1, 31) do
      check(rows, inner, cols, 1, 0)
    end for
  }

  // The JVM kernel works in blocks of 192 rows, 256 inner and 1024 columns.
  test("shapes that cross each cache block") {
    check(193, 5, 6, 1, 0)
    check(5, 257, 6, 1, 0)
    check(5, 6, 1025, 1, 0)
    check(200, 260, 7, 3, -2)
  }

  test("alpha and beta") {
    for (alpha, beta) <- List((1, 1), (2, 3), (-1, 0), (0, 5), (0, 0)) do
      check(3, 4, 5, alpha, beta)
      check(26, 30, 7, alpha, beta)
    end for
  }

  test("entries that overflow wrap") {
    val a = Matrix[Int](Array(Int.MaxValue), 1, 1)
    assertEquals((a @@ Matrix[Int](Array(2), 1, 1)).raw.toSeq, Seq(-2))
  }

  test("a broadcast operand") {
    val column = Matrix[Int](Array.tabulate(20)(identity), 20, 30, 1, 0, 0)
    val dense = Matrix[Int](Array.tabulate(600)(_ % 20), 20, 30)
    val b = Matrix[Int](Array.tabulate(300)(i => i - 100), 30, 10)
    assertEquals((column @@ b).raw.toSeq, (dense @@ b).raw.toSeq)
  }

  test("an empty inner dimension gives zeros") {
    val c = Matrix[Int](Array.empty[Int], 2, 0) @@ Matrix[Int](Array.empty[Int], 0, 3)
    assertEquals(c.shape, (2, 3))
    assertEquals(c.raw.toSeq, Seq.fill(6)(0))
  }

  test("bad shapes and output layouts are rejected") {
    val a = Matrix[Int](Array.fill(6)(1), 2, 3)
    intercept[MatrixDimensionMismatch](a @@ a)
    val square = Matrix[Int](Array.fill(4)(1), 2, 2)
    intercept[MatrixDimensionMismatch](square.`matmulInPlace!`(square, a, 1, 0))
    val rowMajor = Matrix[Int](new Array[Int](4), 2, 2, 2, 1, 0)
    intercept[UnsupportedLayoutException](square.`matmulInPlace!`(square, rowMajor, 1, 0))
  }
end IntMatMulSuite
