package vecxt

import munit.FunSuite

import all.*

/** `+`, `-` and `*` on `Matrix[Int]`, against plain `Int` arithmetic on each element, for every pair of layouts. */
class IntMatrixArithmeticSuite extends FunSuite:

  private val Outside = 99999

  /** `f(i, j)` in every kind of layout, with `Outside` wherever the array is not part of the matrix. */
  private def layouts(rows: Int, cols: Int)(f: (Int, Int) => Int): List[(String, Matrix[Int])] =
    def make(name: String, rowStride: Int, colStride: Int, offset: Int, length: Int) =
      val raw = Array.fill(length)(Outside)
      for i <- 0 until rows; j <- 0 until cols do raw(offset + i * rowStride + j * colStride) = f(i, j)
      end for
      name -> Matrix[Int](raw, rows, cols, rowStride, colStride, offset)
    end make
    val n = rows * cols
    List(
      make("column-major", 1, rows, 0, n),
      make("row-major", cols, 1, 0, n),
      make("leading columns", 1, rows, 0, n + rows),
      make("leading rows", cols, 1, 0, n + cols),
      make("padded", 1, rows + 2, 3, (rows + 2) * cols + 3),
      make("padded, row-major", cols + 3, 1, 2, (cols + 3) * rows + 2),
      make("stepped", 2, 2 * rows + 1, 1, (2 * rows + 1) * cols + 1),
      make("reversed", -1, -rows, n - 1, n)
    )
  end layouts

  // The first is small. In the others, runs are longer than a SIMD vector, and leave a tail.
  private val shapes = List((2, 3), (37, 3), (3, 37), (1, 19), (19, 1), (1, 1))

  private def a(i: Int, j: Int) = i * 7 - j * 5 + 3
  private def b(i: Int, j: Int) = j * 11 - i * 2 - 4

  private def check(m: Matrix[Int], rows: Int, cols: Int, clue: String)(f: (Int, Int) => Int): Unit =
    assertEquals(m.shape, (rows, cols), clue)
    for i <- 0 until rows; j <- 0 until cols do assertEquals(m(i, j), f(i, j), s"$clue at ($i, $j)")
    end for
  end check

  private def outside(m: Matrix[Int]): Int = m.raw.count(_ == Outside)

  private val ops = List[(String, (Int, Int) => Int, (Matrix[Int], Matrix[Int]) => Matrix[Int])](
    ("+", _ + _, _ + _),
    ("-", _ - _, _ - _),
    ("*", _ * _, _ * _),
    ("+:+", _ + _, _ +:+ _),
    ("-:-", _ - _, _ -:- _),
    ("hadamard", _ * _, _.hadamard(_))
  )

  test("two matrices, in every pair of layouts") {
    for (r, c) <- shapes; (nameA, x) <- layouts(r, c)(a); (nameB, y) <- layouts(r, c)(b); (op, f, run) <- ops do
      val clue = s"$nameA $op $nameB, $r x $c"
      val (rawX, rawY) = (x.raw.toList, y.raw.toList)
      val got = run(x, y)
      check(got, r, c, clue)((i, j) => f(a(i, j), b(i, j)))
      assert(!(got.raw eq x.raw) && !(got.raw eq y.raw), clue)
      assertEquals((x.raw.toList, y.raw.toList), (rawX, rawY), s"$clue changed an operand")
    end for
  }

  test("a matrix and a number, on either side, and negation") {
    for (r, c) <- shapes; (name, m) <- layouts(r, c)(a); d <- List(0, 1, -3) do
      check(m + d, r, c, s"$name + $d")(a(_, _) + d)
      check(m - d, r, c, s"$name - $d")(a(_, _) - d)
      check(m * d, r, c, s"$name * $d")(a(_, _) * d)
      check(d + m, r, c, s"$d + $name")(d + a(_, _))
      check(d - m, r, c, s"$d - $name")(d - a(_, _))
      check(d * m, r, c, s"$d * $name")(d * a(_, _))
      check(-m, r, c, s"-$name")(-a(_, _))
    end for
  }

  test("in place with a matrix, in every pair of layouts, without writing outside a view") {
    val inPlace = List[(String, (Int, Int) => Int, (Matrix[Int], Matrix[Int]) => Unit)](
      ("+=", _ + _, _ += _),
      ("-=", _ - _, _ -= _),
      ("*=", _ * _, _ *= _)
    )
    for (r, c) <- shapes; k <- layouts(r, c)(a).indices; (nameB, y) <- layouts(r, c)(b); (op, f, run) <- inPlace do
      val (nameA, x) = layouts(r, c)(a)(k)
      val (padding, rawY) = (outside(x), y.raw.toList)
      run(x, y)
      check(x, r, c, s"$nameA $op $nameB, $r x $c")((i, j) => f(a(i, j), b(i, j)))
      assertEquals(outside(x), padding, s"$nameA $op $nameB wrote outside the view")
      assertEquals(y.raw.toList, rawY)
    end for
  }

  test("in place with a number, without writing outside a view") {
    val inPlace = List[(String, (Int, Int) => Int, (Matrix[Int], Int) => Unit)](
      ("+=", _ + _, _ += _),
      ("-=", _ - _, _ -= _),
      ("*=", _ * _, _ *= _)
    )
    for (r, c) <- shapes; k <- layouts(r, c)(a).indices; (op, f, run) <- inPlace do
      val (name, x) = layouts(r, c)(a)(k)
      val padding = outside(x)
      run(x, -3)
      check(x, r, c, s"$name $op -3, $r x $c")((i, j) => f(a(i, j), -3))
      assertEquals(outside(x), padding, s"$name $op wrote outside the view")
    end for
  }

  test("the operands may share storage") {
    val n = 19
    for k <- layouts(n, n)(a).indices do
      def m = layouts(n, n)(a)(k)._2
      val x = m
      x += x.T
      check(x, n, n, "m += m.T")((i, j) => a(i, j) + a(j, i))
      val y = m
      y -= y
      check(y, n, n, "m -= m")((_, _) => 0)
      val z = m
      z(0 to n - 2, ::) *= z(1 to n - 1, ::)
      check(z, n, n, "overlapping rows")((i, j) => if i < n - 1 then a(i, j) * a(i + 1, j) else a(i, j))
    end for
  }

  test("the result has the orientation of the left operand") {
    val byName = layouts(2, 3)(a).toMap
    for name <- List("column-major", "leading columns", "padded", "stepped") do
      assert((byName(name) + 1).isDenseColMajor, name)
      assert((byName(name) * byName("row-major")).isDenseColMajor, name)
    end for
    for name <- List("row-major", "leading rows", "padded, row-major") do
      assert((byName(name) + 1).isDenseRowMajor, name)
      assert((1 - byName(name)).isDenseRowMajor, name)
      assert((byName(name) * byName("column-major")).isDenseRowMajor, name)
    end for
  }

  test("overflow wraps") {
    for n <- List(1, 19) do
      def m = Matrix.fill(Int.MaxValue, (n, 1))
      assertEquals((m + 1).raw.toList, List.fill(n)(Int.MinValue))
      assertEquals((m + m).raw.toList, List.fill(n)(-2))
      assertEquals((m * m).raw.toList, List.fill(n)(1))
      assertEquals((-2 - m).raw.toList, List.fill(n)(Int.MaxValue))
      assertEquals((-(m + 1)).raw.toList, List.fill(n)(Int.MinValue))
      val x = m
      x *= 2
      assertEquals(x.raw.toList, List.fill(n)(-2))
    end for
  }

  test("a broadcast matrix can be read") {
    val m = Matrix[Int](Array(1, 2), 8, 2, 0, 1, 0)
    check(m + m, 8, 2, "m + m")((_, j) => 2 * (j + 1))
    check(m * 3, 8, 2, "m * 3")((_, j) => 3 * (j + 1))
  }

  test("empty matrices") {
    for (r, c) <- List((0, 3), (3, 0), (0, 0)) do
      val m = Matrix[Int](Array.empty[Int], r, c)
      for x <- List(m + m, m - 1, 2 * m, 1 - m, -m, m.T.T * m) do assertEquals(x.shape, (r, c))
      end for
      m += m
      m *= 2
    end for
  }

  test("shapes must match, and nothing is broadcast") {
    val m = Matrix.fromRows(Array(1, 2, 3), Array(4, 5, 6))
    for other <- List(m.T, m(0 to 0, ::), m(::, 0 to 0)) do
      intercept[MatrixDimensionMismatch](m + other)
      intercept[MatrixDimensionMismatch](m - other)
      intercept[MatrixDimensionMismatch](m * other)
      intercept[MatrixDimensionMismatch](m += other)
      intercept[MatrixDimensionMismatch](m -= other)
      intercept[MatrixDimensionMismatch](m *= other)
    end for
    assertEquals(m.raw.sum, 21)
  }

  test("an Int literal still works with Matrix[Double] and Matrix[Float]") {
    val d = Matrix.fromRows(Array(1.0, 2.0))
    val f = Matrix.fromRows(Array(1.0f, 2.0f))
    assertEquals((2 * d).raw.toList, List(2.0, 4.0))
    assertEquals((d + 1).raw.toList, List(2.0, 3.0))
    assertEquals((1 - d).raw.toList, List(0.0, -1.0))
    assertEquals((2 * f).raw.toList, List(2.0f, 4.0f))
    assertEquals((f + 1).raw.toList, List(2.0f, 3.0f))
    d *= 2
    assertEquals(d.raw.toList, List(2.0, 4.0))
  }
end IntMatrixArithmeticSuite
