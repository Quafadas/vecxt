package vecxt

import all.*

/** `Array`, `Matrix` and `NDArray`, of `Double` and of `Float`, have the same elementwise functions and reductions, on
  * every platform and for every memory layout.
  */
class ApiParitySuite extends munit.FunSuite:

  // All in (0, 1), so in the domain of every function. 35 elements is enough for the SIMD loops and for their tails.
  private val rows = 7
  private val cols = 5
  private def at(i: Int, j: Int): Double = (1 + (i * 11 + j * 17) % 35) / 37.0
  private def at2(i: Int, j: Int): Double = (1 + (i * 5 + j * 11) % 35) / 37.0

  private val expectedOrder = for j <- 0 until cols; i <- 0 until rows yield (i, j)

  private case class Layouts(name: String, rowStride: Int, colStride: Int, offset: Int, length: Int)
  private val layouts = List(
    Layouts("column-major", 1, rows, 0, rows * cols),
    Layouts("row-major", cols, 1, 0, rows * cols),
    Layouts("view", 1, rows + 2, 3, (rows + 2) * cols + 3),
    Layouts("row-major view", cols + 3, 1, 2, (cols + 3) * rows + 2),
    Layouts("stepped", 2, 2 * rows + 1, 1, (2 * rows + 1) * cols + 1)
  )
  private val Outside = 99.0

  private def backing(l: Layouts, f: (Int, Int) => Double): Array[Double] =
    val a = Array.fill(l.length)(Outside)
    for (i, j) <- expectedOrder do a(l.offset + i * l.rowStride + j * l.colStride) = f(i, j)
    end for
    a
  end backing
  private def doubles(l: Layouts, f: (Int, Int) => Double = at): Matrix[Double] =
    Matrix[Double](backing(l, f), rows, cols, l.rowStride, l.colStride, l.offset)
  private def floats(l: Layouts, f: (Int, Int) => Double = at): Matrix[Float] =
    Matrix[Float](backing(l, f).map(_.toFloat), rows, cols, l.rowStride, l.colStride, l.offset)

  private def close(got: Double, want: Double, tol: Double, clue: => String): Unit =
    assert(Math.abs(got - want) <= tol * Math.max(1.0, Math.abs(want)), s"$clue: got $got, want $want")

  private def check(m: Matrix[Double], f: (Int, Int) => Double, clue: String): Unit =
    for (i, j) <- expectedOrder do close(m(i, j), f(i, j), 1e-12, s"$clue ($i, $j)")
  private def checkF(m: Matrix[Float], f: (Int, Int) => Double, clue: String): Unit =
    for (i, j) <- expectedOrder do close(m(i, j), f(i, j), 2e-6, s"$clue ($i, $j)")

  /** Elements of the backing array which are not part of the matrix are as they were. */
  private def untouched(raw: Int => Double, l: Layouts, clue: String): Unit =
    val inside = expectedOrder.map((i, j) => l.offset + i * l.rowStride + j * l.colStride).toSet
    for p <- 0 until l.length if !inside(p) do assertEquals(raw(p), Outside, s"$clue wrote outside the view")
    end for
  end untouched

  private def unary(
      name: String,
      f: Double => Double,
      d: Matrix[Double] => Matrix[Double],
      dIn: Matrix[Double] => Unit,
      s: Matrix[Float] => Matrix[Float],
      sIn: Matrix[Float] => Unit,
      nd: NDArray[Double] => NDArray[Double],
      ndIn: NDArray[Double] => Unit,
      ns: NDArray[Float] => NDArray[Float],
      nsIn: NDArray[Float] => Unit,
      ad: Array[Double] => Array[Double],
      adIn: Array[Double] => Unit,
      as: Array[Float] => Array[Float],
      asIn: Array[Float] => Unit
  ): Unit =
    test(name) {
      val want = (i: Int, j: Int) => f(at(i, j))
      for l <- layouts do
        check(d(doubles(l)), want, s"Matrix[Double] ${l.name}")
        checkF(s(floats(l)), want, s"Matrix[Float] ${l.name}")
        check(nd(doubles(l).toNDArray).toMatrix, want, s"NDArray[Double] ${l.name}")
        checkF(ns(floats(l).toNDArray).toMatrix, want, s"NDArray[Float] ${l.name}")
        val m = doubles(l)
        dIn(m)
        check(m, want, s"Matrix[Double] in place ${l.name}")
        untouched(m.raw(_), l, s"Matrix[Double] ${l.name}")
        val mf = floats(l)
        sIn(mf)
        checkF(mf, want, s"Matrix[Float] in place ${l.name}")
        untouched(mf.raw(_).toDouble, l, s"Matrix[Float] ${l.name}")
      end for
      val dense = layouts.head
      check(Matrix(ad(doubles(dense).raw), rows, cols), want, "Array[Double]")
      checkF(Matrix(as(floats(dense).raw), rows, cols), want, "Array[Float]")
      val (a, af, n, nf) = (doubles(dense), floats(dense), doubles(dense), floats(dense))
      adIn(a.raw)
      asIn(af.raw)
      ndIn(n.toNDArray)
      nsIn(nf.toNDArray)
      check(a, want, "Array[Double] in place")
      checkF(af, want, "Array[Float] in place")
      check(n, want, "NDArray[Double] in place")
      checkF(nf, want, "NDArray[Float] in place")
      intercept[UnsupportedOperationException](ndIn(doubles(layouts(2)).toNDArray))
      intercept[UnsupportedOperationException](nsIn(floats(layouts(2)).toNDArray))
    }

  unary(
    "abs",
    Math.abs(_),
    _.abs,
    _.`abs!`,
    _.abs,
    _.`abs!`,
    _.abs,
    _.`abs!`,
    _.abs,
    _.`abs!`,
    _.abs,
    _.`abs!`,
    _.abs,
    _.`abs!`
  )
  unary(
    "exp",
    Math.exp(_),
    _.exp,
    _.`exp!`,
    _.exp,
    _.`exp!`,
    _.exp,
    _.`exp!`,
    _.exp,
    _.`exp!`,
    _.exp,
    _.`exp!`,
    _.exp,
    _.`exp!`
  )
  unary(
    "expm1",
    Math.expm1(_),
    _.expm1,
    _.`expm1!`,
    _.expm1,
    _.`expm1!`,
    _.expm1,
    _.`expm1!`,
    _.expm1,
    _.`expm1!`,
    _.expm1,
    _.`expm1!`,
    _.expm1,
    _.`expm1!`
  )
  unary(
    "log",
    Math.log(_),
    _.log,
    _.`log!`,
    _.log,
    _.`log!`,
    _.log,
    _.`log!`,
    _.log,
    _.`log!`,
    _.log,
    _.`log!`,
    _.log,
    _.`log!`
  )
  unary(
    "log10",
    Math.log10(_),
    _.log10,
    _.`log10!`,
    _.log10,
    _.`log10!`,
    _.log10,
    _.`log10!`,
    _.log10,
    _.`log10!`,
    _.log10,
    _.`log10!`,
    _.log10,
    _.`log10!`
  )
  unary(
    "log1p",
    Math.log1p(_),
    _.log1p,
    _.`log1p!`,
    _.log1p,
    _.`log1p!`,
    _.log1p,
    _.`log1p!`,
    _.log1p,
    _.`log1p!`,
    _.log1p,
    _.`log1p!`,
    _.log1p,
    _.`log1p!`
  )
  unary(
    "sqrt",
    Math.sqrt(_),
    _.sqrt,
    _.`sqrt!`,
    _.sqrt,
    _.`sqrt!`,
    _.sqrt,
    _.`sqrt!`,
    _.sqrt,
    _.`sqrt!`,
    _.sqrt,
    _.`sqrt!`,
    _.sqrt,
    _.`sqrt!`
  )
  unary(
    "cbrt",
    Math.cbrt(_),
    _.cbrt,
    _.`cbrt!`,
    _.cbrt,
    _.`cbrt!`,
    _.cbrt,
    _.`cbrt!`,
    _.cbrt,
    _.`cbrt!`,
    _.cbrt,
    _.`cbrt!`,
    _.cbrt,
    _.`cbrt!`
  )
  unary(
    "sin",
    Math.sin(_),
    _.sin,
    _.`sin!`,
    _.sin,
    _.`sin!`,
    _.sin,
    _.`sin!`,
    _.sin,
    _.`sin!`,
    _.sin,
    _.`sin!`,
    _.sin,
    _.`sin!`
  )
  unary(
    "cos",
    Math.cos(_),
    _.cos,
    _.`cos!`,
    _.cos,
    _.`cos!`,
    _.cos,
    _.`cos!`,
    _.cos,
    _.`cos!`,
    _.cos,
    _.`cos!`,
    _.cos,
    _.`cos!`
  )
  unary(
    "tan",
    Math.tan(_),
    _.tan,
    _.`tan!`,
    _.tan,
    _.`tan!`,
    _.tan,
    _.`tan!`,
    _.tan,
    _.`tan!`,
    _.tan,
    _.`tan!`,
    _.tan,
    _.`tan!`
  )
  unary(
    "asin",
    Math.asin(_),
    _.asin,
    _.`asin!`,
    _.asin,
    _.`asin!`,
    _.asin,
    _.`asin!`,
    _.asin,
    _.`asin!`,
    _.asin,
    _.`asin!`,
    _.asin,
    _.`asin!`
  )
  unary(
    "acos",
    Math.acos(_),
    _.acos,
    _.`acos!`,
    _.acos,
    _.`acos!`,
    _.acos,
    _.`acos!`,
    _.acos,
    _.`acos!`,
    _.acos,
    _.`acos!`,
    _.acos,
    _.`acos!`
  )
  unary(
    "atan",
    Math.atan(_),
    _.atan,
    _.`atan!`,
    _.atan,
    _.`atan!`,
    _.atan,
    _.`atan!`,
    _.atan,
    _.`atan!`,
    _.atan,
    _.`atan!`,
    _.atan,
    _.`atan!`
  )
  unary(
    "sinh",
    Math.sinh(_),
    _.sinh,
    _.`sinh!`,
    _.sinh,
    _.`sinh!`,
    _.sinh,
    _.`sinh!`,
    _.sinh,
    _.`sinh!`,
    _.sinh,
    _.`sinh!`,
    _.sinh,
    _.`sinh!`
  )
  unary(
    "cosh",
    Math.cosh(_),
    _.cosh,
    _.`cosh!`,
    _.cosh,
    _.`cosh!`,
    _.cosh,
    _.`cosh!`,
    _.cosh,
    _.`cosh!`,
    _.cosh,
    _.`cosh!`,
    _.cosh,
    _.`cosh!`
  )
  unary(
    "tanh",
    Math.tanh(_),
    _.tanh,
    _.`tanh!`,
    _.tanh,
    _.`tanh!`,
    _.tanh,
    _.`tanh!`,
    _.tanh,
    _.`tanh!`,
    _.tanh,
    _.`tanh!`,
    _.tanh,
    _.`tanh!`
  )
  unary(
    "sigmoid",
    x => 1 / (1 + Math.exp(-x)),
    _.sigmoid,
    _.`sigmoid!`,
    _.sigmoid,
    _.`sigmoid!`,
    _.sigmoid,
    _.`sigmoid!`,
    _.sigmoid,
    _.`sigmoid!`,
    _.sigmoid,
    _.`sigmoid!`,
    _.sigmoid,
    _.`sigmoid!`
  )

  test("abs of negative elements") {
    for l <- layouts do
      check(doubles(l, (i, j) => -at(i, j)).abs, at, l.name)
      checkF(floats(l, (i, j) => -at(i, j)).abs, at, l.name)
    end for
  }

  test("clamp, maximum and minimum") {
    val clamped = (i: Int, j: Int) => Math.min(Math.max(at(i, j), 0.25), 0.75)
    val larger = (i: Int, j: Int) => Math.max(at(i, j), at2(i, j))
    val smaller = (i: Int, j: Int) => Math.min(at(i, j), at2(i, j))
    for l <- layouts do
      check(doubles(l).clamp(0.25, 0.75), clamped, l.name)
      checkF(floats(l).clamp(0.25f, 0.75f), clamped, l.name)
      val (m, mf) = (doubles(l), floats(l))
      m.`clamp!`(0.25, 0.75)
      mf.`clamp!`(0.25f, 0.75f)
      check(m, clamped, l.name)
      checkF(mf, clamped, l.name)
      untouched(m.raw(_), l, l.name)
      for r <- layouts do
        check(doubles(l).maximum(doubles(r, at2)), larger, s"${l.name} ${r.name}")
        check(doubles(l).minimum(doubles(r, at2)), smaller, s"${l.name} ${r.name}")
        checkF(floats(l).minimum(floats(r, at2)), smaller, s"${l.name} ${r.name}")
        check(doubles(l).toNDArray.maximum(doubles(r, at2).toNDArray).toMatrix, larger, s"${l.name} ${r.name}")
        checkF(floats(l).toNDArray.maximum(floats(r, at2).toNDArray).toMatrix, larger, s"${l.name} ${r.name}")
      end for
    end for
    val nan = Double.NaN
    assertEquals(Array(1.0, 5.0).maximum(Array(2.0, 3.0)).toList, List(2.0, 5.0))
    assertEquals(Array(1.0f, 5.0f).minimum(Array(2.0f, 3.0f)).toList, List(1.0f, 3.0f))
    assert(Array(nan, 1.0).maximum(Array(1.0, nan)).forall(_.isNaN))
    // A 0-d operand is compared with every element.
    val half = NDArray.scalar(0.5)
    check(doubles(layouts.head).toNDArray.maximum(half).toMatrix, (i, j) => Math.max(at(i, j), 0.5), "0-d right")
    check(half.minimum(doubles(layouts.head).toNDArray).toMatrix, (i, j) => Math.min(at(i, j), 0.5), "0-d left")
    intercept[vecxt.broadcast.ShapeMismatchException](
      NDArray(Array(1.0, 2.0), Array(2)).maximum(NDArray(Array(1.0), Array(1)))
    )
  }

  test("in place arithmetic between matrices of any layouts") {
    for l <- layouts; r <- layouts do
      val clue = s"${l.name} ${r.name}"
      def run(op: (Matrix[Double], Matrix[Double]) => Unit, opF: (Matrix[Float], Matrix[Float]) => Unit)(
          f: (Double, Double) => Double
      ): Unit =
        val (m, mf) = (doubles(l), floats(l))
        op(m, doubles(r, at2))
        opF(mf, floats(r, at2))
        check(m, (i, j) => f(at(i, j), at2(i, j)), clue)
        checkF(mf, (i, j) => f(at(i, j), at2(i, j)), clue)
        untouched(m.raw(_), l, clue)
        untouched(mf.raw(_).toDouble, l, clue)
      end run
      run(_ += _, _ += _)(_ + _)
      run(_ -= _, _ -= _)(_ - _)
      run(_ *= _, _ *= _)(_ * _)
      run(_ /= _, _ /= _)(_ / _)
      check(doubles(l) / doubles(r, at2), (i, j) => at(i, j) / at2(i, j), clue)
      checkF(floats(l) / floats(r, at2), (i, j) => at(i, j) / at2(i, j), clue)
    end for
  }

  test("adding a matrix's own transpose in place uses the original elements") {
    val m = Matrix[Double](Array(1.0, 2.0, 3.0, 4.0), 2, 2)
    m += m.transpose
    assertEquals(m.raw.toList, List(2.0, 5.0, 5.0, 8.0))
    val f = Matrix[Float](Array(1.0f, 2.0f, 3.0f, 4.0f), 2, 2)
    f += f.transpose
    assertEquals(f.raw.toList, List(2.0f, 5.0f, 5.0f, 8.0f))
  }

  test("comparisons, with NaN") {
    val (x, y) = (Array(1.0, 2.0, 3.0, Double.NaN), Array(2.0, 2.0, 1.0, Double.NaN))
    val (xf, yf) = (x.map(_.toFloat), y.map(_.toFloat))
    def m(a: Array[Double]) = Matrix[Double](a, 2, 2)
    def mf(a: Array[Float]) = Matrix[Float](a, 2, 2)
    def all(want: Boolean*)(got: Array[Boolean]*): Unit = got.foreach(g => assertEquals(g.toList, want.toList))
    all(true, false, false, false)(x < y, xf < yf, (m(x) < m(y)).raw, (mf(xf) < mf(yf)).raw)
    all(true, true, false, false)(x <= y, xf <= yf, (m(x) <= m(y)).raw, (mf(xf) <= mf(yf)).raw)
    all(false, false, true, false)(x > y, xf > yf, (m(x) > m(y)).raw, (mf(xf) > mf(yf)).raw)
    all(false, true, true, false)(x >= y, xf >= yf, (m(x) >= m(y)).raw, (mf(xf) >= mf(yf)).raw)
    all(false, true, false, false)(x =:= y, xf =:= yf, (m(x) =:= m(y)).raw, (mf(xf) =:= mf(yf)).raw)
    all(true, false, true, true)(x !:= y, xf !:= yf, (m(x) !:= m(y)).raw, (mf(xf) !:= mf(yf)).raw)
    all(false, true, false, false)(x =:= 2.0, xf =:= 2.0f, (m(x) =:= 2.0).raw, (mf(xf) =:= 2.0f).raw)
    all(true, false, true, true)(x !:= 2.0, xf !:= 2.0f, (m(x) !:= 2.0).raw, (mf(xf) !:= 2.0f).raw)
  }

  test("reductions of a whole matrix") {
    val all = expectedOrder.map(at(_, _)).toArray
    val mean = all.foldLeft(0.0)(_ + _) / all.length
    val variance = all.foldLeft(0.0)((s, x) => s + (x - mean) * (x - mean)) / all.length
    for l <- layouts do
      val (m, f) = (doubles(l), floats(l))
      close(m.max, 35 / 37.0, 1e-12, l.name)
      close(f.max, 35 / 37.0, 1e-6, l.name)
      close(m.min, 1 / 37.0, 1e-12, l.name)
      close(f.min, 1 / 37.0, 1e-6, l.name)
      close(m.product, all.foldLeft(1.0)(_ * _), 1e-12, l.name)
      close(f.product, all.foldLeft(1.0)(_ * _), 1e-6, l.name)
      close(m.variance, variance, 1e-12, l.name)
      close(f.variance, variance, 1e-6, l.name)
      close(m.std, Math.sqrt(variance), 1e-12, l.name)
      close(f.std, Math.sqrt(variance), 1e-6, l.name)
      close(m.toNDArray.std, Math.sqrt(variance), 1e-12, l.name)
      close(f.toNDArray.std, Math.sqrt(variance), 1e-6, l.name)
      // Counted in column-major order, whatever the layout.
      assertEquals(m.argmax, all.indexWhere(_ > 34.5 / 37), l.name)
      assertEquals(f.argmax, all.indexWhere(_ > 34.5 / 37), l.name)
      assertEquals(m.argmin, all.indexWhere(_ < 1.5 / 37), l.name)
      assertEquals(f.argmin, all.indexWhere(_ < 1.5 / 37), l.name)
    end for
  }

  test("reductions by dimension agree with Matrix.sum, and axes with numpy") {
    def stats(xs: Seq[Double]): (Double, Double, Double, Double) =
      val mean = xs.foldLeft(0.0)(_ + _) / xs.length
      val variance = xs.foldLeft(0.0)((s, x) => s + (x - mean) * (x - mean)) / xs.length
      (mean, variance, Math.sqrt(variance), Math.sqrt(xs.foldLeft(0.0)((s, x) => s + x * x)))
    end stats
    for l <- layouts; (dim, axis) <- List((Dimension.Rows, 1), (Dimension.Cols, 0)) do
      val (m, f) = (doubles(l), floats(l))
      val lines =
        if axis == 1 then (0 until rows).map(i => (0 until cols).map(at(i, _)))
        else (0 until cols).map(j => (0 until rows).map(at(_, j)))
      assertEquals(m.variance(dim).shape, m.sum(dim).shape)
      assertEquals(f.argmax(dim).shape, f.sum(dim).shape)
      for (line, k) <- lines.zipWithIndex do
        val (mean, variance, std, norm) = stats(line)
        val (r, c) = if axis == 1 then (k, 0) else (0, k)
        val clue = s"${l.name} $dim $k"
        close(m.mean(dim)(r, c), mean, 1e-12, clue)
        close(f.mean(dim)(r, c), mean, 1e-6, clue)
        close(m.variance(dim)(r, c), variance, 1e-12, clue)
        close(f.variance(dim)(r, c), variance, 1e-6, clue)
        close(m.std(dim)(r, c), std, 1e-12, clue)
        close(f.std(dim)(r, c), std, 1e-6, clue)
        close(m.norm(dim)(r, c), norm, 1e-12, clue)
        close(f.norm(dim)(r, c), norm, 1e-6, clue)
        assertEquals(m.argmax(dim)(r, c), line.indexOf(line.reduce(Math.max(_, _))), clue)
        assertEquals(f.argmin(dim)(r, c), line.indexOf(line.reduce(Math.min(_, _))), clue)
        close(m.toNDArray.variance(axis)(k), variance, 1e-12, clue)
        close(f.toNDArray.std(axis)(k), std, 1e-6, clue)
      end for
    end for
    intercept[InvalidDimensionException](doubles(layouts.head).variance(2))
    intercept[InvalidNDArray](doubles(layouts.head).toNDArray.variance(2))
  }

  test("a dimension number means the same for Matrix as for NDArray, and is numpy's axis") {
    def same[A, B](name: String, m: Matrix[A], n: NDArray[B], axis: Int): Unit =
      assertEquals(m.shape, if axis == 0 then (1, cols) else (rows, 1), s"$name, axis $axis")
      assertEquals(m.raw.toList.map(_.toString), n.data.toList.map(_.toString), s"$name, axis $axis")
    end same
    val m = doubles(layouts.head)
    val f = floats(layouts.head)
    val i = Matrix[Int](Array.tabulate(rows * cols)(k => (k * 11) % 35), rows, cols)
    val (nm, nf, ni) = (m.toNDArray, f.toNDArray, i.toNDArray)
    for axis <- List(0, 1) do
      same("Double max", m.max(axis), nm.max(axis), axis)
      same("Double min", m.min(axis), nm.min(axis), axis)
      same("Double variance", m.variance(axis), nm.variance(axis), axis)
      same("Double std", m.std(axis), nm.std(axis), axis)
      same("Double norm", m.norm(axis), nm.norm(axis), axis)
      same("Double argmax", m.argmax(axis), nm.argmax(axis), axis)
      same("Double argmin", m.argmin(axis), nm.argmin(axis), axis)
      same("Float max", f.max(axis), nf.max(axis), axis)
      same("Float min", f.min(axis), nf.min(axis), axis)
      same("Float mean", f.mean(axis), nf.mean(axis), axis)
      same("Float variance", f.variance(axis), nf.variance(axis), axis)
      same("Float argmax", f.argmax(axis), nf.argmax(axis), axis)
      same("Int sum", i.sum(axis), ni.sum(axis), axis)
      same("Int max", i.max(axis), ni.max(axis), axis)
      same("Int min", i.min(axis), ni.min(axis), axis)
    end for
    // numpy: np.array([[1, 2, 3], [4, 5, 6]])
    val small = Matrix.fromRows[Double](Array(1.0, 2.0, 3.0), Array(4.0, 5.0, 6.0))
    assertEquals(small.sum(0).raw.toList, List(5.0, 7.0, 9.0))
    assertEquals(small.sum(1).raw.toList, List(6.0, 15.0))
    assertEquals(small.mean(0).raw.toList, List(2.5, 3.5, 4.5))
    assertEquals(small.product(0).raw.toList, List(4.0, 10.0, 18.0))
    val smallF = Matrix.fromRows[Float](Array(1.0f, 2.0f, 3.0f), Array(4.0f, 5.0f, 6.0f))
    assertEquals(smallF.sum(0).raw.toList, List(5.0f, 7.0f, 9.0f))
    assertEquals(smallF.product(1).raw.toList, List(6.0f, 120.0f))
  }

  test("Dimension.Rows gives a result for each row, and Dimension.Cols for each column") {
    val m = Matrix.fromRows[Double](Array(1.0, 2.0, 3.0), Array(4.0, 5.0, 6.0))
    for perRow <- List(Dimension.Rows, Dimension.X) do assertEquals(m.sum(perRow).raw.toList, List(6.0, 15.0))
    end for
    for perCol <- List(Dimension.Cols, Dimension.Y) do assertEquals(m.sum(perCol).raw.toList, List(5.0, 7.0, 9.0))
    end for
  }

  test("NDArray variance, std and norm along each axis of a 3-d array") {
    val a = NDArray(Array.tabulate(24)(i => ((i * 7) % 24).toDouble), Array(2, 3, 4))
    val f = NDArray(Array.tabulate(24)(i => ((i * 7) % 24).toFloat), Array(2, 3, 4))
    for axis <- 0 until 3 do
      val mean2 = (a * a).mean(axis)
      val mean = a.mean(axis)
      val n = a.shape(axis)
      val v = a.variance(axis)
      assertEquals(v.shape.toList, mean.shape.toList)
      for i <- 0 until v.numel do
        val want = mean2.data(i) - mean.data(i) * mean.data(i)
        close(v.data(i), want, 1e-10, s"axis $axis")
        close(f.variance(axis).data(i), want, 1e-5, s"axis $axis")
        close(a.norm(axis).data(i), Math.sqrt(mean2.data(i) * n), 1e-10, s"axis $axis")
      end for
    end for
  }

  test("NDArray[Float] dot and matmul, for views too") {
    for l <- layouts; r <- layouts do
      val a = floats(l).toNDArray
      val b = floats(r, at2).toNDArray.T
      val got = a @@ b
      assertEquals(got.shape.toList, List(rows, rows))
      for i <- 0 until rows; j <- 0 until rows do
        val want = (0 until cols).foldLeft(0.0)((s, k) => s + at(i, k) * at2(j, k))
        close(got(i, j), want, 1e-5, s"${l.name} ${r.name}")
      end for
    end for
    val v = NDArray(Array(1.0f, 2.0f, 3.0f, 4.0f), Array(4))
    assertEquals(v.dot(v), 30.0f)
    assertEquals(v(0 until 4 by 2).dot(v(1 until 4 by 2)), 14.0f)
    intercept[vecxt.broadcast.ShapeMismatchException](v.dot(v(0 until 2)))
  }

  test("-NDArray, and Array /= Array") {
    assertEquals((-NDArray(Array(1.0, -2.0), Array(2))).data.toList, List(-1.0, 2.0))
    assertEquals((-NDArray(Array(1.0f, -2.0f), Array(2))).data.toList, List(-1.0f, 2.0f))
    val a = Array(2.0, 9.0)
    a /= Array(4.0, 3.0)
    assertEquals(a.toList, List(0.5, 3.0))
    val f = Array(2.0f, 9.0f)
    f /= Array(4.0f, 3.0f)
    assertEquals(f.toList, List(0.5f, 3.0f))
  }

  test("det and inv of Matrix[Float]") {
    val m = Matrix.fromRows[Float](Array(0.0f, 2.0f, 1.0f), Array(4.0f, 1.0f, 0.0f), Array(3.0f, 5.0f, 2.0f))
    assertEqualsFloat(m.det, 1.0f, 1e-4f)
    assertEqualsFloat(m.T.det, 1.0f, 1e-4f)
    for a <- List(m, m.T, m(0 until 2, 0 until 2)) do
      val identity = a @@ a.inv
      for i <- 0 until a.rows; j <- 0 until a.cols do
        assertEqualsFloat(identity(i, j), if i == j then 1.0f else 0.0f, 1e-4f)
      end for
    end for
    // Small elements are not the same thing as singular.
    val small = Matrix.eye[Float](3) * 1e-10f
    assertEqualsFloat(small.inv(1, 1) / 1e10f, 1.0f, 1e-5f)
    val singular = Matrix.fromRows[Float](Array(1.0f, 2.0f), Array(2.0f, 4.0f))
    assertEquals(singular.det, 0.0f)
    intercept[ArithmeticException](singular.inv)
    intercept[IllegalArgumentException](Matrix.zeros[Float]((2, 3)).det)
  }

end ApiParitySuite
