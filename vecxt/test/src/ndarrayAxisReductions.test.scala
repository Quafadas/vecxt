package vecxt

import munit.FunSuite

import all.*

/** Reductions along an axis, checked against collecting each lane one element at a time, and what max / min do with NaN
  * in every layout.
  */
class NDArrayAxisReductionsSuite extends FunSuite:

  /** Every position in this shape, the first axis varying fastest. */
  private def positions(shape: Seq[Int]): Vector[Vector[Int]] =
    shape.foldLeft(Vector(Vector.empty[Int]))((acc, size) => Vector.tabulate(size)(i => acc.map(_ :+ i)).flatten)

  /** The elements along `axis` for each output element, in output order. */
  private def lanes[A](a: NDArray[A], axis: Int): Vector[Vector[A]] =
    positions(a.shape.toSeq.patch(axis, Nil, 1)).map { at =>
      Vector.tabulate(a.shape(axis)) { i =>
        a.data(a.offset + at.patch(axis, Seq(i), 0).zip(a.strides).map(_ * _).sum)
      }
    }

  private def layouts[A: scala.reflect.ClassTag](f: Int => A): List[(String, NDArray[A])] =
    // 37 is coprime to every size used here, so the values are distinct and out of order.
    def array(shape: Int*): NDArray[A] =
      val n = shape.product
      NDArray(Array.tabulate(n)(i => f((i * 37 + 5) % n)), shape.toArray)
    end array
    List(
      ("vector", array(7)),
      ("matrix", array(4, 3)),
      ("one row", array(1, 5)),
      ("one column", array(5, 1)),
      ("transposed", array(3, 4).T),
      ("slice", array(6, 3).slice(0, 1, 5)),
      ("slice, transposed", array(6, 3).slice(0, 1, 5).T),
      ("stretched along rows", array(1, 3).broadcastTo(Array(4, 3))),
      ("stretched along columns", array(4, 1).broadcastTo(Array(4, 3))),
      ("three axes", array(2, 3, 4)),
      ("three axes, permuted", array(2, 3, 4).transpose(Array(2, 0, 1))),
      ("four axes", array(2, 3, 2, 5)),
      ("no rows", array(0, 3)),
      ("no columns", array(3, 0))
    )
  end layouts

  private def foreachAxis[A](all: List[(String, NDArray[A])])(body: (String, NDArray[A], Int) => Unit): Unit =
    for (name, a) <- all; axis <- 0 until a.ndim do body(s"$name, axis $axis", a, axis)

  private def check[A, B](name: String, a: NDArray[A], axis: Int, result: NDArray[B])(f: Vector[A] => B)(using
      munit.Location
  ): Unit =
    assertEquals(result.shape.toList, a.shape.toList.patch(axis, Nil, 1), name)
    val expected = lanes(a, axis).map(f)
    assert(same(result.data.toVector, expected), s"$name: ${result.data.toVector} != $expected")
  end check

  /** NaN matches NaN. */
  private def same(x: Vector[Any], y: Vector[Any]): Boolean =
    x.length == y.length && x.zip(y).forall {
      case (p: Double, q: Double) => p == q || (p.isNaN && q.isNaN)
      case (p: Float, q: Float)   => p == q || (p.isNaN && q.isNaN)
      case (p, q)                 => p == q
    }

  /** First NaN, else the first element no other beats; -1 for an empty lane. */
  private def arg[A](v: Vector[A])(isNaN: A => Boolean, better: (A, A) => Boolean): Int =
    val nan = v.indexWhere(isNaN)
    if v.isEmpty then -1
    else if nan >= 0 then nan
    else v.indices.foldLeft(0)((best, i) => if better(v(i), v(best)) then i else best)
    end if
  end arg

  private def checkDouble(all: List[(String, NDArray[Double])]): Unit =
    foreachAxis(all) { (name, a, axis) =>
      check(s"sum $name", a, axis, a.sum(axis))(_.foldLeft(0.0)(_ + _))
      check(s"mean $name", a, axis, a.mean(axis))(v => v.foldLeft(0.0)(_ + _) / v.length)
      check(s"product $name", a, axis, a.product(axis))(_.foldLeft(1.0)(_ * _))
      check(s"max $name", a, axis, a.max(axis))(_.foldLeft(Double.NegativeInfinity)(Math.max(_, _)))
      check(s"min $name", a, axis, a.min(axis))(_.foldLeft(Double.PositiveInfinity)(Math.min(_, _)))
      check(s"argmax $name", a, axis, a.argmax(axis))(arg(_)(_.isNaN, _ > _))
      check(s"argmin $name", a, axis, a.argmin(axis))(arg(_)(_.isNaN, _ < _))
    }

  private def checkFloat(all: List[(String, NDArray[Float])]): Unit =
    foreachAxis(all) { (name, a, axis) =>
      check(s"sum $name", a, axis, a.sum(axis))(_.foldLeft(0.0f)(_ + _))
      check(s"mean $name", a, axis, a.mean(axis))(v => v.foldLeft(0.0f)(_ + _) / v.length)
      check(s"max $name", a, axis, a.max(axis))(_.foldLeft(Float.NegativeInfinity)(Math.max(_, _)))
      check(s"min $name", a, axis, a.min(axis))(_.foldLeft(Float.PositiveInfinity)(Math.min(_, _)))
      check(s"argmax $name", a, axis, a.argmax(axis))(arg(_)(_.isNaN, _ > _))
      check(s"argmin $name", a, axis, a.argmin(axis))(arg(_)(_.isNaN, _ < _))
    }

  // Small whole numbers, so products and Float sums are exact on every platform.
  test("NDArray[Double] along an axis")(checkDouble(layouts(i => (i % 9 - 4).toDouble)))
  test("NDArray[Float] along an axis")(checkFloat(layouts(i => (i % 9 - 4).toFloat)))

  test("NDArray[Double] along an axis, with NaN") {
    checkDouble(layouts(i => if i % 5 == 0 then Double.NaN else i.toDouble))
  }
  test("NDArray[Float] along an axis, with NaN") {
    checkFloat(layouts(i => if i % 5 == 0 then Float.NaN else i.toFloat))
  }

  test("NDArray[Int] along an axis") {
    foreachAxis(layouts(_ - 6)) { (name, a, axis) =>
      check(s"sum $name", a, axis, a.sum(axis))(_.sum)
      check(s"product $name", a, axis, a.product(axis))(_.product)
      check(s"max $name", a, axis, a.max(axis))(_.foldLeft(Int.MinValue)(Math.max(_, _)))
      check(s"min $name", a, axis, a.min(axis))(_.foldLeft(Int.MaxValue)(Math.min(_, _)))
      check(s"argmax $name", a, axis, a.argmax(axis))(arg(_)(_ => false, _ > _))
      check(s"argmin $name", a, axis, a.argmin(axis))(arg(_)(_ => false, _ < _))
    }
  }

  test("argmax / argmin along an axis of length 0 are -1") {
    def is(name: String, got: NDArray[Int], shape: List[Int])(using munit.Location): Unit =
      assertEquals((got.shape.toList, got.data.toList), (shape, List.fill(shape.product)(-1)), name)

    val i = NDArray(Array.empty[Int], Array(0, 3))
    val d = NDArray(Array.empty[Double], Array(0, 3))
    val f = NDArray(Array.empty[Float], Array(0, 3))
    is("Int argmax", i.argmax(0), List(3))
    is("Int argmin", i.argmin(0), List(3))
    is("Double argmax", d.argmax(0), List(3))
    is("Double argmin", d.argmin(0), List(3))
    is("Float argmax", f.argmax(0), List(3))
    is("Float argmin", f.argmin(0), List(3))
    is("transposed", d.T.argmax(1), List(3))
    is("one axis", NDArray(Array.empty[Double], Array(0)).argmax(0), Nil)
    // The other axis has length 3, and there are no lanes along it.
    is("no lanes", d.argmax(1), List(0))
  }

  test("Matrix argmax / argmin of an empty row or column are -1") {
    def is[A](name: String, noRows: Matrix[A], noCols: Matrix[A])(f: (Matrix[A], DimensionExtender) => Matrix[Int])(
        using munit.Location
    ): Unit =
      val cols = f(noRows, Dimension.Cols)
      assertEquals((cols.shape, cols.raw.toList), ((1, 3), List(-1, -1, -1)), name)
      val rows = f(noCols, Dimension.Rows)
      assertEquals((rows.shape, rows.raw.toList), ((3, 1), List(-1, -1, -1)), name)
      assertEquals(f(noRows, Dimension.Rows).shape, (0, 1), name)
    end is

    val (d, dT) = (Matrix.zeros[Double]((0, 3)), Matrix.zeros[Double]((3, 0)))
    val (fl, flT) = (Matrix.zeros[Float]((0, 3)), Matrix.zeros[Float]((3, 0)))
    is("Double argmax", d, dT)(_.argmax(_))
    is("Double argmin", d, dT)(_.argmin(_))
    is("Double argmax, transposed", dT.T, d.T)(_.argmax(_))
    is("Float argmax", fl, flT)(_.argmax(_))
    is("Float argmin", fl, flT)(_.argmin(_))
  }

  test("NDArray[Boolean] along an axis") {
    foreachAxis(layouts(_ % 3 == 0)) { (name, a, axis) =>
      check(s"any $name", a, axis, a.any(axis))(_.exists(identity))
      check(s"all $name", a, axis, a.all(axis))(_.forall(identity))
      check(s"countTrue $name", a, axis, a.countTrue(axis))(_.count(identity))
    }
  }

  test("max / min of the whole array are NaN if any element is, in every layout and at every position") {
    for at <- 0 until 12 do
      val d = Array.tabulate(12)(i => if i == at then Double.NaN else i - 5.0)
      val f = d.map(_.toFloat)
      assert(d.max.isNaN && d.min.isNaN, s"Array[Double] at $at")
      assert(f.max.isNaN && f.min.isNaN, s"Array[Float] at $at")
      val ds = NDArray(d, Array(4, 3))
      val fs = NDArray(f, Array(4, 3))
      for (name, a) <- List(("contiguous", ds), ("transposed", ds.T)) do
        assert(a.max.isNaN && a.min.isNaN, s"Double $name at $at")
      end for
      for (name, a) <- List(("contiguous", fs), ("transposed", fs.T)) do
        assert(a.max.isNaN && a.min.isNaN, s"Float $name at $at")
      end for
      // Rows 1 and 2 only: NaN if it is inside the slice, and not if it is outside.
      val inside = at % 4 == 1 || at % 4 == 2
      val sliceD = ds.slice(0, 1, 3)
      val sliceF = fs.slice(0, 1, 3)
      assertEquals((sliceD.max.isNaN, sliceD.min.isNaN), (inside, inside), s"Double slice at $at")
      assertEquals((sliceF.max.isNaN, sliceF.min.isNaN), (inside, inside), s"Float slice at $at")
    end for
  }

  test("NaN gives what numpy gives") {
    // Expected values are numpy 2.6.0's, for x = np.array([[1, 3], [nan, 4], [9, 9]]).
    val nan = Double.NaN
    val x = NDArray(Array(1.0, nan, 9.0, 3.0, 4.0, 9.0), Array(3, 2))
    val xf = NDArray(x.data.map(_.toFloat), Array(3, 2))
    def is(name: String, got: Array[Double], want: Double*)(using munit.Location): Unit =
      assert(same(got.toVector, want.toVector), s"$name: ${got.toVector} != ${want.toVector}")

    is("x.max(0)", x.max(0).data, nan, 9)
    is("x.max(1)", x.max(1).data, 3, nan, 9)
    is("x.min(0)", x.min(0).data, nan, 3)
    is("x.T.max(0)", x.T.max(0).data, 3, nan, 9)
    is("x.T.min(0)", x.T.min(0).data, 1, nan, 9)
    is("x[0:2].max(0)", x.slice(0, 0, 2).max(0).data, nan, 4)
    is("x[2:3].max(0)", x.slice(0, 2, 3).max(0).data, 9, 9)
    is("float32 x.max(0)", xf.max(0).data.map(_.toDouble), nan, 9)
    is("float32 x.min(0)", xf.min(0).data.map(_.toDouble), nan, 3)
    is("whole array", Array(x.max, x.min, x.slice(0, 0, 2).max, x.slice(0, 2, 3).max), nan, nan, nan, 9)
    is("float32 whole array", Array(xf.max, xf.min, xf.slice(0, 0, 2).max).map(_.toDouble), nan, nan, nan)
    assertEquals(x.argmax(0).data.toList, List(1, 2))
    assertEquals(x.argmin(0).data.toList, List(1, 0))
    assertEquals(x.T.argmax(0).data.toList, List(1, 0, 0))
    assertEquals(xf.argmax(0).data.toList, List(1, 2))
  }
end NDArrayAxisReductionsSuite
