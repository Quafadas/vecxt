package vecxt

import munit.FunSuite

import all.*

/** Reductions of a whole array in every layout, checked against folding its elements one at a time in column-major
  * order.
  */
class NDArrayWholeReductionsSuite extends FunSuite:

  /** The elements in column-major order. */
  private def elements[A](a: NDArray[A]): Vector[A] =
    a.shape
      .foldLeft(Vector(Vector.empty[Int]))((acc, size) => Vector.tabulate(size)(i => acc.map(_ :+ i)).flatten)
      .map(at => a.data(a.offset + at.zip(a.strides).map(_ * _).sum))

  private def layouts[A: scala.reflect.ClassTag](f: Int => A): List[(String, NDArray[A])] =
    def array(shape: Int*): NDArray[A] = NDArray(Array.tabulate(shape.product)(f), shape.toArray)
    // Long enough to cover the unrolled SIMD body, and every length of tail, on 512-bit vectors.
    val slices = (1 to 70).toList.flatMap { len =>
      val s = array(75, 3).slice(0, 2, 2 + len)
      List((s"slice of $len rows", s), (s"slice of $len rows, transposed", s.T))
    }
    slices ++ List(
      ("vector", array(150)),
      ("matrix", array(40, 3)),
      ("transposed", array(3, 40).T),
      ("slice of columns", array(20, 5).slice(1, 1, 4)),
      ("slice of both axes", array(40, 6).slice(0, 3, 38).slice(1, 2, 5)),
      ("one row", array(3, 40).slice(0, 1, 2)),
      ("one element", array(3, 4).slice(0, 1, 2).slice(1, 2, 3)),
      ("stretched along columns", array(40, 1).broadcastTo(Array(40, 3))),
      ("stretched along rows", array(1, 3).broadcastTo(Array(40, 3))),
      ("three axes, permuted", array(5, 7, 4).transpose(Array(2, 0, 1))),
      ("three axes, sliced", array(20, 7, 4).slice(0, 1, 19).slice(2, 1, 3)),
      ("three axes, sliced and permuted", array(20, 7, 4).slice(0, 1, 19).transpose(Array(1, 2, 0))),
      ("no rows", array(0, 3)),
      ("no columns", array(3, 0).T)
    )
  end layouts

  /** First NaN, else the first element no other beats; 0 if there are no elements. */
  private def arg[A](v: Vector[A])(isNaN: A => Boolean, better: (A, A) => Boolean): Int =
    val nan = v.indexWhere(isNaN)
    if nan >= 0 then nan
    else v.indices.foldLeft(0)((best, i) => if better(v(i), v(best)) then i else best)
    end if
  end arg

  private def close(name: String, got: Double, want: Double, tol: Double)(using munit.Location): Unit =
    val ok = got == want || (got.isNaN && want.isNaN) || Math.abs(got - want) <= tol * Math.max(1.0, Math.abs(want))
    assert(ok, s"$name: $got != $want")
  end close

  private def checkDouble(f: Int => Double): Unit =
    layouts(f).foreach { (name, a) =>
      val v = elements(a)
      val mean = v.sum / v.length
      close(s"sum $name", a.sum, v.sum, 1e-12)
      close(s"mean $name", a.mean, mean, 1e-12)
      close(s"product $name", a.product, v.product, 1e-12)
      close(s"variance $name", a.variance, v.map(x => (x - mean) * (x - mean)).sum / v.length, 1e-12)
      close(s"norm $name", a.norm, Math.sqrt(v.map(x => x * x).sum), 1e-12)
      close(s"max $name", a.max, v.foldLeft(Double.NegativeInfinity)(Math.max(_, _)), 0)
      close(s"min $name", a.min, v.foldLeft(Double.PositiveInfinity)(Math.min(_, _)), 0)
      if v.nonEmpty then
        assertEquals(a.argmax, arg(v)(_.isNaN, _ > _), s"argmax $name")
        assertEquals(a.argmin, arg(v)(_.isNaN, _ < _), s"argmin $name")
      end if
    }

  private def checkFloat(f: Int => Float): Unit =
    layouts(f).foreach { (name, a) =>
      val v = elements(a)
      val d = v.map(_.toDouble)
      val mean = d.sum / d.length
      close(s"sum $name", a.sum.toDouble, d.sum, 1e-5)
      close(s"mean $name", a.mean.toDouble, mean, 1e-5)
      close(s"product $name", a.product.toDouble, d.product, 1e-4)
      close(s"variance $name", a.variance.toDouble, d.map(x => (x - mean) * (x - mean)).sum / d.length, 1e-4)
      close(s"norm $name", a.norm.toDouble, Math.sqrt(d.map(x => x * x).sum), 1e-5)
      close(s"max $name", a.max.toDouble, d.foldLeft(Double.NegativeInfinity)(Math.max(_, _)), 0)
      close(s"min $name", a.min.toDouble, d.foldLeft(Double.PositiveInfinity)(Math.min(_, _)), 0)
      if v.nonEmpty then
        assertEquals(a.argmax, arg(v)(_.isNaN, _ > _), s"argmax $name")
        assertEquals(a.argmin, arg(v)(_.isNaN, _ < _), s"argmin $name")
      end if
    }

  // Out of order, with ties, and near 1 so that products stay in range.
  private def value(i: Int): Double = 1.0 + ((i * 37) % 101 - 50) / 500.0

  test("NDArray[Double]")(checkDouble(value))
  test("NDArray[Float]")(checkFloat(i => value(i).toFloat))
  test("NDArray[Double], with NaN and infinities") {
    checkDouble(i => if i % 41 == 9 then Double.NaN else if i % 17 == 3 then Double.PositiveInfinity else value(i))
  }
  test("NDArray[Float], with NaN and infinities") {
    checkFloat(i => if i % 41 == 9 then Float.NaN else if i % 17 == 3 then Float.NegativeInfinity else value(i).toFloat)
  }

  test("NDArray[Int]") {
    layouts(i => (i * 37) % 101 - 50).foreach { (name, a) =>
      val v = elements(a)
      assertEquals(a.sum, v.sum, s"sum $name")
      assertEquals(a.product, v.product, s"product $name")
      assertEquals(a.max, v.foldLeft(Int.MinValue)(Math.max(_, _)), s"max $name")
      assertEquals(a.min, v.foldLeft(Int.MaxValue)(Math.min(_, _)), s"min $name")
      if v.nonEmpty then
        assertEquals(a.argmax, arg(v)(_ => false, _ > _), s"argmax $name")
        assertEquals(a.argmin, arg(v)(_ => false, _ < _), s"argmin $name")
      end if
    }
  }

  private def checkEmpty[A: scala.reflect.ClassTag](kind: String)(arg: NDArray[A] => (Int, Int)): Unit =
    test(s"NDArray[$kind] argmax / argmin are -1 if there are no elements, in every layout") {
      def array(shape: Int*): NDArray[A] = NDArray(Array.empty[A], shape.toArray)
      val wrong = List(
        ("vector", array(0)),
        ("no rows", array(0, 3)),
        ("no columns", array(3, 0)),
        ("no rows, transposed", array(0, 3).T),
        ("no columns, transposed", array(3, 0).T),
        ("three axes, permuted", array(2, 0, 4).transpose(Array(2, 0, 1)))
      ).map((name, a) => (name, arg(a))).filter(_._2 != (-1, -1))
      assertEquals(wrong, Nil)
    }
  end checkEmpty

  checkEmpty[Int]("Int")(a => (a.argmax, a.argmin))
  checkEmpty[Double]("Double")(a => (a.argmax, a.argmin))
  checkEmpty[Float]("Float")(a => (a.argmax, a.argmin))

  test("NDArray[Int] argmax / argmin are 0 if every element is the extreme value they start from") {
    val lowest = NDArray(Array.fill(6)(Int.MinValue), Array(2, 3))
    val highest = NDArray(Array.fill(6)(Int.MaxValue), Array(2, 3))
    assertEquals((lowest.argmax, lowest.T.argmax), (0, 0))
    assertEquals((highest.argmin, highest.T.argmin), (0, 0))
  }

  test("NDArray[Boolean]") {
    for (kind, f) <- List[(String, Int => Boolean)](
        ("mixed", _ % 3 == 0),
        ("all true", _ => true),
        ("all false", _ => false),
        ("one true", _ == 90),
        ("one false", _ != 90)
      )
    do
      layouts(f).foreach { (name, a) =>
        val v = elements(a)
        assertEquals(a.countTrue, v.count(identity), s"countTrue $kind $name")
        assertEquals(a.any, v.exists(identity), s"any $kind $name")
        assertEquals(a.all, v.forall(identity), s"all $kind $name")
      }
  }
end NDArrayWholeReductionsSuite
