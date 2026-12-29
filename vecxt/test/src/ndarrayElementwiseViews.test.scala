package vecxt

import scala.reflect.ClassTag

import munit.FunSuite

import all.*

/** Every elementwise operation on slices, transposes and broadcast arrays, against the same thing done one element at a
  * time. The shapes give runs which are single elements, whole columns, several axes joined, and the whole array.
  */
class NDArrayElementwiseViewsSuite extends FunSuite:

  /** The elements in column-major order, read one at a time. */
  private def elements[A](a: NDArray[A]): Vector[A] =
    val positions =
      a.shape.foldLeft(Vector(Vector.empty[Int]))((acc, size) => Vector.tabulate(size)(i => acc.map(_ :+ i)).flatten)
    positions.map(at => a.data(a.offset + at.zip(a.strides).map(_ * _).sum))
  end elements

  /** Views of `shape`, by name, each of an array of its own. */
  private def views[A: ClassTag](shape: Array[Int], seed: Int)(f: Int => A): List[(String, NDArray[A])] =
    val rand = new scala.util.Random(seed)
    def dense(s: Array[Int]): NDArray[A] = NDArray(Array.fill(s.product)(f(rand.nextInt(19) + 1)), s)
    val nd = shape.length
    val dense0 = List("dense" -> dense(shape))
    // The transpose of an array of the reversed shape.
    val reversed = List("reversed axes" -> dense(shape.reverse).transpose(Array.tabulate(nd)(nd - 1 - _)))
    val slices =
      List.tabulate(nd)(k => s"slice of axis $k" -> dense(shape.updated(k, shape(k) + 3)).slice(k, 2, 2 + shape(k)))
    val stretched = List.tabulate(nd)(k => s"axis $k stretched" -> dense(shape.updated(k, 1)).broadcastTo(shape))
    val one = List("one element stretched" -> dense(shape.map(_ => 1)).broadcastTo(shape))
    val backwards =
      val d = dense(shape)
      List("backwards" -> NDArray(d.data, shape, d.strides.map(-_), d.numel - 1))
    end backwards
    dense0 ++ reversed ++ slices ++ stretched ++ one ++ backwards
  end views

  // Lengths either side of a SIMD register, and axes of length 1 at the start, middle and end.
  private val shapes =
    List(
      Array(37),
      Array(5, 7),
      Array(33, 3),
      Array(1, 9),
      Array(9, 1),
      Array(3, 4, 5),
      Array(4, 1, 6),
      Array(2, 3, 2, 5)
    )

  private def pairs[A: ClassTag](f: Int => A)(body: (String, NDArray[A], NDArray[A]) => Unit): Unit =
    for shape <- shapes; (nx, x) <- views(shape, 1)(f); (ny, y) <- views(shape, 2)(f) do
      body(s"[${shape.mkString(", ")}]: $nx; $ny", x, y)

  private def check[A](name: String, got: NDArray[A], shape: Array[Int], want: Vector[A])(using munit.Location): Unit =
    assertEquals(got.shape.toList, shape.toList, name)
    assertEquals(elements(got), want, name)
  end check

  test("Double, two arrays") {
    pairs(_ / 4.0) { (name, x, y) =>
      val xy = elements(x).zip(elements(y))
      check(s"+ $name", x + y, x.shape, xy.map(_ + _))
      check(s"- $name", x - y, x.shape, xy.map(_ - _))
      check(s"* $name", x * y, x.shape, xy.map(_ * _))
      check(s"/ $name", x / y, x.shape, xy.map(_ / _))
      check(s"> $name", x > y, x.shape, xy.map(_ > _))
      check(s"< $name", x < y, x.shape, xy.map(_ < _))
      check(s">= $name", x >= y, x.shape, xy.map(_ >= _))
      check(s"<= $name", x <= y, x.shape, xy.map(_ <= _))
      check(s"=:= $name", x =:= y, x.shape, xy.map(_ == _))
      check(s"!:= $name", x !:= y, x.shape, xy.map(_ != _))
    }
  }

  test("Float, two arrays") {
    pairs(_ / 4.0f) { (name, x, y) =>
      val xy = elements(x).zip(elements(y))
      check(s"+ $name", x + y, x.shape, xy.map(_ + _))
      check(s"- $name", x - y, x.shape, xy.map(_ - _))
      check(s"* $name", x * y, x.shape, xy.map(_ * _))
      check(s"/ $name", x / y, x.shape, xy.map(_ / _))
      check(s"> $name", x > y, x.shape, xy.map(_ > _))
      check(s"< $name", x < y, x.shape, xy.map(_ < _))
      check(s">= $name", x >= y, x.shape, xy.map(_ >= _))
      check(s"<= $name", x <= y, x.shape, xy.map(_ <= _))
      check(s"=:= $name", x =:= y, x.shape, xy.map(_ == _))
      check(s"!:= $name", x !:= y, x.shape, xy.map(_ != _))
    }
  }

  test("Int, two arrays") {
    pairs(identity) { (name, x, y) =>
      val xy = elements(x).zip(elements(y))
      check(s"+ $name", x + y, x.shape, xy.map(_ + _))
      check(s"- $name", x - y, x.shape, xy.map(_ - _))
      check(s"* $name", x * y, x.shape, xy.map(_ * _))
      check(s"/ $name", x / y, x.shape, xy.map(_ / _))
      check(s"% $name", x % y, x.shape, xy.map(_ % _))
      check(s"> $name", x > y, x.shape, xy.map(_ > _))
      check(s"< $name", x < y, x.shape, xy.map(_ < _))
      check(s">= $name", x >= y, x.shape, xy.map(_ >= _))
      check(s"<= $name", x <= y, x.shape, xy.map(_ <= _))
      check(s"=:= $name", x =:= y, x.shape, xy.map(_ == _))
      check(s"!:= $name", x !:= y, x.shape, xy.map(_ != _))
    }
  }

  test("Boolean, two arrays") {
    pairs(_ % 3 == 0) { (name, x, y) =>
      val xy = elements(x).zip(elements(y))
      check(s"&& $name", x && y, x.shape, xy.map(_ && _))
      check(s"|| $name", x || y, x.shape, xy.map(_ || _))
      check(s"not $name", x.not, x.shape, elements(x).map(!_))
    }
  }

  private def each[A: ClassTag](f: Int => A)(body: (String, NDArray[A], Vector[A]) => Unit): Unit =
    for shape <- shapes; (name, x) <- views(shape, 3)(f) do body(s"[${shape.mkString(", ")}]: $name", x, elements(x))

  test("Double, one array and a number") {
    each(i => (i - 10) / 4.0) { (name, x, e) =>
      val s = 0.75
      check(s"+ s $name", x + s, x.shape, e.map(_ + s))
      check(s"- s $name", x - s, x.shape, e.map(_ - s))
      check(s"* s $name", x * s, x.shape, e.map(_ * s))
      check(s"s - $name", s - x, x.shape, e.map(s - _))
      check(s"s / $name", s / x, x.shape, e.map(s / _))
      check(s"> s $name", x > s, x.shape, e.map(_ > s))
      check(s"< s $name", x < s, x.shape, e.map(_ < s))
      check(s">= s $name", x >= s, x.shape, e.map(_ >= s))
      check(s"<= s $name", x <= s, x.shape, e.map(_ <= s))
      check(s"=:= s $name", x =:= s, x.shape, e.map(_ == s))
      check(s"!:= s $name", x !:= s, x.shape, e.map(_ != s))
      check(s"abs $name", x.abs, x.shape, e.map(Math.abs))
      check(s"neg $name", x.neg, x.shape, e.map(-_))
      check(s"sqrt $name", x.abs.sqrt, x.shape, e.map(v => Math.sqrt(Math.abs(v))))
      for (op, got, want) <- List[(String, NDArray[Double], Double => Double)](
          ("/ s", x / s, _ / s),
          ("exp", x.exp, Math.exp),
          ("log", (x + 9.0).log, v => Math.log(v + 9.0)),
          ("tanh", x.tanh, Math.tanh),
          ("sigmoid", x.sigmoid, v => 1.0 / (1.0 + Math.exp(-v)))
        )
      do
        assertEquals(got.shape.toList, x.shape.toList)
        elements(got)
          .zip(e.map(want))
          .foreach((g, w) => assertEqualsDouble(g, w, 1e-13 * (1 + Math.abs(w)), s"$op $name"))
      end for
    }
  }

  test("Float, one array and a number") {
    each(i => (i - 10) / 4.0f) { (name, x, e) =>
      val s = 0.75f
      check(s"+ s $name", x + s, x.shape, e.map(_ + s))
      check(s"- s $name", x - s, x.shape, e.map(_ - s))
      check(s"* s $name", x * s, x.shape, e.map(_ * s))
      check(s"s - $name", s - x, x.shape, e.map(s - _))
      check(s"s / $name", s / x, x.shape, e.map(s / _))
      check(s"> s $name", x > s, x.shape, e.map(_ > s))
      check(s"< s $name", x < s, x.shape, e.map(_ < s))
      check(s">= s $name", x >= s, x.shape, e.map(_ >= s))
      check(s"<= s $name", x <= s, x.shape, e.map(_ <= s))
      check(s"=:= s $name", x =:= s, x.shape, e.map(_ == s))
      check(s"!:= s $name", x !:= s, x.shape, e.map(_ != s))
      check(s"abs $name", x.abs, x.shape, e.map(v => Math.abs(v)))
      check(s"neg $name", x.neg, x.shape, e.map(-_))
      for (op, got, want) <- List[(String, NDArray[Float], Double => Double)](
          ("/ s", x / s, _ / s),
          ("sqrt", (x + 9.0f).sqrt, v => Math.sqrt(v + 9)),
          ("exp", x.exp, Math.exp),
          ("log", (x + 9.0f).log, v => Math.log(v + 9)),
          ("tanh", x.tanh, Math.tanh),
          ("sin", x.sin, Math.sin),
          ("cos", x.cos, Math.cos),
          ("atan", x.atan, Math.atan),
          ("sigmoid", x.sigmoid, v => 1.0 / (1.0 + Math.exp(-v)))
        )
      do
        assertEquals(got.shape.toList, x.shape.toList)
        elements(got).zip(e.map(v => want(v.toDouble))).foreach { (g, w) =>
          assertEqualsDouble(g.toDouble, w, 1e-6 * (1 + Math.abs(w)), s"$op $name")
        }
      end for
    }
  }

  test("Int, one array and a number") {
    each(_ - 30) { (name, x, e) =>
      val s = 7
      check(s"+ s $name", x + s, x.shape, e.map(_ + s))
      check(s"- s $name", x - s, x.shape, e.map(_ - s))
      check(s"* s $name", x * s, x.shape, e.map(_ * s))
      check(s"/ s $name", x / s, x.shape, e.map(_ / s))
      check(s"% s $name", x % s, x.shape, e.map(_ % s))
      check(s"s - $name", s - x, x.shape, e.map(s - _))
      check(s"s / $name", s / x, x.shape, e.map(s / _))
      check(s"> s $name", x > s, x.shape, e.map(_ > s))
      check(s"<= s $name", x <= s, x.shape, e.map(_ <= s))
      check(s"!:= s $name", x !:= s, x.shape, e.map(_ != s))
      check(s"abs $name", x.abs, x.shape, e.map(v => Math.abs(v)))
      check(s"neg $name", x.neg, x.shape, e.map(-_))
    }
  }

  test("in place, into column-major and row-major arrays") {
    for shape <- shapes; (name, y) <- views(shape, 4)(_ / 4.0); rowMajor <- List(false, true) do
      def target: NDArray[Double] =
        val nd = shape.length
        def dense(s: Array[Int]) = NDArray(Array.tabulate(s.product)(_ + 0.5), s)
        if rowMajor then dense(shape.reverse).transpose(Array.tabulate(nd)(nd - 1 - _)) else dense(shape)
        end if
      end target
      val want = elements(target).zip(elements(y))
      def run(op: NDArray[Double] => Unit): NDArray[Double] =
        val t = target
        op(t)
        t
      end run
      val clue = s"[${shape.mkString(", ")}]: $name, row-major $rowMajor"
      check(s"+= $clue", run(_ += y), shape, want.map(_ + _))
      check(s"-= $clue", run(_ -= y), shape, want.map(_ - _))
      check(s"*= $clue", run(_ *= y), shape, want.map(_ * _))
      check(s"/= $clue", run(_ /= y), shape, want.map(_ / _))
    end for
  }

  test("NaN, infinities and signed zeros") {
    val special = Array(Double.NaN, Double.PositiveInfinity, Double.NegativeInfinity, 0.0, -0.0, 1.0)
    // Twelve elements in a run, so that some go through SIMD: every other row of 24.
    val x = NDArray(Array.tabulate(48)(i => special(i % 24 / 4 % 6)), Array(24, 2)).slice(0, 3, 23)
    val e = elements(x)
    def bits(v: Iterable[Double]) = v.map(java.lang.Double.doubleToLongBits).toList
    assertEquals(
      bits(x.neg.data.map(v => if v.isNaN then Double.NaN else v)),
      bits(e.map(v => if v.isNaN then v else -v))
    )
    assertEquals(bits(x.abs.data), bits(e.map(Math.abs)))
    assertEquals((x > 0.0).data.toVector, e.map(_ > 0.0))
    assertEquals((x < 0.0).data.toVector, e.map(_ < 0.0))
    assertEquals((x >= 0.0).data.toVector, e.map(_ >= 0.0))
    assertEquals((x <= 0.0).data.toVector, e.map(_ <= 0.0))
    assertEquals((x =:= x).data.toVector, e.map(v => v == v))
    assertEquals((x !:= x).data.toVector, e.map(v => v != v))
  }

  test("no elements") {
    for shape <- List(Array(0), Array(0, 3), Array(3, 0), Array(2, 0, 4)) do
      val v = mkNDArray(Array.empty[Double], shape, shape.map(_ => 2), 0)
      assertEquals((v + v).shape.toList, shape.toList)
      assertEquals((v + 1.0).data.length + v.exp.data.length + (v > 0.0).data.length + v.abs.data.length, 0)
    end for
  }

end NDArrayElementwiseViewsSuite
