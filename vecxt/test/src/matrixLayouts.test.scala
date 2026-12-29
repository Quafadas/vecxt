package vecxt

import scala.reflect.ClassTag
import scala.util.Failure
import scala.util.Success
import scala.util.Try

import munit.FunSuite

import all.*

/** Runs `Matrix` operations on views with every kind of stride, and compares each with the same operation on a dense
  * copy. In-place operations must also leave the array around the view alone.
  */
class MatrixLayoutsSuite extends FunSuite:

  private val shapes = List((1, 1), (1, 7), (7, 1), (3, 4), (6, 6), (9, 5), (17, 18))

  /** (name, rowStride, colStride, offset), for a matrix of r x c. */
  private def layouts(r: Int, c: Int): List[(String, Int, Int, Int)] = List(
    ("every second row", 2, 2 * r + 1, 1),
    ("rows reversed", -1, r + 2, r - 1),
    ("columns reversed", 1, -r, r * (c - 1)),
    ("both stepped backwards", -2, -(2 * r + 1), 2 * (r - 1) + (2 * r + 1) * (c - 1)),
    ("every third column", 1, 3 * r, 0),
    ("rows and columns stepped", 2, 6 * r, 0),
    ("transposed, stepped", 2 * c + 1, 2, 0),
    ("transposed, reversed", c + 1, -1, c - 1),
    ("leading columns", 1, r, 0),
    ("leading rows, row-major", c, 1, 0)
  )

  private def value(i: Int) = ((i * 7919) % 101 - 50) / 8.0 + 0.3

  private def mkView[A: ClassTag](r: Int, c: Int, l: (String, Int, Int, Int), f: Int => A): Matrix[A] =
    val last = l._4 + math.max(0, (r - 1) * l._2) + math.max(0, (c - 1) * l._3)
    Matrix[A](Array.tabulate(last + 6)(f), r, c, l._2, l._3, l._4)
  end mkView

  /** The elements of any result, in column-major order. */
  private def flat(x: Any): List[Double] = x match
    case m: Matrix[?] =>
      m.rows.toDouble :: m.cols.toDouble ::
        (for j <- 0 until m.cols; i <- 0 until m.rows
        yield num(
          genericArrayAt(m.raw, m.offset + i * m.rowStride + j * m.colStride)
        )).toList
    case a: Array[?] => a.toList.map(num)
    case p: Product  => p.productIterator.toList.flatMap(flat)
    case u: Unit     => Nil
    case other       => List(num(other))

  private def genericArrayAt(a: Any, i: Int): Any = a match
    case a: Array[Double]  => a(i)
    case a: Array[Float]   => a(i)
    case a: Array[Int]     => a(i)
    case a: Array[Boolean] => a(i)

  private def num(x: Any): Double = x match
    case d: Double  => d
    case f: Float   => f.toDouble
    case i: Int     => i.toDouble
    case b: Boolean => if b then 1.0 else 0.0

  private def close(a: List[Double], b: List[Double], tol: Double) =
    a.length == b.length && a
      .zip(b)
      .forall((x, y) => x == y || (x.isNaN && y.isNaN) || math.abs(x - y) <= tol * (1 + math.abs(y)))

  private val failures = collection.mutable.LinkedHashMap.empty[String, List[String]]
  private def note(op: String, where: String, what: String): Unit =
    failures(op) = failures.getOrElse(op, Nil) :+ s"$where: $what"

  private def compare(op: String, where: String, tol: Double, got: => Any, want: => Any): Unit =
    (Try(flat(got)), Try(flat(want))) match
      case (Success(g), Success(w)) => if !close(g, w, tol) then note(op, where, s"WRONG $g want $w".take(110))
      case (Failure(e), Success(_)) => note(op, where, s"THROWS ${e.getClass.getSimpleName} ${e.getMessage}".take(110))
      case (Success(_), Failure(e)) => note(op, where, s"only the dense copy throws ${e.getClass.getSimpleName}")
      case _                        => ()

  /** `pure` get (view, dense copy of another matrix of that shape). */
  private def audit[A: ClassTag](tol: Double, f: Int => A)(
      unary: List[(String, Matrix[A] => Any)],
      binary: List[(String, (Matrix[A], Matrix[A]) => Any)],
      inPlace: List[(String, Matrix[A] => Unit)]
  ): Unit =
    failures.clear()
    for (r, c) <- shapes; l <- layouts(r, c) do
      val where = s"$r x $c ${l._1}"
      def v = mkView(r, c, l, f)
      def d = v.deepCopy
      assertEquals(flat(v), flat(d), where)
      for (n, op) <- unary do compare(n, where, tol, op(v), op(d))
      end for
      for (n, op) <- binary do
        def w = mkView(r, c, layouts(r, c)((layouts(r, c).indexOf(l) + 3) % 10), i => f(i + 11))
        compare(s"$n view,dense", where, tol, op(v, w.deepCopy), op(d, w.deepCopy))
        compare(s"$n dense,view", where, tol, op(w.deepCopy, v), op(w.deepCopy, d))
        compare(s"$n view,view", where, tol, op(v, w), op(d, w.deepCopy))
      end for
      for (n, op) <- inPlace do
        val x = v
        val before = x.raw.toList
        val y = d
        compare(n, where, tol, { op(x); x }, { op(y); y })
        val inside = (for i <- 0 until r; j <- 0 until c yield l._4 + i * l._2 + j * l._3).toSet
        val raw = x.raw.toList
        raw.indices.find(i => !inside(i) && raw(i) != before(i)).foreach(i => note(n, where, s"WROTE OUTSIDE at $i"))
      end for
    end for
    assert(
      failures.isEmpty,
      failures.map((op, fs) => s"$op: ${fs.length} failures, e.g. ${fs.head}").mkString("\n", "\n", "")
    )
  end audit

  private def vec(n: Int) = Array.tabulate(n)(i => i * 0.5 - 1.0)
  private def vecF(n: Int) = vec(n).map(_.toFloat)
  private def pos(m: Matrix[Double]) = m.exp

  test("Double") {
    audit[Double](1e-9, value)(
      List(
        "+ d" -> (_ + 1.5),
        "- d" -> (_ - 1.5),
        "* d" -> (_ * 1.5),
        "/ d" -> (_ / 1.5),
        "d + m" -> (1.5 + _),
        "d - m" -> (1.5 - _),
        "d * m" -> (1.5 * _),
        "d / m" -> (1.5 / _),
        "neg" -> (m => -m),
        "exp" -> (_.exp),
        "log" -> (_.log),
        "sqrt" -> (_.sqrt),
        "sin" -> (_.sin),
        "cos" -> (_.cos),
        "tan" -> (_.tan),
        "**" -> (_ ** 2.0),
        ">=" -> (_ >= 0.3),
        ">" -> (_ > 0.3),
        "<=" -> (_ <= 0.3),
        "<" -> (_ < 0.3),
        "mean" -> (_.mean),
        "sum" -> (_.sum),
        "norm" -> (_.norm),
        "trace" -> (_.trace),
        "max rows" -> (_.max(Dimension.Rows)),
        "max cols" -> (_.max(Dimension.Cols)),
        "min rows" -> (_.min(Dimension.Rows)),
        "min cols" -> (_.min(Dimension.Cols)),
        "sum rows" -> (_.sum(Dimension.Rows)),
        "sum cols" -> (_.sum(Dimension.Cols)),
        "product rows" -> (_.product(Dimension.Rows)),
        "product cols" -> (_.product(Dimension.Cols)),
        "mean rows" -> (_.mean(Dimension.Rows)),
        "mean cols" -> (_.mean(Dimension.Cols)),
        "T" -> (_.T),
        "deepCopy rm" -> (_.deepCopy(asRowMajor = true)),
        "row 0" -> (_.row(0)),
        "col 0" -> (_.col(0)),
        "diag" -> (_.diag),
        "printMat" -> (m =>
          m.printMat; ()
        ),
        "det" -> (_.det),
        "inv" -> (_.inv),
        "adj" -> (m => if m.rows > 6 then () else m.adj),
        "m * vec" -> (m => m * vec(m.cols)),
        "m.T * vec" -> (m => m.T * vec(m.rows)),
        "m *= vec,y" -> { m =>
          val y = vec(m.rows); m.*=(vec(m.cols), y, 2.0, 0.5); y
        },
        "m @@ m.T" -> (m => m @@ m.T),
        "m.T @@ m" -> (m => m.T @@ m),
        "m @@ dense" -> (m => m @@ Matrix[Double](vec(m.cols * 3), m.cols, 3)),
        "dense @@ m" -> (m => Matrix[Double](vec(m.rows * 3), 3, m.rows) @@ m),
        "fmaCols" -> (m => m.fmaCols(vec(m.cols), vec(m.cols))),
        "mapRows" -> (_.mapRows(r => r.map(_ + 1))),
        "mapCols" -> (_.mapCols(r => r.map(_ + 1))),
        "mapRowsToScalar" -> (_.mapRowsToScalar(_.sum)),
        "mapColsToScalar" -> (_.mapColsToScalar(_.sum)),
        "sub" -> (m => m(0 until (m.rows + 1) / 2, ::) + 1.0),
        "gather" -> (m => m(Array(m.rows - 1, 0), ::)),
        "tile" -> (m => Matrix.tile(m, 2, 3)),
        "allTrue" -> (m => (m > 0.3).allTrue)
      ),
      List(
        "+" -> (_ + _),
        "-" -> (_ - _),
        "hadamard" -> (_ hadamard _),
        "/:/" -> (_ /:/ _),
        "maximum" -> (_ maximum _),
        "horzcat" -> (_ horzcat _),
        "vertcat" -> (_ vertcat _),
        "@@" -> ((a, b) => a @@ b.T),
        "T@@" -> ((a, b) => a.T @@ b),
        "*:*" -> ((a, b) => a *:* (b > 0.3))
      ),
      List(
        "+= d" -> (_ += 1.5),
        "-= d" -> (_ -= 1.5),
        "*= d" -> (_ *= 1.5),
        "/= d" -> (_ /= 1.5),
        "d += m" -> (1.5 += _),
        "d -= m" -> (1.5 -= _),
        "d *= m" -> (1.5 *= _),
        "d /= m" -> (1.5 /= _),
        "+= row" -> (m => m += vec(m.cols)),
        "exp!" -> (_.`exp!`),
        "log!" -> (_.`log!`),
        "sqrt!" -> (_.`sqrt!`),
        "sin!" -> (_.`sin!`),
        "cos!" -> (_.`cos!`),
        "tan!" -> (_.`tan!`),
        "m(mask) = v" -> (m => m(m > 0.3) = -1.0),
        "m(f) = v" -> (m => m((x: Double) => x > 0.3) = -1.0),
        "*:*=" -> (m => m *:*= (m > 0.3)),
        "updateInPlace" -> (m => m.updateInPlace(::, Array(0), vec(m.rows))),
        "mapRowsInPlace" -> (_.mapRowsInPlace(r => r.map(_ + 1))),
        "mapColsInPlace" -> (_.mapColsInPlace(r => r.map(_ + 1)))
      )
    )
  }

  test("Float") {
    audit[Float](1e-4, i => value(i).toFloat)(
      List(
        "f + d" -> (_ + 1.5f),
        "f - d" -> (_ - 1.5f),
        "f * d" -> (_ * 1.5f),
        "f / d" -> (_ / 1.5f),
        "f neg" -> (m => -m),
        "f exp" -> (_.exp),
        "f sqrt" -> (_.sqrt),
        "f sin" -> (_.sin),
        "f **" -> (_ ** 2.0f),
        "f >=" -> (_ >= 0.3f),
        "f <" -> (_ < 0.3f),
        "f mean" -> (_.mean),
        "f sum" -> (_.sum),
        "f norm" -> (_.norm),
        "f trace" -> (_.trace),
        "f max rows" -> (_.max(Dimension.Rows)),
        "f max cols" -> (_.max(Dimension.Cols)),
        "f sum rows" -> (_.sum(Dimension.Rows)),
        "f sum cols" -> (_.sum(Dimension.Cols))
      ),
      List(
        "f +" -> (_ + _),
        "f -" -> (_ - _),
        "f hadamard" -> (_ hadamard _),
        "f /:/" -> (_ /:/ _),
        "f maximum" -> (_ maximum _),
        "f *:*" -> ((a, b) => a *:* (b > 0.3f))
      ),
      List(
        "f += d" -> (_ += 1.5f),
        "f -= d" -> (_ -= 1.5f),
        "f *= d" -> (_ *= 1.5f),
        "f /= d" -> (_ /= 1.5f),
        "f += row" -> (m => m += vecF(m.cols)),
        "f -= row" -> (m => m -= vecF(m.cols)),
        "f exp!" -> (_.`exp!`),
        "f *:*=" -> (m => m *:*= (m > 0.3f)),
        "f mask" -> (m => m(m > 0.3f) = -1.0f)
      )
    )
  }

  test("Int") {
    audit[Int](0.0, i => (i * 7919) % 101 - 50)(
      List(
        "i sum rows" -> (_.sum(Dimension.Rows)),
        "i sum cols" -> (_.sum(Dimension.Cols)),
        "i max rows" -> (_.max(Dimension.Rows)),
        "i max cols" -> (_.max(Dimension.Cols))
      ),
      List("i @@" -> ((a, b) => a @@ b.T), "i T@@" -> ((a, b) => a.T @@ b)),
      List("i m(f) = v" -> (m => m((x: Int) => x >= 3) = -1))
    )
  }

  test("Boolean") {
    audit[Boolean](0.0, i => (i * 7919) % 101 > 40)(
      List("allTrue" -> (_.allTrue), "any" -> (_.any), "trues" -> (_.trues), "not" -> (_.not)),
      List("&&" -> (_ && _), "||" -> (_ || _)),
      List("not!" -> (_.`not!`))
    )
  }

  test("ranges with a step select views, also backwards, twice over, and of a transpose") {
    val rows = List(0 until 9 by 2, 8 to 0 by -1, 7 to 1 by -3, 4 to 4 by 5, 2 until 6)
    val cols = List(0 until 5 by 3, 4 to 0 by -2, 0 until 5)
    for r <- rows; c <- cols do
      val m = Matrix[Double](Array.tabulate(45)(value), 9, 5)
      val v = m(r, c)
      assert(v.raw eq m.raw)
      assertEquals(flat(v).drop(2), (for j <- c; i <- r yield m(i, j)).toList)
      assertEquals(flat(m.T(c, r)), flat(v.T))
      val back = v.rows - 1 to 0 by -1
      assertEquals(flat(v(back, ::)).drop(2), (for j <- c; i <- r.reverse yield m(i, j)).toList)
      v(0, 0) = 99.0
      assertEquals(m(r.start, c.start), 99.0)
      val copy = v.deepCopy
      copy(0, 0) = -1.0
      assertEquals(m(r.start, c.start), 99.0)
    end for
  }

  test("selections a view cannot represent are still copies") {
    val m = Matrix[Double](Array.tabulate(45)(value), 9, 5)
    assert(!(m(0 until 9 by 2, Array(0, 3)).raw eq m.raw))
    assertEquals(flat(m(4 to 0 by -2, Array(3, 1))).drop(2), (for j <- List(3, 1); i <- List(4, 2, 0) yield m(i, j)))
    assertEquals(m(0 until 0 by 2, ::).rows, 0)
    intercept[IndexOutOfBoundsException](m(0 to 9 by 3, ::))
  }

  test("matmulInPlace! accumulates onto c with operands BLAS cannot address") {
    val m = Matrix[Double](Array.tabulate(45)(value), 9, 5)
    val v = m(8 to 0 by -2, ::)
    val c = Matrix[Double](vec(25), 5, 5)
    val want = Matrix[Double](vec(25), 5, 5)
    v.`matmulInPlace!`(m(0 until 5, 4 to 0 by -1), c, 2.0, 0.5)
    v.deepCopy.`matmulInPlace!`(m(0 until 5, 4 to 0 by -1).deepCopy, want, 2.0, 0.5)
    assert(close(flat(c), flat(want), 1e-9))
  }
end MatrixLayoutsSuite
