package vecxt

import munit.FunSuite

import all.*

/** Operations which only exist on the JVM, on views BLAS and LAPACK cannot read directly. */
class MatrixLayoutsJvmSuite extends FunSuite:
  private val n = 5
  private def parent =
    Array.tabulate(4 * n * n + 20)(i => ((i * 7919) % 101 - 50) / 8.0 + (if i % 7 == 0 then 9.0 else 0.0))
  private def views = List(
    "rows stepped" -> Matrix[Double](parent, n, n, 2, 2 * n + 1, 1),
    "rows reversed" -> Matrix[Double](parent, n, n, -1, n + 2, n - 1),
    "columns reversed" -> Matrix[Double](parent, n, n, 1, -n, n * (n - 1)),
    "transposed, stepped" -> Matrix[Double](parent, n, n, 2 * n + 1, 2, 0)
  )
  private def list(m: Matrix[Double]) = m.deepCopy.raw.toList
  private def near(a: List[Double], b: List[Double], what: String) =
    assertEquals(a.length, b.length)
    a.zip(b).foreach((x, y) => assertEqualsDouble(x, y, 1e-8 * (1 + math.abs(y)), what))
  end near

  test("decompositions and solve") {
    for (name, v) <- views do
      val before = v.raw.toList
      val d = v.deepCopy
      near(list(solve(v, v)), list(solve(d, d)), s"solve $name")
      near(solve(v, Array.tabulate(n)(_ + 1.0)).toList, solve(d, Array.tabulate(n)(_ + 1.0)).toList, s"solve vec $name")
      near(svd(v).s.toList, svd(d).s.toList, s"svd $name")
      near(list(pinv(v)), list(pinv(d)), s"pinv $name")
      near(list(qr(v).R), list(qr(d).R), s"qr $name")
      near(list(lu(v).L), list(lu(d).L), s"lu $name")
      near(list(cholesky(v @@ v.T)), list(cholesky(d @@ d.T)), s"cholesky $name")
      assertEquals(rank(v), rank(d))
      assertEquals(v.raw.toList, before, s"$name was changed")
    end for
  }

  test("Float products and Int comparison") {
    for (name, v) <- views do
      val f = Matrix[Float](v.raw.map(_.toFloat), n, n, v.rowStride, v.colStride, v.offset)
      val d = f.deepCopy
      assertEquals((f @@ f.T).raw.toList.map(_.round), (d @@ d.T).raw.toList.map(_.round), s"float $name")
      val x = Array.tabulate(n)(_.toFloat)
      assertEquals((f * x).toList.map(_.round), (d * x).toList.map(_.round), s"float vec $name")
      assertEquals(f.colSums.toList.map(_.round), d.colSums.toList.map(_.round), s"colSums $name")
      val i = Matrix[Int](v.raw.map(_.toInt), n, n, v.rowStride, v.colStride, v.offset)
      assertEquals((i >= 3).deepCopy.raw.toList, (i.deepCopy >= 3).raw.toList, s"int $name")
    end for
  }
end MatrixLayoutsJvmSuite
