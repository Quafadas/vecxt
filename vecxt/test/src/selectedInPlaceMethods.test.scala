package vecxt

import scala.compiletime.testing.typeCheckErrors
import scala.compiletime.testing.typeChecks

import munit.FunSuite

import all.*
import vecxt.rangeExtender.RangeExtender

/** In-place methods compile on a view, and not on a selection which may be a copy. */
class SelectedInPlaceMethodsSuite extends FunSuite:

  /** `code` may only use members of this class: it is compiled here, not where `refused` is called. */
  private inline def refused(inline code: String): Unit =
    assert(typeCheckErrors(code).exists(_.message.contains("may be a copy")), code)

  /** Writing with `a(i, j) = x`, or an operator, is refused because it is ambiguous with its guard. */
  private inline def tied(inline code: String): Unit =
    assert(typeCheckErrors(code).exists(_.message.contains("Ambiguous overload")), code)

  private val md = Matrix(Array.tabulate(9)(_ / 10.0), 3, 3)
  private val mf = Matrix(Array.tabulate(9)(_ / 10.0f), 3, 3)
  private val mb = Matrix(Array.tabulate(9)(_ % 2 == 0), 3, 3)
  private val ad = NDArray(Array.tabulate(9)(_ / 10.0), Array(3, 3))
  private val af = NDArray(Array.tabulate(9)(_ / 10.0f), Array(3, 3))
  private val ab = NDArray(Array.tabulate(9)(_ % 2 == 0), Array(3, 3))

  test("Matrix[Double]") {
    refused("md(Array(0, 2), ::).`abs!`")
    refused("md(Array(0, 2), ::).`exp!`")
    refused("md(Array(0, 2), ::).`log!`")
    refused("md(Array(0, 2), ::).`sqrt!`")
    refused("md(Array(0, 2), ::).`sin!`")
    refused("md(Array(0, 2), ::).`cos!`")
    refused("md(Array(0, 2), ::).`tan!`")
    refused("md(Array(0, 2), ::).`asin!`")
    refused("md(Array(0, 2), ::).`acos!`")
    refused("md(Array(0, 2), ::).`atan!`")
    refused("md(Array(0, 2), ::).`sinh!`")
    refused("md(Array(0, 2), ::).`cosh!`")
    refused("md(Array(0, 2), ::).`tanh!`")
    refused("md(Array(0, 2), ::).`cbrt!`")
    refused("md(Array(0, 2), ::).`expm1!`")
    refused("md(Array(0, 2), ::).`log10!`")
    refused("md(Array(0, 2), ::).`log1p!`")
    refused("md(Array(0, 2), ::).`sigmoid!`")
    refused("md(Array(0, 2), ::).`clamp!`(0.1, 0.2)")
    assert(typeChecks("md(0 to 1, ::).`exp!`"))
    assert(typeChecks("md(0 to 1, ::).`clamp!`(0.1, 0.2)"))
  }

  test("Matrix[Float]") {
    refused("mf(Array(0, 2), ::).`abs!`")
    refused("mf(Array(0, 2), ::).`exp!`")
    refused("mf(Array(0, 2), ::).`log!`")
    refused("mf(Array(0, 2), ::).`sqrt!`")
    refused("mf(Array(0, 2), ::).`sin!`")
    refused("mf(Array(0, 2), ::).`cos!`")
    refused("mf(Array(0, 2), ::).`tan!`")
    refused("mf(Array(0, 2), ::).`asin!`")
    refused("mf(Array(0, 2), ::).`acos!`")
    refused("mf(Array(0, 2), ::).`atan!`")
    refused("mf(Array(0, 2), ::).`sinh!`")
    refused("mf(Array(0, 2), ::).`cosh!`")
    refused("mf(Array(0, 2), ::).`tanh!`")
    refused("mf(Array(0, 2), ::).`cbrt!`")
    refused("mf(Array(0, 2), ::).`expm1!`")
    refused("mf(Array(0, 2), ::).`log10!`")
    refused("mf(Array(0, 2), ::).`log1p!`")
    refused("mf(Array(0, 2), ::).`sigmoid!`")
    refused("mf(Array(0, 2), ::).`clamp!`(0.1f, 0.2f)")
    assert(typeChecks("mf(0 to 1, ::).`exp!`"))
    assert(typeChecks("mf(0 to 1, ::).`clamp!`(0.1f, 0.2f)"))
  }

  test("NDArray[Double]") {
    refused("ad(Array(0, 2), ::).`abs!`")
    refused("ad(Array(0, 2), ::).`exp!`")
    refused("ad(Array(0, 2), ::).`log!`")
    refused("ad(Array(0, 2), ::).`sqrt!`")
    refused("ad(Array(0, 2), ::).`sin!`")
    refused("ad(Array(0, 2), ::).`cos!`")
    refused("ad(Array(0, 2), ::).`tan!`")
    refused("ad(Array(0, 2), ::).`asin!`")
    refused("ad(Array(0, 2), ::).`acos!`")
    refused("ad(Array(0, 2), ::).`atan!`")
    refused("ad(Array(0, 2), ::).`sinh!`")
    refused("ad(Array(0, 2), ::).`cosh!`")
    refused("ad(Array(0, 2), ::).`tanh!`")
    refused("ad(Array(0, 2), ::).`cbrt!`")
    refused("ad(Array(0, 2), ::).`expm1!`")
    refused("ad(Array(0, 2), ::).`log10!`")
    refused("ad(Array(0, 2), ::).`log1p!`")
    refused("ad(Array(0, 2), ::).`sigmoid!`")
    refused("ad(Array(0, 2), ::).`clamp!`(0.1, 0.2)")
    assert(typeChecks("ad(0 to 1, ::).`exp!`"))
    assert(typeChecks("ad(0 to 1, ::).`clamp!`(0.1, 0.2)"))
  }

  test("NDArray[Float]") {
    refused("af(Array(0, 2), ::).`abs!`")
    refused("af(Array(0, 2), ::).`exp!`")
    refused("af(Array(0, 2), ::).`log!`")
    refused("af(Array(0, 2), ::).`sqrt!`")
    refused("af(Array(0, 2), ::).`sin!`")
    refused("af(Array(0, 2), ::).`cos!`")
    refused("af(Array(0, 2), ::).`tan!`")
    refused("af(Array(0, 2), ::).`asin!`")
    refused("af(Array(0, 2), ::).`acos!`")
    refused("af(Array(0, 2), ::).`atan!`")
    refused("af(Array(0, 2), ::).`sinh!`")
    refused("af(Array(0, 2), ::).`cosh!`")
    refused("af(Array(0, 2), ::).`tanh!`")
    refused("af(Array(0, 2), ::).`cbrt!`")
    refused("af(Array(0, 2), ::).`expm1!`")
    refused("af(Array(0, 2), ::).`log10!`")
    refused("af(Array(0, 2), ::).`log1p!`")
    refused("af(Array(0, 2), ::).`sigmoid!`")
    refused("af(Array(0, 2), ::).`clamp!`(0.1f, 0.2f)")
    assert(typeChecks("af(0 to 1, ::).`exp!`"))
    assert(typeChecks("af(0 to 1, ::).`clamp!`(0.1f, 0.2f)"))
  }

  test("Boolean, and masks") {
    refused("mb(Array(0, 2), ::).`not!`")
    refused("ab(Array(0, 2), ::).`not!`")
    assert(typeChecks("mb(0 to 1, ::).`not!`"))
    assert(typeChecks("ab(0 to 1, ::).`not!`"))
    refused("ad(ad > 0.1).`exp!`")
  }

  test("submatrix") {
    refused("md.submatrix(Array(0, 2), ::).`exp!`")
    refused("md.submatrix(::, Array(0, 2)).`exp!`")
    refused("2.0 *= md.submatrix(Array(0, 2), ::)")
    assert(!typeChecks("md.submatrix(Array(0, 2), ::) += 1.0"))
    assert(!typeChecks("md.submatrix((Array(0, 2): RangeExtender), ::) *= 2.0"))
    val m = md.deepCopy
    m.submatrix(0 to 1, ::) += 1.0
    m.submatrix(::, 2 to 2).`sqrt!`
    val want = (i: Int, j: Int) =>
      val x = (i + 3 * j) / 10.0 + (if i < 2 then 1.0 else 0.0)
      if j == 2 then math.sqrt(x) else x
      end if
    for i <- 0 until 3; j <- 0 until 3 do assertEqualsDouble(m(i, j), want(i, j), 1e-12)
    end for
  }

  test("mapping rows and columns in place") {
    refused("md(Array(0, 2), ::).mapRowsInPlace(identity)")
    refused("md(Array(0, 2), ::).mapColsInPlace(r => r)")
    refused("md(Array(0, 2), ::).updateInPlace(0 to 0, ::, Array(1.0, 2.0, 3.0))")
    assert(typeChecks("md(0 to 1, ::).mapRowsInPlace(identity)"))
    assert(typeChecks("md(0 to 1, ::).mapColsInPlace(r => r)"))
    assert(typeChecks("md(0 to 1, ::).updateInPlace(0 to 0, ::, Array(1.0, 2.0, 3.0))"))
  }

  private val rc: RowCol = (0, 0)
  private val sd = md(Array(0, 2), ::)
  private val sa = ad(Array(0, 2), ::)
  private val s1 = ad(ad > 0.1)
  private val a3 = NDArray(Array.tabulate(8)(_.toDouble), Array(2, 2, 2))
  private val s3 = a3(Array(0), ::, ::)
  private val a4 = NDArray(Array.tabulate(16)(_.toDouble), Array(2, 2, 2, 2))
  private val s4 = a4(Array(0), ::, ::, ::)

  test("writing elements of a Matrix") {
    tied("md(Array(0, 2), ::)(0, 0) = 1.0")
    tied("sd(0, 0) = 1.0")
    tied("sd(rc) = 1.0")
    tied("sd(sd > 0.1) = 1.0")
    tied("sd((x: Double) => x > 0.1) = 1.0")
    tied("sd(0 to 1, ::) = md(0 to 1, ::)")
    tied("sd(::, 1) = md(0 to 1, 1)")
    tied("sd(1, ::) = md(1, ::)")
    tied("sd(Array(0, 1), ::) += 1.0")
    // The same on the original.
    assert(typeChecks("md(0, 0) = 1.0"))
    assert(typeChecks("md(rc) = 1.0"))
    assert(typeChecks("md(md > 0.1) = 1.0"))
    assert(typeChecks("md((x: Double) => x > 0.1) = 1.0"))
    assert(typeChecks("md(0 to 1, ::) = md(0 to 1, ::)"))
    assert(typeChecks("md(::, 1) = md(::, 1)"))
    assert(typeChecks("md(1, ::) = md(1, ::)"))
    assert(typeChecks("md(Array(0, 1), ::) += 1.0"))
  }

  test("writing elements of an NDArray") {
    tied("s1(0) = 1.0")
    tied("sa(0, 0) = 1.0")
    tied("s3(0, 0, 0) = 1.0")
    tied("s4(0, 0, 0, 0) = 1.0")
    tied("sa(Array(0, 0)) = 1.0")
    tied("sa(sa > 0.1) = 1.0")
    tied("sa(sa > 0.1) = s1")
    tied("sa(0 to 1, ::) = ad(0 to 1, ::)")
    tied("s3(::, ::, ::) = a3")
    tied("s4(::, ::, ::, ::) = a4")
    tied("sa(sa > 0.1) += 1.0")
    assert(typeChecks("ad(0, 0) = 1.0"))
    assert(typeChecks("a3(0, 0, 0) = 1.0"))
    assert(typeChecks("a4(0, 0, 0, 0) = 1.0"))
    assert(typeChecks("ad(Array(0, 0)) = 1.0"))
    assert(typeChecks("ad(ad > 0.1) = 1.0"))
    assert(typeChecks("ad(ad > 0.1) = s1"))
    assert(typeChecks("ad(0 to 1, ::) = ad(0 to 1, ::)"))
    assert(typeChecks("a3(::, ::, ::) = a3"))
    assert(typeChecks("a4(::, ::, ::, ::) = a4"))
  }

  private val mi = Matrix(Array.tabulate(9)(identity), 3, 3)
  private val out = Matrix.zeros[Double]((2, 3))
  private val sf = mf(Array(0, 2), ::)
  private val outF = Matrix.zeros[Float]((2, 3))
  private val si = mi(Array(0, 2), ::)
  private val outI = Matrix.zeros[Int]((2, 3))

  test("the output of a matrix product") {
    refused("md(0 to 1, ::).`matmulInPlace!`(md, sd)")
    refused("md(0 to 1, ::).`matmulInPlace!`(md, sd, 1.0)")
    refused("md(0 to 1, ::).`matmulInPlace!`(md, sd, 1.0, 0.0)")
    refused("mf(0 to 1, ::).`matmulInPlace!`(mf, sf, 1.0f, 0.0f)")
    refused("mi(0 to 1, ::).`matmulInPlace!`(mi, si, 1, 0)")
    // Reading a selection is fine.
    assert(typeChecks("sd.`matmulInPlace!`(md, out)"))
    assert(typeChecks("sd.`matmulInPlace!`(md, out, beta = 0.0)"))
    assert(typeChecks("sf.`matmulInPlace!`(mf, outF, 1.0f, 0.0f)"))
    assert(typeChecks("si.`matmulInPlace!`(mi, outI, 1, 0)"))
  }

  test("what the error suggests works") {
    val m = md.deepCopy
    m(Array(0, 2), ::) = m(Array(0, 2), ::).exp
    for i <- 0 until 3; j <- 0 until 3 do
      val x = (i + 3 * j) / 10.0
      assertEqualsDouble(m(i, j), if i == 1 then x else math.exp(x), 1e-12)
    end for
    val a = ad.deepCopy
    a(a > 0.45) = a(a > 0.45).sqrt
    for k <- 0 until 9 do
      val x = k / 10.0
      assertEqualsDouble(a.data(k), if x > 0.45 then math.sqrt(x) else x, 1e-12)
    end for
    val before = m.raw.toSeq
    val copy: Matrix[Double] = m(Array(0, 2), ::)
    copy.`exp!`
    assertEquals(m.raw.toSeq, before)
  }
end SelectedInPlaceMethodsSuite
