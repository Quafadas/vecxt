package vecxt

import munit.FunSuite

import all.*

import dimensionExtender.DimensionExtender.Dimension.*
import MatrixInstance.update

class MatrixExtensionSuite extends FunSuite:

  def mat1to9 = Matrix.fromRows[Double](
    Array(1.0, 2.0, 3.0),
    Array(4.0, 5.0, 6.0),
    Array(7.0, 8.0, 9.0)
  )

  def raw1to9 = mat1to9.raw

  test("pow") {
    assertVecEquals[Double]((mat1to9 ** 2.0).raw, raw1to9.map(x => x * x))

    val dontMutate = mat1to9
    assertMatrixEquals(
      dontMutate(1 to 2, 1 to 2) ** 2.0,
      Matrix.fromRows[Double](Array(25.0, 36.0), Array(64.0, 81.0))
    )
    assertEqualsDouble(dontMutate(1, 0), 4.0, 0.01)
  }

  test("from rows") {
    assert(mat1to9.isDenseColMajor)

    assert(mat1to9.rows == 3)
    assert(mat1to9.cols == 3)
    assert(mat1to9.raw.length == 9)
    assert(mat1to9.colStride == 3)
    assert(mat1to9.rowStride == 1)
  }

  test("max reduction") {
    val mat1 = Matrix[Double](Array(1.0, 4.0, 2.0, 5.0, 3.0, 6.0), (3, 2))
    val maxR = mat1.max(Rows)
    assertMatrixEquals(
      maxR,
      Matrix[Double](
        Array[Double](5.0, 4.0, 6.0),
        (3, 1)
      )
    )

    val maxC = mat1.max(Cols)
    assertMatrixEquals(maxC, Matrix[Double](Array[Double](4.0, 6.0), (1, 2)))

  }

  test("max reduction, row-major") {
    // Same logical matrix as "max reduction" above ([[1,5],[4,3],[2,6]]), but dense row-major.
    val mat1 = Matrix[Double](Array(1.0, 5.0, 4.0, 3.0, 2.0, 6.0), 3, 2, 2, 1, 0)
    assert(mat1.isDenseRowMajor)

    val maxR = mat1.max(Rows)
    assertMatrixEquals(
      maxR,
      Matrix[Double](
        Array[Double](5.0, 4.0, 6.0),
        (3, 1)
      )
    )

    val maxC = mat1.max(Cols)
    assertMatrixEquals(maxC, Matrix[Double](Array[Double](4.0, 6.0), (1, 2)))
  }

  test("Col major") {
    assert(mat1to9.isDenseColMajor)
    assert(mat1to9.hasSimpleContiguousMemoryLayout)
    assert(mat1to9.transpose.isDenseRowMajor)
    assert(mat1to9.transpose.hasSimpleContiguousMemoryLayout)
  }

  test("min reduction") {
    val mat1 = Matrix[Double](Array(1.0, 4.0, 2.0, 5.0, 3.0, 6.0), (3, 2))
    val minR = mat1.min(Rows)
    assertMatrixEquals(
      minR,
      Matrix[Double](
        Array[Double](1.0, 3.0, 2.0),
        (3, 1)
      )
    )

    val minC = mat1.min(Cols)
    assertMatrixEquals(minC, Matrix[Double](Array[Double](1.0, 3.0), (1, 2)))
  }

  test("min reduction, row-major") {
    // Same logical matrix as "min reduction" above ([[1,5],[4,3],[2,6]]), but dense row-major.
    val mat1 = Matrix[Double](Array(1.0, 5.0, 4.0, 3.0, 2.0, 6.0), 3, 2, 2, 1, 0)
    assert(mat1.isDenseRowMajor)

    val minR = mat1.min(Rows)
    assertMatrixEquals(
      minR,
      Matrix[Double](
        Array[Double](1.0, 3.0, 2.0),
        (3, 1)
      )
    )

    val minC = mat1.min(Cols)
    assertMatrixEquals(minC, Matrix[Double](Array[Double](1.0, 3.0), (1, 2)))
  }

  test("product reduction") {
    val mat1 = Matrix[Double](Array(1.0, 4.0, 2.0, 5.0, 3.0, 6.0), (3, 2))
    val prodR = mat1.product(Rows)
    assertMatrixEquals(
      prodR,
      Matrix[Double](
        Array[Double](5.0, 12.0, 12.0),
        (3, 1)
      )
    )

    val prodC = mat1.product(Cols)
    assertMatrixEquals(prodC, Matrix[Double](Array[Double](8.0, 90.0), (1, 2)))
  }

  test("product reduction, row-major") {
    // Same logical matrix as "product reduction" above ([[1,5],[4,3],[2,6]]), but dense row-major.
    val mat1 = Matrix[Double](Array(1.0, 5.0, 4.0, 3.0, 2.0, 6.0), 3, 2, 2, 1, 0)
    assert(mat1.isDenseRowMajor)

    val prodR = mat1.product(Rows)
    assertMatrixEquals(
      prodR,
      Matrix[Double](
        Array[Double](5.0, 12.0, 12.0),
        (3, 1)
      )
    )

    val prodC = mat1.product(Cols)
    assertMatrixEquals(prodC, Matrix[Double](Array[Double](8.0, 90.0), (1, 2)))
  }

  // mean(dim) divides sum(dim) by the length of the collapsed axis. Non-square matrices throughout, so dividing by
  // the kept axis instead (rows vs cols) would give a different answer.

  test("mean along dimension, column-major") {
    // [[1,5],[4,3],[2,6]]
    val mat1 = Matrix[Double](Array(1.0, 4.0, 2.0, 5.0, 3.0, 6.0), (3, 2))

    assertMatrixEquals(mat1.mean(Rows), Matrix[Double](Array(3.0, 3.5, 4.0), (3, 1)))
    assertMatrixEquals(mat1.mean(Cols), Matrix[Double](Array(7.0 / 3, 14.0 / 3), (1, 2)))
    assertMatrixEquals(mat1.mean(0), mat1.mean(Cols))
    assertMatrixEquals(mat1.mean(1), mat1.mean(Rows))
  }

  test("mean along dimension, row-major") {
    val mat1 = Matrix[Double](Array(1.0, 5.0, 4.0, 3.0, 2.0, 6.0), 3, 2, 2, 1, 0)
    assert(mat1.isDenseRowMajor)

    assertMatrixEquals(mat1.mean(Rows), Matrix[Double](Array(3.0, 3.5, 4.0), (3, 1)))
    assertMatrixEquals(mat1.mean(Cols), Matrix[Double](Array(7.0 / 3, 14.0 / 3), (1, 2)))
  }

  test("mean along dimension, strided view") {
    // [[1,2,3],[4,5,6]] sliced out of the 3x3
    val view = mat1to9(0 to 1, 0 to 2)

    assertMatrixEquals(view.mean(Rows), Matrix[Double](Array(2.0, 5.0), (2, 1)))
    assertMatrixEquals(view.mean(Cols), Matrix[Double](Array(2.5, 3.5, 4.5), (1, 3)))
  }

  test("mean along dimension of a matrix with no elements") {
    // One NaN for each empty row or column, and an empty matrix if there are no rows or columns to report on.
    for (rows, cols) <- List((0, 3), (3, 0), (0, 0)) do
      val m = Matrix[Double](Array.empty[Double], rows, cols)
      for (dim, shape) <- List(Rows -> (rows, 1), Cols -> (1, cols)) do
        val mean = m.mean(dim)
        assertEquals(mean.shape, shape, s"$rows x $cols, $dim")
        assertEquals(mean.raw.length, shape._1 * shape._2, s"$rows x $cols, $dim")
        assert(mean.raw.forall(_.isNaN), s"$rows x $cols, $dim")
      end for
    end for
  }

  test("mean along dimension agrees with overall mean") {
    val mat1 = Matrix[Double](Array(1.0, 4.0, 2.0, 5.0, 3.0, 6.0), (3, 2))
    assertEqualsDouble(mat1.mean(Rows).mean, mat1.mean, 1e-12)
    assertEqualsDouble(mat1.mean(Cols).mean, mat1.mean, 1e-12)
  }

  test("mean along invalid dimension throws") {
    intercept[InvalidDimensionException](mat1to9.mean(2))
  }

  // reduceAlongDimension (which backs sum/min/max/product along a dimension) has no dedicated test at all for
  // Float or Int, row-major or column-major — this covers the same bug as the Double row-major tests above, for
  // both remaining types it was fixed in, using the same logical matrix ([[1,5],[4,3],[2,6]]) throughout.

  test("sum/min/max/product reduction, row-major, Int") {
    val mat1 = Matrix[Int](Array(1, 5, 4, 3, 2, 6), 3, 2, 2, 1, 0)
    assert(mat1.isDenseRowMajor)

    assertMatrixEquals(mat1.sum(Rows), Matrix[Int](Array(6, 7, 8), (3, 1)))
    assertMatrixEquals(mat1.sum(Cols), Matrix[Int](Array(7, 14), (1, 2)))

    assertMatrixEquals(mat1.max(Rows), Matrix[Int](Array(5, 4, 6), (3, 1)))
    assertMatrixEquals(mat1.max(Cols), Matrix[Int](Array(4, 6), (1, 2)))

    assertMatrixEquals(mat1.min(Rows), Matrix[Int](Array(1, 3, 2), (3, 1)))
    assertMatrixEquals(mat1.min(Cols), Matrix[Int](Array(1, 3), (1, 2)))

    assertMatrixEquals(mat1.product(Rows), Matrix[Int](Array(5, 12, 12), (3, 1)))
    assertMatrixEquals(mat1.product(Cols), Matrix[Int](Array(8, 90), (1, 2)))
  }

  test("sum/min/max/product reduction, row-major, Float") {
    val mat1 = Matrix[Float](Array(1.0f, 5.0f, 4.0f, 3.0f, 2.0f, 6.0f), 3, 2, 2, 1, 0)
    assert(mat1.isDenseRowMajor)

    val sumR = mat1.sum(Rows)
    assertEqualsDouble(sumR(0, 0).toDouble, 6.0, 0.0001)
    assertEqualsDouble(sumR(1, 0).toDouble, 7.0, 0.0001)
    assertEqualsDouble(sumR(2, 0).toDouble, 8.0, 0.0001)
    val sumC = mat1.sum(Cols)
    assertEqualsDouble(sumC(0, 0).toDouble, 7.0, 0.0001)
    assertEqualsDouble(sumC(0, 1).toDouble, 14.0, 0.0001)

    val maxR = mat1.max(Rows)
    assertEqualsDouble(maxR(0, 0).toDouble, 5.0, 0.0001)
    assertEqualsDouble(maxR(1, 0).toDouble, 4.0, 0.0001)
    assertEqualsDouble(maxR(2, 0).toDouble, 6.0, 0.0001)
    val maxC = mat1.max(Cols)
    assertEqualsDouble(maxC(0, 0).toDouble, 4.0, 0.0001)
    assertEqualsDouble(maxC(0, 1).toDouble, 6.0, 0.0001)

    val minR = mat1.min(Rows)
    assertEqualsDouble(minR(0, 0).toDouble, 1.0, 0.0001)
    assertEqualsDouble(minR(1, 0).toDouble, 3.0, 0.0001)
    assertEqualsDouble(minR(2, 0).toDouble, 2.0, 0.0001)
    val minC = mat1.min(Cols)
    assertEqualsDouble(minC(0, 0).toDouble, 1.0, 0.0001)
    assertEqualsDouble(minC(0, 1).toDouble, 3.0, 0.0001)

    val prodR = mat1.product(Rows)
    assertEqualsDouble(prodR(0, 0).toDouble, 5.0, 0.0001)
    assertEqualsDouble(prodR(1, 0).toDouble, 12.0, 0.0001)
    assertEqualsDouble(prodR(2, 0).toDouble, 12.0, 0.0001)
    val prodC = mat1.product(Cols)
    assertEqualsDouble(prodC(0, 0).toDouble, 8.0, 0.0001)
    assertEqualsDouble(prodC(0, 1).toDouble, 90.0, 0.0001)
  }

  test("element-wise maximum - simple contiguous layout") {
    val mat1 = Matrix.fromRows[Double](
      Array(1.0, 5.0, 3.0),
      Array(2.0, 1.0, 6.0)
    )
    val mat2 = Matrix.fromRows[Double](
      Array(4.0, 2.0, 7.0),
      Array(1.0, 3.0, 5.0)
    )
    val result = mat1.maximum(mat2)

    val expected = Matrix.fromRows[Double](
      Array(4.0, 5.0, 7.0),
      Array(2.0, 3.0, 6.0)
    )
    assertMatrixEquals(result, expected)
  }

  test("element-wise maximum - non-contiguous layout") {
    // Create matrices with non-standard strides (dense row-major: rowStride=3, colStride=1)
    val mat1 = Matrix[Double](Array(1.0, 2.0, 3.0, 4.0, 5.0, 6.0), 2, 3, 3, 1, 0)
    val mat2 = Matrix[Double](Array(6.0, 5.0, 4.0, 3.0, 2.0, 1.0), 2, 3, 3, 1, 0)
    val result = mat1.maximum(mat2)

    // Expected result: element-wise max, built via fromRows so it's unambiguous regardless of the
    // result's own backing memory order (row- or col-major).
    val expected = Matrix.fromRows[Double](
      Array(6.0, 5.0, 4.0),
      Array(4.0, 5.0, 6.0)
    )
    assertMatrixEquals(result, expected)
  }

  test("element-wise maximum - identical matrices") {
    val mat1 = Matrix.fromRows[Double](
      Array(1.0, 2.0),
      Array(3.0, 4.0)
    )
    val result = mat1.maximum(mat1)
    assertMatrixEquals(result, mat1)
  }

  test("element-wise maximum - transposed (genuinely non-dense) view, non-square, distinct values") {
    // A transposed view is neither dense row-major nor dense col-major (rowStride/colStride are
    // swapped relative to a fresh dense layout of the same shape), so this exercises the
    // `foreach2D` branch of `maximum` rather than the `sameDenseElementWiseMemoryLayoutCheck` fast path.
    val base = Matrix.fromRows[Double](
      Array(1.0, 2.0, 3.0),
      Array(4.0, 5.0, 6.0)
    )
    val mat1 = base.transpose // 3 rows x 2 cols, non-contiguous view
    val mat2 = Matrix.fromRows[Double](
      Array(9.0, 1.0),
      Array(2.0, 8.0),
      Array(7.0, 3.0)
    )
    val result = mat1.maximum(mat2)

    val expected = Matrix.fromRows[Double](
      Array(9.0, 4.0),
      Array(2.0, 8.0),
      Array(7.0, 6.0)
    )
    assertMatrixEquals(result, expected)
  }

  test("log on submatrix (non-contiguous layout) yields correct new matrix") {
    val base = Matrix[Double](Array.tabulate[Double](9)(_.toDouble), 3, 3)
    val sub = base(::, Array(1, 2)) // cols 1&2 of col-major 3x3: values (3,4,5) and (6,7,8)
    val result = sub.log
    assertEqualsDouble(result(0, 0), Math.log(3.0), 1e-10)
    assertEqualsDouble(result(1, 0), Math.log(4.0), 1e-10)
    assertEqualsDouble(result(2, 0), Math.log(5.0), 1e-10)
    assertEqualsDouble(result(0, 1), Math.log(6.0), 1e-10)
    assertEqualsDouble(result(1, 1), Math.log(7.0), 1e-10)
    assertEqualsDouble(result(2, 1), Math.log(8.0), 1e-10)
    // original submatrix is unchanged
    assertEqualsDouble(sub(0, 0), 3.0, 1e-10)
  }

  test("log! on submatrix (non-contiguous layout) mutates underlying array in place") {
    val base = Matrix[Double](Array.tabulate[Double](9)(_.toDouble), 3, 3)
    val sub = base(::, 1 to 2)
    sub.`log!`
    assertEqualsDouble(sub(0, 0), Math.log(3.0), 1e-10)
    assertEqualsDouble(sub(1, 0), Math.log(4.0), 1e-10)
    assertEqualsDouble(sub(2, 0), Math.log(5.0), 1e-10)
    assertEqualsDouble(sub(0, 1), Math.log(6.0), 1e-10)
    assertEqualsDouble(sub(1, 1), Math.log(7.0), 1e-10)
    assertEqualsDouble(sub(2, 1), Math.log(8.0), 1e-10)
    // col 0 of base is untouched — proves in-place on the view
    assertEqualsDouble(base(0, 0), 0.0, 1e-10)
    assertEqualsDouble(base(1, 0), 1.0, 1e-10)
    assertEqualsDouble(base(2, 0), 2.0, 1e-10)
  }

  // Helpers for non-contiguous (submatrix view) tests
  // 3×3 col-major raw=[0..8]: col0=[0,1,2], col1=[3,4,5], col2=[6,7,8]
  // sub = cols 1&2 → 3×2 view: sub(r,0)=col1[r], sub(r,1)=col2[r]
  private def subMatrix: Matrix[Double] =
    val base = Matrix[Double](Array.tabulate[Double](9)(_.toDouble), 3, 3)
    base(::, Array(1, 2))
  end subMatrix

  private def subBoolMatrix: Matrix[Boolean] =
    val base = Matrix[Boolean](Array.tabulate[Boolean](9)(i => i % 2 == 0), 3, 3)
    base(::, Array(1, 2))
  end subBoolMatrix

  test("/ on submatrix yields correct result") {
    val result = subMatrix / 2.0
    assertEqualsDouble(result(0, 0), 1.5, 1e-10)
    assertEqualsDouble(result(1, 0), 2.0, 1e-10)
    assertEqualsDouble(result(2, 0), 2.5, 1e-10)
    assertEqualsDouble(result(0, 1), 3.0, 1e-10)
    assertEqualsDouble(result(1, 1), 3.5, 1e-10)
    assertEqualsDouble(result(2, 1), 4.0, 1e-10)
  }

  test("/:/ on submatrix yields correct result") {
    val divisor = subMatrix / 2.0
    val result = subMatrix./:/(divisor)
    for i <- 0 until 3 do for j <- 0 until 2 do assertEqualsDouble(result(i, j), 2.0, 1e-10)
    end for
  }

  test("exp! on submatrix mutates in place") {
    val s = subMatrix
    s.`exp!`
    assertEqualsDouble(s(0, 0), Math.exp(3.0), 1e-8)
    assertEqualsDouble(s(1, 0), Math.exp(4.0), 1e-8)
    assertEqualsDouble(s(2, 0), Math.exp(5.0), 1e-8)
    assertEqualsDouble(s(0, 1), Math.exp(6.0), 1e-8)
  }

  test("exp on submatrix yields correct result") {
    val result = subMatrix.exp
    assertEqualsDouble(result(0, 0), Math.exp(3.0), 1e-8)
    assertEqualsDouble(result(2, 1), Math.exp(8.0), 1e-8)
    assertEqualsDouble(subMatrix(0, 0), 3.0, 1e-10) // original unchanged
  }

  test("sqrt! on submatrix mutates in place") {
    val s = subMatrix
    s.`sqrt!`
    assertEqualsDouble(s(0, 0), Math.sqrt(3.0), 1e-10)
    assertEqualsDouble(s(2, 1), Math.sqrt(8.0), 1e-10)
  }

  test("sqrt! on submatrix (non-contiguous layout) does not mutate elements outside the view") {
    val base = Matrix[Double](Array.tabulate[Double](9)(_.toDouble), 3, 3)
    val sub = base(::, 1 to 2)
    sub.`sqrt!`
    assertEqualsDouble(sub(0, 0), Math.sqrt(3.0), 1e-10)
    assertEqualsDouble(sub(2, 1), Math.sqrt(8.0), 1e-10)
    // col 0 of base is untouched — proves in-place on the view only
    assertEqualsDouble(base(0, 0), 0.0, 1e-10)
    assertEqualsDouble(base(1, 0), 1.0, 1e-10)
    assertEqualsDouble(base(2, 0), 2.0, 1e-10)
  }

  test("sqrt on submatrix yields correct result") {
    val result = subMatrix.sqrt
    assertEqualsDouble(result(0, 0), Math.sqrt(3.0), 1e-10)
    assertEqualsDouble(result(2, 1), Math.sqrt(8.0), 1e-10)
    assertEqualsDouble(subMatrix(0, 0), 3.0, 1e-10) // original unchanged
  }

  test("sin on submatrix yields correct result") {
    val result = subMatrix.sin
    assertEqualsDouble(result(0, 0), Math.sin(3.0), 1e-10)
    assertEqualsDouble(result(2, 1), Math.sin(8.0), 1e-10)
    assertEqualsDouble(subMatrix(0, 0), 3.0, 1e-10) // original unchanged
  }

  test("sin! on submatrix mutates in place") {
    val s = subMatrix
    s.`sin!`
    assertEqualsDouble(s(0, 0), Math.sin(3.0), 1e-10)
    assertEqualsDouble(s(2, 1), Math.sin(8.0), 1e-10)
  }

  test("sin! on submatrix (non-contiguous layout) does not mutate elements outside the view") {
    val base = Matrix[Double](Array.tabulate[Double](9)(_.toDouble), 3, 3)
    val sub = base(::, 1 to 2)
    sub.`sin!`
    assertEqualsDouble(sub(0, 0), Math.sin(3.0), 1e-10)
    assertEqualsDouble(sub(2, 1), Math.sin(8.0), 1e-10)
    // col 0 of base is untouched — proves in-place on the view only
    assertEqualsDouble(base(0, 0), 0.0, 1e-10)
    assertEqualsDouble(base(1, 0), 1.0, 1e-10)
    assertEqualsDouble(base(2, 0), 2.0, 1e-10)
  }

  test("cos on submatrix yields correct result") {
    val result = subMatrix.cos
    assertEqualsDouble(result(0, 0), Math.cos(3.0), 1e-10)
    assertEqualsDouble(result(2, 1), Math.cos(8.0), 1e-10)
    assertEqualsDouble(subMatrix(0, 0), 3.0, 1e-10) // original unchanged
  }

  test("cos! on submatrix mutates in place") {
    val s = subMatrix
    s.`cos!`
    assertEqualsDouble(s(0, 0), Math.cos(3.0), 1e-10)
    assertEqualsDouble(s(2, 1), Math.cos(8.0), 1e-10)
  }

  test("cos! on submatrix (non-contiguous layout) does not mutate elements outside the view") {
    val base = Matrix[Double](Array.tabulate[Double](9)(_.toDouble), 3, 3)
    val sub = base(::, 1 to 2)
    sub.`cos!`
    assertEqualsDouble(sub(0, 0), Math.cos(3.0), 1e-10)
    assertEqualsDouble(sub(2, 1), Math.cos(8.0), 1e-10)
    // col 0 of base is untouched — proves in-place on the view only
    assertEqualsDouble(base(0, 0), 0.0, 1e-10)
    assertEqualsDouble(base(1, 0), 1.0, 1e-10)
    assertEqualsDouble(base(2, 0), 2.0, 1e-10)
  }

  test("*:* on submatrix with bool mask yields correct result") {
    // raw bool = [T,F,T,F,T,F,T,F,T] → col1=[F,T,F], col2=[T,F,T]
    val result = subMatrix.*:*(subBoolMatrix)
    assertEqualsDouble(result(0, 0), 0.0, 1e-10) // 3 * false
    assertEqualsDouble(result(1, 0), 4.0, 1e-10) // 4 * true
    assertEqualsDouble(result(2, 0), 0.0, 1e-10) // 5 * false
    assertEqualsDouble(result(0, 1), 6.0, 1e-10) // 6 * true
    assertEqualsDouble(result(1, 1), 0.0, 1e-10) // 7 * false
    assertEqualsDouble(result(2, 1), 8.0, 1e-10) // 8 * true
  }

  test("*= on submatrix mutates underlying array in place") {
    val base = Matrix[Double](Array.tabulate[Double](9)(_.toDouble), 3, 3)
    val s = base(::, 1 to 2)
    s *= 3.0
    assertEqualsDouble(s(0, 0), 9.0, 1e-10)
    assertEqualsDouble(s(1, 0), 12.0, 1e-10)
    assertEqualsDouble(s(2, 0), 15.0, 1e-10)
    assertEqualsDouble(base(0, 0), 0.0, 1e-10) // col0 untouched
  }

  test(">= on submatrix yields correct boolean matrix") {
    val result = subMatrix >= 5.0
    assertEquals(result(0, 0), false) // 3 >= 5
    assertEquals(result(1, 0), false) // 4 >= 5
    assertEquals(result(2, 0), true) // 5 >= 5
    assertEquals(result(0, 1), true) // 6 >= 5
    assertEquals(result(1, 1), true) // 7 >= 5
    assertEquals(result(2, 1), true) // 8 >= 5
  }

  test("> on submatrix yields correct boolean matrix") {
    val result = subMatrix > 5.0
    assertEquals(result(0, 0), false) // 3 > 5
    assertEquals(result(2, 0), false) // 5 > 5
    assertEquals(result(0, 1), true) // 6 > 5
  }

  test("<= on submatrix yields correct boolean matrix") {
    val result = subMatrix <= 5.0
    assertEquals(result(0, 0), true) // 3 <= 5
    assertEquals(result(2, 0), true) // 5 <= 5
    assertEquals(result(0, 1), false) // 6 <= 5
  }

  test("< on submatrix yields correct boolean matrix") {
    val result = subMatrix < 5.0
    assertEquals(result(0, 0), true) // 3 < 5
    assertEquals(result(2, 0), false) // 5 < 5
    assertEquals(result(0, 1), false) // 6 < 5
  }

  test("element access") {

    val orig = Matrix.fromRows[Double](
      Array(2.0, 0.0, -1.0),
      Array(0.0, 3.0, 4.0)
    )

    assertEqualsDouble(orig((0, 0)), 2, 0.0001)
    assertEqualsDouble(orig((0, 1)), 0, 0.0001)
    assertEqualsDouble(orig((0, 2)), -1, 0.0001)
    assertEqualsDouble(orig((1, 0)), 0, 0.0001)
    assertEqualsDouble(orig((1, 1)), 3, 0.0001)
    assertEqualsDouble(orig((1, 2)), 4, 0.0001)

  }

  test("diagonal") {
    val orig = Matrix.fromRows[Double](
      Array(2.0, 0.0, -1.0),
      Array(1.0, 3.0, 4.0),
      Array(0.0, 9.0, 5.0)
    )

    val diag = orig.diag
    assertVecEquals(diag, Array[Double](2.0, 3.0, 5.0))

    val diag2 = orig.diag(1: Col, Vertical.Top, Horizontal.Right)
    assertVecEquals(diag2, Array[Double](0.0, 4.0))

    val diag3 = orig.diag(1: Col, Vertical.Top, Horizontal.Left)

    assertVecEquals(diag3, Array[Double](0.0, 1.0))

    val diag4 = orig.diag(1: Col, Vertical.Bottom, Horizontal.Left)
    assertVecEquals(diag4, Array[Double](9.0, 1.0))

    val diag5 = orig.diag(1: Row, Horizontal.Left, Vertical.Top)
    assertVecEquals(diag5, Array[Double](1.0, 0.0))

    val diag6 = orig.diag(orig.cols - 1, Vertical.Top, Horizontal.Left)
    assertVecEquals(diag6, Array[Double](-1.0, 3.0, 0.0))

    val diag7 = orig.diag(orig.cols - 1, Vertical.Bottom, Horizontal.Left)
    assertVecEquals(diag7, Array[Double](5.0, 3.0, 2.0))

    val diag8 = orig.diag(1: Row, Horizontal.Right, Vertical.Top)
    assertVecEquals(diag8, Array[Double](4.0, 0.0))
  }

  test("diagonal irregular") {
    val orig = Matrix.fromRows[Double](
      Array(2.0, 0.0),
      Array(1.0, 3.0),
      Array(0.0, 9.0)
    )

    val diag = orig.diag
    assertVecEquals(diag, Array[Double](2.0, 3.0))

    val diag5 = orig.diag(1: Row, Horizontal.Left, Vertical.Top)
    assertVecEquals(diag5, Array[Double](1.0, 0.0))
  }

  test("operator precedance") {
    val mat1 = Matrix.eye[Double](2)
    val mat2 = Matrix[Double](mat1.raw * 2, (mat1.rows, mat1.cols))

    val mat3 = mat1 +:+ mat1 @@ mat2
    assertEqualsDouble(mat3((0, 0)), 3.0, 0.00001)

  }

  test("dgemv precedance col major") {
    val mat1 = Matrix.fromRows(
      Array(1.0, 2.0, 3.0),
      Array(4.0, 5.0, 6.0)
    )

    val arr1 = Array[Double](1.0, 2.0, 3.0)

    val arr2 = Array[Double](1.0, 2.0)

    assertVecEquals(mat1 * arr1, Array[Double](14.0, 32.0))
    assertVecEquals(mat1.transpose * arr2, Array[Double](9.0, 12.0, 15.0))
  }

  // ─── matrix-vector product across layouts ────────────────────────────────────────────────────────────────────
  // Picks TRANS/lda from the strides, the
  // same way matmulInPlace! does for dgemm, and falls back to an elementwise loop for layouts no single leading
  // dimension can describe. Every fixture below is the same logical 2x3 [[1,2,3],[4,5,6]], so all must agree.

  private def mv2x3ColMajor = Matrix[Double](Array(1.0, 4.0, 2.0, 5.0, 3.0, 6.0), 2, 3, 1, 2, 0)
  private def mv2x3RowMajor = Matrix[Double](Array(1.0, 2.0, 3.0, 4.0, 5.0, 6.0), 2, 3, 3, 1, 0)
  // rowStride 1, colStride 3 over a length-9 array: column j is raw(3j), raw(3j+1); raw(3j+2) is padding.
  private def mv2x3PaddedCol =
    Matrix[Double](Array(1.0, 4.0, 99.0, 2.0, 5.0, 99.0, 3.0, 6.0, 99.0), 2, 3, 1, 3, 0)
  // colStride 1, rowStride 4 over a length-8 array: row i is raw(4i)..raw(4i+2); raw(4i+3) is padding.
  private def mv2x3PaddedRow =
    Matrix[Double](Array(1.0, 2.0, 3.0, 99.0, 4.0, 5.0, 6.0, 99.0), 2, 3, 4, 1, 0)
  // A 2x3 window at offset 5 of a 4x4 column-major parent; the 99.0s around it are the parent's own elements.
  private def mv2x3Offset =
    Matrix[Double](
      Array(99.0, 99.0, 99.0, 99.0, 99.0, 1.0, 4.0, 99.0, 99.0, 2.0, 5.0, 99.0, 99.0, 3.0, 6.0, 99.0),
      4,
      4
    ).submatrix(1 to 2, 1 to 3)

  private def mvFixtures =
    List(mv2x3ColMajor, mv2x3RowMajor, mv2x3PaddedCol, mv2x3PaddedRow, mv2x3Offset)

  test("the matrix-vector fixtures are all logically [[1,2,3],[4,5,6]]") {
    for m <- mvFixtures do
      assertEquals(m.shape, (2, 3), s"shape, layout ${m.layoutString}")
      for
        row <- 0 until 2
        col <- 0 until 3
      do assertEqualsDouble(m(row, col), (row * 3 + col + 1).toDouble, 1e-9, s"at ($row, $col) ${m.layoutString}")
      end for
    end for
  }

  test("matrix * vector agrees across every layout") {
    val x = Array[Double](1.0, 2.0, 3.0)
    // [[1,2,3],[4,5,6]] * [1,2,3] = [1+4+9, 4+10+18]
    for m <- mvFixtures do assertVecEquals(m * x, Array[Double](14.0, 32.0))
    end for
  }

  test("matrix * vector honours alpha across every layout") {
    val x = Array[Double](1.0, 1.0, 1.0)
    for m <- mvFixtures do assertVecEquals(m.*(x, 2.0), Array[Double](12.0, 30.0))
    end for
  }

  // `*` is the allocating wrapper over `*=`; `beta` is only meaningful on the latter, where the destination comes
  // from the caller. These check that the accumulation actually happens, on every layout, and that it agrees with
  // what `*` computes when there is nothing to accumulate onto.

  test("matrix *= vector accumulates per beta across every layout") {
    val x = Array[Double](1.0, 2.0, 3.0) // m @@ x is [14, 32]
    for m <- mvFixtures do
      val y = Array[Double](100.0, 200.0)
      m.*=(x, y, 1.0, 1.0)
      assertVecEquals(y, Array[Double](114.0, 232.0))

      val y2 = Array[Double](10.0, 20.0)
      m.*=(x, y2, 2.0, 3.0) // 2*[14,32] + 3*[10,20]
      assertVecEquals(y2, Array[Double](58.0, 124.0))
    end for
  }

  test("matrix *= vector with beta = 0 overwrites, and matches *") {
    val x = Array[Double](1.0, 2.0, 3.0)
    for m <- mvFixtures do
      val y = Array[Double](100.0, 200.0)
      m.*=(x, y, 1.0, 0.0)
      assertVecEquals(y, Array[Double](14.0, 32.0))
      assertVecEquals(y, m * x)
    end for
  }

  test("matrix *= vector with beta = 0 does not read the destination") {
    // BLAS specifies beta == 0 writes y without reading it, so NaN in the destination must not propagate. The
    // elementwise fallback branches on beta explicitly to match; without that, `alpha * acc + 0.0 * NaN` is NaN and
    // the two paths would disagree on the same input.
    val x = Array[Double](1.0, 2.0, 3.0)
    for m <- mvFixtures do
      val y = Array[Double](Double.NaN, Double.NaN)
      m.*=(x, y, 1.0, 0.0)
      assertVecEquals(y, Array[Double](14.0, 32.0))
    end for

    // Including on the broadcast fixture, which is the one that always takes the fallback.
    val broadcast = Matrix[Double](Array(2.0, 3.0), 2, 3, 1, 0, 0)
    val y = Array[Double](Double.NaN, Double.NaN)
    broadcast.*=(x, y, 1.0, 0.0)
    assertVecEquals(y, Array[Double](12.0, 18.0))
  }

  test("matrix *= vector rejects a mismatched destination length") {
    intercept[IllegalArgumentException](
      mv2x3RowMajor.*=(Array[Double](1.0, 2.0, 3.0), Array[Double](0.0, 0.0, 0.0))
    )
  }

  test("matrix * vector handles a broadcast column, which no leading dimension can express") {
    // colStride 0: every logical column reads the same two elements, so the layout is not a dgemv block at all.
    val m = Matrix[Double](Array(2.0, 3.0), 2, 3, 1, 0, 0)
    assert(!(m.colStride >= m.rows), "fixture must fail the lda guard and take the elementwise path")
    // Each row is that row's value repeated three times: [2,2,2] and [3,3,3].
    assertVecEquals(m * Array[Double](1.0, 2.0, 3.0), Array[Double](12.0, 18.0))
  }

  test("matrix * vector rejects a mismatched vector length") {
    intercept[IllegalArgumentException](mv2x3RowMajor * Array[Double](1.0, 2.0))
  }

  test("zeros") {
    val tensor = Matrix.zeros[Double](2, 2)
    assertVecEquals[Double](tensor.raw, Array[Double](0.0, 0.0, 0.0, 0.0))
  }

  test("eye") {
    val tensor = Matrix.eye[Double](2)
    assertVecEquals[Double](tensor.raw, Array[Double](1.0, 0.0, 0.0, 1.0))
  }

  test("ones") {
    val tensor = Matrix.ones[Double]((2, 2))
    assertVecEquals[Double](tensor.raw, Array[Double](1.0, 1.0, 1.0, 1.0))
  }

  test("multiply, divide, add, subtract elementwise") {
    val mat = Matrix.eye[Double](2)

    val t2 = mat + 1
    assertEqualsDouble(t2.sum, 6.0, 0.0001)

    val t3 = t2 * 2
    assertEqualsDouble(t3.sum, 12.0, 0.0001)

    val t4 = t3 - 5
    assertEqualsDouble(t4.sum, -8.0, 0.0001)

    val t5 = t4 / 8
    assertEqualsDouble(t5.sum, -1.0, 0.0001)

    assertVecEquals[Double](t5.raw, Array[Double](-0.125, -0.375, -0.375, -0.125))

  }

  test("MAtrix addition and subtration") {
    val mat1 = Matrix.eye[Double](2)
    val mat2 = Matrix.eye[Double](2)
    val result = mat1 +:+ mat2
    assertVecEquals[Double](result.raw, Array[Double](2.0, 0.0, 0.0, 2.0))

    val result2 = mat1 -:- mat2
    assertVecEquals[Double](result2.raw, Array[Double](0.0, 0.0, 0.0, 0.0))
  }

  test("Matrix creation from nested Array") {
    val nestedArr = Array(
      Array[Double](1.0, 2.0, 3.5), // col 1
      Array[Double](3.0, 4.0, 5.0), // col 2
      Array[Double](6.0, 7.0, 8.0) // col 2
    )
    val matrix = Matrix.fromColumns[Double](nestedArr.toArray*)
    assertVecEquals[Double](matrix.raw, Array[Double](1.0, 2.0, 3.5, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0))

    val nestedArr3 = Array(
      Array[Double](1.0, 2.0, 3.5), // col 1
      Array[Double](3.0, 4.0, 5.0) // col 2
    )
    val matrix3 = Matrix.fromColumns[Double](nestedArr3.toArray*)
    assertVecEquals[Double](matrix3.raw, Array[Double](1.0, 2.0, 3.5, 3.0, 4.0, 5.0))

    val nestedArr2 = Array(
      Array[Double](1.0, 3.0), // row 1
      Array[Double](2.0, 4.0), // row 2
      Array[Double](3.5, 5.0) // row 3
    )
    val matrix2 = Matrix.fromRows[Double](nestedArr2.toArray*)
    assertVecEquals[Double](matrix2.raw, Array[Double](1.0, 2.0, 3.5, 3.0, 4.0, 5.0))

  }

  test("Matrix multiplication") {
    val mat1 = Matrix.fromRows[Double](
      Array(0.0, 0.0),
      Array(1.0, 0.0)
    )
    val mat2 = Matrix.fromRows[Double](
      Array(0.0, 1.0),
      Array(0.0, 0.0)
    )
    val mult = Matrix[Double](Array(0.0, 0.0, 0.0, 1.0), 2, 2)

    val result = mat1.matmul(mat2)
    assertMatrixEquals(result, mult)

  }

  test("Matrix multiplication2") {
    val mat1 = Matrix[Double](Array(1.0, 4.0, 2.0, 5.0, 3.0, 6.0), (2, 3))
    val mat2 = Matrix[Double](Array(7.0, 9.0, 11.0, 8.0, 10, 12.0), (3, 2))
    val result = mat1.matmul(mat2)
    assertEquals(result.rows, 2)
    assertEquals(result.cols, 2)
    assertVecEquals[Double](result.raw, Array(58.0, 139.0, 64.0, 154.0))
  }

  test("Matrix transpose") {
    val orig = Matrix.fromRows(
      Array(2.0, 0.0, -1.0),
      Array(0.0, 3.0, 4.0)
    )
    val transpose = Matrix.fromRows(
      Array(2.0, 0.0),
      Array(0.0, 3.0),
      Array(-1.0, 4.0)
    )

    assertMatrixEquals(orig.transpose, transpose)

  }

  test("Tensor raw array retrieval") {
    val mat = Matrix[Double](Array[Double](1.0, 2.0, 3.0, 4.0), (2, 2))
    assertVecEquals[Double](mat.raw, Array(1.0, 2.0, 3.0, 4.0))

  }

  test("Tensor elementAt retrieval for 2D tensor") {
    val tensor = Matrix.fromRows(
      Array[Double](1.0, 2.0),
      Array[Double](3.0, 4.0)
    )
    assertEquals(tensor((0, 0)), 1.0)
    assertEquals(tensor((0, 1)), 2.0)
    assertEquals(tensor((1, 0)), 3.0)
    assertEquals(tensor((1, 1)), 4.0)
  }

  test("list indexes") {
    val indexes: Array[RowCol] = Array((0, 1), (1, 0), (1, 1))
    val newMat = mat1to9(indexes)

    assertEquals(newMat.raw.length, 9)

    assertVecEquals[Double](newMat.raw, Array[Double](0.0, 4.0, 0.0, 2.0, 5.0, 0.0, 0.0, 0.0, 0.0))

  }

  // test("Tensor elementAt retrieval for 3D tensor") {
  //   val tensor = Matrix(Array[Double](1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0), (2, 2, 2))
  //   assertEquals(tensor.elementAt((0, 0, 0)), 1.0)
  //   assertEquals(tensor.elementAt((0, 0, 1)), 2.0)
  //   assertEquals(tensor.elementAt((0, 1, 0)), 3.0)
  //   assertEquals(tensor.elementAt((0, 1, 1)), 4.0)
  //   assertEquals(tensor.elementAt((1, 0, 0)), 5.0)
  //   assertEquals(tensor.elementAt((1, 0, 1)), 6.0)
  //   assertEquals(tensor.elementAt((1, 1, 0)), 7.0)
  //   assertEquals(tensor.elementAt((1, 1, 1)), 8.0)
  // }

  // test("Tensor creation") {
  //   val array = Array[Double](1.0, 2.0, 3.0, 4.0)
  //   val tensor = Tensor(array, (2, 2))
  //   assertEquals(tensor.raw, array)
  // }

  // test("Vector creation") {
  //   val array = Array[Double](1.0, 2.0, 3.0)
  //   val vector = Vector(array)
  //   assertEquals(vector.raw, array)
  // }

  test("Matrix creation") {
    val array = Array[Double](1.0, 2.0, 3.0, 4.0)
    val matrix = Matrix[Double](array, (2, 2))
    assertEquals(matrix.raw, array)
  }

  test("Matrix rows and cols") {
    val array = Array[Double](1.0, 2.0, 3.0, 4.0)
    val matrix = Matrix[Double](array, (2, 2))
    assertEquals(matrix.rows, 2)
    assertEquals(matrix.cols, 2)
  }

  test("Matrix row extraction") {
    val array = Array[Double](1.0, 2.0, 3.0, 4.0)
    val matrix = Matrix[Double](array, (2, 2))
    val row = matrix.row(0)
    assertVecEquals(row, Array[Double](1.0, 3.0))

    val row2 = matrix.row(1)
    assertVecEquals(row2, Array[Double](2.0, 4.0))
  }

  test("update") {
    val mat = Matrix[Double](Array(1.0, 2.0, 3.0, 4.0), (2, 2))
    mat((0, 0)) = 5.0
    assertEquals(mat.raw(0), 5.0)

    mat((1, 1)) = 6.0
    assertEquals(mat.raw(3), 6.0)

    mat((1, 0)) = 7.0
    assertEquals(mat.raw(1), 7.0)
  }

  test("trace") {
    val mat = Matrix[Double](Array(1.0, 2.0, 3.0, 4.0), (2, 2))
    assertEquals(mat.trace, 5.0)
  }

  test("Matrix column extraction") {
    val array = Array[Double](1.0, 2.0, 3.0, 4.0)
    val matrix = Matrix[Double](array, (2, 2))
    val col1 = matrix.col(0)
    assertVecEquals(col1, Array[Double](1.0, 2.0))

    val col = matrix.col(1)
    assertVecEquals(col, Array[Double](3.0, 4.0))

  }

  test("That we have to provide ints for dimensions") {
    // We should allow non-integer values in the dimensions of the Tuple.
    val code = "Matrix((1, 1.0), Array.ofSize[Double](6))"
    val code2 = """Matrix((1, "s"), Array.ofSize[Double](6))"""
    compileErrors(code)
    compileErrors(code2)
  }

  test("matrix scale") {
    val array = Array[Double](1.0, 2.0, 3.0, 4.0)
    val matrix = Matrix[Double](array, (2, 2))
    matrix *= 2
    assertVecEquals[Double](matrix.raw, Array[Double](2.0, 4.0, 6.0, 8.0))
  }

  test("matrix ops") {
    val mat1 = Matrix.eye[Double](3) // multiplication in place
    mat1 *= 2
    val mat2 = Matrix.eye[Double](3) +:+ Matrix.eye[Double](3) // addition
    assertVecEquals[Double](mat1.raw, mat2.raw)
  }

  test("matrix * elementwise") {
    val mat1 = Matrix.eye[Double](3) // multiplication in place
    mat1 *= 2
    val mat2 = Matrix.eye[Double](3) +:+ Matrix.eye[Double](3) // addition
    assertVecEquals[Double](mat1.raw, mat2.raw)

    val product = mat1.hadamard(mat2)

    assertVecEquals[Double](product.raw, (Matrix.eye[Double](3) * 4.0).raw)

  }

  test("dimensions whose product overflows an Int fail to build") {
    val empty = Array.empty[Double]
    val one = Array(1.0)
    // In Int arithmetic the products wrap to 0 and to 1, the lengths of these arrays.
    intercept[InvalidMatrix](Matrix(empty, 65536, 65536))
    intercept[InvalidMatrix](Matrix(empty, (65536, 65536)))
    intercept[InvalidMatrix](Matrix((65536, 65536), empty))
    intercept[InvalidMatrix](Matrix(one, 641, 6700417))
    intercept[InvalidMatrix](Matrix(Array.empty[Int], 65536, 65536))
    intercept[InvalidMatrix](dimMatDInstantiateCheck(empty, (65536, 65536)))
    intercept[InvalidMatrix](dimMatDInstantiateCheck(one, (641, 6700417)))
    intercept[InvalidMatrix](Matrix.zeros[Double]((65536, 65536)))
  }

  test("an empty matrix may have one large dimension") {
    assertEquals(Matrix(Array.empty[Double], 0, Int.MaxValue).numel, 0)
    assertEquals(Matrix(Array.empty[Double], Int.MaxValue, 0).numel, 0)
  }

  test("the dimension exceptions report shapes as (rows, cols)") {
    val a = Matrix.zeros[Double]((2, 3))
    val b = Matrix.zeros[Double]((4, 5))

    def check(ex: MatrixDimensionMismatch) =
      assertEquals((ex.aRows, ex.aCols, ex.bRows, ex.bCols), (2, 3, 4, 5))
      assertEquals(ex.getMessage, "Matrix dimensions do not match. Matrix A : (2, 3), Matrix B : (4, 5)")
    end check

    check(intercept[MatrixDimensionMismatch](a @@ b))
    check(intercept[MatrixDimensionMismatch](a +:+ b))
    check(intercept[MatrixDimensionMismatch](a.horzcat(b)))
    check(intercept[MatrixDimensionMismatch](a.vertcat(b)))

    val ex = intercept[InvalidMatrix](Matrix(Array(1.0, 2.0, 3.0, 4.0), 2, 3))
    assertEquals((ex.rows, ex.cols, ex.data), (2, 3, 4))
    assertEquals(
      ex.getMessage,
      "Matrix dimensions do not match. Matrix A : (2, 3), is provided with data of length 4"
    )
  }

  test("invalid matrix fails to build") {
    val array = Array[Double](1.0, 2.0, 3.0, 4.0)
    intercept[InvalidMatrix](
      Matrix[Double](array, (2, 3))
    )

    intercept[InvalidMatrix](
      Matrix[Double]((2, 3), array)
    )

    intercept[MatrixDimensionMismatch](
      Matrix.eye[Double](1) +:+ Matrix.eye[Double](2)
    )

    intercept[java.lang.AssertionError](
      Matrix.fromColumns(
        Array[Double](3.0, 2.0, 3.0),
        Array[Double](2.0, 1.0)
      )
    )

    intercept[InvalidMatrix](
      Matrix[Double](Array.ofDim[Double](6), (-2, -3))
    )

    intercept[InvalidMatrix](
      Matrix[Double](Array.ofDim[Double](6), -2, -3)
    )

    intercept[java.lang.AssertionError](
      Matrix.fromRows(
        Array[Double](3.0, 2.0, 3.0),
        Array[Double](2.0, 1.0)
      )
    )
  }

  test("nonEmptyMatCheck throws on empty matrix") {
    // 0x0 matrix should be considered empty
    intercept[MatrixEmptyException] {
      val empty = Matrix[Double](Array.empty[Double], (0, 0))
      nonEmptyMatCheck(empty)
    }

    // 0xN matrix should be considered empty
    intercept[MatrixEmptyException] {
      val emptyRows = Matrix[Double](Array.empty[Double], (0, 3))
      nonEmptyMatCheck(emptyRows)
    }

    // Nx0 matrix should be considered empty
    intercept[MatrixEmptyException] {
      val emptyCols = Matrix[Double](Array.empty[Double], (3, 0))
      nonEmptyMatCheck(emptyCols)
    }
  }

  test("nonEmptyMatCheck passes on non-empty matrix") {
    val mat = Matrix.eye[Double](2)
    // Should not throw
    nonEmptyMatCheck(mat)
  }

  test("squareMatCheck throws on non-square matrix") {
    val mat = Matrix.fromRows[Double](
      Array[Double](1.0, 2.0, 3.0),
      Array[Double](4.0, 5.0, 6.0)
    )

    intercept[MatrixNotSquareException] {
      squareMatCheck(mat)
    }
  }

  test("squareMatCheck passes on square matrix") {
    val mat = Matrix.eye[Double](3)
    // Should not throw
    squareMatCheck(mat)
  }

  test("update") {
    val mat = Matrix.fromRows[Double](
      Array[Double](1.0, 2.0, 3.0),
      Array[Double](4.0, 5.0, 6.0)
    )
    mat.update(1, 0, 10.0)

    assertEquals(mat(1, 0), 10.0)
    val m2 = mat.transpose
    m2(0, 1) = (20.0)
    assertEquals(m2(0, 1), 20.0)

    val mat2 = mat1to9
    mat2.update(1, 0, 10.0)
    assertEquals(mat2(1, 0), 10.0)
    val m3 = mat2.transpose
    m3(0, 1) = (20.0)
    assertEquals(m3(0, 1), 20.0)
  }

  test("deep copy") {
    val mat = Matrix.fromRows[Double](
      Array[Double](1.0, 2.0, 3.0),
      Array[Double](4.0, 5.0, 6.0)
    )
    assert(mat.isDenseColMajor)
    assertEquals(mat.rows, 2)
    assertEquals(mat.cols, 3)
    assertEquals(mat.rowStride, 1)
    assertEquals(mat.colStride, 2)
    val copy = mat.deepCopy
    assertEquals(copy.rowStride, 1)
    assertEquals(copy.colStride, 2)
    assertEquals(copy.rows, 2)
    assertEquals(copy.cols, 3)
    assertEquals(copy.offset, 0)
    assertMatrixEquals(mat, copy)
    assert(mat.raw ne copy.raw)
  }

  test("row syntax returns a hard copied array") {
    val mat = mat1to9
    assertVecEquals(mat.row(0), Array[Double](1.0, 2.0, 3.0))
    assertVecEquals(mat.row(1), Array[Double](4.0, 5.0, 6.0))
    assertVecEquals(mat.row(2), Array[Double](7.0, 8.0, 9.0))
  }

  test("slice syntax (zero copy matrix)") {
    val mat = mat1to9
    val a = mat(::, ::)
    assertVecEquals[Double](a.raw, mat.raw)

    val b = mat(Array[Int](1), ::)
    assertMatrixEquals(Matrix(Array[Double](4.0, 5.0, 6.0), 1, 3), b)

    val b1 = mat(Array[Int](1), ::) // this should be the same.
    assertMatrixEquals(Matrix(Array[Double](4.0, 5.0, 6.0), 1, 3), b1)

    // A slice of a slice...
    val b2 = b1(::, Array(2)) // this should be the same.
    assertMatrixEquals(Matrix(Array[Double](6.0), 1, 1), b2)

    val c = mat(::, Array[Int](1))
    assertMatrixEquals(Matrix(Array[Double](2.0, 5.0, 8.0), 3, 1), c)

    val d = mat(Array[Int](1), Array[Int](1))
    assertMatrixEquals(Matrix(Array[Double](5.0), 1, 1), d)

    val e = mat(0 to 1, 0 to 1)
    assertMatrixEquals(Matrix(Array[Double](1.0, 4.0, 2.0, 5.0), 2, 2), e)

    val f = mat(Array.from[Int](Array(0, 2)), 0 to 1)
    assertMatrixEquals(Matrix(Array[Double](1.0, 7.0, 2.0, 8.0), 2, 2), f)

    // Int shorthand syntax: mat(::, 0) should equal mat(::, Array(0))
    val g = mat(::, 1)
    assertMatrixEquals(Matrix(Array[Double](2.0, 5.0, 8.0), 3, 1), g)

    val h = mat(1, ::)
    assertMatrixEquals(Matrix(Array[Double](4.0, 5.0, 6.0), 1, 3), h)

    val i2 = mat(1, 0 to 1)
    assertMatrixEquals(Matrix(Array[Double](4.0, 5.0), 1, 2), i2)

    val j = mat(0 to 1, 1)
    assertMatrixEquals(Matrix(Array[Double](2.0, 5.0), 2, 1), j)

  }

  test("hadamard product") {
    val mat1 = Matrix.eye[Double](3)
    val mat2 = Matrix.eye[Double](3) * 2
    val result = mat1.hadamard(mat2)
    assertVecEquals[Double](result.raw, Array[Double](2.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0))
  }

  test("hadamard product with non-simple layout") {
    // Create base matrices
    val base1 = Matrix[Double](Array.tabulate[Double](9)(i => (i + 1).toDouble), 3, 3)
    val base2 = Matrix[Double](Array.tabulate[Double](9)(i => (i + 10).toDouble), 3, 3)

    // Create views with non-simple layouts
    val view1 = base1(::, Array(1, 2)) // columns 1 and 2
    val view2 = base2(::, Array(1, 2)) // columns 1 and 2

    // Compute hadamard product
    val result = view1.hadamard(view2)

    // Expected values (column-major):
    // view1 columns 1,2 of base1 = [[4,7], [5,8], [6,9]]
    // view2 columns 1,2 of base2 = [[13,16], [14,17], [15,18]]
    // hadamard should give element-wise multiplication
    assert(result.rows == 3)
    assert(result.cols == 2)
    assertEqualsDouble(result(0, 0), 4.0 * 13.0, 0.0001) // 52
    assertEqualsDouble(result(1, 0), 5.0 * 14.0, 0.0001) // 70
    assertEqualsDouble(result(2, 0), 6.0 * 15.0, 0.0001) // 90
    assertEqualsDouble(result(0, 1), 7.0 * 16.0, 0.0001) // 112
    assertEqualsDouble(result(1, 1), 8.0 * 17.0, 0.0001) // 136
    assertEqualsDouble(result(2, 1), 9.0 * 18.0, 0.0001) // 162
  }

  test("hadamard product with mixed layouts") {
    // One matrix with simple layout, one with non-simple
    val simple = Matrix[Double](Array(1.0, 2.0, 3.0, 4.0, 5.0, 6.0), 3, 2)
    val base = Matrix[Double](Array.tabulate[Double](9)(i => (i + 10).toDouble), 3, 3)
    val view = base(::, Array(0, 2)) // columns 0 and 2

    val result = simple.hadamard(view)

    assert(result.rows == 3)
    assert(result.cols == 2)
    assertEqualsDouble(result(0, 0), 1.0 * 10.0, 0.0001)
    assertEqualsDouble(result(1, 0), 2.0 * 11.0, 0.0001)
    assertEqualsDouble(result(2, 0), 3.0 * 12.0, 0.0001)
    assertEqualsDouble(result(0, 1), 4.0 * 16.0, 0.0001)
    assertEqualsDouble(result(1, 1), 5.0 * 17.0, 0.0001)
    assertEqualsDouble(result(2, 1), 6.0 * 18.0, 0.0001)
  }

  test("hadamard product with transposed matrix") {
    val mat1 = Matrix[Double](Array(1.0, 2.0, 3.0, 4.0, 5.0, 6.0), 2, 3)
    val mat2 = Matrix[Double](Array(10.0, 20.0, 30.0, 40.0, 50.0, 60.0), 3, 2)

    // Transpose mat2 to have the same shape as mat1
    val mat2T = mat2.transpose

    assert(mat1.rows == mat2T.rows)
    assert(mat1.cols == mat2T.cols)

    val result = mat1.hadamard(mat2T)

    assert(result.rows == 2)
    assert(result.cols == 3)
    // mat1 (col-major 2x3): [[1,3,5], [2,4,6]]
    // mat2 (col-major 3x2): [[10,40], [20,50], [30,60]]
    // mat2T (row-major 2x3): [[10,20,30], [40,50,60]]
    assertEqualsDouble(result(0, 0), 1.0 * 10.0, 0.0001) // 10
    assertEqualsDouble(result(1, 0), 2.0 * 40.0, 0.0001) // 80
    assertEqualsDouble(result(0, 1), 3.0 * 20.0, 0.0001) // 60
    assertEqualsDouble(result(1, 1), 4.0 * 50.0, 0.0001) // 200
    assertEqualsDouble(result(0, 2), 5.0 * 30.0, 0.0001) // 150
    assertEqualsDouble(result(1, 2), 6.0 * 60.0, 0.0001) // 360
  }

  test("symmetricMatCheck passes on symmetric matrix") {
    val mat = Matrix.fromRows[Double](
      Array[Double](1.0, 2.0, 3.0),
      Array[Double](2.0, 4.0, 5.0),
      Array[Double](3.0, 5.0, 6.0)
    )

    // Should not throw for exactly symmetric matrix
    symmetricMatCheck(mat)

    // With a small tolerance, still should not throw
    symmetricMatCheck(mat, tol = 1e-2)
  }

  test("symmetricMatCheck throws on non-symmetric matrix with correct indices and values") {
    // Start with a symmetric matrix
    val base = Matrix.fromRows[Double](
      Array[Double](1.0, 2.0, 3.0),
      Array[Double](2.0, 4.0, 5.0),
      Array[Double](3.0, 5.0, 6.0)
    )

    // Introduce asymmetry at (1,0) vs (0,1)
    val mat = base.deepCopy
    mat(1, 0) = 10.0 // now mat(1,0) != mat(0,1)

    val ex = intercept[MatrixNotSymmetricException] {
      symmetricMatCheck(mat, tol = 1e-12)
    }

    assertEquals(ex.rows, mat.rows)
    assertEquals(ex.cols, mat.cols)
    assertEquals(ex.i, 1)
    assertEquals(ex.j, 0)
    assertEqualsDouble(ex.valueIJ, mat(1, 0), 0.0, "valueIJ should match mat(1,0)")
    assertEqualsDouble(ex.valueJI, mat(0, 1), 0.0, "valueJI should match mat(0,1)")
  }

  // Scaling by a power of two is exact, so the verdict must be the same at every scale.
  for scale <- Seq(math.pow(2, -60), math.pow(2, -20), 1.0, math.pow(2, 20), math.pow(2, 60)) do
    def scaled(a: Double, b: Double, c: Double, d: Double) =
      Matrix.fromRows[Double](Array(a * scale, b * scale), Array(c * scale, d * scale))
    def scaledF(a: Double, b: Double, c: Double, d: Double) =
      Matrix.fromRows[Float](
        Array((a * scale).toFloat, (b * scale).toFloat),
        Array((c * scale).toFloat, (d * scale).toFloat)
      )

    test(s"symmetricMatCheck allows rounding at scale $scale") {
      symmetricMatCheck(scaled(1.0, 0.5, 0.5 + 1e-9, 1.0))
      symmetricMatCheck(scaledF(1.0, 0.5, 0.5 + 1e-6, 1.0))
      // noise around zero, as in the covariance of uncorrelated variables
      symmetricMatCheck(scaled(1.0, 1e-17, -1e-17, 1.0))
      symmetricMatCheck(scaledF(1.0, 1e-8, -1e-8, 1.0))
    }

    test(s"symmetricMatCheck reports a real asymmetry at scale $scale") {
      intercept[MatrixNotSymmetricException](symmetricMatCheck(scaled(1.0, 0.1, -0.1, 1.0)))
      intercept[MatrixNotSymmetricException](symmetricMatCheck(scaled(1.0, 0.5, 0.5 + 1e-6, 1.0)))
      intercept[MatrixNotSymmetricException](symmetricMatCheck(scaledF(1.0, 0.1, -0.1, 1.0)))
      intercept[MatrixNotSymmetricException](symmetricMatCheck(scaledF(1.0, 0.5, 0.5 + 1e-4, 1.0)))
    }
  end for

  test("symmetricMatCheck does not depend on the units of each variable") {
    // variances of 1e12 and 1e-12: the covariance is on the scale of 1
    symmetricMatCheck(Matrix.fromRows[Double](Array(1e12, 0.5), Array(0.5 + 1e-9, 1e-12)))
    intercept[MatrixNotSymmetricException](
      symmetricMatCheck(Matrix.fromRows[Double](Array(1e12, 0.5), Array(0.4, 1e-12)))
    )
  }

  test("symmetricMatCheck reports an off-diagonal NaN, or infinity on one side") {
    val nan = Double.NaN
    val inf = Double.PositiveInfinity
    for (b, c) <- Seq((nan, nan), (nan, 1.0), (1.0, nan), (inf, 1.0), (1.0, inf), (inf, -inf)) do
      intercept[MatrixNotSymmetricException](symmetricMatCheck(Matrix.fromRows[Double](Array(1.0, b), Array(c, 1.0))))
      intercept[MatrixNotSymmetricException](
        symmetricMatCheck(Matrix.fromRows[Float](Array(1.0f, b.toFloat), Array(c.toFloat, 1.0f)))
      )
    end for
  }

  test("map rows") {
    val mapped = mat1to9.mapRows[Double](row => row * 2)
    // Compared logically, not as `mapped.raw` vs `mat1to9.raw * 2`: mapRows now returns a row-major matrix, so the
    // two backing arrays hold the same values in different orders. assertMatrixEquals indexes via (i, j), so it
    // checks the thing that is actually being claimed and is indifferent to either side's layout.
    assertMatrixEquals(mapped, mat1to9 * 2.0)

    val mapped2 = mat1to9.mapRowsToScalar[Double](row => row.sum)
    assertVecEquals[Double](mapped2.raw, Array[Double](6.0, 15.0, 24.0))

    val mapped3 = mat1to9.mapRows[Double](row => row / row.sum)
    assert(mapped3.rows == 3)
    assert(mapped3.cols == 3)

    assertVecEquals[Double](mapped3.row(0), Array[Double](1.0, 2.0, 3.0) / 6.0)
  }

  test("map rows in place") {
    val mat = mat1to9
    mat.mapRowsInPlace(row => row / row.sum)
    assert(mat.rows == 3)
    assert(mat.cols == 3)
    assertVecEquals[Double](mat.row(0), Array[Double](1.0, 2.0, 3.0) / 6.0)
    assertVecEquals[Double](mat.row(1), Array[Double](4.0, 5.0, 6.0) / 15.0)
    assertVecEquals[Double](mat.row(2), Array[Double](7.0, 8.0, 9.0) / 24.0)
  }

  test("map cols in place") {
    val mat = mat1to9
    mat.mapColsInPlace(col => col / col.sum)
    assert(mat.rows == 3)
    assert(mat.cols == 3)
    assertVecEquals[Double](mat.col(0), Array[Double](1.0, 4.0, 7.0) / 12.0)
    assertVecEquals[Double](mat.col(1), Array[Double](2.0, 5.0, 8.0) / 15.0)
    assertVecEquals[Double](mat.col(2), Array[Double](3.0, 6.0, 9.0) / 18.0)
  }

  test("map cols") {
    val mapped = mat1to9.mapCols[Double](col => col * 2.0)
    assertVecEquals[Double](mapped.raw, mat1to9.raw * 2)

    val mapped2 = mat1to9.mapColsToScalar[Double](col => col.sum)
    assertVecEquals[Double](mapped2.raw, Array[Double](12.0, 15.0, 18.0))

    val mapped3 = mat1to9.mapCols[Double](col => col / col.sum)
    assertVecEquals[Double](mapped3.col(0), Array[Double](1.0, 4.0, 7.0) / 12.0)
  }

  test("map cols non square") {

    val mat = Matrix.fromRows[Double](
      Array(1.0, 2.0, 3.0),
      Array(4.0, 5.0, 6.0)
    )
    val mapped = mat.mapCols[Double](col => col - col.max)

    assertVecEquals[Double](mapped.row(0), Array[Double](-3.0, -3.0, -3.0))
    assertVecEquals[Double](mapped.row(1), Array[Double](-0.0, -0.0, 0.0))

    val mapped2 = mat.mapColsToScalar[Double](col => col.sum)
    assertVecEquals[Double](mapped2.raw, Array[Double](5.0, 7.0, 9.0))
  }

  test("map rows non square") {

    val mat = Matrix.fromRows[Double](
      Array(1.0, 2.0, 3.0),
      Array(4.0, 5.0, 6.0)
    )
    val mapped = mat.mapRows[Double](row => row - row.max)

    assertVecEquals[Double](mapped.row(0), Array[Double](-2.0, -1.0, 0.0))
    assertVecEquals[Double](mapped.row(1), Array[Double](-2.0, -1.0, 0.0))

    val mapped2 = mat.mapRowsToScalar[Double](col => col.sum)
    assertVecEquals[Double](mapped2.raw, Array[Double](6.0, 15.0))

  }

  test("update row") {
    val mat: Matrix[Double] = mat1to9
    mat.updateInPlace(Array[Int](0), ::, Array[Double](10.0, 20.0, 30.0))
    // mat(Array[Int](2), ::) = Array[Double](10.0, 20.0, 30.0)
    // assertVecEquals(mat.row(0), Array[Double](10.0, 20.0, 30.0))
    // assertVecEquals(mat.row(2), Array[Double](10.0, 20.0, 30.0))
  }

  test("map rows non square") {
    val mat1 = Matrix[Double](
      Array(1.0, 4.0, 2.0, 5.0, 3.0, 6.0),
      (2, 3)
    )
    val mapped = mat1.mapRows[Double](r => r / r.sum)
    assertVecEquals[Double](mapped.row(0), Array[Double](1.0, 2.0, 3.0) / 6.0)
  }

  test("horzcat") {
    val mat1 = Matrix.fromRows[Double](
      Array[Double](1.0, 2.0, 3.0),
      Array[Double](4.0, 5.0, 6.0)
    )
    val mat2 = Matrix.fromRows[Double](
      Array[Double](7.0, 8.0, 9.0),
      Array[Double](10.0, 11.0, 12.0)
    )
    val expected = Matrix.fromRows[Double](
      Array[Double](1.0, 2.0, 3.0, 7.0, 8.0, 9.0),
      Array[Double](4.0, 5.0, 6.0, 10.0, 11.0, 12.0)
    )
    val result = mat1.horzcat(mat2)
    assertMatrixEquals(result, expected)
  }

  test("vertcat") {
    val mat1 = Matrix.fromRows(
      Array[Double](1.0, 2.0, 3.0),
      Array[Double](4.0, 5.0, 6.0)
    )
    val mat2 = Matrix.fromRows(
      Array[Double](7.0, 8.0, 9.0),
      Array[Double](10.0, 11.0, 12.0)
    )
    val expected = Matrix.fromRows(
      Array[Double](1.0, 2.0, 3.0),
      Array[Double](4.0, 5.0, 6.0),
      Array[Double](7.0, 8.0, 9.0),
      Array[Double](10.0, 11.0, 12.0)
    )
    val result = mat1.vertcat(mat2)
    assertMatrixEquals(result, expected)
  }

  test("selection with two ranges") {
    val mat = Matrix.fromRows[Double](
      Array(1.0, 2.0, 3.0, 10.0),
      Array(4.0, 5.0, 6.0, 10.0),
      Array(7.0, 8.0, 9.0, 10.0),
      Array(7.0, 8.0, 9.0, 10.0),
      Array(7.0, 8.0, 9.0, 10.0)
    )

    val expected = Matrix.fromRows[Double](
      Array(1.0, 2.0, 3.0),
      Array(4.0, 5.0, 6.0),
      Array(7.0, 8.0, 9.0)
    )
    assertMatrixEquals(mat(0 to 2, 0 to 2), expected)
  }

  private def gather3x3RowMajor =
    Matrix[Double](Array(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0), 3, 3, 3, 1, 0)

  // rowStride 1, colStride 4 over a length-12 array: column j occupies raw(4j)..raw(4j+2), raw(4j+3) is padding.
  private def gather3x3Padded =
    Matrix[Double](
      Array(1.0, 4.0, 7.0, 99.0, 2.0, 5.0, 8.0, 99.0, 3.0, 6.0, 9.0, 99.0),
      3,
      3,
      1,
      4,
      0
    )

  // A 3x3 window at offset 5 of a 4x4 column-major parent; the surrounding 99.0s are the parent's own elements,
  // which a mis-derived index would pick up instead of the view's.
  private def gather3x3Offset =
    Matrix[Double](
      Array(99.0, 99.0, 99.0, 99.0, 99.0, 1.0, 4.0, 7.0, 99.0, 2.0, 5.0, 8.0, 99.0, 3.0, 6.0, 9.0),
      4,
      4
    ).submatrix(1 to 3, 1 to 3)

  test("the gather fixtures are all logically mat1to9, in layouts the old isDenseColMajor guard rejected") {
    for m <- List(gather3x3RowMajor, gather3x3Padded, gather3x3Offset) do
      assert(!m.isDenseColMajor, s"fixture must exercise the general gather, got ${m.layoutString}")
      assertEquals(m.shape, (3, 3))
      for
        row <- 0 until 3
        col <- 0 until 3
      do assertEqualsDouble(m(row, col), mat1to9(row, col), 1e-9, s"at ($row, $col)")
      end for
    end for
  }

  test("gather with a non-contiguous row selection agrees across layouts") {
    // rows {0, 2} is not a contiguous run, so this takes the gather path rather than the submatrix view.
    val expected = Matrix.fromRows[Double](Array(1.0, 2.0), Array(7.0, 8.0))
    // dense column-major: the one layout the old code already handled, asserted here as the reference.
    assertMatrixEquals(mat1to9(Array[Int](0, 2), 0 to 1), expected)
    assertMatrixEquals(gather3x3RowMajor(Array[Int](0, 2), 0 to 1), expected)
    assertMatrixEquals(gather3x3Padded(Array[Int](0, 2), 0 to 1), expected)
    assertMatrixEquals(gather3x3Offset(Array[Int](0, 2), 0 to 1), expected)
  }

  test("gather with a non-contiguous column selection agrees across layouts") {
    val expected = Matrix.fromRows[Double](
      Array(1.0, 3.0),
      Array(4.0, 6.0),
      Array(7.0, 9.0)
    )
    assertMatrixEquals(mat1to9(::, Array[Int](0, 2)), expected)
    assertMatrixEquals(gather3x3RowMajor(::, Array[Int](0, 2)), expected)
    assertMatrixEquals(gather3x3Padded(::, Array[Int](0, 2)), expected)
    assertMatrixEquals(gather3x3Offset(::, Array[Int](0, 2)), expected)
  }

  test("gather honours out-of-order and repeated indices") {
    // A gather, not a slice: indices may be permuted and may repeat, in which case the source element is duplicated.
    val expected = Matrix.fromRows[Double](
      Array(7.0, 8.0, 9.0),
      Array(1.0, 2.0, 3.0),
      Array(7.0, 8.0, 9.0)
    )
    assertMatrixEquals(mat1to9(Array[Int](2, 0, 2), ::), expected)
    assertMatrixEquals(gather3x3RowMajor(Array[Int](2, 0, 2), ::), expected)
    assertMatrixEquals(gather3x3Offset(Array[Int](2, 0, 2), ::), expected)
  }

  test("gather on both axes at once agrees across layouts") {
    val expected = Matrix.fromRows[Double](Array(9.0, 7.0), Array(3.0, 1.0))
    assertMatrixEquals(mat1to9(Array[Int](2, 0), Array[Int](2, 0)), expected)
    assertMatrixEquals(gather3x3RowMajor(Array[Int](2, 0), Array[Int](2, 0)), expected)
    assertMatrixEquals(gather3x3Padded(Array[Int](2, 0), Array[Int](2, 0)), expected)
    assertMatrixEquals(gather3x3Offset(Array[Int](2, 0), Array[Int](2, 0)), expected)
  }

  test("a gather result is a copy, independent of the source") {
    val src = gather3x3RowMajor
    val gathered = src(Array[Int](0, 2), ::)
    gathered(0, 0) = -99.0
    assertEqualsDouble(src(0, 0), 1.0, 1e-9)
  }

end MatrixExtensionSuite
