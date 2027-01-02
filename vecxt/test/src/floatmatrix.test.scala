package vecxt

import munit.FunSuite

import all.*

class FloatMatrixExtensionSuite extends FunSuite:

  test("scalar subtract/divide elementwise - Float") {
    val mat = Matrix[Float](Array(2.0f, 4.0f, 6.0f, 8.0f), (2, 2))

    val t1 = mat - 1.0f
    assertVecEquals[Float](t1.raw, Array[Float](1.0f, 3.0f, 5.0f, 7.0f))

    val t2 = t1 / 2.0f
    assertVecEquals[Float](t2.raw, Array[Float](0.5f, 1.5f, 2.5f, 3.5f))

    val inPlace = mat.deepCopy
    inPlace /= 2.0f
    assertVecEquals[Float](inPlace.raw, Array[Float](1.0f, 2.0f, 3.0f, 4.0f))
  }

  test("matrix addition and subtraction - Float") {
    val mat1 = Matrix.eye[Float](2)
    val mat2 = Matrix.eye[Float](2)
    val result = mat1 +:+ mat2
    assertVecEquals[Float](result.raw, Array[Float](2.0f, 0.0f, 0.0f, 2.0f))

    val result2 = mat1 -:- mat2
    assertVecEquals[Float](result2.raw, Array[Float](0.0f, 0.0f, 0.0f, 0.0f))

    val result3 = mat1 + mat2
    assertVecEquals[Float](result3.raw, Array[Float](2.0f, 0.0f, 0.0f, 2.0f))
  }

  test("hadamard product - Float") {
    val mat1 = Matrix[Float](Array(1.0f, 2.0f, 3.0f, 4.0f), (2, 2))
    val mat2 = Matrix[Float](Array(2.0f, 2.0f, 2.0f, 2.0f), (2, 2))

    val result = mat1.hadamard(mat2)
    assertVecEquals[Float](result.raw, Array[Float](2.0f, 4.0f, 6.0f, 8.0f))

    val result2 = mat1 * mat2
    assertVecEquals[Float](result2.raw, Array[Float](2.0f, 4.0f, 6.0f, 8.0f))
  }

  test("/:/ elementwise divide - Float") {
    val mat1 = Matrix[Float](Array(2.0f, 4.0f, 6.0f, 8.0f), (2, 2))
    val mat2 = Matrix[Float](Array(2.0f, 2.0f, 2.0f, 2.0f), (2, 2))

    val result = mat1 /:/ mat2
    assertVecEquals[Float](result.raw, Array[Float](1.0f, 2.0f, 3.0f, 4.0f))
  }

  test("element-wise maximum - Float") {
    val mat1 = Matrix[Float](Array(1.0f, 5.0f, 3.0f, 2.0f), (2, 2))
    val mat2 = Matrix[Float](Array(4.0f, 2.0f, 3.0f, 8.0f), (2, 2))

    val result = mat1.maximum(mat2)
    assertVecEquals[Float](result.raw, Array[Float](4.0f, 5.0f, 3.0f, 8.0f))
  }

  test("unary_- - Float") {
    val mat = Matrix[Float](Array(1.0f, -2.0f, 3.0f, -4.0f), (2, 2))
    val result = -mat
    assertVecEquals[Float](result.raw, Array[Float](-1.0f, 2.0f, -3.0f, 4.0f))
  }

  test("exp/log/sqrt/sin/cos/tan - Float") {
    val mat = Matrix[Float](Array(1.0f, 2.0f, 3.0f, 4.0f), (2, 2))

    assertEqualsFloat(mat.exp.raw(0), Math.exp(1.0).toFloat, 1e-5f)
    assertEqualsFloat(mat.log.raw(0), Math.log(1.0).toFloat, 1e-5f)
    assertEqualsFloat(mat.sqrt.raw(1), Math.sqrt(2.0).toFloat, 1e-5f)
    assertEqualsFloat(mat.sin.raw(2), Math.sin(3.0).toFloat, 1e-5f)
    assertEqualsFloat(mat.cos.raw(3), Math.cos(4.0).toFloat, 1e-5f)
    assertEqualsFloat(mat.tan.raw(0), Math.tan(1.0).toFloat, 1e-5f)

    val expInPlace = mat.deepCopy
    expInPlace.`exp!`
    assertEqualsFloat(expInPlace.raw(0), Math.exp(1.0).toFloat, 1e-5f)

    val logInPlace = mat.deepCopy
    logInPlace.`log!`
    assertEqualsFloat(logInPlace.raw(0), Math.log(1.0).toFloat, 1e-5f)

    val sqrtInPlace = mat.deepCopy
    sqrtInPlace.`sqrt!`
    assertEqualsFloat(sqrtInPlace.raw(1), Math.sqrt(2.0).toFloat, 1e-5f)

    val sinInPlace = mat.deepCopy
    sinInPlace.`sin!`
    assertEqualsFloat(sinInPlace.raw(2), Math.sin(3.0).toFloat, 1e-5f)

    val cosInPlace = mat.deepCopy
    cosInPlace.`cos!`
    assertEqualsFloat(cosInPlace.raw(3), Math.cos(4.0).toFloat, 1e-5f)

    val tanInPlace = mat.deepCopy
    tanInPlace.`tan!`
    assertEqualsFloat(tanInPlace.raw(0), Math.tan(1.0).toFloat, 1e-5f)
  }

  test("mean - Float") {
    val mat = Matrix[Float](Array(1.0f, 2.0f, 3.0f, 4.0f), (2, 2))
    assertEqualsFloat(mat.mean, 2.5f, 1e-5f)
  }

  test("** power - Float") {
    val mat = Matrix[Float](Array(1.0f, 2.0f, 3.0f, 4.0f), (2, 2))
    val result = mat ** 2.0f
    assertVecEquals[Float](result.raw, Array[Float](1.0f, 4.0f, 9.0f, 16.0f))
  }

  test("trace - Float") {
    val mat = Matrix[Float](Array(1.0f, 2.0f, 3.0f, 4.0f), (2, 2))
    assertEqualsFloat(mat.trace, 5.0f, 1e-5f)
  }

  test("sum/sumSIMD - Float") {
    val mat = Matrix[Float](Array(1.0f, 2.0f, 3.0f, 4.0f), (2, 2))
    assertEqualsFloat(mat.sum, 10.0f, 1e-5f)
    assertEqualsFloat(mat.sumSIMD, 10.0f, 1e-5f)
  }

  test("norm - Float") {
    val mat = Matrix[Float](Array(3.0f, 4.0f), (2, 1))
    assertEqualsFloat(mat.norm, 5.0f, 1e-5f)
  }

  // 2^24 and then a million ones: a `Float` accumulator that has reached 2^24 does not change when 1 is added to it.
  private val manyRows = 1024
  private val manyCols = 1025
  private def firstThenOnes(first: Float): Array[Float] =
    val arr = Array.fill(manyRows * manyCols)(1.0f)
    arr(0) = first
    arr
  end firstThenOnes

  // The same elements with padding around them, so that no dense fast path applies.
  private def padded(arr: Array[Float], rows: Int, cols: Int): Matrix[Float] =
    val raw = Array.fill((rows + 1) * cols + 1)(Float.NaN)
    var j = 0
    while j < cols do
      System.arraycopy(arr, j * rows, raw, 1 + j * (rows + 1), rows)
      j += 1
    end while
    Matrix[Float](raw, rows, cols, 1, rows + 1, 1)
  end padded

  private def assertRelative(actual: Float, expected: Double)(using munit.Location): Unit =
    assertEqualsDouble(actual / expected, 1.0, 1e-6)

  test("sum, mean and norm of a large view do not lose the small elements - Float") {
    val n = manyRows * manyCols
    val sum = 16777216.0 + (n - 1)
    val view = padded(firstThenOnes(16777216.0f), manyRows, manyCols)
    assertRelative(view.sum, sum)
    assertRelative(view.sumSIMD, sum)
    assertRelative(view.mean, sum / n)
    // 4096 * 4096 == 2^24
    assertRelative(padded(firstThenOnes(4096.0f), manyRows, manyCols).norm, Math.sqrt(sum))
  }

  test("norm of a view does not overflow or underflow part way - Float") {
    assertRelative(padded(Array(3e20f, 0.0f, 0.0f, 4e20f), 2, 2).norm, 5e20)
    assertRelative(padded(Array(3e-25f, 0.0f, 0.0f, 4e-25f), 2, 2).norm, 5e-25)
  }

  test("sum, mean and norm of a view with no elements, NaN or infinity - Float") {
    val empty = Matrix[Float](Array.empty[Float], 0, 3)
    assertEquals((empty.sum, empty.norm), (0.0f, 0.0f))
    assert(empty.mean.isNaN)
    val nan = padded(Array(1.0f, Float.NaN), 2, 1)
    assert(nan.sum.isNaN && nan.mean.isNaN && nan.norm.isNaN)
    val inf = padded(Array(1.0f, Float.NegativeInfinity), 2, 1)
    assertEquals((inf.sum, inf.norm), (Float.NegativeInfinity, Float.PositiveInfinity))
  }

  test("kronecker is a compile error until it is implemented") {
    val onFloat =
      compileErrors("Matrix[Float](Array(1.0f, 2.0f), (2, 1)).kronecker(Matrix[Float](Array(1.0f), (1, 1)))")
    val onDouble =
      compileErrors("Matrix[Double](Array(1.0, 2.0), (2, 1)).kronecker(Matrix[Double](Array(1.0), (1, 1)))")
    assert(onFloat.contains("kronecker is not implemented yet"), onFloat)
    assert(onDouble.contains("kronecker is not implemented yet"), onDouble)
  }

end FloatMatrixExtensionSuite
