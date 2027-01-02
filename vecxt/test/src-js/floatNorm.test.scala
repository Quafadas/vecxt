package vecxt

import munit.FunSuite

import all.*

class FloatNormSuite extends FunSuite:

  private def assertRelative(actual: Float, expected: Double)(using munit.Location): Unit =
    assertEqualsDouble(actual / expected, 1.0, 1e-6)

  // `snrm2` in @stdlib accumulates in single precision, and stops growing once the sum of squares reaches 2^24.
  test("norm of a large array does not lose the small elements") {
    val arr = Array.fill(1 << 20)(1.0f)
    arr(0) = 4096.0f
    val expected = Math.sqrt(16777216.0 + (arr.length - 1))
    assertRelative(arr.norm, expected)
    assertRelative(Matrix[Float](arr, 1024, 1024).norm, expected)
  }

  test("norm at the edges of the Float range, and of every small length") {
    assertRelative(Array(3e20f, 4e20f).norm, 5e20)
    assertRelative(Array(3e-25f, 4e-25f).norm, 5e-25)
    assertEquals(Array.empty[Float].norm, 0.0f)
    assert(Array(1.0f, Float.NaN).norm.isNaN)
    assertEquals(Array(1.0f, Float.NegativeInfinity).norm, Float.PositiveInfinity)
    for n <- 1 to 9 do
      assertRelative(Array.tabulate(n)(i => (i + 1).toFloat).norm, Math.sqrt((1 to n).map(i => i * i).sum))
    end for
  }
end FloatNormSuite
