package vecxt

import scala.scalajs.js.typedarray.Float64Array

class BlasFacadeSuite extends munit.FunSuite:

  // The single-precision routine is off by about 1e-8 here, so the tolerance tells the two apart.
  test("ddot is double precision") {
    val x = Float64Array.of(0.1, 0.2)
    val y = Float64Array.of(3.0, 4.0)
    assertEqualsDouble(blas.ddot(2, x, 1, y, 1), 1.1, 1e-15)
  }

  test("ddot honours strides") {
    val x = Float64Array.of(0.1, 100.0, 0.2)
    val y = Float64Array.of(3.0, 4.0)
    assertEqualsDouble(blas.ddot(2, x, 2, y, 1), 1.1, 1e-15)
  }

end BlasFacadeSuite
