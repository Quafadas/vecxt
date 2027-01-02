package vecxt

import munit.FunSuite

import all.*

class IntMatrixSelectionSuite extends FunSuite:
  test("a mask multiplied into a selection changes the matrix") {
    val m = Matrix(Array.tabulate(9)(_ + 1), 3, 3)
    m(Array(0, 2), ::) *:*= Matrix(Array(true, false, true, false, true, false), 2, 3)
    assertEquals(m.raw.toList, List(1, 2, 0, 4, 5, 0, 7, 8, 0))
  }
end IntMatrixSelectionSuite
