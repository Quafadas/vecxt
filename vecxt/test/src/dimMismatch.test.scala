package vecxt

import munit.FunSuite

import all.*

/** `VectorDimensionMismatch` used to report the two lengths the wrong way round, calling the second array's length the
  * first.
  */
class DimMismatchSuite extends FunSuite:

  private def checkMessage(first: Int, second: Int)(body: => Any)(using munit.Location): Unit =
    val e = intercept[VectorDimensionMismatch](body)
    assertEquals(e.givenDimension, first)
    assertEquals(e.requiredDimension, second)
    assertEquals(
      e.getMessage,
      s"Expected Vector dimensions to match. First dimension was : $first, second was : $second ."
    )
  end checkMessage

  test("Double: the message gives the lengths in argument order") {
    checkMessage(2, 3)(Array(1.0, 2.0) + Array(1.0, 2.0, 3.0))
    checkMessage(3, 2)(Array(1.0, 2.0, 3.0) + Array(1.0, 2.0))
  }

  test("Int: the message gives the lengths in argument order") {
    checkMessage(2, 3)(Array(1, 2) + Array(1, 2, 3))
  }

  test("Boolean mask: the message gives the lengths in argument order") {
    checkMessage(2, 3)(Array(1.0, 2.0).mask(Array(true, false, true)))
  }

  test("dimCheckLen: the message gives the array's length, then the length needed") {
    checkMessage(2, 3)(dimCheckLen(Array(1.0, 2.0), 3))
  }

end DimMismatchSuite
