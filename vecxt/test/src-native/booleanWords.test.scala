package vecxt

import all.*

/** The Native `&&` / `||` read memory without bounds checks, so a short operand must be rejected up front. */
class BooleanWordsSuite extends munit.FunSuite:

  test("&& and || reject a shorter right-hand side") {
    val a = Array.fill(16)(true)
    for n <- List(0, 7, 8, 15) do
      intercept[ArrayIndexOutOfBoundsException](a && Array.fill(n)(true))
      intercept[ArrayIndexOutOfBoundsException](a || Array.fill(n)(true))
    end for
  }

  test("&& and || ignore the extra elements of a longer right-hand side") {
    val a = Array.fill(9)(true)
    assertEquals((a && Array.fill(20)(true)).toList, a.toList)
    assertEquals((a || Array.fill(20)(false)).toList, a.toList)
  }
end BooleanWordsSuite
