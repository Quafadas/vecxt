package vecxt

/** `BooleanWords` reads memory without bounds checks, so a short operand must be rejected up front. The public `&&` /
  * `||` reject any difference in length before they call it; see `MaskSizesSuite`.
  */
class BooleanWordsSuite extends munit.FunSuite:

  test("and / or reject a shorter right-hand side") {
    val a = Array.fill(16)(true)
    for n <- List(0, 7, 8, 15) do
      intercept[ArrayIndexOutOfBoundsException](BooleanWords.and(a, Array.fill(n)(true)))
      intercept[ArrayIndexOutOfBoundsException](BooleanWords.or(a, Array.fill(n)(true)))
    end for
  }

  test("and / or ignore the extra elements of a longer right-hand side") {
    val a = Array.fill(9)(true)
    assertEquals(BooleanWords.and(a, Array.fill(20)(true)).toList, a.toList)
    assertEquals(BooleanWords.or(a, Array.fill(20)(false)).toList, a.toList)
  }
end BooleanWordsSuite
