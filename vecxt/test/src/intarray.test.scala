package vecxt

import all.*

class IntArrayExtensionSuite extends munit.FunSuite:

  lazy val v_fill = Array[Int](0, 1, 2, 3, 4, 5, 6, 7, 8, 9)

  test("-") {
    val v1 = Array.tabulate[Int](21)(i => i)
    val v2 = Array.tabulate[Int](21)(i => i - 1)
    assertVecEquals((v2 - v1), Array.fill[Int](v1.length)(-1))
  }

  test("+") {
    val v2 = Array(1, 2, 3, 4, 5, 6, 7, 8, 9)
    val v1 = Array(1, 2, 3, 4, 5, 6, 7, 8, 9)
    assertVecEquals((v2 + v1), Array(2, 4, 6, 8, 10, 12, 14, 16, 18))
  }

  test("dot") {
    val v1 = Array.tabulate[Int](10)(i => i)
    val v2 = Array.tabulate[Int](10)(i => i)
    assertEquals(v1.dot(v2), 285)
  }

  test("sum") {
    val v1 = Array.tabulate[Int](10)(i => i)

    assertEquals(v1.sum, 45)
  }

  test("int Array / scalar") {
    val values = Array.tabulate[Int](33)(i => (i + 1) * 3)
    val actual = values / 3.0

    var i = 0
    while i < values.length do
      assertEqualsDouble(actual(i), i + 1.0, 1e-12, clue = s"at index $i")
      i += 1
    end while
  }

  test("int Array / float scalar") {
    val values = Array.tabulate[Int](33)(i => i * 2 + 1)
    val actual = values / 2.0f

    var i = 0
    while i < values.length do
      assertEqualsDouble(actual(i).toDouble, values(i).toFloat / 2.0f, 1e-6, clue = s"at index $i")
      i += 1
    end while
  }

  test("int Array * float scalar") {
    val values = Array.tabulate[Int](33)(i => i - 16)
    val actual = values * 1.5f

    var i = 0
    while i < values.length do
      assertEqualsDouble(actual(i).toDouble, values(i).toFloat * 1.5f, 1e-6, clue = s"at index $i")
      i += 1
    end while
  }

  test("array eq") {
    val v1 = Array(1, 2, 3, 4, 5)

    val compared = v1 =:= v1.reverse

    val compared2 = v1 =:= 2

    assertEquals(compared.trues, 1)
    assert(compared(2))

    assertEquals(compared2.trues, 1)
    assert(compared2(1))

  }

  test("increments") {

    val v1 = Array[Int](1, 2, 3, 4, 5, 6, 7, 8, 9, 10)
    v1.increments.foreach(d => assertEquals(d, 1))
    val v2 = Array[Int](0, 2)
    assertVecEquals(v2.increments, v2)

    val v3 = Array[Int](45, 47, 48, 51, 54, 56, 54)
    assertVecEquals(v3.increments, Array(45, 2, 1, 3, 3, 2, -2))
  }

  test("logical comparisons") {
    val check = v_fill < 5
    assertVecEquals(check, Array(true, true, true, true, true, false, false, false, false, false))

    val checkGt = v_fill > 5
    assertVecEquals(checkGt, Array(false, false, false, false, false, false, true, true, true, true))

    val checkGte = v_fill >= 5
    assertVecEquals(checkGte, Array(false, false, false, false, false, true, true, true, true, true))

    val checkLte = v_fill <= 5
    assertVecEquals(checkLte, Array(true, true, true, true, true, true, false, false, false, false))

  }

  test("contiguous") {
    val v1 = Array.tabulate[Int](10)(i => i)
    assert(v1.contiguous)

    val v2 = Array(0, 2)
    assert(!v2.contiguous)
  }

  test("contiguous edge cases") {
    // Vacuously true with no adjacent pair to violate the property. Not a curiosity: Matrix.submatrix and
    // Matrix.apply(rowRange, colRange) branch on this, so a single-index selection like mat(Array(1), ::) takes the
    // zero-copy view path precisely because a one-element array answers true here.
    assert(Array.emptyIntArray.contiguous)
    assert(Array(7).contiguous)

    // Ascending by exactly one — a descending run, a larger step, or a repeat all fail.
    assert(!Array(2, 1, 0).contiguous)
    assert(!Array(0, 2, 4).contiguous)
    assert(!Array(0, 0).contiguous)

    // The break must happen wherever it occurs, including at the very last pair.
    assert(!Array(0, 1, 2, 9).contiguous)
    assert(Array(-2, -1, 0, 1).contiguous)
  }

  test("mean arithmetic progression") {
    val v = Array.tabulate[Int](10)(identity)
    println(v.printArr)
    assertEqualsDouble(v.mean, 4.5d, 1e-12)
  }

  test("variance/std zero spread") {
    val v = Array.fill[Int](6)(7)
    assertEqualsDouble(v.mean, 7d, 0.0, 1e-12)
    assertEqualsDouble(v.variance, 0.0, 1e-12)
    assertEqualsDouble(v.std, 0.0, 1e-12)
  }

  test("variance/std arithmetic progression") {
    val v = Array.tabulate[Int](10)(identity)
    val expectedVar = 8.25d
    assertEqualsDouble(v.variance, expectedVar, 1e-9)
    assertEqualsDouble(v.std, math.sqrt(expectedVar), 1e-9)
  }

  test("meanAndVariance zero spread") {
    val v = Array.fill[Int](6)(7)
    val stats = v.meanAndVariance
    assertEqualsDouble(stats.mean, 7d, 1e-12)
    assertEqualsDouble(stats.variance, 0.0, 1e-12)
  }

  test("meanAndVariance arithmetic progression") {
    val v = Array.tabulate[Int](10)(identity)
    val stats = v.meanAndVariance
    val expectedVar = 8.25d
    assertEqualsDouble(stats.mean, 4.5d, 1e-12)
    assertEqualsDouble(stats.variance, expectedVar, 1e-9)
  }

  test("select picks indices in order") {
    val base = Array.tabulate[Int](10)(identity)
    val idx = Array(0, 3, 5, 9)
    assertVecEquals(base.select(idx), Array(0, 3, 5, 9))
  }

  test("select handles duplicates and unsorted indices") {
    val base = Array.tabulate[Int](6)(identity)
    val idx = Array(5, 2, 5, 0)
    assertVecEquals(base.select(idx), Array(5, 2, 5, 0))
  }

  test("select with empty index array") {
    val base = Array.tabulate[Int](4)(identity)
    val idx = Array.emptyIntArray
    assertVecEquals(base.select(idx), Array.emptyIntArray)
  }

  test("countsToIdx basic") {
    val counts = Array(2, 3, 1)
    // 2 ones, 3 twos, 1 three => [1, 1, 2, 2, 2, 3]
    assertVecEquals(counts.countsToIdx, Array(1, 1, 2, 2, 2, 3))
  }

  test("countsToIdx with zeros") {
    val counts = Array(1, 0, 2, 0, 1)
    // 1 one, 0 twos, 2 threes, 0 fours, 1 five => [1, 3, 3, 5]
    assertVecEquals(counts.countsToIdx, Array(1, 3, 3, 5))
  }

  test("countsToIdx empty array") {
    val counts = Array.emptyIntArray
    assertVecEquals(counts.countsToIdx, Array.emptyIntArray)
  }

  test("countsToIdx all zeros") {
    val counts = Array(0, 0, 0)
    assertVecEquals(counts.countsToIdx, Array.emptyIntArray)
  }

  test("countsToIdx single element") {
    val counts = Array(5)
    assertVecEquals(counts.countsToIdx, Array(1, 1, 1, 1, 1))
  }

end IntArrayExtensionSuite
