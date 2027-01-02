package vecxt

import all.*

/** `Array[Int]` has the same operations on every platform, and they fail in the same way. */
class IntArrayParitySuite extends munit.FunSuite:

  // Empty, shorter than any SIMD vector, and longer than one, with and without a scalar tail.
  private val sizes = List(0, 1, 2, 3, 4, 7, 8, 9, 16, 17, 33, 64, 67)

  private def left(n: Int): Array[Int] = Array.tabulate(n)(i => (i * 7) % 5 - 2)
  private def right(n: Int): Array[Int] = Array.tabulate(n)(i => (i * 3) % 5 - 2)

  private type ArrayOp = (Array[Int], Array[Int]) => Array[Boolean]
  private type NumOp = (Array[Int], Int) => Array[Boolean]

  private val comparisons: List[(String, (Int, Int) => Boolean, ArrayOp, NumOp)] = List(
    ("=:=", _ == _, (a, b) => a =:= b, (a, n) => a =:= n),
    ("!:=", _ != _, (a, b) => a !:= b, (a, n) => a !:= n),
    ("<", _ < _, (a, b) => a < b, (a, n) => a < n),
    ("<=", _ <= _, (a, b) => a <= b, (a, n) => a <= n),
    (">", _ > _, (a, b) => a > b, (a, n) => a > n),
    (">=", _ >= _, (a, b) => a >= b, (a, n) => a >= n),
    ("lt", _ < _, (a, b) => a.lt(b), (a, n) => a.lt(n)),
    ("lte", _ <= _, (a, b) => a.lte(b), (a, n) => a.lte(n)),
    ("gt", _ > _, (a, b) => a.gt(b), (a, n) => a.gt(n)),
    ("gte", _ >= _, (a, b) => a.gte(b), (a, n) => a.gte(n))
  )

  for (name, want, arrayOp, numOp) <- comparisons do
    test(s"$name with an array") {
      for n <- sizes do
        val a = left(n)
        val b = right(n)
        assertEquals(arrayOp(a, b).toList, List.tabulate(n)(i => want(a(i), b(i))), s"n = $n")
      end for
    }

    test(s"$name with a number") {
      for n <- sizes do
        val a = left(n)
        assertEquals(numOp(a, 1).toList, List.tabulate(n)(i => want(a(i), 1)), s"n = $n")
      end for
    }

    test(s"$name throws for arrays of different lengths") {
      for (n, m) <- List((2, 3), (3, 2), (0, 1), (1, 0), (16, 17), (64, 8)) do
        val e = intercept[VectorDimensionMismatch](arrayOp(left(n), right(m)))
        assertEquals((e.givenDimension, e.requiredDimension), (n, m))
      end for
    }
  end for

  test("sumSIMD") {
    for n <- sizes do assertEquals(left(n).sumSIMD, left(n).foldLeft(0)(_ + _), s"n = $n")
    end for
    assertEquals(Array(Int.MaxValue, 1).sumSIMD, Int.MinValue)
  }

  test("increments, including of an empty array") {
    for n <- sizes do
      val a = left(n)
      assertEquals(a.increments.toList, List.tabulate(n)(i => if i == 0 then a(0) else a(i) - a(i - 1)), s"n = $n")
    end for
  }

  test("countsToIdx says which count is negative") {
    val e = intercept[IllegalArgumentException](Array(2, -1).countsToIdx)
    assertEquals(e.getMessage, "Counts must not be negative, but count 1 is -1")
    // These add up to a valid length, so only a check of each count finds the problem.
    intercept[IllegalArgumentException](Array(-1, 2).countsToIdx)
  }

  test("countsToIdx rejects a total too large for an Int") {
    intercept[IllegalArgumentException](Array(Int.MaxValue, 1).countsToIdx)
    // Wraps to 1 in Int arithmetic.
    intercept[IllegalArgumentException](Array(Int.MaxValue, Int.MaxValue, 3).countsToIdx)
  }

end IntArrayParitySuite
