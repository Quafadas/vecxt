package vecxt

import all.*

class ClampSuite extends munit.FunSuite:

  test("clamp") {
    val v1 = Array[Double](1.0, 5.0, 3.0, 8.0, 2.0)
    v1.`clamp!`(2.0, 4.0)
    assertEquals(v1.length, 5)
    assertEqualsDouble(v1(0), 2.0, 0.0001) // clamped from 1.0
    assertEqualsDouble(v1(1), 4.0, 0.0001) // clamped from 5.0
    assertEqualsDouble(v1(2), 3.0, 0.0001) // unchanged
    assertEqualsDouble(v1(3), 4.0, 0.0001) // clamped from 8.0
    assertEqualsDouble(v1(4), 2.0, 0.0001) // clamped from 2.0

  }

  test("clampMax should clamp values above the threshold") {
    val v1 = Array[Double](1.0, 5.0, 3.0, 8.0, 2.0)
    val clamped = v1.clampMax(4.0)

    assertEquals(clamped.length, 5)
    assertEqualsDouble(clamped(0), 1.0, 0.0001) // unchanged
    assertEqualsDouble(clamped(1), 4.0, 0.0001) // clamped from 5.0
    assertEqualsDouble(clamped(2), 3.0, 0.0001) // unchanged
    assertEqualsDouble(clamped(3), 4.0, 0.0001) // clamped from 8.0
    assertEqualsDouble(clamped(4), 2.0, 0.0001) // unchanged
  }

  test("clampMax should handle edge case with exact threshold values") {
    val v1 = Array[Double](3.0, 5.0, 5.0, 7.0)
    val clamped = v1.clampMax(5.0)

    assertEqualsDouble(clamped(0), 3.0, 0.0001) // unchanged
    assertEqualsDouble(clamped(1), 5.0, 0.0001) // unchanged (exactly at threshold)
    assertEqualsDouble(clamped(2), 5.0, 0.0001) // unchanged (exactly at threshold)
    assertEqualsDouble(clamped(3), 5.0, 0.0001) // clamped from 7.0
  }

  test("clampMin should clamp values below the threshold") {
    val v1 = Array[Double](1.0, 5.0, 3.0, 0.5, 8.0)
    val clamped = v1.clampMin(2.0)

    assertEquals(clamped.length, 5)
    assertEqualsDouble(clamped(0), 2.0, 0.0001) // clamped from 1.0
    assertEqualsDouble(clamped(1), 5.0, 0.0001) // unchanged
    assertEqualsDouble(clamped(2), 3.0, 0.0001) // unchanged
    assertEqualsDouble(clamped(3), 2.0, 0.0001) // clamped from 0.5
    assertEqualsDouble(clamped(4), 8.0, 0.0001) // unchanged
  }

  test("clampMin should handle edge case with exact threshold values") {
    val v1 = Array[Double](1.0, 3.0, 3.0, 5.0)
    val clamped = v1.clampMin(3.0)

    assertEqualsDouble(clamped(0), 3.0, 0.0001) // clamped from 1.0
    assertEqualsDouble(clamped(1), 3.0, 0.0001) // unchanged (exactly at threshold)
    assertEqualsDouble(clamped(2), 3.0, 0.0001) // unchanged (exactly at threshold)
    assertEqualsDouble(clamped(3), 5.0, 0.0001) // unchanged
  }

  test("clampMax should handle infinity values") {
    val v1 = Array[Double](1.0, Double.PositiveInfinity, 3.0, Double.NegativeInfinity)
    val clamped = v1.clampMax(5.0)

    assertEqualsDouble(clamped(0), 1.0, 0.0001)
    assertEqualsDouble(clamped(1), 5.0, 0.0001) // PositiveInfinity clamped to 5.0
    assertEqualsDouble(clamped(2), 3.0, 0.0001)
    assertEquals(clamped(3), Double.NegativeInfinity) // NegativeInfinity unchanged
  }

  test("clampMin should handle infinity values") {
    val v1 = Array[Double](1.0, Double.PositiveInfinity, 3.0, Double.NegativeInfinity)
    val clamped = v1.clampMin(2.0)

    assertEqualsDouble(clamped(0), 2.0, 0.0001) // clamped from 1.0
    assertEquals(clamped(1), Double.PositiveInfinity) // PositiveInfinity unchanged
    assertEqualsDouble(clamped(2), 3.0, 0.0001)
    assertEqualsDouble(clamped(3), 2.0, 0.0001) // NegativeInfinity clamped to 2.0
  }

  test("maxClamp alias should work identically to clampMax") {
    val v1 = Array[Double](1.0, 5.0, 3.0, 8.0)
    val clampedMax = v1.clampMax(4.0)
    val maxClamped = v1.maxClamp(4.0)

    assertVecEquals(clampedMax, maxClamped)
  }

  test("aliases should compiled") {
    val v1 = Array[Double](1.0, 5.0, 3.0, 0.5)
    assertVecEquals(v1.clampMax(2.0), v1.maxClamp(2.0))
    assertVecEquals(v1.clampMin(2.0), v1.minClamp(2.0))
  }

  // Lengths 0..40 cover every vector-body / scalar-tail split.
  test("the in-place clamps have both names on every platform, and match the copying ones") {
    val pool = Array(-5.0, 1.0, 2.5, 7.0, Double.NaN, Double.PositiveInfinity, Double.NegativeInfinity)
    def inPlace[A](a: Array[A])(f: Array[A] => Unit): List[String] =
      val out = a.clone
      f(out)
      out.toList.map(_.toString)
    end inPlace
    for
      n <- 0 to 40
      bound <- List(2.0, Double.NaN)
    do
      val d = Array.tabulate(n)(i => pool((i * 3 + n) % pool.length))
      val f = d.map(_.toFloat)
      val boundF = bound.toFloat
      // Compared as text, so that NaN equals NaN.
      val dMin = d.clampMin(bound).toList.map(_.toString)
      val dMax = d.clampMax(bound).toList.map(_.toString)
      val fMin = f.clampMin(boundF).toList.map(_.toString)
      val fMax = f.clampMax(boundF).toList.map(_.toString)
      val clue = s"n=$n, bound=$bound"
      assertEquals(inPlace(d)(_.`clampMin!`(bound)), dMin, clue)
      assertEquals(inPlace(d)(_.`minClamp!`(bound)), dMin, clue)
      assertEquals(inPlace(d)(_.`clampMax!`(bound)), dMax, clue)
      assertEquals(inPlace(d)(_.`maxClamp!`(bound)), dMax, clue)
      assertEquals(inPlace(f)(_.`clampMin!`(boundF)), fMin, clue)
      assertEquals(inPlace(f)(_.`minClamp!`(boundF)), fMin, clue)
      assertEquals(inPlace(f)(_.`clampMax!`(boundF)), fMax, clue)
      assertEquals(inPlace(f)(_.`maxClamp!`(boundF)), fMax, clue)
    end for
  }

  test("empty array should work with both clamp methods") {
    val empty = Array[Double]()
    val clampedMax = empty.clampMax(5.0)
    val clampedMin = empty.clampMin(2.0)

    assertEquals(clampedMax.length, 0)
    assertEquals(clampedMin.length, 0)
  }

  test("single element array should work correctly") {
    val single = Array[Double](3.0)

    val clampedMax = single.clampMax(2.0)
    assertEqualsDouble(clampedMax(0), 2.0, 0.0001) // clamped down
  }

  // Lengths 1..40 cover every vector-body / scalar-tail split; NaN must pass through unchanged everywhere.
  test("clamp family matches the scalar definition, incl. NaN, Double and Float") {
    val pool =
      Array(-5.0, -2.0, -1.5, 0.5, 1.0, 2.5, 3.0, 7.0, Double.NaN, Double.PositiveInfinity, Double.NegativeInfinity)
    def same(a: Double, b: Double) = (a.isNaN && b.isNaN) || a == b
    for n <- 1 to 40 do
      val d = Array.tabulate(n)(i => pool((i * 7 + n) % pool.length))
      val f = d.map(_.toFloat)
      def ref(x: Double, lo: Double, hi: Double) = if x > hi then hi else if x < lo then lo else x
      val c = d.clamp(-1.5, 2.5)
      val cMin = d.clampMin(-1.5)
      val cMax = d.clampMax(2.5)
      val fc = f.clamp(-1.5f, 2.5f)
      val fMin = f.clampMin(-1.5f)
      val fMax = f.clampMax(2.5f)
      for i <- 0 until n do
        val x = d(i)
        assert(same(c(i), ref(x, -1.5, 2.5)), s"Double clamp n=$n i=$i x=$x got ${c(i)}")
        assert(same(cMin(i), ref(x, -1.5, Double.PositiveInfinity)), s"Double clampMin n=$n i=$i x=$x")
        assert(same(cMax(i), ref(x, Double.NegativeInfinity, 2.5)), s"Double clampMax n=$n i=$i x=$x")
        assert(same(fc(i).toDouble, ref(x, -1.5, 2.5)), s"Float clamp n=$n i=$i x=$x got ${fc(i)}")
        assert(same(fMin(i).toDouble, ref(x, -1.5, Double.PositiveInfinity)), s"Float clampMin n=$n i=$i x=$x")
        assert(same(fMax(i).toDouble, ref(x, Double.NegativeInfinity, 2.5)), s"Float clampMax n=$n i=$i x=$x")
      end for
    end for
  }

  // As in NumPy. Lengths 1..40 cover every vector-body / scalar-tail split.
  test("clamp with the floor above the ceiling gives the ceiling, wherever the element is") {
    val pool = Array(-5.0, 2.0, 2.5, 3.0, 7.0, Double.NaN, Double.PositiveInfinity, Double.NegativeInfinity)
    for n <- 1 to 40 do
      val d = Array.tabulate(n)(i => pool((i * 3 + n) % pool.length))
      val f = d.map(_.toFloat)
      val want = d.map(x => if x.isNaN then x else 2.0).toList.map(_.toString)
      val dIn = d.clone
      dIn.`clamp!`(3.0, 2.0)
      val fIn = f.clone
      fIn.`clamp!`(3.0f, 2.0f)
      val results = List(
        "Array[Double]" -> d.clamp(3.0, 2.0),
        "Array[Double] in place" -> dIn,
        "Array[Float]" -> f.clamp(3.0f, 2.0f).map(_.toDouble),
        "Array[Float] in place" -> fIn.map(_.toDouble),
        "NDArray[Double]" -> NDArray(d, Array(n)).clamp(3.0, 2.0).toArray,
        "NDArray[Float]" -> NDArray(f, Array(n)).clamp(3.0f, 2.0f).toArray.map(_.toDouble),
        "Matrix[Double]" -> Matrix(d, n, 1).clamp(3.0, 2.0).raw,
        "Matrix[Float]" -> Matrix(f, n, 1).clamp(3.0f, 2.0f).raw.map(_.toDouble)
      )
      // Compared as text, so that NaN equals NaN. JS writes 2.0 as "2", on both sides.
      for (name, got) <- results do assertEquals(got.toList.map(_.toString), want, s"$name, n=$n")
      end for
    end for
  }

  // As in NumPy. Lengths 0..40 cover every vector-body / scalar-tail split.
  test("clamp with a NaN bound gives NaN, wherever the element is") {
    val pool = Array(-5.0, 1.0, 2.5, 7.0, Double.NaN, Double.PositiveInfinity, Double.NegativeInfinity)
    val nan = Double.NaN
    for
      n <- 0 to 40
      (lo, hi) <- List((nan, 2.0), (0.0, nan), (nan, nan))
    do
      val d = Array.tabulate(n)(i => pool((i * 3 + n) % pool.length))
      val f = d.map(_.toFloat)
      val (loF, hiF) = (lo.toFloat, hi.toFloat)
      val dIn = d.clone
      dIn.`clamp!`(lo, hi)
      val fIn = f.clone
      fIn.`clamp!`(loF, hiF)
      val results = List(
        "Array[Double]" -> d.clamp(lo, hi),
        "Array[Double] in place" -> dIn,
        "Array[Float]" -> f.clamp(loF, hiF).map(_.toDouble),
        "Array[Float] in place" -> fIn.map(_.toDouble),
        "NDArray[Double]" -> NDArray(d, Array(n)).clamp(lo, hi).toArray,
        "NDArray[Float]" -> NDArray(f, Array(n)).clamp(loF, hiF).toArray.map(_.toDouble),
        "Matrix[Double]" -> Matrix(d, n, 1).clamp(lo, hi).raw,
        "Matrix[Float]" -> Matrix(f, n, 1).clamp(loF, hiF).raw.map(_.toDouble)
      )
      for (name, got) <- results do
        assertEquals(got.length, n, name)
        assert(got.forall(_.isNaN), s"$name, n=$n, bounds ($lo, $hi): ${got.toList}")
      end for
    end for
  }

  test("clampMin and clampMax with a NaN bound give NaN, wherever the element is") {
    val pool = Array(-5.0, 1.0, 2.5, 7.0, Double.NaN, Double.PositiveInfinity, Double.NegativeInfinity)
    for n <- 0 to 40 do
      val d = Array.tabulate(n)(i => pool((i * 3 + n) % pool.length))
      val f = d.map(_.toFloat)
      val results = List(
        "Double clampMin" -> d.clampMin(Double.NaN),
        "Double minClamp" -> d.minClamp(Double.NaN),
        "Double clampMax" -> d.clampMax(Double.NaN),
        "Double maxClamp" -> d.maxClamp(Double.NaN),
        "Float clampMin" -> f.clampMin(Float.NaN).map(_.toDouble),
        "Float minClamp" -> f.minClamp(Float.NaN).map(_.toDouble),
        "Float clampMax" -> f.clampMax(Float.NaN).map(_.toDouble),
        "Float maxClamp" -> f.maxClamp(Float.NaN).map(_.toDouble)
      )
      for (name, got) <- results do
        assertEquals(got.length, n, name)
        assert(got.forall(_.isNaN), s"$name, n=$n: ${got.toList}")
      end for
    end for
  }

end ClampSuite
