package vecxt

import all.*

class StatsSuite extends munit.FunSuite:

  // .yes

  test("sample covariance") {
    // Sample version
    // https://corporatefinanceinstitute.com/resources/data-science/covariance/

    val vector1 = Array[Double](1692.0, 1978.0, 1884.0, 2151.0, 2519.0)
    val vector2 = Array[Double](68.0, 102.0, 110.0, 112.0, 154.0)

    val result = vector1.covariance(vector2)

    assertEqualsDouble(result, 9107.3, 0.001)
  }

  test("covariance of fewer than two pairs is NaN") {
    assert(Array.empty[Double].covariance(Array.empty[Double]).isNaN, "Double, empty")
    assert(Array.empty[Float].covariance(Array.empty[Float]).isNaN, "Float, empty")
    assert(Array(3.0).covariance(Array(4.0)).isNaN, "Double, one pair")
    assert(Array(3.0f).covariance(Array(4.0f)).isNaN, "Float, one pair")
  }

  test("covariance of arrays with different lengths throws") {
    val short = Array(1.0, 2.0, 3.0)
    val long = Array(1.0, 2.0, 3.0, 4.0)
    for (a, b) <- Seq((short, long), (long, short), (Array.empty[Double], short), (short, Array.empty[Double])) do
      intercept[VectorDimensionMismatch](a.covariance(b))
      intercept[VectorDimensionMismatch](a.map(_.toFloat).covariance(b.map(_.toFloat)))
    end for
  }

  test("sum") {
    val v = Array[Double](1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0)
    assertEqualsDouble(v.sum, 55.0, 0.001)
  }

  test("sample variance and std") {
    val v = Array[Double](2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0)
    assertEqualsDouble(v.variance(VarianceMode.Sample), 4.571429, 0.00001)
    assertEqualsDouble(v.stdDev(VarianceMode.Sample), 2.13809, 0.00001)
  }

  test("variance of an empty array is NaN in both modes, and of a single value only in Sample mode") {
    for mode <- VarianceMode.values do
      val d = Array.empty[Double]
      val f = Array.empty[Float]
      val i = Array.empty[Int]
      assert(d.meanAndVariance(mode).variance.isNaN, s"Double meanAndVariance $mode")
      assert(f.meanAndVariance(mode).variance.isNaN, s"Float meanAndVariance $mode")
      assert(i.meanAndVariance(mode).variance.isNaN, s"Int meanAndVariance $mode")
      assert(d.variance(mode).isNaN, s"Double variance $mode")
      assert(f.variance(mode).isNaN, s"Float variance $mode")
      assert(i.variance(mode).isNaN, s"Int variance $mode")
      assert(d.std(mode).isNaN, s"Double std $mode")
      assert(f.std(mode).isNaN, s"Float std $mode")
      assert(i.std(mode).isNaN, s"Int std $mode")
    end for

    assert(Array(3.0).variance(VarianceMode.Sample).isNaN)
    assert(Array(3.0f).variance(VarianceMode.Sample).isNaN)
    assert(Array(3).variance(VarianceMode.Sample).isNaN)
    assertEquals(Array(3.0).variance(VarianceMode.Population), 0.0)
    assertEquals(Array(3.0f).variance(VarianceMode.Population), 0.0f)
    assertEquals(Array(3).variance(VarianceMode.Population), 0.0)
  }

  test("elementRanks") {

    assertVecEquals(
      Array.tabulate[Double](10)((i: Int) => 11.0 - i).elementRanks,
      Array[Double](10, 9, 8, 7, 6, 5, 4, 3, 2, 1)
    )
    assertVecEquals(
      Array.fill[Double](5)(42.0).elementRanks,
      Array[Double](3, 3, 3, 3, 3)
    )
    assertVecEquals(
      Array[Double](1, 2, 2, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 5).elementRanks,
      Array[Double](1, 2.5, 2.5, 5, 5, 5, 8.5, 8.5, 8.5, 8.5, 13, 13, 13, 13, 13)
    )
    assertVecEquals(
      Array[Double](1, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 4, 4, 5).elementRanks,
      Array[Double](3, 3, 3, 3, 3, 7.5, 7.5, 7.5, 7.5, 11, 11, 11, 13.5, 13.5, 15)
    )
    assertEquals(Array.empty[Double].elementRanks.length, 0)
  }

  test("elementRanks matches a count of smaller and equal elements") {
    val rand = new scala.util.Random(1)
    // Around the insertion sort's run length and its multiples, with many ties and with few.
    for n <- Seq(1, 2, 15, 16, 17, 31, 32, 33, 47, 48, 49, 64, 65, 100, 257); distinct <- Seq(3, 1000) do
      val v = Array.fill(n)((rand.nextInt(distinct) - distinct / 2) / 4.0)
      val expected = v.map(x => v.count(_ < x) + (v.count(_ == x) + 1) / 2.0)
      assertVecEquals(v.elementRanks, expected)
      assertEquals(v.map(_.toFloat).elementRanks.toSeq, expected.map(_.toFloat).toSeq, s"Float, n=$n")
      assertVecEquals(v.sorted.elementRanks, expected.sorted)
      assertVecEquals(v.sorted.reverse.elementRanks, expected.sorted.reverse)
    end for
  }

  test("elementRanks of NaN, infinities and signed zeros") {
    val inf = Double.PositiveInfinity
    val v = Array(Double.NaN, 0.0, inf, -0.0, -inf, Double.NaN, inf)
    val expected = Array(6.0, 2.5, 4.5, 2.5, 1.0, 7.0, 4.5)
    assertVecEquals(v.elementRanks, expected)
    assertEquals(v.map(_.toFloat).elementRanks.toSeq, expected.map(_.toFloat).toSeq)
    assertVecEquals(Array.fill(3)(Double.NaN).elementRanks, Array(1.0, 2.0, 3.0))
  }

  test("elementRanks leaves its input alone") {
    val v = Array(3.0, 1.0, 2.0)
    v.elementRanks
    assertVecEquals(v, Array(3.0, 1.0, 2.0))
  }

  test("pearson correlation coefficient") {
    // https://www.statisticshowto.com/probability-and-statistics/correlation-coefficient-formula/
    val v1 = Array[Double](43.0, 21.0, 25.0, 42.0, 57.0, 59.0)
    val v2 = Array[Double](99.0, 65.0, 79.0, 75.0, 87.0, 81.0)
    assertEqualsDouble(v1.pearsonCorrelationCoefficient(v2), 0.529809, 0.0001)

  }

  test("pearson correlation coefficient is shift invariant") {
    // r is unchanged by adding a constant. The one-pass `n·Σxy − Σx·Σy` form cancels catastrophically once the offset
    // is large relative to the spread: on this data it gave 0.5231 at 1e8, and NaN on noisier data.
    val v1 = Array[Double](43.0, 21.0, 25.0, 42.0, 57.0, 59.0)
    val v2 = Array[Double](99.0, 65.0, 79.0, 75.0, 87.0, 81.0)
    for offset <- Seq(1e6, 1e8, 1e10) do
      assertEqualsDouble(
        (v1 + offset).pearsonCorrelationCoefficient(v2 + offset),
        0.529809,
        0.0001,
        clue = s"offset $offset"
      )
    end for
  }

  test("pearson correlation coefficient does not depend on the scale of either array") {
    // Spans both sides of the switch to rescaling. Seven elements, so that the unrolled loops and their tails both run.
    val x = Array[Double](43.0, 21.0, 25.0, 42.0, 57.0, 59.0, 30.0)
    val y = Array[Double](99.0, 65.0, 79.0, 75.0, 87.0, 81.0, 70.0)
    val expected = x.pearsonCorrelationCoefficient(y)
    val scales = Seq(1e-300, 1e-200, 1e-162, 1e-90, 1e-71, 1e-69, 1.0, 1e67, 1e70, 1e80, 1e155, 1e200, 1e306)
    for s1 <- scales; s2 <- scales do
      val a = x * s1
      val b = y * s2
      assertEqualsDouble(a.pearsonCorrelationCoefficient(b), expected, 1e-13, s"scales $s1, $s2")
      assertEqualsDouble(a.pearsonCorrelationCoefficient(b * -1.0), -expected, 1e-13, s"scales $s1, -$s2")
      assertEqualsDouble(a.pearsonCorrelationCoefficient(a), 1.0, 1e-13, s"scale $s1")
    end for
  }

  test("pearson correlation coefficient of the smallest and largest doubles") {
    for x <- Seq(Double.MinPositiveValue, Double.MaxValue) do
      val a = Array(x, -x, x, -x)
      assertEqualsDouble(a.pearsonCorrelationCoefficient(a), 1.0, 1e-14)
      assertEqualsDouble(a.pearsonCorrelationCoefficient(Array(1.0, 2.0, 1.0, 2.0)), -1.0, 1e-14)
      // The sum overflows, or the spread is a single subnormal.
      assertEqualsDouble(Array(x, x, 0.0).pearsonCorrelationCoefficient(Array(1.0, 1.0, 0.0)), 1.0, 1e-14)
    end for
  }

  test("pearson correlation coefficient is shift invariant at extreme scales") {
    // Rescaling must be exact: a rounded factor would disturb the low bits that hold the spread.
    val x = Array[Double](43.0, 21.0, 25.0, 42.0, 57.0, 59.0) + 1e10
    val y = Array[Double](99.0, 65.0, 79.0, 75.0, 87.0, 81.0) + 1e10
    val expected = x.pearsonCorrelationCoefficient(y)
    for s <- Seq(Math.pow(2, -600), Math.pow(2, 600)) do
      assertEqualsDouble((x * s).pearsonCorrelationCoefficient(y * s), expected, 1e-13, s"scale $s")
    end for
  }

  test("pearson correlation coefficient is NaN without spread, and for NaN and infinite elements") {
    val ok = Array(1.0, 2.0, 4.0)
    assert(Array.empty[Double].pearsonCorrelationCoefficient(Array.empty[Double]).isNaN)
    assert(Array(1.0).pearsonCorrelationCoefficient(Array(2.0)).isNaN)
    for bad <- Seq(
        Array(0.0, 0.0, 0.0),
        Array(3.0, 3.0, 3.0),
        Array(1e200, 1e200, 1e200),
        Array(1e-200, 1e-200, 1e-200),
        Array(1.0, Double.NaN, 2.0),
        Array(1.0, Double.PositiveInfinity, 2.0),
        Array(Double.NegativeInfinity, 1e200, 2.0)
      )
    do
      assert(bad.pearsonCorrelationCoefficient(ok).isNaN, bad.mkString(","))
      assert(ok.pearsonCorrelationCoefficient(bad).isNaN, bad.mkString(","))
    end for
  }

  test("element rank") {
    val v = Array[Double](1.0, 5.0, 3.0, 6.0, 1.0, 5.0)
    /*
      1.0 is the first, but has as tied rank. Take the average - 1.5
     */
    assertVecEquals(
      v.elementRanks,
      Array[Double](1.5, 4.5, 3.0, 6.0, 1.5, 4.5)
    )
  }

  test("spearmans rank") {
    // https://statistics.laerd.com/statistical-guides/spearmans-rank-order-correlation-statistical-guide-2.php
    val v1 = Array[Double](56.0, 75.0, 45.0, 71.0, 62.0, 64.0, 58.0, 80.0, 76.0, 61.0)
    val v2 = Array[Double](66.0, 70.0, 40.0, 60.0, 65.0, 56.0, 59.0, 77.0, 67.0, 63.0)
    assertEqualsDouble(v1.spearmansRankCorrelation(v2), 0.6727, 0.001)

    // https://en.wikipedia.org/wiki/Spearman%27s_rank_correlation_coefficient

    val v3 = Array[Double](86.0, 97.0, 99.0, 100.0, 101.0, 103.0, 106.0, 110.0, 112.0, 113.0)
    val v4 = Array[Double](2, 20.0, 28.0, 27.0, 50.0, 29.0, 7.0, 17.0, 6.0, 12.0)
    assertEqualsDouble(-0.1757575, v3.spearmansRankCorrelation(v4), 0.000001)
  }

  test("dot product") {
    val v1 = Array[Double](1.0, 2.0, 3.0)
    val v2 = Array[Double](4.0, 5.0, 6.0)
    assertEqualsDouble(v1.dot(v2), 32.0, 0.0001)
  }

  // https://www.learndatasci.com/glossary/cosine-similarity/
  test("cosine similarity") {
    val v1 = Array[Double](1.0, 1, 1, 1, 1, 0, 0)
    val v2 = Array[Double](0.0, 0, 1.0, 1.0, 0, 1.0, 1.0)
    assertEqualsDouble(cosineSimilarity(v1, v2), 0.44721, 0.0001)
  }

  test("dot of empty arrays is zero") {
    assertEquals(Array.empty[Double].dot(Array.empty[Double]), 0.0)
  }

  test("cosine similarity is NaN for empty, all-zero, NaN and infinite vectors") {
    val ok = Array(1.0, 2.0)
    assert(cosineSimilarity(Array.empty[Double], Array.empty[Double]).isNaN)
    for bad <- Seq(Array(0.0, 0.0), Array(Double.NaN, 1.0), Array(0.0, Double.NaN), Array(Double.PositiveInfinity, 1.0))
    do
      assert(cosineSimilarity(bad, ok).isNaN, bad.mkString(","))
      assert(cosineSimilarity(ok, bad).isNaN, bad.mkString(","))
    end for
  }

  test("cosine similarity does not depend on the scale of either vector") {
    // Spans both sides of the switch to rescaling, at 1e-140 and 1e140.
    val scales = Seq(1e-300, 1e-200, 1e-162, 1e-155, 1e-141, 1e-139, 1.0, 1e139, 1e141, 1e155, 1e200, 1e307)
    for s1 <- scales; s2 <- scales do
      val a = Array(3.0 * s1, 4.0 * s1)
      def check(x: Double, y: Double, expected: Double) =
        assertEqualsDouble(cosineSimilarity(a, Array(x * s2, y * s2)), expected, 1e-14, s"scales $s1, $s2")
      check(3.0, 4.0, 1.0)
      check(4.0, 3.0, 0.96)
      check(-4.0, 3.0, 0.0)
      check(-3.0, -4.0, -1.0)
    end for
  }

  test("cosine similarity of the smallest and largest doubles") {
    for x <- Seq(Double.MinPositiveValue, Double.MaxValue) do
      assertEqualsDouble(cosineSimilarity(Array(x, 0.0), Array(x, 0.0)), 1.0, 1e-14)
      assertEqualsDouble(cosineSimilarity(Array(x, x), Array(x, 0.0)), Math.sqrt(0.5), 1e-14)
    end for
  }

  // Lengths 1..40 span every vector-body / scalar-tail split for 2-, 4- and 8-lane species with 4 accumulators.
  test("max and min find the extremum at every position, Double and Float") {
    for
      n <- 1 to 40
      k <- 0 until n
    do
      val base = Array.tabulate(n)(i => ((i * 37) % 23 - 11).toDouble)
      val hi = base.clone()
      hi(k) = 1000.0
      val lo = base.clone()
      lo(k) = -1000.0
      assertEquals(hi.max, 1000.0, s"Double max n=$n k=$k")
      assertEquals(lo.min, -1000.0, s"Double min n=$n k=$k")
      assertEquals(hi.map(_.toFloat).max, 1000.0f, s"Float max n=$n k=$k")
      assertEquals(lo.map(_.toFloat).min, -1000.0f, s"Float min n=$n k=$k")
    end for
  }

end StatsSuite
