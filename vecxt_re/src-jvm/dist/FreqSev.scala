package vecxt_re

import java.time.LocalDate
import java.time.temporal.ChronoUnit

import vecxt.all.*

import io.circe.Decoder
import io.circe.DecodingFailure
import io.circe.Encoder
import io.circe.Json
import io.circe.syntax.*

/** Collective risk model: a claim-count (frequency) distribution paired with a per-claim severity distribution.
  *
  * The aggregate loss is $S = \sum_{i=1}^{N} X_i$ with $N$ drawn from `frequency` and the $X_i$ iid from `severity`.
  *
  * Serialises to JSON with only the distribution parameters; the frequency carries a `"type"` discriminator so the
  * Poisson / Negative Binomial choice survives a round trip:
  * {{{
  * {
  *   "frequency": {"type": "NegativeBinomial", "a": 2.0, "b": 0.5},
  *   "severity": {"empirical": {"values": [...], "weights": [...]}, "mixingPoint": 1e6, "paretoShape": 1.8}
  * }
  * }}}
  *
  * @param frequency
  *   The claim-count distribution
  * @param severity
  *   The per-claim loss distribution
  */
case class FreqSev(frequency: Poisson | NegativeBinomial, severity: Mixed):

  /** Expected aggregate loss, $E[S] = E[N] \, E[X]$. */
  def mean: Double = frequency.mean * severity.mean

  /** Aggregate loss variance, $Var(S) = E[N] \, Var(X) + Var(N) \, E[X]^2$. Infinite when the severity variance is. */
  def variance: Double =
    val ex = severity.mean
    frequency.mean * severity.variance + frequency.variance * ex * ex
  end variance

  /** Simulate the individual losses of a single period. */
  def draw: Array[Double] =
    val n = frequency.draw
    val out = new Array[Double](n)
    var i = 0
    while i < n do
      out(i) = severity.draw
      i += 1
    end while
    out
  end draw

  /** Simulate the aggregate loss of a single period. */
  def drawAggregate: Double =
    val n = frequency.draw
    var total = 0.0
    var i = 0
    while i < n do
      total += severity.draw
      i += 1
    end while
    total
  end drawAggregate

  /** Simulate `numberIterations` one-year periods as a [[Scenarr]], ready for the reinsurance calculations (e.g.
    * `tower.splitScenarioAmounts`).
    *
    *   1. For each iteration, draw the number of claims from `frequency`.
    *   1. For each claim, draw a severity.
    *   1. For each claim, draw a day of occurrence, uniform over the year starting at `day1` (0-based: day 0 is
    *      `day1`).
    *   1. Unfold the claim counts into a contiguous iteration column (1-based), e.g. counts `[2, 0, 1]` become
    *      iterations `[1, 1, 3]`.
    *
    * Days are sorted within each iteration so the result is sorted by iteration then day.
    *
    * The frequency is taken to count claims in excess of `threshold`, so every drawn severity must exceed it. Claims
    * are never dropped (that would understate the frequency); an `IllegalStateException` is thrown if any severity draw
    * is at or below `threshold`.
    *
    * {{{
    * val scenarr = freqSev.drawScenarr(numberIterations = 10000, day1 = LocalDate.of(2026, 1, 1), name = "property")
    * }}}
    *
    * @param numberIterations
    *   Number of simulated years
    * @param day1
    *   The first day of the simulated year
    * @param name
    *   Name of the resulting Scenarr
    * @param threshold
    *   Reporting threshold; the severity must only generate losses strictly above it
    */
  def drawScenarr(
      numberIterations: Int,
      day1: LocalDate = LocalDate.of(2019, 1, 1),
      name: String = "",
      threshold: Double = 0d
  ): Scenarr =
    require(numberIterations > 0, s"numberIterations must be > 0, got $numberIterations")
    require(threshold >= 0d, s"threshold must be >= 0, got $threshold")
    val daysInYear = ChronoUnit.DAYS.between(day1, day1.plusYears(1)).toInt
    val rng = scala.util.Random()

    // 1. number of claims per iteration
    val claimCounts = new Array[Int](numberIterations)
    var c = 0
    while c < numberIterations do
      claimCounts(c) = frequency.draw
      c += 1
    end while
    val numClaims = claimCounts.sumSIMD

    // 2. a severity per claim
    val amounts = new Array[Double](numClaims)
    c = 0
    while c < numClaims do
      amounts(c) = severity.draw
      c += 1
    end while

    // 3. a uniform day per claim
    val days = new Array[Int](numClaims)
    c = 0
    while c < numClaims do
      days(c) = rng.nextInt(daysInYear)
      c += 1
    end while

    // 4. unfold the counts into a contiguous, 1-based iteration column; sort days within each iteration
    val iterations = new Array[Int](numClaims)
    var start = 0
    var itr = 0
    while itr < numberIterations do
      val end = start + claimCounts(itr)
      java.util.Arrays.fill(iterations, start, end, itr + 1)
      java.util.Arrays.sort(days, start, end)
      start = end
      itr += 1
    end while

    // 5. the frequency counts claims in excess of the threshold, so every severity must exceed it. Dropping
    //    claims here would silently thin the frequency, so fail loudly instead. All claims exceed the threshold iff
    //    the smallest does: a single SIMD min-reduction. NaN propagates through the vector MIN, so it is caught too.
    val minAmount = amounts.minSIMD
    if !(minAmount > threshold) then
      throw new IllegalStateException(
        s"severity drew $minAmount, which is not above the threshold $threshold. The frequency counts claims in " +
          "excess of the threshold, so the severity distribution must only generate losses above it."
      )
    end if

    Scenarr.withGeneratedIds(
      iterations,
      days,
      amounts,
      numberIterations,
      threshold = threshold,
      day1 = day1,
      name = name,
      isSorted = true
    )
  end drawScenarr

end FreqSev

object FreqSev:

  private val PoissonTag = "Poisson"
  private val NegativeBinomialTag = "NegativeBinomial"

  /** Frequency codec: the distribution's own JSON plus a `"type"` discriminator. */
  given frequencyEncoder: Encoder[Poisson | NegativeBinomial] = Encoder.instance {
    case p: Poisson           => p.asJson.deepMerge(Json.obj("type" -> PoissonTag.asJson))
    case nb: NegativeBinomial => nb.asJson.deepMerge(Json.obj("type" -> NegativeBinomialTag.asJson))
  }

  given frequencyDecoder: Decoder[Poisson | NegativeBinomial] = Decoder.instance { c =>
    c.downField("type").as[String].flatMap {
      case PoissonTag          => c.as[Poisson]
      case NegativeBinomialTag => c.as[NegativeBinomial]
      case other               =>
        Left(
          DecodingFailure(
            s"unknown frequency type '$other', expected '$PoissonTag' or '$NegativeBinomialTag'",
            c.history
          )
        )
    }
  }

  given freqSevEncoder: Encoder[FreqSev] =
    Encoder.forProduct2[FreqSev, Poisson | NegativeBinomial, Mixed]("frequency", "severity")(fs =>
      (fs.frequency, fs.severity)
    )

  given freqSevDecoder: Decoder[FreqSev] =
    Decoder.forProduct2[FreqSev, Poisson | NegativeBinomial, Mixed]("frequency", "severity")(FreqSev.apply)

end FreqSev
