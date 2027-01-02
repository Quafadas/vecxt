package vecxt_re

import vecxt.annotations.AllocFree
import vecxt.annotations.HotPath

import jdk.incubator.vector.DoubleVector
import jdk.incubator.vector.IntVector
import jdk.incubator.vector.VectorOperators

/** The loops behind [[SplitLosses.splitAmntFast]].
  *
  * The species are fields of this object, and must stay so. As a method parameter, C2 cannot treat a species as a
  * constant, and then each vector may be an object on the heap.
  *
  * There is one method for each combination of terms, so the terms are plain `Double`s and nothing is decided inside a
  * loop. Each reads `in` and writes `out`, which may be the same array, and applies `share` last. A share of 1 changes
  * nothing.
  */
private[vecxt_re] object SplitKernels:

  private final val spd = DoubleVector.SPECIES_PREFERRED
  private final val spdl = spd.length()
  private final val spi = IntVector.SPECIES_PREFERRED
  private final val spil = spi.length()

  /** The number of elements that `totals` adds up at a time: small enough for the running sum to stay in L1. */
  private final val Block = 1024

  // `inline` for the closures: each kernel is then a loop of its own, with no call per element.
  private inline def eachLoss(in: Array[Double], out: Array[Double])(
      inline vector: DoubleVector => DoubleVector
  )(inline scalar: Double => Double): Unit =
    val n = in.length
    val bound = spd.loopBound(n)
    var i = 0
    while i < bound do
      vector(DoubleVector.fromArray(spd, in, i)).intoArray(out, i)
      i += spdl
    end while
    while i < n do
      out(i) = scalar(in(i))
      i += 1
    end while
  end eachLoss

  // ── Occurrence terms, which apply to each loss by itself ───────────────────

  @AllocFree
  @HotPath
  def scale(in: Array[Double], out: Array[Double], share: Double): Unit =
    eachLoss(in, out)(_.mul(share))(_ * share)

  @AllocFree
  @HotPath
  def limit(in: Array[Double], out: Array[Double], lim: Double, share: Double): Unit =
    eachLoss(in, out)(_.min(lim).mul(share))(x => math.min(x, lim) * share)

  @AllocFree
  @HotPath
  def retention(in: Array[Double], out: Array[Double], ret: Double, share: Double): Unit =
    eachLoss(in, out)(_.sub(ret).max(0.0).mul(share))(x => math.max(x - ret, 0.0) * share)

  @AllocFree
  @HotPath
  def retentionAndLimit(in: Array[Double], out: Array[Double], ret: Double, lim: Double, share: Double): Unit =
    eachLoss(in, out)(_.sub(ret).max(0.0).min(lim).mul(share))(x => math.min(math.max(x - ret, 0.0), lim) * share)

  // Franchise (see DeductibleType): nothing until the loss reaches the franchise point (x >= ret), then the full loss,
  // capped at limit + franchise point. Must agree with rpt.franchiseFunction and Layer.cap.
  @AllocFree
  @HotPath
  def franchise(in: Array[Double], out: Array[Double], ret: Double, share: Double): Unit =
    eachLoss(in, out)(v => DoubleVector.zero(spd).blend(v, v.compare(VectorOperators.GE, ret)).mul(share))(x =>
      (if x >= ret then x else 0.0) * share
    )

  @AllocFree
  @HotPath
  def franchiseAndLimit(in: Array[Double], out: Array[Double], ret: Double, lim: Double, share: Double): Unit =
    val maxPay = lim + ret
    eachLoss(in, out)(v => DoubleVector.zero(spd).blend(v.min(maxPay), v.compare(VectorOperators.GE, ret)).mul(share))(
      x => (if x >= ret then math.min(x, maxPay) else 0.0) * share
    )
  end franchiseAndLimit

  @AllocFree
  @HotPath
  def reverseFranchise(in: Array[Double], out: Array[Double], ret: Double, share: Double): Unit =
    eachLoss(in, out)(v => DoubleVector.zero(spd).blend(v, v.compare(VectorOperators.LE, ret)).mul(share))(x =>
      (if x <= ret then x else 0.0) * share
    )

  @AllocFree
  @HotPath
  def reverseFranchiseAndLimit(in: Array[Double], out: Array[Double], ret: Double, lim: Double, share: Double): Unit =
    eachLoss(in, out)(v => DoubleVector.zero(spd).blend(v, v.compare(VectorOperators.LE, ret)).min(lim).mul(share))(x =>
      math.min(if x <= ret then x else 0.0, lim) * share
    )

  // ── Aggregate terms, which apply to the running total of each year ─────────

  /** Applies `terms` to the running total of each year, and gives each loss the amount by which the result rose.
    *
    * One pass: the running total and the previous result are all that carries over from one loss to the next. Not
    * vectorised, because each total needs the one before it.
    */
  private inline def eachYear(years: Array[Int], in: Array[Double], out: Array[Double], share: Double)(
      inline terms: Double => Double
  ): Unit =
    val n = in.length
    var i = 0
    while i < n do
      val year = years(i)
      var total = in(i)
      var before = terms(total)
      out(i) = before * share
      i += 1
      while i < n && years(i) == year do
        total += in(i)
        val after = terms(total)
        out(i) = (after - before) * share
        before = after
        i += 1
      end while
    end while
  end eachYear

  @AllocFree
  @HotPath
  def aggLimit(years: Array[Int], in: Array[Double], out: Array[Double], lim: Double, share: Double): Unit =
    eachYear(years, in, out, share)(x => math.min(x, lim))

  @AllocFree
  @HotPath
  def aggRetention(years: Array[Int], in: Array[Double], out: Array[Double], ret: Double, share: Double): Unit =
    eachYear(years, in, out, share)(x => math.max(x - ret, 0.0))

  @AllocFree
  @HotPath
  def aggRetentionAndLimit(
      years: Array[Int],
      in: Array[Double],
      out: Array[Double],
      ret: Double,
      lim: Double,
      share: Double
  ): Unit =
    eachYear(years, in, out, share)(x => math.min(math.max(x - ret, 0.0), lim))

  @AllocFree
  @HotPath
  def aggFranchise(years: Array[Int], in: Array[Double], out: Array[Double], ret: Double, share: Double): Unit =
    eachYear(years, in, out, share)(x => if x >= ret then x else 0.0)

  @AllocFree
  @HotPath
  def aggFranchiseAndLimit(
      years: Array[Int],
      in: Array[Double],
      out: Array[Double],
      ret: Double,
      lim: Double,
      share: Double
  ): Unit =
    val maxPay = lim + ret
    eachYear(years, in, out, share)(x => if x >= ret then math.min(x, maxPay) else 0.0)
  end aggFranchiseAndLimit

  @AllocFree
  @HotPath
  def aggReverseFranchise(years: Array[Int], in: Array[Double], out: Array[Double], ret: Double, share: Double): Unit =
    eachYear(years, in, out, share)(x => if x <= ret then x else 0.0)

  @AllocFree
  @HotPath
  def aggReverseFranchiseAndLimit(
      years: Array[Int],
      in: Array[Double],
      out: Array[Double],
      ret: Double,
      lim: Double,
      share: Double
  ): Unit =
    eachYear(years, in, out, share)(x => math.min(if x <= ret then x else 0.0, lim))

  // ── The rest of the split ──────────────────────────────────────────────────

  /** Whether `years` never decreases. */
  @AllocFree
  @HotPath
  def isSorted(years: Array[Int]): Boolean =
    val n = years.length
    var sorted = true
    var i = 1
    while sorted && i <= n - spil do
      sorted = !IntVector
        .fromArray(spi, years, i)
        .compare(VectorOperators.LT, IntVector.fromArray(spi, years, i - 1))
        .anyTrue()
      i += spil
    end while
    while sorted && i < n do
      sorted = years(i) >= years(i - 1)
      i += 1
    end while
    sorted
  end isSorted

  /** Adds up the layers into `ceded`, which must hold zeros, and puts what is left of `losses` in `retained`.
    *
    * Works through the losses a block at a time. A vector holding the sum over the layers, which looks simpler, was one
    * heap object per step: C2 did not keep it in a register across the loop over the layers.
    */
  @AllocFree
  def totals(
      splits: Array[Array[Double]],
      losses: Array[Double],
      ceded: Array[Double],
      retained: Array[Double]
  ): Unit =
    val n = losses.length
    var from = 0
    while from < n do
      val until = math.min(n, from + Block)
      var layer = 0
      while layer < splits.length do
        addRun(splits(layer), ceded, from, until)
        layer += 1
      end while
      subtractRun(losses, ceded, retained, from, until)
      from = until
    end while
  end totals

  /** `total += x`, for the elements from `from` up to `until`. */
  @AllocFree
  @HotPath
  private def addRun(x: Array[Double], total: Array[Double], from: Int, until: Int): Unit =
    val bound = from + spd.loopBound(until - from)
    var i = from
    while i < bound do
      DoubleVector.fromArray(spd, total, i).add(DoubleVector.fromArray(spd, x, i)).intoArray(total, i)
      i += spdl
    end while
    while i < until do
      total(i) += x(i)
      i += 1
    end while
  end addRun

  /** `out = x - y`, for the elements from `from` up to `until`. */
  @AllocFree
  @HotPath
  private def subtractRun(x: Array[Double], y: Array[Double], out: Array[Double], from: Int, until: Int): Unit =
    val bound = from + spd.loopBound(until - from)
    var i = from
    while i < bound do
      DoubleVector.fromArray(spd, x, i).sub(DoubleVector.fromArray(spd, y, i)).intoArray(out, i)
      i += spdl
    end while
    while i < until do
      out(i) = x(i) - y(i)
      i += 1
    end while
  end subtractRun

end SplitKernels
