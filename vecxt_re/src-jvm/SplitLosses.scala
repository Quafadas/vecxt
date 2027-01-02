package vecxt_re

import java.util.stream.IntStream

object SplitLosses:
  extension (tower: Tower)
    /** High-performance SIMD optimized version for small number of layers (1 -5) and large number of claims.
      *
      * `years` must be sorted ascending (non-decreasing): the aggregate terms are applied per contiguous run of a year,
      * so an unsorted year would be split into several runs. Throws IllegalArgumentException otherwise.
      *
      * @param years
      * @param losses
      * @param bc
      * @return
      */
    def splitAmntFast(years: Array[Int], losses: Array[Double]): (
        ceded: Array[Double],
        retained: Array[Double],
        splits: IndexedSeq[(layer: Layer, cededToLayer: Array[Double])]
    ) =
      assert(years.length == losses.length)

      // Once, up front: a throw from inside processLayer would surface wrapped in ExecutionException when parallel.
      if !SplitKernels.isSorted(years) then
        var k = 1
        while years(k) >= years(k - 1) do k += 1
        end while
        throw IllegalArgumentException(
          s"splitAmntFast requires years sorted ascending; years($k) = ${years(k)} < years(${k - 1}) = ${years(k - 1)}"
        )
      end if

      if losses.isEmpty then (Array.empty[Double], Array.empty[Double], tower.layers.map(_ -> Array.empty[Double]))
      else

        val layers = tower.layers
        val numLosses = losses.length
        val numLayers = layers.length

        // Per-layer splits (column major) and totals
        val cededSplits = new Array[Array[Double]](numLayers)
        val retained = new Array[Double](numLosses)
        val ceded = new Array[Double](numLosses)

        def processLayer(layerIdx: Int): Unit =
          cededSplits(layerIdx) = cededToLayer(layers(layerIdx), years, losses)

        /** Benchmarking 15.01.2026
          *
          * If there is only one layer, no point paying the setup cost of parralism.
          *
          * if there is only a small number of losses to process, then benchmarking suggests that the L1 cache keeps
          * everything in memory and crushes the setup and teardown costs of parrallism
          *
          * So parrallism only helps, in the case where we have a reasonably large number of losses and more than one
          * layer...
          */
        (numLosses, numLayers) match
          case (_, 0)                => () // empty tower: nothing ceded
          case (_, 1)                => processLayer(0)
          case (nl, _) if nl < 50000 =>
            var i = 0
            while i < numLayers do
              processLayer(i)
              i += 1
            end while
          case _ =>
            // Runs on the shared ForkJoinPool: no thread creation per call, the calling thread takes part, and an
            // exception from a layer is rethrown as is (not wrapped in ExecutionException).
            IntStream.range(0, numLayers).parallel().forEach(idx => processLayer(idx))
        end match

        SplitKernels.totals(cededSplits, losses, ceded, retained)

        (ceded, retained, layers.zip(cededSplits))
      end if
  end extension

  /** The part of each loss that goes to `layer`, as a new array. */
  private def cededToLayer(layer: Layer, years: Array[Int], losses: Array[Double]): Array[Double] =
    if layer.aggLimit.isEmpty && layer.aggRetention.isEmpty then
      // No aggregate terms, so the running totals of each year would cancel out (adding only rounding).
      occurrence(layer, losses, layer.share)
    else
      // The share applies to what is left after the aggregate terms.
      val hasOccurrenceTerms = layer.occLimit.isDefined || layer.occRetention.isDefined
      val in = if hasOccurrenceTerms then occurrence(layer, losses, 1.0) else losses
      val out = if hasOccurrenceTerms then in else new Array[Double](losses.length)
      aggregate(layer, years, in, out)
      out

  private def occurrence(layer: Layer, losses: Array[Double], share: Double): Array[Double] =
    import DeductibleType.*
    val out = new Array[Double](losses.length)
    (layer.occRetention, layer.occLimit) match
      case (None, None)      => SplitKernels.scale(losses, out, share)
      case (None, Some(lim)) => SplitKernels.limit(losses, out, lim, share)
      case (Some(ret), None) =>
        layer.occType match
          case Retention        => SplitKernels.retention(losses, out, ret, share)
          case Franchise        => SplitKernels.franchise(losses, out, ret, share)
          case ReverseFranchise => SplitKernels.reverseFranchise(losses, out, ret, share)
      case (Some(ret), Some(lim)) =>
        layer.occType match
          case Retention        => SplitKernels.retentionAndLimit(losses, out, ret, lim, share)
          case Franchise        => SplitKernels.franchiseAndLimit(losses, out, ret, lim, share)
          case ReverseFranchise => SplitKernels.reverseFranchiseAndLimit(losses, out, ret, lim, share)
    end match
    out
  end occurrence

  private def aggregate(layer: Layer, years: Array[Int], in: Array[Double], out: Array[Double]): Unit =
    import DeductibleType.*
    val share = layer.share
    (layer.aggRetention, layer.aggLimit) match
      case (None, None)      => SplitKernels.scale(in, out, share)
      case (None, Some(lim)) => SplitKernels.aggLimit(years, in, out, lim, share)
      case (Some(ret), None) =>
        layer.aggType match
          case Retention        => SplitKernels.aggRetention(years, in, out, ret, share)
          case Franchise        => SplitKernels.aggFranchise(years, in, out, ret, share)
          case ReverseFranchise => SplitKernels.aggReverseFranchise(years, in, out, ret, share)
      case (Some(ret), Some(lim)) =>
        layer.aggType match
          case Retention        => SplitKernels.aggRetentionAndLimit(years, in, out, ret, lim, share)
          case Franchise        => SplitKernels.aggFranchiseAndLimit(years, in, out, ret, lim, share)
          case ReverseFranchise => SplitKernels.aggReverseFranchiseAndLimit(years, in, out, ret, lim, share)
    end match
  end aggregate
end SplitLosses
