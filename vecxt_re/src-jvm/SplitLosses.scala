package vecxt_re

import java.util.stream.IntStream

import jdk.incubator.vector.DoubleVector
import jdk.incubator.vector.VectorOperators
import jdk.incubator.vector.VectorSpecies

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
      var k = 1
      while k < years.length do
        if years(k) < years(k - 1) then
          throw IllegalArgumentException(
            s"splitAmntFast requires years sorted ascending; years($k) = ${years(k)} < years(${k - 1}) = ${years(k - 1)}"
          )
        end if
        k += 1
      end while

      if losses.isEmpty then (Array.empty[Double], Array.empty[Double], tower.layers.map(_ -> Array.empty[Double]))
      else

        val layers = tower.layers
        val numLosses = losses.length
        val numLayers = layers.length

        // Per-layer splits (column major) and totals
        val cededSplits = new Array[Array[Double]](numLayers)
        var l = 0
        while l < numLayers do
          cededSplits(l) = losses.clone()
          l += 1
        end while
        val retained = new Array[Double](numLosses) // fully written in step 5
        val ceded = new Array[Double](numLosses)

        // SIMD species for vectorization
        val species = DoubleVector.SPECIES_PREFERRED
        val vectorSize = species.length()

        def processLayer(layerIdx: Int): Unit =
          val layer = layers(layerIdx)
          val col = cededSplits(layerIdx)

          // Occurrence layer
          layer.occType match
            case DeductibleType.Retention =>
              applyRetentionSIMD(col, 0, numLosses, layer.occLimit, layer.occRetention, species)
            case DeductibleType.Franchise =>
              applyFranchiseSIMD(col, 0, numLosses, layer.occLimit, layer.occRetention, species)
            case DeductibleType.ReverseFranchise =>
              applyReverseFranchise(col, 0, numLosses, layer.occLimit, layer.occRetention)
          end match

          if layer.aggLimit.isEmpty && layer.aggRetention.isEmpty then
            // No aggregate terms: every aggregate kernel is the identity, so the per-year cumulative sum and diff
            // would cancel out (adding only rounding). Two scalar passes saved.
            if layer.share != 1.0 then applyShareSIMD(col, 0, numLosses, layer.share, species)
            end if
          else
            // Cumulative sum within each year group using a single pass
            var i = 0
            var prevYear = -1
            var cumSum = 0.0
            while i < numLosses do
              if years(i) != prevYear then
                prevYear = years(i)
                cumSum = col(i)
              else cumSum += col(i)
              end if
              col(i) = cumSum
              i += 1
            end while

            // Aggregate terms, on the cumulative amounts
            layer.aggType match
              case DeductibleType.Retention =>
                applyRetentionSIMD(col, 0, numLosses, layer.aggLimit, layer.aggRetention, species)
              case DeductibleType.Franchise =>
                applyFranchiseSIMD(col, 0, numLosses, layer.aggLimit, layer.aggRetention, species)
              case DeductibleType.ReverseFranchise =>
                applyReverseFranchise(col, 0, numLosses, layer.aggLimit, layer.aggRetention)
            end match

            // Back to per-loss amounts (diff within year groups), with the share folded in: one pass instead of two
            val share = layer.share
            i = 0
            var prevVal = 0.0
            prevYear = -1
            while i < numLosses do
              val current = col(i)
              if years(i) != prevYear then
                prevYear = years(i)
                col(i) = current * share
              else col(i) = (current - prevVal) * share
              end if
              prevVal = current
              i += 1
            end while
          end if
        end processLayer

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

        // Step 5: total ceded per loss and retained (vectorized)
        val loopBound = species.loopBound(numLosses)
        var i = 0
        var layerIdx = 0
        while i < loopBound do
          var sumVector = DoubleVector.zero(species)
          layerIdx = 0
          while layerIdx < numLayers do
            val col = cededSplits(layerIdx)
            val v = DoubleVector.fromArray(species, col, i)
            sumVector = sumVector.add(v)
            layerIdx += 1
          end while

          sumVector.intoArray(ceded, i)
          val originalVector = DoubleVector.fromArray(species, losses, i)
          val retainedVector = originalVector.sub(sumVector)
          retainedVector.intoArray(retained, i)
          i += vectorSize
        end while

        // Tail loop
        while i < numLosses do
          var sum = 0.0
          layerIdx = 0
          while layerIdx < numLayers do
            sum += cededSplits(layerIdx)(i)
            layerIdx += 1
          end while
          ceded(i) = sum
          retained(i) = losses(i) - sum
          i += 1
        end while

        (ceded, retained, layers.zip(cededSplits))
      end if
  end extension

  private def applyRetentionSIMD(
      data: Array[Double],
      offset: Int,
      length: Int,
      limit: Option[Double],
      retention: Option[Double],
      species: VectorSpecies[java.lang.Double]
  ): Unit =
    val vectorSize = species.length()
    val loopBound = species.loopBound(length)

    (retention, limit) match
      case (Some(ret), Some(lim)) =>
        val retVector = DoubleVector.broadcast(species, ret)
        val limVector = DoubleVector.broadcast(species, lim)

        var i = 0
        while i < loopBound do
          val vector = DoubleVector.fromArray(species, data, offset + i)
          val afterRet = vector.sub(retVector).max(0.0)
          val result = afterRet.min(limVector)
          result.intoArray(data, offset + i)
          i += vectorSize
        end while

        // Handle remaining elements
        while i < length do
          val value = data(offset + i)
          data(offset + i) = math.min(math.max(value - ret, 0.0), lim)
          i += 1
        end while

      case (Some(ret), None) =>
        val retVector = DoubleVector.broadcast(species, ret)

        var i = 0
        while i < loopBound do
          val vector = DoubleVector.fromArray(species, data, offset + i)
          val result = vector.sub(retVector).max(0.0)
          result.intoArray(data, offset + i)
          i += vectorSize
        end while

        while i < length do
          val value = data(offset + i)
          data(offset + i) = math.max(value - ret, 0.0)
          i += 1
        end while

      case (None, Some(lim)) =>
        val limVector = DoubleVector.broadcast(species, lim)

        var i = 0
        while i < loopBound do
          val vector = DoubleVector.fromArray(species, data, offset + i)
          val result = vector.min(limVector)
          result.intoArray(data, offset + i)
          i += vectorSize
        end while

        while i < length do
          data(offset + i) = math.min(data(offset + i), lim)
          i += 1
        end while

      case (None, None) =>
      // No changes needed
    end match
  end applyRetentionSIMD

  private def applyFranchiseSIMD(
      data: Array[Double],
      offset: Int,
      length: Int,
      limit: Option[Double],
      retention: Option[Double],
      species: VectorSpecies[java.lang.Double]
  ): Unit =
    // Franchise (see DeductibleType): nothing until the loss reaches the franchise point (x >= ret), then the full
    // loss, capped at limit + franchise point. Must agree with rpt.franchiseFunction and Layer.cap.
    val vectorSize = species.length()
    val loopBound = species.loopBound(length)

    (retention, limit) match
      case (Some(ret), Some(lim)) =>
        val maxPay = lim + ret
        val retVector = DoubleVector.broadcast(species, ret)
        val maxPayVector = DoubleVector.broadcast(species, maxPay)
        val zeroVector = DoubleVector.zero(species)

        var i = 0
        while i < loopBound do
          val vector = DoubleVector.fromArray(species, data, offset + i)
          val mask = vector.compare(VectorOperators.GE, retVector)
          val result = vector.min(maxPayVector).blend(zeroVector, mask.not())
          result.intoArray(data, offset + i)
          i += vectorSize
        end while

        while i < length do
          val value = data(offset + i)
          data(offset + i) = if value >= ret then math.min(value, maxPay) else 0.0
          i += 1
        end while

      case (Some(ret), None) =>
        val retVector = DoubleVector.broadcast(species, ret)
        val zeroVector = DoubleVector.zero(species)

        var i = 0
        while i < loopBound do
          val vector = DoubleVector.fromArray(species, data, offset + i)
          val mask = vector.compare(VectorOperators.GE, retVector)
          val result = vector.blend(zeroVector, mask.not())
          result.intoArray(data, offset + i)
          i += vectorSize
        end while

        while i < length do
          val value = data(offset + i)
          data(offset + i) = if value >= ret then value else 0.0
          i += 1
        end while

      case (None, Some(lim)) =>
        val limVector = DoubleVector.broadcast(species, lim)

        var i = 0
        while i < loopBound do
          val vector = DoubleVector.fromArray(species, data, offset + i)
          val result = vector.min(limVector)
          result.intoArray(data, offset + i)
          i += vectorSize
        end while

        while i < length do
          data(offset + i) = math.min(data(offset + i), lim)
          i += 1
        end while

      case (None, None) =>
      // No changes needed
    end match
  end applyFranchiseSIMD

  private def applyReverseFranchise(
      data: Array[Double],
      offset: Int,
      length: Int,
      limit: Option[Double],
      retention: Option[Double]
  ): Unit =
    var i = 0
    while i < length do
      val value = data(offset + i)
      val afterRetention = retention match
        case None      => value
        case Some(ret) => if value <= ret then value else 0.0

      data(offset + i) = limit match
        case None      => afterRetention
        case Some(lim) => math.min(afterRetention, lim)

      i += 1
    end while
  end applyReverseFranchise

  private def applyShareSIMD(
      data: Array[Double],
      offset: Int,
      length: Int,
      share: Double,
      species: VectorSpecies[java.lang.Double]
  ): Unit =
    val vectorSize = species.length()
    val loopBound = species.loopBound(length)
    val shareVector = DoubleVector.broadcast(species, share)

    var i = 0
    while i < loopBound do
      val vector = DoubleVector.fromArray(species, data, offset + i)
      val result = vector.mul(shareVector)
      result.intoArray(data, offset + i)
      i += vectorSize
    end while

    while i < length do
      data(offset + i) *= share
      i += 1
    end while
  end applyShareSIMD
end SplitLosses
