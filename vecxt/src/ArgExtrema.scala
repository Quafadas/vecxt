package vecxt

/** First-index argmax / argmin over `Array[Float]`, shared by `Array[Float]` on Native and column-major
  * `NDArray[Float]` everywhere.
  *
  * `seed` is the value to beat; the result is 0 when nothing does. NaNs never beat it, so they are skipped.
  *
  * On Native, clang turns the plain `if v > best` update into a conditional select, making every iteration wait on the
  * last. There (`BlockScan.enabled`) the scan tests four elements against an unchanged `best`, and rescans only when
  * one beats it. The JVM and JS keep the plain loop: they already branch, and rescanning made ascending data slower.
  */
private[vecxt] object ArgExtrema:

  def argmax(vec: Array[Float], seed: Float): Int = scan(vec, seed, _ > _)
  def argmin(vec: Array[Float], seed: Float): Int = scan(vec, seed, _ < _)

  // `inline` erases the `better` closure, leaving a primitive loop in each method above.
  private inline def scan(vec: Array[Float], seed: Float, inline better: (Float, Float) => Boolean): Int =
    val n = vec.length
    var bestIdx = 0
    var best = seed
    var i = 0

    inline if BlockScan.enabled then
      // Scalar head: covers small arrays, and the early elements where the extremum changes often.
      val head = Math.min(n, 16)
      while i < head do
        if better(vec(i), best) then
          best = vec(i)
          bestIdx = i
        end if
        i += 1
      end while

      while i < n - 3 do
        // Non-short-circuiting `|`: one branch per block, almost never taken.
        if better(vec(i), best) | better(vec(i + 1), best) | better(vec(i + 2), best) | better(vec(i + 3), best) then
          var j = i
          while j < i + 4 do
            if better(vec(j), best) then
              best = vec(j)
              bestIdx = j
            end if
            j += 1
          end while
        end if
        i += 4
      end while
    end if

    while i < n do
      if better(vec(i), best) then
        best = vec(i)
        bestIdx = i
      end if
      i += 1
    end while
    bestIdx
  end scan

end ArgExtrema
