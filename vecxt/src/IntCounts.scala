package vecxt

import vecxt.annotations.AllocFree
import vecxt.annotations.HotPath

/** The check behind `countsToIdx`, shared by every platform. */
private[vecxt] object IntCounts:

  /** The sum of `counts`, which is the length of `counts.countsToIdx`.
    *
    * Throws an `IllegalArgumentException` if a count is negative, or if the sum does not fit in an `Int`. The sum is
    * accumulated in `Long`, so it cannot wrap to a plausible length.
    */
  @AllocFree
  @HotPath
  def total(counts: Array[Int]): Int =
    var sum = 0L
    var i = 0
    while i < counts.length do
      val count = counts(i)
      if count < 0 then throw new IllegalArgumentException(s"Counts must not be negative, but count $i is $count")
      end if
      sum += count
      i += 1
    end while
    if sum > Int.MaxValue then
      throw new IllegalArgumentException(s"Counts must add up to at most ${Int.MaxValue}, but their sum is $sum")
    end if
    sum.toInt
  end total

end IntCounts
