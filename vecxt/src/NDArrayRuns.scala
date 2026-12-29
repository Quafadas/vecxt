package vecxt

import vecxt.ndarray.*

/** Splits any `NDArray` into runs: elements a fixed step apart, which one kernel call can reduce.
  *
  * A slice, transposed or not, has an axis along which elements are adjacent, so its runs have step 1 and suit SIMD.
  * Only the start of each run needs divisions. Runs may visit elements in any order.
  */
private[vecxt] object NDArrayRuns:

  /** The whole array is one run. */
  final val Whole = -1

  /** Below this, the work of starting a run outweighs its elements being adjacent. */
  private final val MinAdjacentRun = 4

  /** The axis to take runs along: the longest whose elements are adjacent, else the longest. */
  def runAxis(a: NDArray[?]): Int =
    if a.isContiguous then Whole
    else
      var adjacent = 0
      var longest = 0
      var k = 0
      while k < a.ndim do
        if a.shape(k) > a.shape(longest) then longest = k
        end if
        if a.strides(k) == 1 && (a.strides(adjacent) != 1 || a.shape(k) > a.shape(adjacent)) then adjacent = k
        end if
        k += 1
      end while
      if a.ndim > 0 && a.strides(adjacent) == 1 && a.shape(adjacent) >= MinAdjacentRun then adjacent
      else longest
      end if
  end runAxis

  // A 0-d view is one run of one element.
  def runLength(a: NDArray[?], axis: Int): Int =
    if axis == Whole then a.numel else if a.ndim == 0 then 1 else a.shape(axis)

  def runStep(a: NDArray[?], axis: Int): Int =
    if axis == Whole || a.ndim == 0 then 1 else a.strides(axis)

  /** Where run `r` starts in `a.data`, counting runs along `axis` with the first of the other axes varying fastest. */
  def runStart(a: NDArray[?], axis: Int, r: Int): Int =
    var pos = a.offset
    if axis != Whole then
      var rest = r
      var k = 0
      while k < a.ndim do
        if k != axis then
          pos += (rest % a.shape(k)) * a.strides(k)
          rest /= a.shape(k)
        end if
        k += 1
      end while
    end if
    pos
  end runStart

  /** Calls `f(start, length, step)` for each run. */
  inline def foreachRun(a: NDArray[?])(inline f: (Int, Int, Int) => Unit): Unit =
    val axis = runAxis(a)
    val len = runLength(a, axis)
    val step = runStep(a, axis)
    val runs = if len == 0 then 0 else a.numel / len
    var r = 0
    while r < runs do
      f(runStart(a, axis, r), len, step)
      r += 1
    end while
  end foreachRun

  /** Index, in column-major order, of the first element whose position in `a.data` satisfies `p`; 0 if none does. */
  inline def firstIndex(a: NDArray[?])(inline p: Int => Boolean): Int =
    val n = a.numel
    val rows = if a.ndim == 0 then 1 else a.shape(0)
    val step = if a.ndim == 0 then 1 else a.strides(0)
    var found = -1
    var j = 0
    while found < 0 && j < n do
      var pos = runStart(a, 0, j / rows)
      val end = j + rows
      while found < 0 && j < end do
        if p(pos) then found = j
        end if
        pos += step
        j += 1
      end while
    end while
    if found < 0 then 0 else found
    end if
  end firstIndex

end NDArrayRuns
