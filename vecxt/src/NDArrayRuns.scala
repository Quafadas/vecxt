package vecxt

import vecxt.ndarray.*

/** Splits any `NDArray` into runs: elements a fixed step apart, which one kernel call can reduce.
  *
  * A slice, transposed or not, has an axis along which elements are adjacent, so its runs have step 1 and suit SIMD.
  * Only the start of each run needs divisions. Runs may visit elements in any order.
  *
  * For example, the first two rows of a dense column-major matrix of 9 rows and 5 columns give two runs of 5 elements,
  * 9 apart. The first 8 rows give five runs of 8 adjacent elements.
  *
  * A position here is an index into `a.data`. An axis must be valid, and the methods do not check it.
  */
private[vecxt] object NDArrayRuns:

  /** In place of an axis: the whole array is one run. */
  final val Whole = -1

  /** Below this, the work of starting a run outweighs its elements being adjacent. */
  private final val MinAdjacentRun = 4

  /** Below this, a loop the JIT has vectorised spends its time in the scalar loops before and after the SIMD one. */
  private final val MinVectorisedRun = 32

  /** The axis to take runs along: the longest whose elements are adjacent, else the longest. [[Whole]] if the array is
    * contiguous, in column-major or row-major order. An adjacent axis counts only from [[MinAdjacentRun]] elements.
    */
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

  /** Elements in each run along `axis`, which may be [[Whole]]. */
  // A 0-d view is one run of one element.
  def runLength(a: NDArray[?], axis: Int): Int =
    if axis == Whole then a.numel else if a.ndim == 0 then 1 else a.shape(axis)

  /** How far apart neighbours in a run are in `a.data`. It is negative along a reversed axis and 0 along a stretched
    * one.
    */
  def runStep(a: NDArray[?], axis: Int): Int =
    if axis == Whole || a.ndim == 0 then 1 else a.strides(axis)

  /** Where run `r` starts in `a.data`, counting runs along `axis` with the first of the other axes varying fastest.
    *
    * `r` must be less than the number of runs. No other axis may have length 0, as this divides by their lengths.
    */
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

  /** Calls `f(start, length, step)` for each run, and not at all if the array has no elements. Together the runs visit
    * every element once, but not in column-major order, so `f` must not depend on the order.
    */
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

  /** Index, in column-major order, of the first element whose position in `a.data` satisfies `p`; 0 if none does.
    *
    * The index counts elements, and `p` takes a position in `a.data`. They differ for a view. As 0 is also the index of
    * the first element, the caller must know that there is a match, or check.
    */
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

  /** Whether elements along `axis` are adjacent, and enough of them that starting a run for each output is worth it. */
  def adjacentAlong(a: NDArray[?], axis: Int): Boolean =
    a.strides(axis) == 1 && a.shape(axis) >= MinAdjacentRun

  /** Reduces along `axis` with one call of `kernel(start, length, step)` for each element of `out`.
    *
    * `out` is the column-major result without `axis`, so its length must be the product of the other axes.
    */
  inline def reduceEachRun[B](a: NDArray[?], axis: Int, out: Array[B])(inline kernel: (Int, Int, Int) => B): Unit =
    val len = a.shape(axis)
    val step = a.strides(axis)
    var r = 0
    while r < out.length do
      out(r) = kernel(runStart(a, axis, r), len, step)
      r += 1
    end while
  end reduceEachRun

  /** Folds each element of `a` into the element of `out` it reduces to. `inline` for the concrete element types.
    *
    * `out` is the column-major result without `axis`. The caller must fill it with the starting value, as `f` takes
    * what is there as its first argument. `a` must have at least one axis. Elements are visited in column-major order,
    * so those that share a result are folded in order along `axis`.
    */
  inline def foldAxis[A, B](a: NDArray[A], axis: Int, out: Array[B])(
      inline f: (B, A) => B
  ): Unit =
    val n = a.numel
    val ndim = a.ndim
    val inCumProd = colMajorStrides(a.shape)
    val outStrides = reducedStrides(a.shape, axis)
    // Neighbours along the first axis are a fixed step apart, so only the start of each column needs the divisions.
    val rows = a.shape(0)
    val stepIn = a.strides(0)
    val stepOut = outStrides(0)

    var j = 0
    while j < n do
      var posIn = a.offset
      var posOut = 0
      var k = 1
      while k < ndim do
        val coord = (j / inCumProd(k)) % a.shape(k)
        posIn += coord * a.strides(k)
        posOut += coord * outStrides(k)
        k += 1
      end while
      val end = j + rows
      if axis == 0 then
        // The whole column reduces to one element, so keep it out of memory until the end.
        var acc = out(posOut)
        while j < end do
          acc = f(acc, a.data(posIn))
          posIn += stepIn
          j += 1
        end while
        out(posOut) = acc
      else if stepIn == 1 && stepOut == 1 && rows >= MinVectorisedRun then
        // The JIT can only vectorise a step it knows.
        var i = 0
        while i < rows do
          out(posOut + i) = f(out(posOut + i), a.data(posIn + i))
          i += 1
        end while
        j = end
      else
        while j < end do
          out(posOut) = f(out(posOut), a.data(posIn))
          posIn += stepIn
          posOut += stepOut
          j += 1
        end while
      end if
    end while
  end foldAxis

end NDArrayRuns
