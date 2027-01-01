package vecxt

/** Copies elements picked by position along each axis into a dense column-major array. Every operation that
  * materialises a view or gathers by index goes through here.
  *
  * The public callers include `NDArray`'s `toArray` and its selection by index:
  *
  * {{{
  * val a = NDArray(Array(1, 2, 3, 4, 5, 6), Array(2, 3))
  * a // => [[1, 3, 5], [2, 4, 6]]
  * a.T.toArray // => [1, 3, 5, 2, 4, 6]
  * a(Array(1, 0), Array(2, 0)) // => [[6, 2], [5, 1]]
  * }}}
  */
private[vecxt] object IndexedCopy:

  /** Below this, `System.arraycopy` costs more to call than it saves. */
  private final val MinBulk = 32

  /** Offsets of `size` positions `stride` apart, starting at 0: a whole axis of a view. */
  def offsets(size: Int, stride: Int): Array[Int] =
    val out = new Array[Int](size)
    var i = 0
    while i < size do
      out(i) = i * stride
      i += 1
    end while
    out
  end offsets

  /** Offsets of the positions in `indices`, on an axis with the given stride. The indices may repeat and be in any
    * order, and are not checked.
    */
  def offsets(indices: Array[Int], stride: Int): Array[Int] =
    val out = new Array[Int](indices.length)
    var i = 0
    while i < indices.length do
      out(i) = indices(i) * stride
      i += 1
    end while
    out
  end offsets

  /** Fills `dst` with `src(offset + axes(0)(i) + axes(1)(j) + ...)`, `i` varying fastest.
    *
    * `dst` must have the same runtime element type as `src`, and exactly one element per combination of positions. It
    * must not be the same array as `src`. None of this is checked, and nor are the positions.
    *
    * @param src
    *   the array to read
    * @param offset
    *   the position in `src` that the entries of `axes` count from
    * @param axes
    *   for each axis, the offsets of the positions to copy, as made by [[offsets]]. If there are no axes, one element
    *   is copied. If any axis has no positions, none are.
    * @param dst
    *   the array to fill
    */
  def apply[A](src: Array[A], offset: Int, axes: Array[Array[Int]], dst: Array[A]): Unit =
    val run = innermostRun(axes)
    val starts = runStarts(offset, axes)
    val len = run.length
    if starts.length > 0 then
      if len >= MinBulk && adjacent(run) then
        var r = 0
        while r < starts.length do
          System.arraycopy(src, starts(r) + run(0), dst, r * len, len)
          r += 1
        end while
      else
        // Reading an abstract `A` would box every element (vecxt/issues/105, check C6a), so recover the array's
        // concrete type first. The cases cover every JVM array type; `Array[AnyRef]` is every reference type.
        (src: Any) match
          case s: Array[Double]  => copy(s, starts, run, dst.asInstanceOf[Array[Double]])
          case s: Array[Float]   => copy(s, starts, run, dst.asInstanceOf[Array[Float]])
          case s: Array[Int]     => copy(s, starts, run, dst.asInstanceOf[Array[Int]])
          case s: Array[Long]    => copy(s, starts, run, dst.asInstanceOf[Array[Long]])
          case s: Array[Boolean] => copy(s, starts, run, dst.asInstanceOf[Array[Boolean]])
          case s: Array[Byte]    => copy(s, starts, run, dst.asInstanceOf[Array[Byte]])
          case s: Array[Short]   => copy(s, starts, run, dst.asInstanceOf[Array[Short]])
          case s: Array[Char]    => copy(s, starts, run, dst.asInstanceOf[Array[Char]])
          case s: Array[AnyRef]  => copy(s, starts, run, dst.asInstanceOf[Array[AnyRef]])
          case other             =>
            throw new IllegalArgumentException(s"Not a recognised array type: ${other.getClass.getName}")
        end match
      end if
    end if
  end apply

  /** The reverse of [[apply]]: writes `src` to `dst(offset + axes(0)(i) + axes(1)(j) + ...)`, `i` varying fastest.
    *
    * A position selected more than once keeps the last value written to it. `src` and `dst` must not be the same array.
    */
  def scatter[A](src: Array[A], dst: Array[A], offset: Int, axes: Array[Array[Int]]): Unit =
    val run = innermostRun(axes)
    val starts = runStarts(offset, axes)
    (dst: Any) match
      case d: Array[Double]  => write(src.asInstanceOf[Array[Double]], starts, run, d)
      case d: Array[Float]   => write(src.asInstanceOf[Array[Float]], starts, run, d)
      case d: Array[Int]     => write(src.asInstanceOf[Array[Int]], starts, run, d)
      case d: Array[Long]    => write(src.asInstanceOf[Array[Long]], starts, run, d)
      case d: Array[Boolean] => write(src.asInstanceOf[Array[Boolean]], starts, run, d)
      case d: Array[Byte]    => write(src.asInstanceOf[Array[Byte]], starts, run, d)
      case d: Array[Short]   => write(src.asInstanceOf[Array[Short]], starts, run, d)
      case d: Array[Char]    => write(src.asInstanceOf[Array[Char]], starts, run, d)
      case d: Array[AnyRef]  => write(src.asInstanceOf[Array[AnyRef]], starts, run, d)
      case other             =>
        throw new IllegalArgumentException(s"Not a recognised array type: ${other.getClass.getName}")
    end match
  end scatter

  /** The first axis with more than one position, or the last axis. The innermost loop runs along it. */
  private def innermost(axes: Array[Array[Int]]): Int =
    var k = 0
    while k < axes.length - 1 && axes(k).length == 1 do k += 1
    end while
    k
  end innermost

  /** The positions along the innermost axis. A 0-d array has no axes, and one element. */
  private def innermostRun(axes: Array[Array[Int]]): Array[Int] =
    if axes.length == 0 then new Array[Int](1) else axes(innermost(axes))

  /** Where each run along the innermost axis starts. Empty if there is nothing to copy. */
  private def runStarts(offset: Int, axes: Array[Array[Int]]): Array[Int] =
    val inner = innermost(axes)
    // Axes before the innermost one add a fixed amount.
    var base = offset
    var count = if innermostRun(axes).length == 0 then 0 else 1
    var k = 0
    while k < axes.length do
      if k < inner then base += axes(k)(0)
      else if k > inner then count *= axes(k).length
      end if
      k += 1
    end while
    val starts = new Array[Int](count)
    var r = 0
    while r < count do
      var pos = base
      var rest = r
      k = inner + 1
      while k < axes.length do
        val axis = axes(k)
        pos += axis(rest % axis.length)
        rest /= axis.length
        k += 1
      end while
      starts(r) = pos
      r += 1
    end while
    starts
  end runStarts

  /** Whether each offset is one more than the one before, so that the run can be copied as a block. */
  private def adjacent(offsets: Array[Int]): Boolean =
    var i = 1
    while i < offsets.length && offsets(i) == offsets(i - 1) + 1 do i += 1
    end while
    i >= offsets.length
  end adjacent

  // `inline` for the concrete element type of each branch above.
  private inline def copy[B](src: Array[B], starts: Array[Int], run: Array[Int], dst: Array[B]): Unit =
    var out = 0
    var r = 0
    while r < starts.length do
      val start = starts(r)
      var i = 0
      while i < run.length do
        dst(out) = src(start + run(i))
        out += 1
        i += 1
      end while
      r += 1
    end while
  end copy

  private inline def write[B](src: Array[B], starts: Array[Int], run: Array[Int], dst: Array[B]): Unit =
    var in = 0
    var r = 0
    while r < starts.length do
      val start = starts(r)
      var i = 0
      while i < run.length do
        dst(start + run(i)) = src(in)
        in += 1
        i += 1
      end while
      r += 1
    end while
  end write

end IndexedCopy
