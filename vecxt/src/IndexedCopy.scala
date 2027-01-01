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
    // The innermost loop runs along the first axis with more than one position. Axes before it add a fixed amount.
    var base = offset
    var inner = 0
    var n = 1
    var k = 0
    while k < axes.length do
      n *= axes(k).length
      k += 1
    end while
    if n > 0 then
      while inner < axes.length - 1 && axes(inner).length == 1 do
        base += axes(inner)(0)
        inner += 1
      end while
      val run = if axes.length == 0 then new Array[Int](1) else axes(inner)
      val len = run.length
      val starts = new Array[Int](n / len)
      var r = 0
      while r < starts.length do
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

      if len >= MinBulk && adjacent(run) then
        r = 0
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

end IndexedCopy
