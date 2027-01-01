package vecxt

import vecxt.ndarray.*

/** The loops behind `where`. A scalar operand arrives as an array of one element with every stride 0. */
private[vecxt] object WhereKernel:

  /** Fills `out`, in column-major order, with `x` where `condition` is true and `y` elsewhere. All three have the same
    * shape, and `out` has the same runtime element type as `x.data` and `y.data`. `out` must have room for every
    * element. The shapes are not checked here.
    */
  def apply[A](condition: NDArray[Boolean], x: NDArray[A], y: NDArray[A], out: Array[A]): Unit =
    // Reading an abstract `A` would box every element (vecxt/issues/105, check C6a), so recover the arrays' concrete
    // type first. The cases cover every JVM array type; `Array[AnyRef]` is every reference type.
    (out: Any) match
      case o: Array[Double] =>
        val (xs, ys) = (x.data.asInstanceOf[Array[Double]], y.data.asInstanceOf[Array[Double]])
        foreachRun(condition, x, y)((po, pc, sc, px, sx, py, sy, len) =>
          WhereRuns.select(condition.data, pc, sc, xs, px, sx, ys, py, sy, o, po, len)
        )
      case o: Array[Float] =>
        val (xs, ys) = (x.data.asInstanceOf[Array[Float]], y.data.asInstanceOf[Array[Float]])
        foreachRun(condition, x, y)((po, pc, sc, px, sx, py, sy, len) =>
          WhereRuns.select(condition.data, pc, sc, xs, px, sx, ys, py, sy, o, po, len)
        )
      case o: Array[Int] =>
        val (xs, ys) = (x.data.asInstanceOf[Array[Int]], y.data.asInstanceOf[Array[Int]])
        foreachRun(condition, x, y)((po, pc, sc, px, sx, py, sy, len) =>
          WhereRuns.select(condition.data, pc, sc, xs, px, sx, ys, py, sy, o, po, len)
        )
      case o: Array[Long]    => scalar(condition, x, y, o)
      case o: Array[Boolean] => scalar(condition, x, y, o)
      case o: Array[Byte]    => scalar(condition, x, y, o)
      case o: Array[Short]   => scalar(condition, x, y, o)
      case o: Array[Char]    => scalar(condition, x, y, o)
      case o: Array[AnyRef]  => scalar(condition, x, y, o)
      case other => throw new IllegalArgumentException(s"Not a recognised array type: ${other.getClass.getName}")
    end match
  end apply

  /** Sets the first `n` elements of `out` where `condition` is true to the one element of `value`.
    *
    * The others keep their values. `condition` and `out` are read in the order of their arrays, so both must be laid
    * out in the same way, and hold at least `n` elements.
    */
  def assign[A](condition: Array[Boolean], value: Array[A], out: Array[A], n: Int): Unit =
    (out: Any) match
      case o: Array[Double] =>
        WhereRuns.select(condition, 0, 1, value.asInstanceOf[Array[Double]], 0, 0, o, 0, 1, o, 0, n)
      case o: Array[Float] =>
        WhereRuns.select(condition, 0, 1, value.asInstanceOf[Array[Float]], 0, 0, o, 0, 1, o, 0, n)
      case o: Array[Int]  => WhereRuns.select(condition, 0, 1, value.asInstanceOf[Array[Int]], 0, 0, o, 0, 1, o, 0, n)
      case o: Array[Long] => selectScalar(condition, 0, 1, value.asInstanceOf[Array[Long]], 0, 0, o, 0, 1, o, 0, n)
      case o: Array[Boolean] =>
        selectScalar(condition, 0, 1, value.asInstanceOf[Array[Boolean]], 0, 0, o, 0, 1, o, 0, n)
      case o: Array[Byte]   => selectScalar(condition, 0, 1, value.asInstanceOf[Array[Byte]], 0, 0, o, 0, 1, o, 0, n)
      case o: Array[Short]  => selectScalar(condition, 0, 1, value.asInstanceOf[Array[Short]], 0, 0, o, 0, 1, o, 0, n)
      case o: Array[Char]   => selectScalar(condition, 0, 1, value.asInstanceOf[Array[Char]], 0, 0, o, 0, 1, o, 0, n)
      case o: Array[AnyRef] => selectScalar(condition, 0, 1, value.asInstanceOf[Array[AnyRef]], 0, 0, o, 0, 1, o, 0, n)
      case other => throw new IllegalArgumentException(s"Not a recognised array type: ${other.getClass.getName}")
    end match
  end assign

  /** [[apply]] for one element type which has no SIMD version. */
  private inline def scalar[B](condition: NDArray[Boolean], x: NDArray[?], y: NDArray[?], out: Array[B]): Unit =
    val xs = x.data.asInstanceOf[Array[B]]
    val ys = y.data.asInstanceOf[Array[B]]
    foreachRun(condition, x, y)((po, pc, sc, px, sx, py, sy, len) =>
      selectScalar(condition.data, pc, sc, xs, px, sx, ys, py, sy, out, po, len)
    )
  end scalar

  /** One run: `len` elements, each operand starting at its `p` and advancing by its `s`.
    *
    * `inline` for the concrete element type. Both values are read before choosing, so that the choice need not be a
    * branch: a random condition would be mispredicted about every other element.
    */
  inline def selectScalar[B](
      c: Array[Boolean],
      pc: Int,
      sc: Int,
      x: Array[B],
      px: Int,
      sx: Int,
      y: Array[B],
      py: Int,
      sy: Int,
      out: Array[B],
      po: Int,
      len: Int
  ): Unit =
    var ic = pc
    var ix = px
    var iy = py
    var i = 0
    while i < len do
      val xi = x(ix)
      val yi = y(iy)
      out(po + i) = if c(ic) then xi else yi
      ic += sc
      ix += sx
      iy += sy
      i += 1
    end while
  end selectScalar

  /** [[selectScalar]], with loops of their own for adjacent elements, two scalars, and a scalar `x`. */
  inline def selectByStep[B](
      c: Array[Boolean],
      pc: Int,
      sc: Int,
      x: Array[B],
      px: Int,
      sx: Int,
      y: Array[B],
      py: Int,
      sy: Int,
      out: Array[B],
      po: Int,
      len: Int
  ): Unit =
    var i = 0
    if sc == 1 && sx == 1 && sy == 1 then
      while i < len do
        val xi = x(px + i)
        val yi = y(py + i)
        out(po + i) = if c(pc + i) then xi else yi
        i += 1
      end while
    else if sc == 1 && sx == 0 && sy == 0 && len > 0 then
      val xi = x(px)
      val yi = y(py)
      while i < len do
        out(po + i) = if c(pc + i) then xi else yi
        i += 1
      end while
    else if sc == 1 && sx == 0 && sy == 1 && len > 0 then
      val xi = x(px)
      while i < len do
        val yi = y(py + i)
        out(po + i) = if c(pc + i) then xi else yi
        i += 1
      end while
    else selectScalar(c, pc, sc, x, px, sx, y, py, sy, out, po, len)
    end if
  end selectByStep

  /** Calls `f` for each run along the first axis, or once for everything if every operand allows it. */
  private inline def foreachRun(c: NDArray[Boolean], x: NDArray[?], y: NDArray[?])(
      inline f: (Int, Int, Int, Int, Int, Int, Int, Int) => Unit
  ): Unit =
    val n = c.numel
    val ndim = c.ndim
    val flat = c.isColMajor && isFlat(x) && isFlat(y)
    // Neighbours along the first axis are a fixed step apart, so only the start of each run needs divisions.
    val rows = if flat || ndim == 0 then n else c.shape(0)
    val sc = if flat then 1 else step(c)
    val sx = if flat && x.isColMajor then 1 else step(x)
    val sy = if flat && y.isColMajor then 1 else step(y)
    var j = 0
    while j < n do
      var pc = c.offset
      var px = x.offset
      var py = y.offset
      var rest = j / rows
      var k = 1
      while k < ndim do
        val coord = rest % c.shape(k)
        rest /= c.shape(k)
        pc += coord * c.strides(k)
        px += coord * x.strides(k)
        py += coord * y.strides(k)
        k += 1
      end while
      // `f` is expanded here only, so that `apply` holds one copy of the loops for each element type.
      f(j, pc, sc, px, sx, py, sy, rows)
      j += rows
    end while
  end foreachRun

  /** How far apart neighbours along the first axis are. Zero for a 0-d array, which has only one element. */
  private def step(a: NDArray[?]): Int = if a.ndim == 0 then 0 else a.strides(0)

  /** Whether elements in column-major order are one apart, or all the same element. */
  private def isFlat(a: NDArray[?]): Boolean =
    a.isColMajor || {
      var k = 0
      while k < a.ndim && a.strides(k) == 0 do k += 1
      end while
      k == a.ndim
    }
  end isFlat

end WhereKernel
