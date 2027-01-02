package vecxt

/** One run of `where` (see [[WhereKernel]]). JS and Native have no SIMD here.
  *
  * Each method fills `len` adjacent elements of `out`, from index `po`, with the element of `x` where the condition is
  * true, and of `y` elsewhere. `c`, `x` and `y` each start at their `p` and advance by their `s`. A step of 0 repeats
  * one element, which is how a scalar is passed, and that element must exist even if `len` is 0. Nothing is checked.
  */
private[vecxt] object WhereRuns:

  /** `if c then x else y` for one run of `Double`. `out` may be `x` or `y`, if each element is written where it was
    * read.
    */
  def select(
      c: Array[Boolean],
      pc: Int,
      sc: Int,
      x: Array[Double],
      px: Int,
      sx: Int,
      y: Array[Double],
      py: Int,
      sy: Int,
      out: Array[Double],
      po: Int,
      len: Int
  ): Unit =
    WhereKernel.selectByStep(c, pc, sc, x, px, sx, y, py, sy, out, po, len)
  end select

  /** `if c then x else y` for one run of `Float`. `out` may be `x` or `y`, if each element is written where it was
    * read.
    */
  def select(
      c: Array[Boolean],
      pc: Int,
      sc: Int,
      x: Array[Float],
      px: Int,
      sx: Int,
      y: Array[Float],
      py: Int,
      sy: Int,
      out: Array[Float],
      po: Int,
      len: Int
  ): Unit =
    WhereKernel.selectByStep(c, pc, sc, x, px, sx, y, py, sy, out, po, len)
  end select

  /** `if c then x else y` for one run of `Int`. `out` may be `x` or `y`, if each element is written where it was read.
    */
  def select(
      c: Array[Boolean],
      pc: Int,
      sc: Int,
      x: Array[Int],
      px: Int,
      sx: Int,
      y: Array[Int],
      py: Int,
      sy: Int,
      out: Array[Int],
      po: Int,
      len: Int
  ): Unit =
    WhereKernel.selectByStep(c, pc, sc, x, px, sx, y, py, sy, out, po, len)
  end select

end WhereRuns
