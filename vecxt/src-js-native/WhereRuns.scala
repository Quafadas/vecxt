package vecxt

/** One run of `where` (see [[WhereKernel]]). JS and Native have no SIMD here. */
private[vecxt] object WhereRuns:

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
