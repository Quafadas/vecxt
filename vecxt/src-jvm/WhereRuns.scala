package vecxt

import vecxt.annotations.AllocFree

import jdk.incubator.vector.DoubleVector
import jdk.incubator.vector.FloatVector
import jdk.incubator.vector.IntVector
import jdk.incubator.vector.VectorMask

/** One run of `where` (see [[WhereKernel]]): SIMD when the condition's elements are adjacent and each operand is
  * adjacent or a scalar, else the shared scalar loop.
  *
  * Each method fills `len` adjacent elements of `out`, from index `po`, with the element of `x` where the condition is
  * true, and of `y` elsewhere. `c`, `x` and `y` each start at their `p` and advance by their `s`. A step of 0 repeats
  * one element, which is how a scalar is passed, and that element must exist even if `len` is 0. Nothing is checked.
  */
private[vecxt] object WhereRuns:

  private final val spd = DoubleVector.SPECIES_PREFERRED
  private final val spf = FloatVector.SPECIES_PREFERRED
  private final val spi = IntVector.SPECIES_PREFERRED

  /** Blends whole vectors; returns how many elements were done. The loads are `inline` so that each combination of
    * array and scalar operands gets a loop without a branch.
    */
  private inline def blendDouble(c: Array[Boolean], pc: Int, out: Array[Double], po: Int, len: Int)(
      inline x: Int => DoubleVector,
      inline y: Int => DoubleVector
  ): Int =
    val bound = spd.loopBound(len)
    var i = 0
    while i < bound do
      y(i).blend(x(i), VectorMask.fromArray(spd, c, pc + i)).intoArray(out, po + i)
      i += spd.length()
    end while
    bound
  end blendDouble

  /** `if c then x else y` for one run of `Double`. `out` may be `x` or `y`, if each element is written where it was
    * read.
    */
  @AllocFree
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
    val done =
      if sc != 1 then 0
      else if sx == 1 && sy == 1 then
        blendDouble(c, pc, out, po, len)(
          i => DoubleVector.fromArray(spd, x, px + i),
          i => DoubleVector.fromArray(spd, y, py + i)
        )
      else if sx == 0 && sy == 1 then
        val vx = DoubleVector.broadcast(spd, x(px))
        blendDouble(c, pc, out, po, len)(_ => vx, i => DoubleVector.fromArray(spd, y, py + i))
      else if sx == 1 && sy == 0 then
        val vy = DoubleVector.broadcast(spd, y(py))
        blendDouble(c, pc, out, po, len)(i => DoubleVector.fromArray(spd, x, px + i), _ => vy)
      else if sx == 0 && sy == 0 && len > 0 then
        val vx = DoubleVector.broadcast(spd, x(px))
        val vy = DoubleVector.broadcast(spd, y(py))
        blendDouble(c, pc, out, po, len)(_ => vx, _ => vy)
      else 0
    WhereKernel.selectScalar(
      c,
      pc + done * sc,
      sc,
      x,
      px + done * sx,
      sx,
      y,
      py + done * sy,
      sy,
      out,
      po + done,
      len - done
    )
  end select

  /** Blends whole vectors; returns how many elements were done. The loads are `inline` so that each combination of
    * array and scalar operands gets a loop without a branch.
    */
  private inline def blendFloat(c: Array[Boolean], pc: Int, out: Array[Float], po: Int, len: Int)(
      inline x: Int => FloatVector,
      inline y: Int => FloatVector
  ): Int =
    val bound = spf.loopBound(len)
    var i = 0
    while i < bound do
      y(i).blend(x(i), VectorMask.fromArray(spf, c, pc + i)).intoArray(out, po + i)
      i += spf.length()
    end while
    bound
  end blendFloat

  /** `if c then x else y` for one run of `Float`. `out` may be `x` or `y`, if each element is written where it was
    * read.
    */
  @AllocFree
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
    val done =
      if sc != 1 then 0
      else if sx == 1 && sy == 1 then
        blendFloat(c, pc, out, po, len)(
          i => FloatVector.fromArray(spf, x, px + i),
          i => FloatVector.fromArray(spf, y, py + i)
        )
      else if sx == 0 && sy == 1 then
        val vx = FloatVector.broadcast(spf, x(px))
        blendFloat(c, pc, out, po, len)(_ => vx, i => FloatVector.fromArray(spf, y, py + i))
      else if sx == 1 && sy == 0 then
        val vy = FloatVector.broadcast(spf, y(py))
        blendFloat(c, pc, out, po, len)(i => FloatVector.fromArray(spf, x, px + i), _ => vy)
      else if sx == 0 && sy == 0 && len > 0 then
        val vx = FloatVector.broadcast(spf, x(px))
        val vy = FloatVector.broadcast(spf, y(py))
        blendFloat(c, pc, out, po, len)(_ => vx, _ => vy)
      else 0
    WhereKernel.selectScalar(
      c,
      pc + done * sc,
      sc,
      x,
      px + done * sx,
      sx,
      y,
      py + done * sy,
      sy,
      out,
      po + done,
      len - done
    )
  end select

  /** Blends whole vectors; returns how many elements were done. The loads are `inline` so that each combination of
    * array and scalar operands gets a loop without a branch.
    */
  private inline def blendInt(c: Array[Boolean], pc: Int, out: Array[Int], po: Int, len: Int)(
      inline x: Int => IntVector,
      inline y: Int => IntVector
  ): Int =
    val bound = spi.loopBound(len)
    var i = 0
    while i < bound do
      y(i).blend(x(i), VectorMask.fromArray(spi, c, pc + i)).intoArray(out, po + i)
      i += spi.length()
    end while
    bound
  end blendInt

  /** `if c then x else y` for one run of `Int`. `out` may be `x` or `y`, if each element is written where it was read.
    */
  @AllocFree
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
    val done =
      if sc != 1 then 0
      else if sx == 1 && sy == 1 then
        blendInt(c, pc, out, po, len)(
          i => IntVector.fromArray(spi, x, px + i),
          i => IntVector.fromArray(spi, y, py + i)
        )
      else if sx == 0 && sy == 1 then
        val vx = IntVector.broadcast(spi, x(px))
        blendInt(c, pc, out, po, len)(_ => vx, i => IntVector.fromArray(spi, y, py + i))
      else if sx == 1 && sy == 0 then
        val vy = IntVector.broadcast(spi, y(py))
        blendInt(c, pc, out, po, len)(i => IntVector.fromArray(spi, x, px + i), _ => vy)
      else if sx == 0 && sy == 0 && len > 0 then
        val vx = IntVector.broadcast(spi, x(px))
        val vy = IntVector.broadcast(spi, y(py))
        blendInt(c, pc, out, po, len)(_ => vx, _ => vy)
      else 0
    WhereKernel.selectScalar(
      c,
      pc + done * sc,
      sc,
      x,
      px + done * sx,
      sx,
      y,
      py + done * sy,
      sy,
      out,
      po + done,
      len - done
    )
  end select

end WhereRuns
