package vecxt

import vecxt.annotations.AllocFree
import vecxt.annotations.HotPath

import jdk.incubator.vector.DoubleVector
import jdk.incubator.vector.FloatVector
import jdk.incubator.vector.IntVector
import jdk.incubator.vector.VectorOperators

/** One run of an elementwise operation (see [[NDArrayElementwise]]): SIMD when each operand is adjacent or a repeated
  * element, else the shared scalar loops.
  *
  * The JIT does not vectorise the scalar ones on its own. Each array starts at an offset of its own, so for all it can
  * tell, writing one element changes the next one to be read.
  *
  * Each method handles one run of `len` elements. `x` starts at index `px` and advances by `sx`, and `y` likewise. The
  * results go to adjacent elements of `out`, from index `po`. A step of 0 repeats one element, which is how a number is
  * passed. Nothing is checked, so the caller must make sure that every index is in range and that `len` is not 0.
  */
private[vecxt] object ElementwiseRuns:
  import NDArrayElementwise.run

  private final val spd = DoubleVector.SPECIES_PREFERRED
  private final val spf = FloatVector.SPECIES_PREFERRED
  private final val spi = IntVector.SPECIES_PREFERRED

  /** Whole vectors of a run; returns how many elements were done. `store` is given where to write each result. */
  private inline def vectorsDouble(
      x: Array[Double],
      px: Int,
      sx: Int,
      y: Array[Double],
      py: Int,
      sy: Int,
      po: Int,
      len: Int
  )(inline store: (DoubleVector, DoubleVector, Int) => Unit): Int =
    val bound = spd.loopBound(len)
    var i = 0
    if sx == 1 && sy == 1 then
      while i < bound do
        store(DoubleVector.fromArray(spd, x, px + i), DoubleVector.fromArray(spd, y, py + i), po + i)
        i += spd.length()
      end while
    else if sx == 1 && sy == 0 then
      val vy = DoubleVector.broadcast(spd, y(py))
      while i < bound do
        store(DoubleVector.fromArray(spd, x, px + i), vy, po + i)
        i += spd.length()
      end while
    else if sx == 0 && sy == 1 then
      val vx = DoubleVector.broadcast(spd, x(px))
      while i < bound do
        store(vx, DoubleVector.fromArray(spd, y, py + i), po + i)
        i += spd.length()
      end while
    end if
    i
  end vectorsDouble

  /** `x + y` for one run of `Double`. */
  @AllocFree
  def add(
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
    val done = vectorsDouble(x, px, sx, y, py, sy, po, len)((a, b, at) => a.add(b).intoArray(out, at))
    run(x, px, sx, y, py, sy, out, po, done, len)(_ + _)
  end add

  /** `x - y` for one run of `Double`. */
  @AllocFree
  def subtract(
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
    val done = vectorsDouble(x, px, sx, y, py, sy, po, len)((a, b, at) => a.sub(b).intoArray(out, at))
    run(x, px, sx, y, py, sy, out, po, done, len)(_ - _)
  end subtract

  /** `x * y` for one run of `Double`. */
  @AllocFree
  def multiply(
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
    val done = vectorsDouble(x, px, sx, y, py, sy, po, len)((a, b, at) => a.mul(b).intoArray(out, at))
    run(x, px, sx, y, py, sy, out, po, done, len)(_ * _)
  end multiply

  /** `x / y` for one run of `Double`. Dividing by zero gives an infinity or NaN. */
  @AllocFree
  def divide(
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
    val done = vectorsDouble(x, px, sx, y, py, sy, po, len)((a, b, at) => a.div(b).intoArray(out, at))
    run(x, px, sx, y, py, sy, out, po, done, len)(_ / _)
  end divide

  /** `x > y` for one run of `Double`. False if either is NaN. */
  @AllocFree
  def greater(
      x: Array[Double],
      px: Int,
      sx: Int,
      y: Array[Double],
      py: Int,
      sy: Int,
      out: Array[Boolean],
      po: Int,
      len: Int
  ): Unit =
    val done =
      vectorsDouble(x, px, sx, y, py, sy, po, len)((a, b, at) => a.compare(VectorOperators.GT, b).intoArray(out, at))
    run(x, px, sx, y, py, sy, out, po, done, len)(_ > _)
  end greater

  /** `x >= y` for one run of `Double`. False if either is NaN. */
  @AllocFree
  def greaterOrEqual(
      x: Array[Double],
      px: Int,
      sx: Int,
      y: Array[Double],
      py: Int,
      sy: Int,
      out: Array[Boolean],
      po: Int,
      len: Int
  ): Unit =
    val done =
      vectorsDouble(x, px, sx, y, py, sy, po, len)((a, b, at) => a.compare(VectorOperators.GE, b).intoArray(out, at))
    run(x, px, sx, y, py, sy, out, po, done, len)(_ >= _)
  end greaterOrEqual

  /** `x == y` for one run of `Double`. False if either is NaN, and true of 0.0 and -0.0. */
  @AllocFree
  def equal(
      x: Array[Double],
      px: Int,
      sx: Int,
      y: Array[Double],
      py: Int,
      sy: Int,
      out: Array[Boolean],
      po: Int,
      len: Int
  ): Unit =
    val done =
      vectorsDouble(x, px, sx, y, py, sy, po, len)((a, b, at) => a.compare(VectorOperators.EQ, b).intoArray(out, at))
    run(x, px, sx, y, py, sy, out, po, done, len)(_ == _)
  end equal

  /** `x != y` for one run of `Double`. True if either is NaN, and false of 0.0 and -0.0. */
  @AllocFree
  def notEqual(
      x: Array[Double],
      px: Int,
      sx: Int,
      y: Array[Double],
      py: Int,
      sy: Int,
      out: Array[Boolean],
      po: Int,
      len: Int
  ): Unit =
    val done =
      vectorsDouble(x, px, sx, y, py, sy, po, len)((a, b, at) => a.compare(VectorOperators.NE, b).intoArray(out, at))
    run(x, px, sx, y, py, sy, out, po, done, len)(_ != _)
  end notEqual

  /** Whole vectors of a run; returns how many elements were done. `store` is given where to write each result. */
  private inline def vectorsFloat(
      x: Array[Float],
      px: Int,
      sx: Int,
      y: Array[Float],
      py: Int,
      sy: Int,
      po: Int,
      len: Int
  )(inline store: (FloatVector, FloatVector, Int) => Unit): Int =
    val bound = spf.loopBound(len)
    var i = 0
    if sx == 1 && sy == 1 then
      while i < bound do
        store(FloatVector.fromArray(spf, x, px + i), FloatVector.fromArray(spf, y, py + i), po + i)
        i += spf.length()
      end while
    else if sx == 1 && sy == 0 then
      val vy = FloatVector.broadcast(spf, y(py))
      while i < bound do
        store(FloatVector.fromArray(spf, x, px + i), vy, po + i)
        i += spf.length()
      end while
    else if sx == 0 && sy == 1 then
      val vx = FloatVector.broadcast(spf, x(px))
      while i < bound do
        store(vx, FloatVector.fromArray(spf, y, py + i), po + i)
        i += spf.length()
      end while
    end if
    i
  end vectorsFloat

  /** `x + y` for one run of `Float`. */
  @AllocFree
  def add(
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
    val done = vectorsFloat(x, px, sx, y, py, sy, po, len)((a, b, at) => a.add(b).intoArray(out, at))
    run(x, px, sx, y, py, sy, out, po, done, len)(_ + _)
  end add

  /** `x - y` for one run of `Float`. */
  @AllocFree
  def subtract(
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
    val done = vectorsFloat(x, px, sx, y, py, sy, po, len)((a, b, at) => a.sub(b).intoArray(out, at))
    run(x, px, sx, y, py, sy, out, po, done, len)(_ - _)
  end subtract

  /** `x * y` for one run of `Float`. */
  @AllocFree
  def multiply(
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
    val done = vectorsFloat(x, px, sx, y, py, sy, po, len)((a, b, at) => a.mul(b).intoArray(out, at))
    run(x, px, sx, y, py, sy, out, po, done, len)(_ * _)
  end multiply

  /** `x / y` for one run of `Float`. Dividing by zero gives an infinity or NaN. */
  @AllocFree
  def divide(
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
    val done = vectorsFloat(x, px, sx, y, py, sy, po, len)((a, b, at) => a.div(b).intoArray(out, at))
    run(x, px, sx, y, py, sy, out, po, done, len)(_ / _)
  end divide

  /** `x > y` for one run of `Float`. False if either is NaN. */
  @AllocFree
  def greater(
      x: Array[Float],
      px: Int,
      sx: Int,
      y: Array[Float],
      py: Int,
      sy: Int,
      out: Array[Boolean],
      po: Int,
      len: Int
  ): Unit =
    val done =
      vectorsFloat(x, px, sx, y, py, sy, po, len)((a, b, at) => a.compare(VectorOperators.GT, b).intoArray(out, at))
    run(x, px, sx, y, py, sy, out, po, done, len)(_ > _)
  end greater

  /** `x >= y` for one run of `Float`. False if either is NaN. */
  @AllocFree
  def greaterOrEqual(
      x: Array[Float],
      px: Int,
      sx: Int,
      y: Array[Float],
      py: Int,
      sy: Int,
      out: Array[Boolean],
      po: Int,
      len: Int
  ): Unit =
    val done =
      vectorsFloat(x, px, sx, y, py, sy, po, len)((a, b, at) => a.compare(VectorOperators.GE, b).intoArray(out, at))
    run(x, px, sx, y, py, sy, out, po, done, len)(_ >= _)
  end greaterOrEqual

  /** `x == y` for one run of `Float`. False if either is NaN, and true of 0.0 and -0.0. */
  @AllocFree
  def equal(
      x: Array[Float],
      px: Int,
      sx: Int,
      y: Array[Float],
      py: Int,
      sy: Int,
      out: Array[Boolean],
      po: Int,
      len: Int
  ): Unit =
    val done =
      vectorsFloat(x, px, sx, y, py, sy, po, len)((a, b, at) => a.compare(VectorOperators.EQ, b).intoArray(out, at))
    run(x, px, sx, y, py, sy, out, po, done, len)(_ == _)
  end equal

  /** `x != y` for one run of `Float`. True if either is NaN, and false of 0.0 and -0.0. */
  @AllocFree
  def notEqual(
      x: Array[Float],
      px: Int,
      sx: Int,
      y: Array[Float],
      py: Int,
      sy: Int,
      out: Array[Boolean],
      po: Int,
      len: Int
  ): Unit =
    val done =
      vectorsFloat(x, px, sx, y, py, sy, po, len)((a, b, at) => a.compare(VectorOperators.NE, b).intoArray(out, at))
    run(x, px, sx, y, py, sy, out, po, done, len)(_ != _)
  end notEqual

  /** Whole vectors of a run; returns how many elements were done. `store` is given where to write each result. */
  private inline def vectorsInt(
      x: Array[Int],
      px: Int,
      sx: Int,
      y: Array[Int],
      py: Int,
      sy: Int,
      po: Int,
      len: Int
  )(inline store: (IntVector, IntVector, Int) => Unit): Int =
    val bound = spi.loopBound(len)
    var i = 0
    if sx == 1 && sy == 1 then
      while i < bound do
        store(IntVector.fromArray(spi, x, px + i), IntVector.fromArray(spi, y, py + i), po + i)
        i += spi.length()
      end while
    else if sx == 1 && sy == 0 then
      val vy = IntVector.broadcast(spi, y(py))
      while i < bound do
        store(IntVector.fromArray(spi, x, px + i), vy, po + i)
        i += spi.length()
      end while
    else if sx == 0 && sy == 1 then
      val vx = IntVector.broadcast(spi, x(px))
      while i < bound do
        store(vx, IntVector.fromArray(spi, y, py + i), po + i)
        i += spi.length()
      end while
    end if
    i
  end vectorsInt

  /** `x + y` for one run of `Int`. Wraps on overflow. */
  @AllocFree
  def add(x: Array[Int], px: Int, sx: Int, y: Array[Int], py: Int, sy: Int, out: Array[Int], po: Int, len: Int): Unit =
    val done = vectorsInt(x, px, sx, y, py, sy, po, len)((a, b, at) => a.add(b).intoArray(out, at))
    run(x, px, sx, y, py, sy, out, po, done, len)(_ + _)
  end add

  /** `x - y` for one run of `Int`. Wraps on overflow. */
  @AllocFree
  def subtract(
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
    val done = vectorsInt(x, px, sx, y, py, sy, po, len)((a, b, at) => a.sub(b).intoArray(out, at))
    run(x, px, sx, y, py, sy, out, po, done, len)(_ - _)
  end subtract

  /** `x * y` for one run of `Int`. Wraps on overflow. */
  @AllocFree
  def multiply(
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
    val done = vectorsInt(x, px, sx, y, py, sy, po, len)((a, b, at) => a.mul(b).intoArray(out, at))
    run(x, px, sx, y, py, sy, out, po, done, len)(_ * _)
  end multiply

  // There is no SIMD integer division.
  /** `x / y` for one run of `Int`, rounded towards zero. `Int.MinValue / -1` wraps to `Int.MinValue`.
    *
    * @throws java.lang.ArithmeticException
    *   if an element of `y` is zero. The results before it have then been written to `out`.
    */
  @AllocFree
  @HotPath
  def divide(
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
    run(x, px, sx, y, py, sy, out, po, 0, len)(_ / _)

  /** `x % y` for one run of `Int`. A result which is not zero has the sign of `x`.
    *
    * @throws java.lang.ArithmeticException
    *   if an element of `y` is zero. The results before it have then been written to `out`.
    */
  @AllocFree
  @HotPath
  def remainder(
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
    run(x, px, sx, y, py, sy, out, po, 0, len)(_ % _)

  /** `x > y` for one run of `Int`. */
  @AllocFree
  def greater(
      x: Array[Int],
      px: Int,
      sx: Int,
      y: Array[Int],
      py: Int,
      sy: Int,
      out: Array[Boolean],
      po: Int,
      len: Int
  ): Unit =
    val done =
      vectorsInt(x, px, sx, y, py, sy, po, len)((a, b, at) => a.compare(VectorOperators.GT, b).intoArray(out, at))
    run(x, px, sx, y, py, sy, out, po, done, len)(_ > _)
  end greater

  /** `x >= y` for one run of `Int`. */
  @AllocFree
  def greaterOrEqual(
      x: Array[Int],
      px: Int,
      sx: Int,
      y: Array[Int],
      py: Int,
      sy: Int,
      out: Array[Boolean],
      po: Int,
      len: Int
  ): Unit =
    val done =
      vectorsInt(x, px, sx, y, py, sy, po, len)((a, b, at) => a.compare(VectorOperators.GE, b).intoArray(out, at))
    run(x, px, sx, y, py, sy, out, po, done, len)(_ >= _)
  end greaterOrEqual

  /** `x == y` for one run of `Int`. */
  @AllocFree
  def equal(
      x: Array[Int],
      px: Int,
      sx: Int,
      y: Array[Int],
      py: Int,
      sy: Int,
      out: Array[Boolean],
      po: Int,
      len: Int
  ): Unit =
    val done =
      vectorsInt(x, px, sx, y, py, sy, po, len)((a, b, at) => a.compare(VectorOperators.EQ, b).intoArray(out, at))
    run(x, px, sx, y, py, sy, out, po, done, len)(_ == _)
  end equal

  /** `x != y` for one run of `Int`. */
  @AllocFree
  def notEqual(
      x: Array[Int],
      px: Int,
      sx: Int,
      y: Array[Int],
      py: Int,
      sy: Int,
      out: Array[Boolean],
      po: Int,
      len: Int
  ): Unit =
    val done =
      vectorsInt(x, px, sx, y, py, sy, po, len)((a, b, at) => a.compare(VectorOperators.NE, b).intoArray(out, at))
    run(x, px, sx, y, py, sy, out, po, done, len)(_ != _)
  end notEqual

end ElementwiseRuns
