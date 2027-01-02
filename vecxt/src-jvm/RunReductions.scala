package vecxt

import vecxt.annotations.AllocFree
import vecxt.annotations.HotPath

import dev.ludovic.netlib.blas.JavaBLAS.getInstance as blas
import jdk.incubator.vector.ByteVector
import jdk.incubator.vector.DoubleVector
import jdk.incubator.vector.FloatVector
import jdk.incubator.vector.IntVector
import jdk.incubator.vector.VectorMask
import jdk.incubator.vector.VectorOperators
import jdk.incubator.vector.VectorShape
import jdk.incubator.vector.VectorSpecies

/** Reductions of one run of an `NDArray` (see [[NDArrayRuns]]): SIMD when its elements are adjacent, else the shared
  * scalar kernels.
  *
  * Four vector accumulators and no single-vector loop before the scalar tail, as in `doublearrays.reduceOp`.
  */
private[vecxt] object RunReductions:
  final val HasSimd = true

  private final val spd = DoubleVector.SPECIES_PREFERRED
  private final val spf = FloatVector.SPECIES_PREFERRED
  private final val spi = IntVector.SPECIES_PREFERRED
  private final val spb = ByteVector.SPECIES_PREFERRED

  // For `foldWide`: as many floats as there are doubles in a register. No shape holds a single float, so at least two.
  private final val spWide = if spd.length() >= 2 then spd else DoubleVector.SPECIES_128
  private final val spNarrow: VectorSpecies[java.lang.Float] =
    VectorSpecies.of(java.lang.Float.TYPE, VectorShape.forBitSize(spWide.length() * java.lang.Float.SIZE))

  private inline def foldDouble(
      data: Array[Double],
      from: Int,
      len: Int,
      inline initial: Double,
      inline op: VectorOperators.Associative
  )(
      inline f: (DoubleVector, DoubleVector) => DoubleVector,
      inline merge: (DoubleVector, DoubleVector) => DoubleVector,
      inline tail: (Double, Double) => Double
  ): Double =
    val sp = spd
    val l = sp.length()
    val end = from + len
    val step = 4 * l
    val bound4 = end - (len % step)
    var a0 = DoubleVector.broadcast(sp, initial)
    var a1 = DoubleVector.broadcast(sp, initial)
    var a2 = DoubleVector.broadcast(sp, initial)
    var a3 = DoubleVector.broadcast(sp, initial)
    var i = from
    while i < bound4 do
      a0 = f(a0, DoubleVector.fromArray(sp, data, i))
      a1 = f(a1, DoubleVector.fromArray(sp, data, i + l))
      a2 = f(a2, DoubleVector.fromArray(sp, data, i + 2 * l))
      a3 = f(a3, DoubleVector.fromArray(sp, data, i + 3 * l))
      i += step
    end while
    var t = merge(merge(a0, a1), merge(a2, a3)).reduceLanes(op)
    while i < end do
      t = tail(t, data(i))
      i += 1
    end while
    t
  end foldDouble

  private inline def foldFloat(
      data: Array[Float],
      from: Int,
      len: Int,
      inline initial: Float,
      inline op: VectorOperators.Associative
  )(
      inline f: (FloatVector, FloatVector) => FloatVector,
      inline merge: (FloatVector, FloatVector) => FloatVector,
      inline tail: (Double, Float) => Double
  ): Double =
    val sp = spf
    val l = sp.length()
    val end = from + len
    val step = 4 * l
    val bound4 = end - (len % step)
    var a0 = FloatVector.broadcast(sp, initial)
    var a1 = FloatVector.broadcast(sp, initial)
    var a2 = FloatVector.broadcast(sp, initial)
    var a3 = FloatVector.broadcast(sp, initial)
    var i = from
    while i < bound4 do
      a0 = f(a0, FloatVector.fromArray(sp, data, i))
      a1 = f(a1, FloatVector.fromArray(sp, data, i + l))
      a2 = f(a2, FloatVector.fromArray(sp, data, i + 2 * l))
      a3 = f(a3, FloatVector.fromArray(sp, data, i + 3 * l))
      i += step
    end while
    var t = merge(merge(a0, a1), merge(a2, a3)).reduceLanes(op).toDouble
    while i < end do
      t = tail(t, data(i))
      i += 1
    end while
    t
  end foldFloat

  private inline def widen(data: Array[Float], i: Int): DoubleVector =
    FloatVector.fromArray(spNarrow, data, i).convertShape(VectorOperators.F2D, spWide, 0).asInstanceOf[DoubleVector]

  /** Adds up `f(accumulator, elements)` in `Double`.
    *
    * It has half as many lanes as [[foldFloat]], which is the price of not overflowing, and of not losing small
    * elements once the total is large.
    */
  private inline def foldWide(data: Array[Float], from: Int, len: Int)(
      inline f: (DoubleVector, DoubleVector) => DoubleVector,
      inline tail: (Double, Float) => Double
  ): Double =
    val l = spWide.length()
    val end = from + len
    val step = 4 * l
    val bound4 = end - (len % step)
    var a0 = DoubleVector.zero(spWide)
    var a1 = DoubleVector.zero(spWide)
    var a2 = DoubleVector.zero(spWide)
    var a3 = DoubleVector.zero(spWide)
    var i = from
    while i < bound4 do
      a0 = f(a0, widen(data, i))
      a1 = f(a1, widen(data, i + l))
      a2 = f(a2, widen(data, i + 2 * l))
      a3 = f(a3, widen(data, i + 3 * l))
      i += step
    end while
    var t = a0.add(a1).add(a2.add(a3)).reduceLanes(VectorOperators.ADD)
    while i < end do
      t = tail(t, data(i))
      i += 1
    end while
    t
  end foldWide

  @AllocFree
  def sum(data: Array[Double], from: Int, len: Int, step: Int): Double =
    if step == 1 then foldDouble(data, from, len, 0.0, VectorOperators.ADD)(_.add(_), _.add(_), (t, x) => t + x)
    else StridedReductions.sum(data, from, len, step)

  @AllocFree
  def product(data: Array[Double], from: Int, len: Int, step: Int): Double =
    if step == 1 then foldDouble(data, from, len, 1.0, VectorOperators.MUL)(_.mul(_), _.mul(_), (t, x) => t * x)
    else StridedReductions.product(data, from, len, step)

  /** Sum of squared deviations from `μ`. */
  @AllocFree
  def sumSqDev(data: Array[Double], from: Int, len: Int, step: Int, μ: Double): Double =
    if step == 1 then
      val μVec = DoubleVector.broadcast(spd, μ)
      foldDouble(data, from, len, 0.0, VectorOperators.ADD)(
        (acc, v) =>
          val d = v.sub(μVec)
          d.fma(d, acc)
        ,
        _.add(_),
        (t, x) =>
          val d = x - μ
          t + d * d
      )
    else StridedReductions.sumSqDev(data, from, len, step, μ)

  @AllocFree
  def max(data: Array[Double], from: Int, len: Int, step: Int): Double =
    if step == 1 then
      foldDouble(data, from, len, Double.NegativeInfinity, VectorOperators.MAX)(
        _.max(_),
        _.max(_),
        (t, x) => Math.max(t, x)
      )
    else StridedReductions.max(data, from, len, step)

  @AllocFree
  def min(data: Array[Double], from: Int, len: Int, step: Int): Double =
    if step == 1 then
      foldDouble(data, from, len, Double.PositiveInfinity, VectorOperators.MIN)(
        _.min(_),
        _.min(_),
        (t, x) => Math.min(t, x)
      )
    else StridedReductions.min(data, from, len, step)

  /** Sum of the run, added up in `Double` and not rounded to `Float`. */
  @AllocFree
  def sum(data: Array[Float], from: Int, len: Int, step: Int): Double =
    if step == 1 then foldWide(data, from, len)(_.add(_), (t, x) => t + x.toDouble)
    else StridedReductions.sum(data, from, len, step)

  @AllocFree
  def product(data: Array[Float], from: Int, len: Int, step: Int): Double =
    if step == 1 then
      foldFloat(data, from, len, 1.0f, VectorOperators.MUL)(_.mul(_), _.mul(_), (t, x) => t * x.toDouble)
    else StridedReductions.product(data, from, len, step)

  /** Sum of squared deviations from `μ`, computed in `Double`, so the squares of `Float`s cannot overflow. */
  @AllocFree
  def sumSqDev(data: Array[Float], from: Int, len: Int, step: Int, μ: Double): Double =
    if step == 1 then
      val μVec = DoubleVector.broadcast(spWide, μ)
      foldWide(data, from, len)(
        (acc, v) =>
          val d = v.sub(μVec)
          d.fma(d, acc)
        ,
        (t, x) =>
          val d = x.toDouble - μ
          t + d * d
      )
    else StridedReductions.sumSqDev(data, from, len, step, μ)

  @AllocFree
  def max(data: Array[Float], from: Int, len: Int, step: Int): Float =
    if step == 1 then
      foldFloat(data, from, len, Float.NegativeInfinity, VectorOperators.MAX)(
        _.max(_),
        _.max(_),
        (t, x) => Math.max(t, x.toDouble)
      ).toFloat
    else StridedReductions.max(data, from, len, step)

  @AllocFree
  def min(data: Array[Float], from: Int, len: Int, step: Int): Float =
    if step == 1 then
      foldFloat(data, from, len, Float.PositiveInfinity, VectorOperators.MIN)(
        _.min(_),
        _.min(_),
        (t, x) => Math.min(t, x.toDouble)
      ).toFloat
    else StridedReductions.min(data, from, len, step)

  private inline def foldInt(
      data: Array[Int],
      from: Int,
      len: Int,
      inline initial: Int,
      inline op: VectorOperators.Associative
  )(
      inline f: (IntVector, IntVector) => IntVector,
      inline tail: (Int, Int) => Int
  ): Int =
    val sp = spi
    val l = sp.length()
    val end = from + len
    val step = 4 * l
    val bound4 = end - (len % step)
    var a0 = IntVector.broadcast(sp, initial)
    var a1 = IntVector.broadcast(sp, initial)
    var a2 = IntVector.broadcast(sp, initial)
    var a3 = IntVector.broadcast(sp, initial)
    var i = from
    while i < bound4 do
      a0 = f(a0, IntVector.fromArray(sp, data, i))
      a1 = f(a1, IntVector.fromArray(sp, data, i + l))
      a2 = f(a2, IntVector.fromArray(sp, data, i + 2 * l))
      a3 = f(a3, IntVector.fromArray(sp, data, i + 3 * l))
      i += step
    end while
    var t = f(f(a0, a1), f(a2, a3)).reduceLanes(op)
    while i < end do
      t = tail(t, data(i))
      i += 1
    end while
    t
  end foldInt

  @AllocFree
  def sum(data: Array[Int], from: Int, len: Int, step: Int): Int =
    if step == 1 then foldInt(data, from, len, 0, VectorOperators.ADD)(_.add(_), _ + _)
    else StridedReductions.sum(data, from, len, step)

  export StridedReductions.sumInDouble

  def dot(a: Array[Double], fromA: Int, stepA: Int, b: Array[Double], fromB: Int, stepB: Int, len: Int): Double =
    if stepA == 1 && stepB == 1 then blas.ddot(len, a, fromA, 1, b, fromB, 1)
    else StridedReductions.dot(a, fromA, stepA, b, fromB, stepB, len)

  @AllocFree
  def product(data: Array[Int], from: Int, len: Int, step: Int): Int =
    if step == 1 then foldInt(data, from, len, 1, VectorOperators.MUL)(_.mul(_), _ * _)
    else StridedReductions.product(data, from, len, step)

  @AllocFree
  def max(data: Array[Int], from: Int, len: Int, step: Int): Int =
    if step == 1 then foldInt(data, from, len, Int.MinValue, VectorOperators.MAX)(_.max(_), Math.max(_, _))
    else StridedReductions.max(data, from, len, step)

  @AllocFree
  def min(data: Array[Int], from: Int, len: Int, step: Int): Int =
    if step == 1 then foldInt(data, from, len, Int.MaxValue, VectorOperators.MIN)(_.min(_), Math.min(_, _))
    else StridedReductions.min(data, from, len, step)

  @AllocFree
  @HotPath
  def countTrue(data: Array[Boolean], from: Int, len: Int, step: Int): Int =
    if step == 1 then
      val l = spb.length()
      val end = from + len
      val bound = end - (len % l)
      var count = 0
      var i = from
      while i < bound do
        count += VectorMask.fromArray(spb, data, i).trueCount()
        i += l
      end while
      count + StridedReductions.countTrue(data, i, end - i, 1)
    else StridedReductions.countTrue(data, from, len, step)

  /** Whether any element equals `value`. */
  @AllocFree
  @HotPath
  def contains(data: Array[Boolean], from: Int, len: Int, step: Int, value: Boolean): Boolean =
    if step == 1 then
      val l = spb.length()
      val end = from + len
      val bound = end - (len % l)
      var found = false
      var i = from
      while i < bound && !found do
        val mask = VectorMask.fromArray(spb, data, i)
        found = if value then mask.anyTrue() else !mask.allTrue()
        i += l
      end while
      found || StridedReductions.contains(data, i, end - i, 1, value)
    else StridedReductions.contains(data, from, len, step, value)

end RunReductions
