package vecxt

import vecxt.NDArrayElementwise.*
import vecxt.annotations.HotPath
import vecxt.broadcast.*
import vecxt.ndarray.*

/** Logic and counting for `NDArray[Boolean]`, the masks that comparisons such as `a > 1.0` give.
  *
  * Operands must have the same shape. Shapes are not broadcast for you: call `broadcastTo` first. The one exception is
  * a 0-d array, which acts as a single Boolean. Every operation works on any layout, including slices, transposes,
  * reversed and broadcast views, except `not!`, which needs a contiguous array.
  *
  * In the examples a mask is written as nested rows, so `[[true, false], [false, true]]` has the first row
  * `true, false`.
  *
  * {{{
  * val a = NDArray(Array(1, 4, 2, 5, 3, 6), Array(2, 3))
  * val m = (a > 1) && (a < 5)
  * m // => [[false, true, true], [true, false, false]]
  * m.countTrue // => 3
  * m.any(0) // => [true, true, true]
  * m.all(0) // => [false, false, false]
  * }}}
  */
object NDArrayBooleanOps:
  export vecxt.NDArrayBooleanGuards.*

  // ── Loops for views, one method for each operation (see `NDArrayElementwise`) ──

  // `&` and `|`, not `&&` and `||`, which are branches that a random mask makes unpredictable.
  private def andViews(a: NDArray[Boolean], b: NDArray[Boolean]): NDArray[Boolean] =
    zip(a, b)((x, px, sx, y, py, sy, out, po, len) => run(x, px, sx, y, py, sy, out, po, 0, len)(_ & _))
  private def orViews(a: NDArray[Boolean], b: NDArray[Boolean]): NDArray[Boolean] =
    zip(a, b)((x, px, sx, y, py, sy, out, po, len) => run(x, px, sx, y, py, sy, out, po, 0, len)(_ | _))

  // A view and a single Boolean.

  private def andValue(a: NDArray[Boolean], s: Boolean): NDArray[Boolean] =
    zipNumber(a, Array(s))((x, px, sx, y, py, sy, out, po, len) => run(x, px, sx, y, py, sy, out, po, 0, len)(_ & _))
  private def orValue(a: NDArray[Boolean], s: Boolean): NDArray[Boolean] =
    zipNumber(a, Array(s))((x, px, sx, y, py, sy, out, po, len) => run(x, px, sx, y, py, sy, out, po, 0, len)(_ | _))

  @HotPath
  private def notView(a: NDArray[Boolean]): NDArray[Boolean] = map(a)(x => !x)

  /** Folds the elements along `axis` with `f`, starting from `initial`. `axis` must be valid, and `f` must not depend
    * on the order of the elements. The same structure as `NDArrayReductions.reduceAxis`.
    */
  private[NDArrayBooleanOps] inline def reduceAxisBool(
      a: NDArray[Boolean],
      axis: Int,
      inline initial: Boolean,
      inline f: (Boolean, Boolean) => Boolean
  ): NDArray[Boolean] =
    val outShape = removeAxis(a.shape, axis)
    val outN = shapeProduct(outShape)
    val out = new Array[Boolean](outN)
    java.util.Arrays.fill(out, initial)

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
      else
        while j < end do
          out(posOut) = f(out(posOut), a.data(posIn))
          posIn += stepIn
          posOut += stepOut
          j += 1
        end while
      end if
    end while

    mkNDArray(out, outShape, colMajorStrides(outShape), 0)
  end reduceAxisBool

  /** The number of true elements along `axis`, which must be valid. */
  @HotPath
  private[NDArrayBooleanOps] def countTrueAxis(
      a: NDArray[Boolean],
      axis: Int
  ): NDArray[Int] =
    val outShape = removeAxis(a.shape, axis)
    val outN = shapeProduct(outShape)
    val out = new Array[Int](outN)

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
      while j < end do
        if a.data(posIn) then out(posOut) += 1
        end if
        posIn += stepIn
        posOut += stepOut
        j += 1
      end while
    end while

    mkNDArray(out, outShape, colMajorStrides(outShape), 0)
  end countTrueAxis

  /** A copy of `shape` without the entry at `axis`, which must be valid. */
  private[NDArrayBooleanOps] def removeAxis(shape: Array[Int], axis: Int): Array[Int] =
    val result = new Array[Int](shape.length - 1)
    var i = 0
    var j = 0
    while i < shape.length do
      if i != axis then
        result(j) = shape(i)
        j += 1
      end if
      i += 1
    end while
    result
  end removeAxis

  // ── Flat-array loop helpers (col-major fast path) ────────────────────────

  /** The opposite of each element, in a new array. */
  @HotPath
  private def flatUnaryNot(data: Array[Boolean]): Array[Boolean] =
    val n = data.length
    val out = new Array[Boolean](n)
    var i = 0
    while i < n do
      out(i) = !data(i)
      i += 1
    end while
    out
  end flatUnaryNot

  // ── Extension methods on NDArray[Boolean] ─────────────────────────────────

  extension (a: NDArray[Boolean])

    // ── Logical binary ops (same shape required) ──────────────────────────

    /** A mask that is true where both masks are true. The result is a new array. If either mask is 0-d, its value is
      * combined with every element of the other.
      *
      * Unlike `&&` for two Booleans, the right side is always evaluated, so it cannot guard against an error on the
      * right.
      *
      * {{{
      * val m = NDArray(Array(true, false, false, false, true, false), Array(2, 3))
      * val right = NDArray(Array(false, false, false, true, true, true), Array(2, 3))
      * m && right // => [[false, false, true], [false, false, false]]
      * m && NDArray.scalar(true) // => [[true, false, true], [false, false, false]]
      * m && m.T // throws ShapeMismatchException
      * }}}
      *
      * @throws vecxt.broadcast.ShapeMismatchException
      *   if the shapes differ and neither array is 0-d
      */
    def &&(b: NDArray[Boolean]): NDArray[Boolean] =
      if b.ndim == 0 then andValue(a, b.data(b.offset))
      else if a.ndim == 0 then andValue(b, a.data(a.offset))
      else if !sameShape(a.shape, b.shape) then
        throw ShapeMismatchException(
          s"Logical && requires same shape: [${a.shape.mkString(",")}] vs [${b.shape.mkString(",")}]. " +
            "Use broadcastTo to align shapes first."
        )
      else if a.isColMajor && b.isColMajor then
        mkNDArray(BooleanArrayOps.and(a.data, b.data), a.shape.clone(), colMajorStrides(a.shape), 0)
      else andViews(a, b)
      end if
    end &&

    /** A mask that is true where at least one of the masks is true. The result is a new array. If either mask is 0-d,
      * its value is combined with every element of the other. The right side is always evaluated.
      *
      * {{{
      * val m = NDArray(Array(true, false, false, false, true, false), Array(2, 3))
      * val right = NDArray(Array(false, false, false, true, true, true), Array(2, 3))
      * m || right // => [[true, false, true], [false, true, true]]
      * m || NDArray.scalar(false) // => [[true, false, true], [false, false, false]]
      * }}}
      *
      * @throws vecxt.broadcast.ShapeMismatchException
      *   if the shapes differ and neither array is 0-d
      */
    def ||(b: NDArray[Boolean]): NDArray[Boolean] =
      if b.ndim == 0 then orValue(a, b.data(b.offset))
      else if a.ndim == 0 then orValue(b, a.data(a.offset))
      else if !sameShape(a.shape, b.shape) then
        throw ShapeMismatchException(
          s"Logical || requires same shape: [${a.shape.mkString(",")}] vs [${b.shape.mkString(",")}]. " +
            "Use broadcastTo to align shapes first."
        )
      else if a.isColMajor && b.isColMajor then
        mkNDArray(BooleanArrayOps.or(a.data, b.data), a.shape.clone(), colMajorStrides(a.shape), 0)
      else orViews(a, b)
      end if
    end ||

    // ── Unary ops ──────────────────────────────────────────────────────────

    /** A new mask with every element reversed. There is no `!` for a mask, so `!m` does not compile.
      *
      * {{{
      * val m = NDArray(Array(true, false, false, false, true, false), Array(2, 3))
      * m.not // => [[false, true, false], [true, true, true]]
      * }}}
      */
    def not: NDArray[Boolean] =
      if a.isColMajor then mkNDArray(flatUnaryNot(a.data), a.shape.clone(), colMajorStrides(a.shape), 0)
      else notView(a)

    /** Reverses every element in place. Every array that shares `data` changes too.
      *
      * This array must be contiguous: dense, in column-major or row-major order, and covering all of `data`. So the
      * transpose of a whole matrix is accepted, and a slice is not. Use [[not]] for any other layout.
      *
      * {{{
      * val m = NDArray(Array(true, false, false, false), Array(2, 2))
      * m.`not!`
      * m // => [[false, true], [true, true]]
      * m.T.`not!`
      * m // => [[true, false], [false, false]]
      * m.slice(0, 0, 1).`not!` // throws InvalidNDArray
      * }}}
      *
      * @throws vecxt.InvalidNDArray
      *   if this array is not contiguous
      */
    @HotPath
    def `not!`: Unit =
      if !a.isContiguous then throw InvalidNDArray("In-place ops require a contiguous NDArray")
      end if
      var i = 0
      while i < a.data.length do
        a.data(i) = !a.data(i)
        i += 1
      end while
    end `not!`

    // ── Full reductions ────────────────────────────────────────────────────

    /** Whether at least one element is true. False for an array with no elements.
      *
      * {{{
      * val a = NDArray(Array(1, 4, 2, 5, 3, 6), Array(2, 3))
      * (a > 5).any // => true
      * (a > 6).any // => false
      * }}}
      */
    @HotPath
    def any: Boolean =
      var found = false
      NDArrayRuns.foreachRun(a) { (start, len, step) =>
        if !found then found = RunReductions.contains(a.data, start, len, step, true)
        end if
      }
      found
    end any

    /** Whether every element is true. True for an array with no elements.
      *
      * {{{
      * val a = NDArray(Array(1, 4, 2, 5, 3, 6), Array(2, 3))
      * (a > 0).all // => true
      * (a > 1).all // => false
      * }}}
      */
    @HotPath
    def all: Boolean =
      var found = false
      NDArrayRuns.foreachRun(a) { (start, len, step) =>
        if !found then found = RunReductions.contains(a.data, start, len, step, false)
        end if
      }
      !found
    end all

    /** The number of elements that are true.
      *
      * {{{
      * val a = NDArray(Array(1, 4, 2, 5, 3, 6), Array(2, 3))
      * (a > 2).countTrue // => 4
      * }}}
      */
    @HotPath
    def countTrue: Int =
      var count = 0
      NDArrayRuns.foreachRun(a)((start, len, step) => count += RunReductions.countTrue(a.data, start, len, step))
      count
    end countTrue

    // ── Axis reductions ────────────────────────────────────────────────────

    /** Whether at least one element along `axis` is true. The result has one axis fewer: for a matrix, axis 0 gives an
      * answer for each column and axis 1 for each row. A 1-d array gives a 0-d one.
      *
      * {{{
      * val m = NDArray(Array(true, false, false, false, true, false), Array(2, 3))
      * m.any(0) // => [true, false, true]
      * m.any(1) // => [true, false]
      * m.any(-1) // throws InvalidNDArray
      * }}}
      *
      * @throws vecxt.InvalidNDArray
      *   if `axis` is not in `0 until ndim`. A negative axis does not count from the end
      */
    def any(axis: Int): NDArray[Boolean] =
      if axis < 0 || axis >= a.ndim then throw InvalidNDArray(s"Axis $axis out of range [0, ${a.ndim})")
      end if
      reduceAxisBool(a, axis, false, _ || _)
    end any

    /** Whether every element along `axis` is true. The result has one axis fewer: for a matrix, axis 0 gives an answer
      * for each column and axis 1 for each row.
      *
      * {{{
      * val m = NDArray(Array(true, true, false, true, true, true), Array(2, 3))
      * m.all(0) // => [true, false, true]
      * m.all(1) // => [false, true]
      * }}}
      *
      * @throws vecxt.InvalidNDArray
      *   if `axis` is not in `0 until ndim`. A negative axis does not count from the end
      */
    def all(axis: Int): NDArray[Boolean] =
      if axis < 0 || axis >= a.ndim then throw InvalidNDArray(s"Axis $axis out of range [0, ${a.ndim})")
      end if
      reduceAxisBool(a, axis, true, _ && _)
    end all

    /** The number of true elements along `axis`. The result has one axis fewer: for a matrix, axis 0 gives a count for
      * each column and axis 1 for each row.
      *
      * {{{
      * val m = NDArray(Array(true, false, false, false, true, false), Array(2, 3))
      * m.countTrue(0) // => [1, 0, 1]
      * m.countTrue(1) // => [2, 0]
      * }}}
      *
      * @throws vecxt.InvalidNDArray
      *   if `axis` is not in `0 until ndim`. A negative axis does not count from the end
      */
    def countTrue(axis: Int): NDArray[Int] =
      if axis < 0 || axis >= a.ndim then throw InvalidNDArray(s"Axis $axis out of range [0, ${a.ndim})")
      end if
      countTrueAxis(a, axis)
    end countTrue

  end extension

end NDArrayBooleanOps
