package vecxt

import vecxt.ndarray.*

/** Broadcasting for [[ndarray.NDArray]]: repeating an array along axes of size 1, without copying, so that it fits
  * another shape.
  *
  * The rules are those of numpy. Shapes are compared from the last axis backwards, missing axes at the front count as
  * size 1, and an axis of size 1 stretches to match the other.
  *
  * The elementwise operators such as `+` do not broadcast by themselves. Call [[broadcastTo]] or [[broadcastPair]]
  * first.
  *
  * {{{
  * val a = NDArray(Array(1.0, 2.0, 3.0, 4.0, 5.0, 6.0), Array(2, 3))
  * val column = NDArray.fromArray(Array(10.0, 20.0)).unsqueeze(1)
  * a + column // throws ShapeMismatchException
  * a + column.broadcastTo(a.shape) // => [[11.0, 13.0, 15.0], [22.0, 24.0, 26.0]]
  * }}}
  */
object broadcast:

  /** Thrown when a shape cannot be broadcast to another.
    *
    * {{{
    * broadcastShape(Array(2, 3), Array(2)) // throws BroadcastException
    * }}}
    */
  class BroadcastException(msg: String) extends RuntimeException(msg)

  /** Thrown when an operation on two arrays needs shapes that match, and they do not. The elementwise operators, `dot`
    * and `matmul` throw it.
    *
    * {{{
    * NDArray.fromArray(Array(1.0, 2.0)) + NDArray.fromArray(Array(1.0, 2.0, 3.0)) // throws ShapeMismatchException
    * }}}
    */
  class ShapeMismatchException(msg: String) extends RuntimeException(msg)

  /** True if two shapes have the same rank and element-wise equal dimensions.
    *
    * {{{
    * sameShape(Array(2, 3), Array(2, 3)) // => true
    * sameShape(Array(2, 3), Array(1, 2, 3)) // => false
    * }}}
    */
  def sameShape(a: Array[Int], b: Array[Int]): Boolean =
    if a.length != b.length then false
    else
      var i = 0
      var eq = true
      while i < a.length && eq do
        if a(i) != b(i) then eq = false
        end if
        i += 1
      end while
      eq

  /** Compute the output shape for broadcasting two shapes.
    *
    * Shapes are right-aligned; a dimension of 1 expands to match the other.
    *
    * {{{
    * broadcastShape(Array(2, 3), Array(3)) // => [2, 3]
    * broadcastShape(Array(4, 1), Array(1, 5)) // => [4, 5]
    * broadcastShape(Array(2, 3), Array(2)) // throws BroadcastException
    * }}}
    *
    * @throws vecxt.broadcast.BroadcastException
    *   if the shapes are incompatible. The dimension in its message counts from the front of the output shape.
    */
  def broadcastShape(a: Array[Int], b: Array[Int]): Array[Int] =
    val n = math.max(a.length, b.length)
    val out = new Array[Int](n)
    var i = 0
    while i < n do
      val ai = i - (n - a.length)
      val bi = i - (n - b.length)
      val da = if ai < 0 then 1 else a(ai)
      val db = if bi < 0 then 1 else b(bi)
      if da == db then out(i) = da
      else if da == 1 then out(i) = db
      else if db == 1 then out(i) = da
      else
        throw BroadcastException(
          s"Cannot broadcast shapes [${a.mkString(",")}] and [${b.mkString(",")}]: " +
            s"incompatible at dimension $i ($da vs $db)"
        )
      end if
      i += 1
    end while
    out
  end broadcastShape

  /** Compute broadcast-extended strides for `arr` viewed as having `outShape`.
    *
    * Prepends 0s for dimensions padded on the left; sets stride to 0 for original dimensions of size 1 (broadcast).
    *
    * It does not check that `arr` can be broadcast to `outShape`. Use [[broadcastTo]], which does.
    *
    * {{{
    * val a = NDArray(Array(1, 2, 3, 4, 5, 6), Array(2, 3))
    * broadcastStrides(a, Array(4, 2, 3)) // => [0, 1, 2]
    * broadcastStrides(NDArray.fromArray(Array(1, 2)).unsqueeze(1), Array(2, 3)) // => [1, 0]
    * }}}
    */
  def broadcastStrides(arr: NDArray[?], outShape: Array[Int]): Array[Int] =
    val n = outShape.length
    val strides = new Array[Int](n)
    var i = 0
    while i < n do
      val arrIdx = i - (n - arr.ndim)
      if arrIdx < 0 then strides(i) = 0
      else if arr.shape(arrIdx) == 1 then strides(i) = 0
      else strides(i) = arr.strides(arrIdx)
      end if
      i += 1
    end while
    strides
  end broadcastStrides

  extension [A](arr: NDArray[A])

    /** Return a zero-copy view of this NDArray broadcast to `targetShape`.
      *
      * Dimensions of size 1 are expanded via stride 0; prepended dimensions (when `targetShape` has more dims) also get
      * stride 0. If the shape is already `targetShape`, this returns `arr` itself.
      *
      * {{{
      * val row = NDArray.fromArray(Array(1, 2, 3))
      * row.broadcastTo(Array(2, 3)) // => [[1, 2, 3], [1, 2, 3]]
      * row.unsqueeze(1).broadcastTo(Array(3, 2)) // => [[1, 1], [2, 2], [3, 3]]
      * NDArray.scalar(7).broadcastTo(Array(2, 2)) // => [[7, 7], [7, 7]]
      * row.broadcastTo(Array(3, 2)) // throws BroadcastException
      * }}}
      *
      * Caveat: indices along a stretched axis share one element. Writing to one of them writes to all of them, and to
      * `arr`. Use `deepCopy` first if the result is to be changed.
      *
      * {{{
      * val row = NDArray.fromArray(Array(1, 2, 3))
      * val b = row.broadcastTo(Array(2, 3))
      * b(0, 0) = 100
      * b // => [[100, 2, 3], [100, 2, 3]]
      * row // => [100, 2, 3]
      * }}}
      *
      * As in numpy, an axis of size 1 can also be stretched to size 0, which gives an array without elements.
      *
      * {{{
      * NDArray.scalar(7).broadcastTo(Array(0, 2)).numel // => 0
      * NDArray.scalar(7).broadcastTo(Array(-1, 2)) // throws InvalidNDArray
      * NDArray.scalar(7).broadcastTo(Array(70000, 70000)) // throws InvalidNDArray
      * }}}
      *
      * @param targetShape
      *   the shape of the result, which must have at least as many axes as `arr`
      * @throws vecxt.broadcast.BroadcastException
      *   if the shapes are incompatible
      * @throws vecxt.InvalidNDArray
      *   if the shapes are compatible, but `targetShape` has a negative dimension or more than `Int.MaxValue` elements
      */
    def broadcastTo(targetShape: Array[Int]): NDArray[A] =
      if sameShape(arr.shape, targetShape) then arr
      else
        if arr.ndim > targetShape.length then
          throw BroadcastException(
            s"Cannot broadcast shape [${arr.shape.mkString(",")}] to [${targetShape.mkString(",")}]: " +
              "source has more dimensions than target"
          )
        end if
        val n = targetShape.length
        var i = 0
        while i < n do
          val arrIdx = i - (n - arr.ndim)
          val da = if arrIdx < 0 then 1 else arr.shape(arrIdx)
          val dt = targetShape(i)
          if da != dt && da != 1 then
            throw BroadcastException(
              s"Cannot broadcast shape [${arr.shape.mkString(",")}] to [${targetShape.mkString(",")}]: " +
                s"incompatible at dimension $i ($da vs $dt)"
            )
          end if
          i += 1
        end while
        mkNDArray(arr.data, targetShape.clone(), broadcastStrides(arr, targetShape), arr.offset)
  end extension

  /** Broadcast both operands to their common shape.
    *
    * Returns `(a', b')` where both have `shape == broadcastShape(a.shape, b.shape)`. Both are views, as from
    * [[broadcastTo]].
    *
    * {{{
    * val column = NDArray.fromArray(Array(1.0, 2.0)).unsqueeze(1)
    * val row = NDArray.fromArray(Array(10.0, 20.0, 30.0))
    * val (a, b) = broadcastPair(column, row)
    * a // => [[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]]
    * a + b // => [[11.0, 21.0, 31.0], [12.0, 22.0, 32.0]]
    * }}}
    *
    * @throws vecxt.broadcast.BroadcastException
    *   if the shapes are incompatible
    * @throws vecxt.InvalidNDArray
    *   if the common shape has more than `Int.MaxValue` elements
    */
  def broadcastPair[A](a: NDArray[A], b: NDArray[A]): (NDArray[A], NDArray[A]) =
    val outShape = broadcastShape(a.shape, b.shape)
    (a.broadcastTo(outShape), b.broadcastTo(outShape))
  end broadcastPair

end broadcast
