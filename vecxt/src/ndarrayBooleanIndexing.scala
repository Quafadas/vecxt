package vecxt

import scala.annotation.targetName
import scala.reflect.ClassTag

import vecxt.NDArrayBooleanOps.countTrue
import vecxt.broadcast.*
import vecxt.ndarray.*
import vecxt.ndarrayOps.readableWhileWriting

/** Setting the elements of an `NDArray` that a mask selects: `a(mask) = value` and `a(mask) = values`.
  *
  * A mask has the shape of the array, and usually comes from a comparison. Reading with one, `a(mask)`, is a method of
  * `NDArray` itself.
  *
  * {{{
  * val a = NDArray(Array(1, 4, 2, 5, 3, 6), Array(2, 3))
  * a(a > 3) // => [4, 5, 6]
  * a(a > 3) += 10
  * a // => [[1, 2, 3], [14, 15, 16]]
  * a(a > 3) = 0
  * a // => [[1, 2, 3], [0, 0, 0]]
  * }}}
  */
object NDArrayBooleanIndexing:

  extension [A: ClassTag](arr: NDArray[A])

    /** Sets the elements where `mask` is true to `value`, in place. This is what `a(mask) = value` calls.
      *
      * It writes to `data`, so every array that shares it changes too. The mask may have any layout, and may even share
      * memory with this array.
      *
      * {{{
      * val a = NDArray(Array(1.0, -4.0, -2.0, 5.0, 3.0, -6.0), Array(2, 3))
      * a(a < 0.0) = 0.0
      * a // => [[1.0, 0.0, 3.0], [0.0, 5.0, 0.0]]
      * val firstTwo = a.slice(1, 0, 2)
      * firstTwo(firstTwo > 0.0) = 9.0 // throws InvalidNDArray
      * }}}
      *
      * @param mask
      *   must have the shape of this array. It is not broadcast
      * @param value
      *   a single value. For a different value in each place, assign an `NDArray` with one element for each true
      * @throws vecxt.broadcast.ShapeMismatchException
      *   if the shapes differ
      * @throws vecxt.InvalidNDArray
      *   if this array is not contiguous, as most slices are not
      */
    inline def update(mask: NDArray[Boolean], value: A): Unit =

      if !sameShape(arr.shape, mask.shape) then
        throw ShapeMismatchException(
          s"Boolean mask assignment requires arr and mask to have the same shape: [${arr.shape.mkString(",")}] vs [${mask.shape.mkString(",")}]."
        )
      end if
      if !arr.isContiguous then throw InvalidNDArray("Boolean mask assignment requires a contiguous NDArray")
      end if

      if (arr.isColMajor && mask.isColMajor) || (arr.isRowMajor && mask.isRowMajor) then
        val v = new Array[A](1)
        v(0) = value
        WhereKernel.assign(mask.data, v, arr.data, arr.numel)
      else
        val keep = readableWhileWriting(mask, arr)
        val n = arr.numel
        val ndim = arr.ndim
        val cumProd = colMajorStrides(arr.shape)
        // Neighbours along the first axis are a fixed step apart, so only the start of each column needs the divisions.
        val rows = if ndim == 0 then 1 else arr.shape(0)
        val stepArr = if ndim == 0 then 0 else arr.strides(0)
        val stepMask = if ndim == 0 then 0 else keep.strides(0)
        var j = 0
        while j < n do
          var posArr = arr.offset
          var posMask = keep.offset
          var k = 1
          while k < ndim do
            val coord = (j / cumProd(k)) % arr.shape(k)
            posArr += coord * arr.strides(k)
            posMask += coord * keep.strides(k)
            k += 1
          end while
          val end = j + rows
          while j < end do
            // Always writes, so that the choice need not be a branch, which a random mask would mispredict.
            val old = arr.data(posArr)
            arr.data(posArr) = if keep.data(posMask) then value else old
            posArr += stepArr
            posMask += stepMask
            j += 1
          end while
        end while
      end if
    end update

  end extension

  extension [A](arr: NDArray[A])
    /** Sets the elements where `mask` is true to `values`, in column-major order: the order in which `a(mask)` returns
      * them. Changes this array in place, which must be contiguous and have the same shape as `mask`.
      *
      * `values` is 1-d with one element for each true in `mask`, or 0-d, which sets them all to the same value. If it
      * does not fit, nothing is changed.
      *
      * {{{
      * val a = NDArray(Array(1.0, 2.0, 3.0), Array(3))
      * a(a > 1.0) = NDArray(Array(20.0, 30.0), Array(2))
      * a // => [1.0, 20.0, 30.0]
      * }}}
      *
      * @throws vecxt.broadcast.ShapeMismatchException
      *   if the shapes of this array and `mask` differ, or `values` does not fit
      * @throws vecxt.InvalidNDArray
      *   if this array is not contiguous, as most slices are not
      */
    @targetName("updateMasked")
    def update(mask: NDArray[Boolean], values: NDArray[A]): Unit =
      assignSelected(arr, mask, values)
  end extension

  /** `arr(mask)`. The result has the same runtime element type as `arr`. */
  private[vecxt] def select[A](arr: NDArray[A], mask: NDArray[Boolean]): NDArray[A] =
    if !sameShape(arr.shape, mask.shape) then
      throw ShapeMismatchException(
        s"Boolean indexing requires arr and mask to have the same shape: [${arr.shape.mkString(",")}] vs [${mask.shape.mkString(",")}]."
      )
    end if
    val count = mask.countTrue
    val out = elementTag(arr).newArray(count)
    // Reading an abstract `A` would box every element (vecxt/issues/105, check C6a), so recover the concrete type first.
    (out: Any) match
      case o: Array[Double]  => gather(arr.data.asInstanceOf[Array[Double]], arr, mask, o)
      case o: Array[Float]   => gather(arr.data.asInstanceOf[Array[Float]], arr, mask, o)
      case o: Array[Int]     => gather(arr.data.asInstanceOf[Array[Int]], arr, mask, o)
      case o: Array[Long]    => gather(arr.data.asInstanceOf[Array[Long]], arr, mask, o)
      case o: Array[Boolean] => gather(arr.data.asInstanceOf[Array[Boolean]], arr, mask, o)
      case o: Array[Byte]    => gather(arr.data.asInstanceOf[Array[Byte]], arr, mask, o)
      case o: Array[Short]   => gather(arr.data.asInstanceOf[Array[Short]], arr, mask, o)
      case o: Array[Char]    => gather(arr.data.asInstanceOf[Array[Char]], arr, mask, o)
      case o: Array[AnyRef]  => gather(arr.data.asInstanceOf[Array[AnyRef]], arr, mask, o)
      case other => throw new IllegalArgumentException(s"Not a recognised array type: ${other.getClass.getName}")
    end match
    mkNDArray(out, Array(count), Array(1), 0)
  end select

  /** `arr(mask) = values`. Everything is checked before the first write. */
  private[vecxt] def assignSelected[A](arr: NDArray[A], mask: NDArray[Boolean], values: NDArray[A]): Unit =
    if !sameShape(arr.shape, mask.shape) then
      throw ShapeMismatchException(
        s"Boolean mask assignment requires arr and mask to have the same shape: [${arr.shape.mkString(",")}] vs [${mask.shape.mkString(",")}]."
      )
    end if
    if !arr.isContiguous then throw InvalidNDArray("Boolean mask assignment requires a contiguous NDArray")
    end if
    val count = mask.countTrue
    if values.ndim > 1 || (values.ndim == 1 && values.numel != count) then
      throw ShapeMismatchException(
        s"Boolean mask assignment selects $count elements, so it needs values of shape [$count] or a 0-d array, not [${values.shape.mkString(",")}]."
      )
    end if
    val keep = readableWhileWriting(mask, arr)
    val from = readableWhileWriting(values, arr)(using elementTag(arr))
    (arr.data: Any) match
      case o: Array[Double]  => scatter(from.data.asInstanceOf[Array[Double]], from, keep, count, o, arr)
      case o: Array[Float]   => scatter(from.data.asInstanceOf[Array[Float]], from, keep, count, o, arr)
      case o: Array[Int]     => scatter(from.data.asInstanceOf[Array[Int]], from, keep, count, o, arr)
      case o: Array[Long]    => scatter(from.data.asInstanceOf[Array[Long]], from, keep, count, o, arr)
      case o: Array[Boolean] => scatter(from.data.asInstanceOf[Array[Boolean]], from, keep, count, o, arr)
      case o: Array[Byte]    => scatter(from.data.asInstanceOf[Array[Byte]], from, keep, count, o, arr)
      case o: Array[Short]   => scatter(from.data.asInstanceOf[Array[Short]], from, keep, count, o, arr)
      case o: Array[Char]    => scatter(from.data.asInstanceOf[Array[Char]], from, keep, count, o, arr)
      case o: Array[AnyRef]  => scatter(from.data.asInstanceOf[Array[AnyRef]], from, keep, count, o, arr)
      case other => throw new IllegalArgumentException(s"Not a recognised array type: ${other.getClass.getName}")
    end match
  end assignSelected

  private def elementTag[A](arr: NDArray[A]): ClassTag[A] = ClassTag(arr.elementClass)

  /** Fills `out` with the selected elements. `inline` for the concrete element type.
    *
    * Every element is written, and the next one overwrites it unless it was selected. A branch on a random mask would
    * be mispredicted about every other element.
    */
  private inline def gather[B](src: Array[B], arr: NDArray[?], mask: NDArray[Boolean], out: Array[B]): Unit =
    val keep = mask.data
    var j = 0
    if arr.isColMajor && mask.isColMajor then
      val count = out.length
      var i = 0
      while j < count do
        out(j) = src(i)
        j += (if keep(i) then 1 else 0)
        i += 1
      end while
    else
      foreachColumn(arr, mask, j < out.length) { (pos, posMask) =>
        out(j) = src(pos)
        j += (if keep(posMask) then 1 else 0)
      }
    end if
  end gather

  /** Writes the `count` elements of `values` to the selected places, without a branch for the same reason. */
  private inline def scatter[B](
      src: Array[B],
      values: NDArray[?],
      mask: NDArray[Boolean],
      count: Int,
      out: Array[B],
      arr: NDArray[?]
  ): Unit =
    val keep = mask.data
    var j = 0
    if arr.isColMajor && mask.isColMajor && values.isColMajor && values.ndim == 1 then
      var i = 0
      while j < count do
        val value = src(j)
        val old = out(i)
        out(i) = if keep(i) then value else old
        j += (if keep(i) then 1 else 0)
        i += 1
      end while
    else
      val step = if values.ndim == 0 then 0 else values.strides(0)
      foreachColumn(arr, mask, j < count) { (pos, posMask) =>
        val value = src(values.offset + j * step)
        val old = out(pos)
        out(pos) = if keep(posMask) then value else old
        j += (if keep(posMask) then 1 else 0)
      }
    end if
  end scatter

  /** Calls `f` with the place of each element in `a.data` and in `b.data`, in column-major order, while `continue`. The
    * shapes must be the same.
    */
  private inline def foreachColumn(a: NDArray[?], b: NDArray[?], inline continue: Boolean)(
      inline f: (Int, Int) => Unit
  ): Unit =
    val n = a.numel
    val ndim = a.ndim
    // Neighbours along the first axis are a fixed step apart, so only the start of each column needs the divisions.
    val rows = if ndim == 0 then 1 else a.shape(0)
    val stepA = if ndim == 0 then 0 else a.strides(0)
    val stepB = if ndim == 0 then 0 else b.strides(0)
    var start = 0
    while start < n && continue do
      var posA = a.offset
      var posB = b.offset
      var rest = start / rows
      var k = 1
      while k < ndim do
        val coord = rest % a.shape(k)
        rest /= a.shape(k)
        posA += coord * a.strides(k)
        posB += coord * b.strides(k)
        k += 1
      end while
      var i = 0
      while i < rows && continue do
        f(posA, posB)
        posA += stepA
        posB += stepB
        i += 1
      end while
      start += rows
    end while
  end foreachColumn

end NDArrayBooleanIndexing
