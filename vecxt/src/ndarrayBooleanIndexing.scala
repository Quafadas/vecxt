package vecxt

import scala.reflect.ClassTag

import vecxt.BooleanArrays.trues
import vecxt.broadcast.*
import vecxt.ndarray.*
import vecxt.ndarrayOps.readableWhileWriting
import vecxt.ndarrayOps.toArray

/** Selecting and setting the elements of an `NDArray` with a mask: `a(mask)` and `a(mask) = value`.
  *
  * A mask has the shape of the array, and usually comes from a comparison.
  *
  * {{{
  * val a = NDArray(Array(1, 4, 2, 5, 3, 6), Array(2, 3))
  * a(a > 3) // => [4, 5, 6]
  * a(a > 3) = 0
  * a // => [[1, 2, 3], [0, 0, 0]]
  * }}}
  */
object NDArrayBooleanIndexing:

  extension [A: ClassTag](arr: NDArray[A])

    /** The elements where `mask` is true, as a new 1-d array.
      *
      * They come in column-major order, whatever the layout of the array: down the first column, then the second. NumPy
      * would give them row by row. Transpose both the array and the mask for that order.
      *
      * {{{
      * val a = NDArray(Array(1, 4, 2, 5, 3, 6), Array(2, 3))
      * a // => [[1, 2, 3], [4, 5, 6]]
      * val even = (a % 2) =:= 0
      * a(even) // => [4, 2, 6]
      * a.T(even.T) // => [2, 4, 6]
      * a(a > 6).shape // => [0]
      * a(even.T) // throws ShapeMismatchException
      * }}}
      *
      * The result is a copy, so writing to it does not change this array. In particular `a(mask) += 1` compiles and
      * does nothing to `a`. Use `a(mask) = value` to set elements, or `a += where(mask, 1, 0)` to add to them.
      *
      * {{{
      * val a = NDArray(Array(1, 2, 3), Array(3))
      * a(a > 1) += 10
      * a // => [1, 2, 3]
      * }}}
      *
      * @param mask
      *   must have the shape of this array. It is not broadcast
      * @throws vecxt.broadcast.ShapeMismatchException
      *   if the shapes differ
      */
    inline def apply(mask: NDArray[Boolean]): NDArray[A] =

      if !sameShape(arr.shape, mask.shape) then
        throw ShapeMismatchException(
          s"Boolean indexing requires arr and mask to have the same shape: [${arr.shape.mkString(",")}] vs [${mask.shape.mkString(",")}]."
        )
      end if

      val data = if arr.isColMajor then arr.data else arr.toArray
      val keep = if mask.isColMajor then mask.data else mask.toArray
      val count = keep.trues
      val out = new Array[A](count)
      // Every element is written, and the next one overwrites it unless it was selected. A branch on a random mask
      // would be mispredicted about every other element.
      var j = 0
      var i = 0
      while j < count do
        out(j) = data(i)
        j += (if keep(i) then 1 else 0)
        i += 1
      end while
      mkNDArray(out, Array(count), Array(1), 0)
    end apply

    /** Sets the elements where `mask` is true to `value`, in place. This is what `a(mask) = value` calls.
      *
      * It writes to `data`, so every array that shares it changes too. The mask may have any layout, and may even share
      * memory with this array.
      *
      * {{{
      * val a = NDArray(Array(1.0, -4.0, -2.0, 5.0, 3.0, -6.0), Array(2, 3))
      * a(a < 0.0) = 0.0
      * a // => [[1.0, 0.0, 3.0], [0.0, 5.0, 0.0]]
      * a.slice(1, 0, 2)(a.slice(1, 0, 2) > 0.0) = 9.0 // throws InvalidNDArray
      * }}}
      *
      * @param mask
      *   must have the shape of this array. It is not broadcast
      * @param value
      *   a single value. To take values from another array, use `where`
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

end NDArrayBooleanIndexing
