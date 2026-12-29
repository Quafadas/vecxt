package vecxt

import scala.reflect.ClassTag

import vecxt.BooleanArrays.trues
import vecxt.broadcast.*
import vecxt.ndarray.*
import vecxt.ndarrayOps.readableWhileWriting
import vecxt.ndarrayOps.toArray

object NDArrayBooleanIndexing:

  extension [A: ClassTag](arr: NDArray[A])

    /** Select elements where mask is true. Returns a 1-D col-major NDArray. Mask must have the same shape as arr.
      * Result length = mask.countTrue.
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

    /** Set elements where mask is true to `value`. Mutates arr.data in-place. Mask must have the same shape as arr, and
      * arr must be contiguous.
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
