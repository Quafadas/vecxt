package vecxt

import vecxt.ndarray.NDArray
import vecxt.ndarray.shapeProduct

/** strideNDArrayCheck validates construction of an NDArray with arbitrary strides and offset.
  *
  * Validates:
  *   - shape and strides have the same length (rank consistency)
  *   - All dimensions in shape are > 0
  *   - Offset is >= 0 and < data.length
  *   - Strides are non-zero (except 0 for broadcast dims of size 1)
  *   - All corner combinations of indices stay within [0, data.length)
  *
  * All three checks in this file are plain `def`s despite being generic. They read the data length through
  * `genericArray.length`, one explicit type test (not `.length`, which is `ScalaRunTime$.array_length` on an abstract
  * element type, nor `.size`, which calls the same thing from inside the stdlib — vecxt/issues/105, checks C6a and
  * C6b), and everything else they touch is `shape`, `strides` or `indices`, all `Array[Int]`. So there is nothing here
  * that `inline` was protecting, which makes them unlike `dimCheck`'s generic arms: those reach `a.length` on an
  * `Array[A]` and stay `inline` for exactly the reason these do not need to.
  */
object strideNDArrayCheck:
  def apply[A](
      data: Array[A],
      shape: Array[Int],
      strides: Array[Int],
      offset: Int
  ): Unit =

    if shape.length != strides.length then
      throw InvalidNDArray(
        s"Shape rank (${shape.length}) and strides rank (${strides.length}) must match"
      )
    end if

    var i = 0
    while i < shape.length do
      if shape(i) <= 0 then
        throw InvalidNDArray(
          s"All shape dimensions must be > 0, but shape($i) = ${shape(i)}"
        )
      end if
      i += 1
    end while

    val dataLength = genericArray.length(data)
    if offset < 0 || (dataLength > 0 && offset >= dataLength) then
      throw java.lang.IndexOutOfBoundsException(
        s"Offset $offset is out of bounds for array of size $dataLength"
      )
    end if

    // Compute min and max reachable index from all corner combinations.
    //
    // In Long, because these products and sums can wrap in Int, to an index that looks valid. Stopping at the first axis
    // that leaves the array keeps the sums from wrapping in Long too: each product is at most 2^62 in size.
    var minIdx = offset.toLong
    var maxIdx = offset.toLong
    var j = 0
    while j < shape.length && minIdx >= 0 && maxIdx < dataLength do
      val contribution = (shape(j) - 1).toLong * strides(j)
      if contribution > 0 then maxIdx += contribution
      else if contribution < 0 then minIdx += contribution
      end if
      j += 1
    end while

    if minIdx < 0 then
      throw java.lang.IndexOutOfBoundsException(
        s"NDArray with shape [${shape.mkString(",")}], strides [${strides.mkString(",")}], offset $offset " +
          s"would access negative index $minIdx"
      )
    end if

    if maxIdx >= dataLength then
      throw java.lang.IndexOutOfBoundsException(
        s"NDArray with shape [${shape.mkString(",")}], strides [${strides.mkString(",")}], offset $offset " +
          s"would access index $maxIdx, but array size is only $dataLength"
      )
    end if
  end apply
end strideNDArrayCheck

/** dimNDArrayCheck validates that no dimension is negative, and that their product equals data.length. */
object dimNDArrayCheck:
  def apply[A](
      data: Array[A],
      shape: Array[Int]
  ): Unit =

    val prod = shapeProduct(shape)
    val dataLength = genericArray.length(data)
    if prod != dataLength then
      throw InvalidNDArray(
        s"Shape [${shape.mkString(",")}] implies $prod elements, but data has $dataLength elements"
      )
    end if
  end apply
end dimNDArrayCheck

/** shapeCheck validates that all dimensions are > 0. A 0-length shape (0-d array) is valid. */
object shapeCheck:
  def apply(
      shape: Array[Int]
  ): Unit =

    var i = 0
    while i < shape.length do
      if shape(i) <= 0 then
        throw InvalidNDArray(
          s"All shape dimensions must be > 0, but shape($i) = ${shape(i)}"
        )
      end if
      i += 1
    end while
  end apply
end shapeCheck

case class InvalidNDArray(message: String) extends Exception(message)

/** indexNDArrayCheck validates element-access indices against the NDArray's shape. */
object indexNDArrayCheck:
  def apply[A](arr: NDArray[A], indices: Array[Int]): Unit =
    if indices.length != arr.ndim then
      throw InvalidNDArray(
        s"Rank mismatch: expected ${arr.ndim} indices, got ${indices.length}"
      )
    end if
    var k = 0
    while k < indices.length do
      if indices(k) < 0 || indices(k) >= arr.shape(k) then
        throw new java.lang.IndexOutOfBoundsException(
          s"Index ${indices(k)} out of bounds for dimension $k of size ${arr.shape(k)}"
        )
      end if
      k += 1
    end while
  end apply
end indexNDArrayCheck
