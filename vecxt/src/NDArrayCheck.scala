package vecxt

import vecxt.ndarray.NDArray
import vecxt.ndarray.shapeProduct

/** strideNDArrayCheck validates construction of an NDArray with arbitrary strides and offset.
  *
  * Validates:
  *   - shape and strides have the same length (rank consistency)
  *   - All dimensions in shape are > 0
  *   - Offset is >= 0 and < data.length
  *   - All corner combinations of indices stay within [0, data.length)
  *
  * It does not reject a stride of 0, which is how an element is repeated, nor strides that make different indices share
  * an element.
  *
  * `NDArray(data, shape, strides, offset)` calls this, so there is normally no need to.
  *
  * All three checks in this file are plain `def`s despite being generic. They read the data length through
  * `genericArray.length`, one explicit type test (not `.length`, which is `ScalaRunTime$.array_length` on an abstract
  * element type, nor `.size`, which calls the same thing from inside the stdlib — vecxt/issues/105, checks C6a and
  * C6b), and everything else they touch is `shape`, `strides` or `indices`, all `Array[Int]`. So there is nothing here
  * that `inline` was protecting, which makes them unlike `dimCheck`'s generic arms: those reach `a.length` on an
  * `Array[A]` and stay `inline` for exactly the reason these do not need to.
  */
object strideNDArrayCheck:
  /** Returns normally if the arguments describe a valid array, and throws if not.
    *
    * {{{
    * val data = Array(1, 2, 3, 4, 5, 6)
    * vecxt.strideNDArrayCheck(data, Array(2, 3), Array(3, 1), 0) // returns normally
    * vecxt.strideNDArrayCheck(data, Array(3), Array(-1), 2) // returns normally
    * vecxt.strideNDArrayCheck(data, Array(3), Array(-1), 1) // throws IndexOutOfBoundsException
    * vecxt.strideNDArrayCheck(data, Array(2, 3), Array(1), 0) // throws InvalidNDArray
    * }}}
    *
    * @param data
    *   the backing array, of which only the length is read
    * @param shape
    *   the size of each axis. Empty for a 0-dimensional array.
    * @param strides
    *   how far one step along each axis moves through `data`
    * @param offset
    *   the position in `data` of the first element
    * @throws vecxt.InvalidNDArray
    *   if `shape` and `strides` differ in length, or a dimension is not positive
    * @throws java.lang.IndexOutOfBoundsException
    *   if `offset` or any element falls outside `data`
    */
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

/** dimNDArrayCheck validates that no dimension is negative, and that their product equals data.length.
  *
  * `NDArray(data, shape)` calls this.
  */
object dimNDArrayCheck:
  /** Returns normally if `data` holds exactly as many elements as `shape` needs, and throws if not.
    *
    * {{{
    * vecxt.dimNDArrayCheck(Array(1, 2, 3, 4, 5, 6), Array(2, 3)) // returns normally
    * vecxt.dimNDArrayCheck(Array(1, 2, 3), Array(2, 3)) // throws InvalidNDArray
    * }}}
    *
    * Dimensions of 0 are accepted, for an empty array.
    *
    * @throws vecxt.InvalidNDArray
    *   if a dimension is negative, or the product of `shape` is not the length of `data`
    */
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

/** shapeCheck validates that all dimensions are > 0. A 0-length shape (0-d array) is valid.
  *
  * The factories that allocate, such as `NDArray.zeros`, call this, and so does `reshape`.
  */
object shapeCheck:
  /** Returns normally if every dimension is positive, and throws if not.
    *
    * It does not check that the number of elements fits in an `Int`.
    *
    * {{{
    * vecxt.shapeCheck(Array(2, 3)) // returns normally
    * vecxt.shapeCheck(Array.empty[Int]) // returns normally
    * vecxt.shapeCheck(Array(2, 0)) // throws InvalidNDArray
    * }}}
    *
    * @throws vecxt.InvalidNDArray
    *   if a dimension is 0 or negative
    */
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

/** Thrown when an NDArray has the wrong number of axes, or a shape or axis that an operation cannot use.
  *
  * An index outside an axis is a `java.lang.IndexOutOfBoundsException` instead. Shapes of two arrays that do not fit
  * together are a [[broadcast.BroadcastException]] or [[broadcast.ShapeMismatchException]].
  *
  * {{{
  * NDArray.fromArray(Array(1, 2)).T // throws InvalidNDArray
  * NDArray.fromArray(Array(1, 2)).sum(1) // throws InvalidNDArray
  * }}}
  *
  * @param message
  *   what was wrong, including the shape or axis
  */
case class InvalidNDArray(message: String) extends Exception(message)

/** indexNDArrayCheck validates element-access indices against the NDArray's shape.
  *
  * Reading and writing with an `Array[Int]` of indices call this.
  */
object indexNDArrayCheck:
  /** Returns normally if `indices` names an element of `arr`, and throws if not.
    *
    * {{{
    * val a = NDArray.zeros[Int](Array(2, 3))
    * vecxt.indexNDArrayCheck(a, Array(1, 2)) // returns normally
    * vecxt.indexNDArrayCheck(a, Array(2, 1)) // throws IndexOutOfBoundsException
    * vecxt.indexNDArrayCheck(a, Array(1)) // throws InvalidNDArray
    * }}}
    *
    * @param indices
    *   one index for each axis
    * @throws vecxt.InvalidNDArray
    *   if there is not exactly one index for each axis
    * @throws java.lang.IndexOutOfBoundsException
    *   if an index is negative or too large
    */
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
