package vecxt

/** strideMatInstantiateCheck performs a set of safety checks when constructing a matrix view with arbitrary strides and
  * offset into a backing array, so that no element of the view is outside the array. Every strided `Matrix(...)`
  * factory calls it.
  *
  * It checks that:
  *   - the number of rows and the number of columns are positive. An empty matrix is rejected, unless the array is
  *     empty too.
  *   - the offset is within the bounds of the backing array.
  *   - the smallest and the largest index that the matrix can reach, given its strides and offset, are within the
  *     bounds of the array.
  *
  * Any strides are allowed if those hold. A zero stride repeats one row or column (broadcasting), and a negative stride
  * reverses an axis.
  *
  * {{{
  * val raw = Array(1, 2, 3, 4, 5, 6)
  * val check = vecxt.strideMatInstantiateCheck
  *
  * check(raw, rows = 2, cols = 3, rowStride = 3, colStride = 1, offset = 0)
  * check(raw, rows = 2, cols = 3, rowStride = -3, colStride = 1, offset = 3)
  * check(raw, rows = 100, cols = 6, rowStride = 0, colStride = 1, offset = 0)
  *
  * check(raw, 3, 3, 3, 1, 0) // throws IndexOutOfBoundsException
  * check(raw, 2, 3, -3, 1, 0) // throws IndexOutOfBoundsException
  * check(raw, 1, 1, 1, 1, 6) // throws IndexOutOfBoundsException
  * check(raw, 0, 3, 1, 1, 0) // throws InvalidMatrix
  * }}}
  *
  * Caveat: it does not check whether different elements of the matrix share a place in the array.
  *
  * @throws vecxt.InvalidMatrix
  *   if `rows` or `cols` is not positive
  * @throws java.lang.IndexOutOfBoundsException
  *   if the offset, or any element, is outside the array
  */
object strideMatInstantiateCheck:

  /** All of the checks only ever read a length - never an element - so the concrete/generic split only has to happen
    * once, here, rather than being duplicated across every overload below.
    */
  private def checkLengths(length: Int, rows: Row, cols: Col, rowStride: Int, colStride: Int, offset: Int): Unit =

    // An empty matrix over an empty array has no elements to check. Arithmetic on an empty selection makes these.
    if length == 0 && offset == 0 && rows >= 0 && cols >= 0 && (rows == 0 || cols == 0) then return
    end if

    // Check basic dimension validity
    if rows <= 0 || cols <= 0 then throw InvalidMatrix(rows, cols, length)
    end if

    // Check offset bounds
    if offset < 0 || offset >= length then
      throw java.lang.IndexOutOfBoundsException(
        s"Offset $offset is out of bounds for array of size $length"
      )
    end if

    // For 1x1 matrices, enforce sensible strides for semantic clarity
    // if rows == 1 && cols == 1 then
    //   if (rowStride != 0 && rowStride != 1) || (colStride != 0 && colStride != 1) then
    //     throw IllegalArgumentException(
    //       s"For 1x1 matrix, strides should be 0 (broadcast) or 1 (standard). Got rowStride=$rowStride, colStride=$colStride"
    //     )
    // end if

    // Compute the min and max reachable index by accumulating each axis's own contribution independently, rather
    // than enumerating the 4 corners (row in {0, rows-1}) x (col in {0, cols-1}) and taking min/max over them.
    // linearIndex is separable (offset + row*rowStride + col*colStride, each axis independent of the other), so
    // the global min/max over the box is exactly the sum of each axis's own min/max contribution — same technique
    // as strideNDArrayCheck in NDArrayCheck.scala, specialised here to exactly two axes instead of a loop over
    // shape.length. No behaviour change: allocates nothing, where the corner-enumeration version built two Seqs, a
    // for-comprehension and a third Seq on every matrix construction, including every zero-copy submatrix view.
    //
    // In Long, because these products and sums can wrap in Int, to an index that looks valid. They cannot wrap in
    // Long: each product is at most 2^62 in size, and below it by more than any offset.
    var minIndex = offset.toLong
    var maxIndex = offset.toLong

    val rowContribution = (rows - 1).toLong * rowStride
    if rowContribution > 0 then maxIndex += rowContribution
    else if rowContribution < 0 then minIndex += rowContribution
    end if

    val colContribution = (cols - 1).toLong * colStride
    if colContribution > 0 then maxIndex += colContribution
    else if colContribution < 0 then minIndex += colContribution
    end if

    // Check bounds
    if minIndex < 0 then
      throw java.lang.IndexOutOfBoundsException(
        s"Matrix with dimensions ($rows, $cols), strides ($rowStride, $colStride), and offset $offset " +
          s"would access negative index $minIndex"
      )
    end if

    if maxIndex >= length then
      throw java.lang.IndexOutOfBoundsException(
        s"Matrix with dimensions ($rows, $cols), strides ($rowStride, $colStride), and offset $offset " +
          s"would access index $maxIndex, but array size is only $length"
      )
    end if
  end checkLengths

  // Generic arm: the length comes from `genericArray.length`, a single explicit type test (vecxt/issues/105).
  // Neither `.length` (ScalaRunTime.array_length, check C6a) nor `.size` (the same call one frame down inside
  // ArrayOps.size$extension, check C6b) is right here. The concrete overloads below use `.length`, which is a
  // single `arraylength` instruction, and overload resolution picks them whenever the caller's type is concrete.
  /** Checks a layout against an array of any element type.
    *
    * @param raw
    *   The underlying data array. Only its length is read.
    * @param rows
    *   Number of matrix rows
    * @param cols
    *   Number of matrix columns
    * @param rowStride
    *   Memory offset between consecutive rows
    * @param colStride
    *   Memory offset between consecutive columns
    * @param offset
    *   Starting position in the data array
    */
  def apply[A](raw: Array[A], rows: Row, cols: Col, rowStride: Int, colStride: Int, offset: Int): Unit =
    checkLengths(genericArray.length(raw), rows, cols, rowStride, colStride, offset)

  /** The same check for an `Array[Double]`. */
  def apply(raw: Array[Double], rows: Row, cols: Col, rowStride: Int, colStride: Int, offset: Int): Unit =
    checkLengths(raw.length, rows, cols, rowStride, colStride, offset)

  /** The same check for an `Array[Float]`. */
  def apply(raw: Array[Float], rows: Row, cols: Col, rowStride: Int, colStride: Int, offset: Int): Unit =
    checkLengths(raw.length, rows, cols, rowStride, colStride, offset)

  /** The same check for an `Array[Int]`. */
  def apply(raw: Array[Int], rows: Row, cols: Col, rowStride: Int, colStride: Int, offset: Int): Unit =
    checkLengths(raw.length, rows, cols, rowStride, colStride, offset)

  /** The same check for an `Array[Long]`. */
  def apply(raw: Array[Long], rows: Row, cols: Col, rowStride: Int, colStride: Int, offset: Int): Unit =
    checkLengths(raw.length, rows, cols, rowStride, colStride, offset)

  /** The same check for an `Array[Boolean]`. */
  def apply(raw: Array[Boolean], rows: Row, cols: Col, rowStride: Int, colStride: Int, offset: Int): Unit =
    checkLengths(raw.length, rows, cols, rowStride, colStride, offset)
end strideMatInstantiateCheck
