package vecxt

import vecxt.matrix.*
import vecxt.ndarray.*

/** Zero-copy conversions between [[matrix.Matrix]] and [[ndarray.NDArray]].
  *
  * Both types describe a strided view of a flat array, so converting only rewraps the backing array. Neither direction
  * repeats the bounds check: the source was checked when it was made, and the same elements are reachable afterwards.
  */
object MatrixNDArrayBridge:

  extension [A](m: Matrix[A])
    /** This matrix as a 2-D NDArray of shape `[rows, cols]`.
      *
      * Zero-copy for any layout: the result shares the backing array, so writes to one are visible in the other. Use
      * `deepCopy` on the result for an independent array.
      */
    def toNDArray: NDArray[A] =
      mkNDArray(m.raw, Array[Int](m.rows, m.cols), Array[Int](m.rowStride, m.colStride), m.offset)
  end extension

  extension [A](arr: NDArray[A])
    /** This 2-D NDArray as a Matrix, with axis 0 as the rows and axis 1 as the columns.
      *
      * Zero-copy for any strides: the result shares the backing array, so writes to one are visible in the other.
      *
      * @throws InvalidNDArray
      *   if the array is not 2-D. There is no guess at whether a 1-D array is a row or a column: use `unsqueeze(0)` or
      *   `unsqueeze(1)` first to say which.
      */
    def toMatrix: Matrix[A] =
      if arr.ndim != 2 then
        throw InvalidNDArray(s"toMatrix requires a 2-D NDArray, but got shape [${arr.shape.mkString(",")}]")
      end if
      Matrix.mkMatrix(
        arr.data,
        Layout(
          arr.shape(0),
          arr.shape(1),
          arr.strides(0),
          arr.strides(1),
          arr.offset,
          genericArray.length(arr.data)
        )
      )
    end toMatrix
  end extension

end MatrixNDArrayBridge
