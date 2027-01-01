package vecxt

import vecxt.matrix.*
import vecxt.ndarray.*

/** Zero-copy conversions between [[matrix.Matrix]] and [[ndarray.NDArray]].
  *
  * Both types describe a strided view of a flat array, so converting only rewraps the backing array. Neither direction
  * repeats the bounds check: the source was checked when it was made, and the same elements are reachable afterwards.
  *
  * {{{
  * val m = Matrix.fromRows(Array(1.0, 2.0, 3.0), Array(4.0, 5.0, 6.0))
  * m.toNDArray.sum(0) // => [5.0, 7.0, 9.0]
  * m.toNDArray.toMatrix // => [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
  * }}}
  */
object MatrixNDArrayBridge:

  extension [A](m: Matrix[A])
    /** This matrix as a 2-D NDArray of shape `[rows, cols]`.
      *
      * Zero-copy for any layout: the result shares the backing array, so writes to one are visible in the other. Use
      * `deepCopy` on the result for an independent array.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0, 2.0, 3.0), Array(4.0, 5.0, 6.0))
      * val a = m.toNDArray
      * a.shape // => [2, 3]
      * a(1, 0) = 40.0
      * m // => [[1.0, 2.0, 3.0], [40.0, 5.0, 6.0]]
      * m(::, 1 to 2).toNDArray // => [[2.0, 3.0], [5.0, 6.0]]
      * }}}
      */
    def toNDArray: NDArray[A] =
      mkNDArray(m.raw, Array[Int](m.rows, m.cols), Array[Int](m.rowStride, m.colStride), m.offset)
  end extension

  extension [A](arr: NDArray[A])
    /** This 2-D NDArray as a Matrix, with axis 0 as the rows and axis 1 as the columns.
      *
      * Zero-copy for any strides: the result shares the backing array, so writes to one are visible in the other.
      *
      * {{{
      * val a = NDArray(Array(1, 2, 3, 4, 5, 6), Array(2, 3))
      * a.toMatrix // => [[1, 3, 5], [2, 4, 6]]
      * a.T.toMatrix.shape // => (3, 2)
      *
      * val v = NDArray.fromArray(Array(1, 2, 3))
      * v.toMatrix // throws InvalidNDArray
      * v.unsqueeze(1).toMatrix // => [[1], [2], [3]]
      * }}}
      *
      * Caveat: for a view made by `broadcastTo`, repeated elements share memory in the matrix too. Setting one sets all
      * of them, and methods that change the whole matrix in place, such as `+=`, throw [[UnsupportedLayoutException]].
      *
      * @throws vecxt.InvalidNDArray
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
