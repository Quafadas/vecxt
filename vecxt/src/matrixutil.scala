package vecxt

import scala.reflect.ClassTag

import vecxt.MatrixInstance.*
import vecxt.matrix.*

// import vecxt.arrayUtil.printArr
/** Operations that treat a [[matrix.Matrix]] as rows, columns or diagonals, and that transpose or join matrices. They
  * work for any element type and for any layout, views included.
  *
  * Most of them copy. [[transpose]] does not, and the `InPlace` methods write into the matrix they are called on. To
  * select rows or columns without copying, index the matrix instead: `m(0, ::)`.
  */
object matrixUtil:
  /** A vertical direction, or an edge to start from: an argument of the directed versions of [[diag]].
    *
    * {{{
    * val m = Matrix.fromRows(Array(1, 2, 3), Array(4, 5, 6))
    * m.diag(0, Vertical.Bottom, Horizontal.Right) // => [4, 2]
    * }}}
    */
  enum Vertical:
    case Top, Bottom
  end Vertical

  /** A horizontal direction, or an edge to start from: an argument of the directed versions of [[diag]].
    *
    * {{{
    * val m = Matrix.fromRows(Array(1, 2, 3), Array(4, 5, 6))
    * m.diag(2, Vertical.Top, Horizontal.Left) // => [3, 5]
    * }}}
    */
  enum Horizontal:
    case Left, Right
  end Horizontal

  /** Writes `src` into row `i` of `dest`, for any layout `dest` may have.
    *
    * Extracted because the `mapRows*` / `mapCols*` family all used to write back via
    * `updateInPlace(Array[Int](idx), ::, ...)`, which allocates three arrays per line: the one-element `Array[Int]`
    * naming the line, and then — inside `updateInPlace` — `range(::, n)`, which is `Array.from((0 until n).toArray)`
    * and so builds the full index array *twice*. None of that survives here: the line index stays an `Int`, and the
    * walk is the same hoisted-base strided loop as `row`, degenerating to an `arraycopy` for a contiguous row.
    *
    * Top-level rather than a member of the `Matrix[A]` extension below because `mapRows[B]` writes into a `Matrix[B]`,
    * so the destination's element type is independent of the source's.
    */
  private inline def writeRow[C](dest: Matrix[C], i: Int, src: Array[C]): Unit =
    if src.length != dest.cols then throw MatrixDimensionMismatch(1, dest.cols, 1, src.length)
    end if
    val base = dest.layout.linearIndex(i, 0)
    if dest.colStride == 1 then System.arraycopy(src, 0, dest.raw, base, dest.cols)
    else
      var j = 0
      var idx = base
      while j < dest.cols do
        dest.raw(idx) = src(j)
        idx += dest.colStride
        j += 1
      end while
    end if
  end writeRow

  /** Column-wise mirror of [[writeRow]]. */
  private inline def writeCol[C](dest: Matrix[C], i: Int, src: Array[C]): Unit =
    if src.length != dest.rows then throw MatrixDimensionMismatch(dest.rows, 1, src.length, 1)
    end if
    val base = dest.layout.linearIndex(0, i)
    if dest.rowStride == 1 then System.arraycopy(src, 0, dest.raw, base, dest.rows)
    else
      var j = 0
      var idx = base
      while j < dest.rows do
        dest.raw(idx) = src(j)
        idx += dest.rowStride
        j += 1
      end while
    end if
  end writeCol

  /** Copies every element of `src` into the dense column-major buffer `dest` (of `destRows` rows), placing `src`'s
    * `(0, 0)` at `(rowOff, colOff)`. Shared by `horzcat` and `vertcat`, which differ only in which offset they advance.
    *
    * Three paths, narrowing:
    *   - `src` is contiguous column-major *and* lands as one contiguous run (`rowOff == 0`, and its rows span the full
    *     destination height) — a single `arraycopy` for the whole matrix. Both operands of `horzcat` hit this.
    *   - `src` is contiguous column-major but interleaves with the other operand — one `arraycopy` per column. Both
    *     operands of `vertcat` hit this, since there `destRows > src.rows` by construction.
    *   - anything else — a strided read through `linearIndex`, correct for any layout at all.
    *
    * `hasSimpleContiguousMemoryLayout` rather than bare `isDenseColMajor` is what makes the `arraycopy` paths sound: it
    * additionally requires `dataLength == numel`, which excludes a view that is dense by stride but still carries a
    * larger parent array behind it.
    */
  private inline def blitInto[C](
      src: Matrix[C],
      dest: Array[C],
      destRows: Int,
      rowOff: Int,
      colOff: Int
  ): Unit =
    if src.hasSimpleContiguousMemoryLayout && src.isDenseColMajor then
      if rowOff == 0 && destRows == src.rows then System.arraycopy(src.raw, 0, dest, colOff * destRows, src.numel)
      else
        var j = 0
        while j < src.cols do
          System.arraycopy(src.raw, j * src.rows, dest, (colOff + j) * destRows + rowOff, src.rows)
          j += 1
        end while
      end if
    else
      src.layout.foreach2D { (i, j) =>
        dest(rowOff + i + (colOff + j) * destRows) = src.raw(src.layout.linearIndex(i, j))
      }
    end if
  end blitInto

  extension [A](m: Matrix[A])

    /** Replaces each row with `f` of that row, in place.
      *
      * `f` receives a copy of the row, so it may change or return its argument. It must return an array as long as the
      * row. Calling this on a view changes the matrix it came from.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0, 3.0), Array(2.0, 6.0))
      * m.mapRowsInPlace(row => row / row.sum)
      * m // => [[0.25, 0.75], [0.25, 0.75]]
      *
      * // Only the last two columns.
      * val w = Matrix.fromRows(Array(1, 2, 3), Array(4, 5, 6))
      * w(::, 1 to 2).mapRowsInPlace(_.reverse)
      * w // => [[1, 3, 2], [4, 6, 5]]
      * }}}
      *
      * @throws vecxt.MatrixDimensionMismatch
      *   if `f` returns an array of another length. Rows before that one have already been replaced.
      */
    inline def mapRowsInPlace(
        inline f: Array[A] => Array[A]
    )(using ClassTag[A]): Unit =
      var idx = 0
      while idx < m.rows do
        writeRow(m, idx, f(m.row(idx)))
        idx += 1
      end while
    end mapRowsInPlace

    /** A new matrix of the same shape, in which each row is `f` of the same row of this one.
      *
      * `f` receives a copy of the row, and must return an array as long as the row. If it returns one number, use
      * [[mapRowsToScalar]].
      *
      * {{{
      * val m = Matrix.fromRows(Array(1, 2, 3), Array(4, 5, 6))
      * m.mapRows(row => row.map(_ / 2.0)) // => [[0.5, 1.0, 1.5], [2.0, 2.5, 3.0]]
      * m.mapRows(row => row.reverse).raw // => [3, 2, 1, 6, 5, 4]
      * m.mapRows(row => row.take(2)) // throws MatrixDimensionMismatch
      * }}}
      *
      * The result is dense **row**-major, not column-major like the rest of the `Matrix(raw, rows, cols)` factories.
      *
      * This is a row-wise operation: it reads a row at a time and writes a row at a time. A column-major destination
      * makes every one of those writes stride by `rows`, whereas a row-major one makes each row a contiguous run — so
      * `writeRow` takes its `arraycopy` path instead of the strided loop, and on a row-major source the whole method
      * becomes `arraycopy` in, `arraycopy` out. It also matches the layout policy the scalar ops already document in
      * `doublematrix.scala` (result orientation follows the operation's own unit-stride axis) rather than
      * unconditionally normalising to column-major.
      *
      * [[mapCols]] deliberately keeps the column-major default for the mirror-image reason.
      *
      * The zero-dimension guard is not cosmetic: the strided factory routes through `strideMatInstantiateCheck`, which
      * rejects a matrix without rows or columns, while the `(raw, rows, cols)` factory permits them. Without it an
      * empty matrix would start throwing `InvalidMatrix` where it previously mapped to an empty result.
      *
      * @throws vecxt.MatrixDimensionMismatch
      *   if `f` returns an array of another length
      */
    inline def mapRows[B](
        inline f: Array[A] => Array[B]
    )(using ClassTag[B], ClassTag[A]): Matrix[B] =
      val newArr = Array.ofDim[B](m.numel)
      val m2 =
        if m.rows == 0 || m.cols == 0 then Matrix(newArr, m.rows, m.cols)
        else Matrix(newArr, m.rows, m.cols, m.cols, 1, 0)
      var idx = 0
      while idx < m.rows do
        writeRow(m2, idx, f(m.row(idx)))
        idx += 1
      end while
      m2
    end mapRows

    /** Reduces each row to one value with `f`. The result is a matrix with one column and a row for each row of this
      * one.
      *
      * `f` receives a copy of the row. Use `.raw` on the result for a plain array.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1, 2, 3), Array(4, 5, 6))
      * m.mapRowsToScalar(_.sum) // => [[6], [15]]
      * m.mapRowsToScalar(row => row.max / 2.0).raw // => [1.5, 3.0]
      * }}}
      *
      * The `isDenseRowMajor` special case this used to carry — allocate the row and `System.arraycopy` into it — is now
      * exactly what [[row]] does on its own, under the strictly weaker condition `colStride == 1`. That covers dense
      * row-major plus every row-contiguous layout it excluded (non-zero offset, padded row stride), so the duplicated
      * branch bought nothing and applied less often than the general one it was guarding.
      */
    inline def mapRowsToScalar[B](
        inline f: Array[A] => B
    )(using ClassTag[B], ClassTag[A]): Matrix[B] =
      val newArr = Array.ofDim[B](m.rows)
      var i = 0
      while i < m.rows do
        newArr(i) = f(m.row(i))
        i += 1
      end while
      Matrix(newArr, (m.rows, 1))
    end mapRowsToScalar

    /** Replaces each column with `f` of that column, in place.
      *
      * `f` receives a copy of the column, and must return an array as long as the column. Calling this on a view
      * changes the matrix it came from.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0, 5.0), Array(3.0, 9.0))
      * m.mapColsInPlace(col => col - col.mean)
      * m // => [[-1.0, -2.0], [1.0, 2.0]]
      * }}}
      *
      * @throws vecxt.MatrixDimensionMismatch
      *   if `f` returns an array of another length. Columns before that one have already been replaced.
      */
    inline def mapColsInPlace(
        inline f: Array[A] => Array[A]
    )(using ClassTag[A]): Unit =
      var idx = 0
      while idx < m.cols do
        writeCol(m, idx, f(m.col(idx)))
        idx += 1
      end while
    end mapColsInPlace

    /** A new matrix of the same shape, in which each column is `f` of the same column of this one. It is dense
      * column-major.
      *
      * `f` receives a copy of the column, and must return an array as long as the column. If it returns one number, use
      * [[mapColsToScalar]].
      *
      * {{{
      * val m = Matrix.fromRows(Array(1, 2, 3), Array(4, 5, 6))
      * m.mapCols(col => col.reverse) // => [[4, 5, 6], [1, 2, 3]]
      * m.mapCols(col => col.map(_ / 2.0)) // => [[0.5, 1.0, 1.5], [2.0, 2.5, 3.0]]
      * }}}
      *
      * @throws vecxt.MatrixDimensionMismatch
      *   if `f` returns an array of another length
      */
    inline def mapCols[B](
        inline f: Array[A] => Array[B]
    )(using ClassTag[B], ClassTag[A]): Matrix[B] =
      val newArr = Array.ofDim[B](m.numel)
      val m2 = Matrix(newArr, m.rows, m.cols)
      var idx = 0
      while idx < m.cols do
        writeCol(m2, idx, f(m.col(idx)))
        idx += 1
      end while
      m2
    end mapCols

    /** Reduces each column to one value with `f`. The result is a matrix with one row and a column for each column of
      * this one.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1, 2, 3), Array(4, 5, 6))
      * m.mapColsToScalar(_.sum) // => [[5, 7, 9]]
      * }}}
      *
      * Column-wise mirror of [[mapRowsToScalar]]; its `isDenseColMajor` branch is subsumed by [[col]]'s
      * `rowStride == 1` fast path for the same reason.
      */
    inline def mapColsToScalar[B](
        inline f: Array[A] => B
    )(using ClassTag[B], ClassTag[A]): Matrix[B] =
      val newArr = Array.ofDim[B](m.cols)
      var i = 0
      while i < m.cols do
        newArr(i) = f(m.col(i))
        i += 1
      end while
      Matrix[B](newArr, (1, m.cols))
    end mapColsToScalar

    /** Alias for [[transpose]]: a view, which shares its data with this matrix.
      *
      * {{{
      * Matrix.fromRows(Array(1, 2, 3), Array(4, 5, 6)).T // => [[1, 4], [2, 5], [3, 6]]
      * }}}
      */
    def T: Matrix[A] = m.transpose

    /** Returns the transpose of this matrix by swapping rows and columns.
      *
      * This operation is performed efficiently by swapping the dimensions and strides without copying the underlying
      * data. The transposed matrix shares the same underlying raw data as the original matrix, so writing to one
      * changes the other. Use `m.transpose.deepCopy` for an independent matrix.
      *
      * {{{
      * val m = Matrix(Array(1, 2, 3, 4, 5, 6), 2, 3)
      * m // => [[1, 3, 5], [2, 4, 6]]
      * val mt = m.transpose
      * mt // => [[1, 2], [3, 4], [5, 6]]
      *
      * mt(2, 0) = 50
      * m // => [[1, 3, 50], [2, 4, 6]]
      * }}}
      *
      * @return
      *   a new Matrix with rows and columns swapped, sharing the same underlying data
      */
    def transpose: Matrix[A] = Matrix.mkMatrix(m.raw, m.layout.transpose)

    /** The main diagonal, as a new array: the elements `(0, 0)`, `(1, 1)` and so on.
      *
      * The matrix need not be square. The length is the smaller of `rows` and `cols`.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1, 2, 3), Array(4, 5, 6))
      * m.diag // => [1, 5]
      * m.T.diag // => [1, 5]
      * }}}
      */
    inline def diag(using ClassTag[A]): Array[A] =
      val minDim = Math.min(m.rows, m.cols)
      val newArr = Array.ofDim[A](minDim)
      var i = 0
      while i < minDim do
        newArr(i) = m((i, i))
        i += 1
      end while
      newArr
    end diag

    /** A diagonal that starts in column `col` of the top or bottom row, as a new array.
      *
      * From there it moves one column in `direction` and one row away from the starting edge at each step, until it
      * leaves the matrix.
      *
      * {{{
      * val m = Matrix.fromRows(
      *   Array(1, 2, 3, 4),
      *   Array(5, 6, 7, 8),
      *   Array(9, 10, 11, 12)
      * )
      * m.diag(1, Vertical.Top, Horizontal.Right) // => [2, 7, 12]
      * m.diag(1, Vertical.Top, Horizontal.Left) // => [2, 5]
      * m.diag(1, Vertical.Bottom, Horizontal.Right) // => [10, 7, 4]
      * // The anti-diagonal, from the top right corner.
      * m.diag(m.cols - 1, Vertical.Top, Horizontal.Left) // => [4, 7, 10]
      * }}}
      *
      * @param col
      *   the column to start in, from 0 to `cols - 1`. Other values are not supported: most of them throw.
      * @param startFrom
      *   the row to start in: `Vertical.Top` is the first row, `Vertical.Bottom` is the last
      * @param direction
      *   which way to move along the columns
      */
    inline def diag(col: Col, startFrom: Vertical, direction: Horizontal)(using ClassTag[A]): Array[A] =
      val minDim = direction match
        case Horizontal.Right => Math.min(m.rows, m.cols - col)
        case Horizontal.Left  => Math.min(m.rows, col + 1)

      val newArr = Array.ofDim[A](minDim)
      var i = 0
      while i < minDim do
        val thisRow = if startFrom == Vertical.Top then i else m.rows - i - 1
        val colIdx = if direction == Horizontal.Left then col - i else col + i

        newArr(i) = m((thisRow, colIdx))
        i += 1
      end while
      newArr
    end diag

    /** A diagonal that starts in row `row` of the first or last column, as a new array.
      *
      * From there it moves one row in `direction` and one column away from the starting edge at each step, until it
      * leaves the matrix.
      *
      * Caveat: `Vertical.Bottom` currently ignores where to start. It returns the right number of elements, but reads
      * them from row 0 instead of from `row`, so it is correct only for `row = 0`. `Vertical.Top` is right.
      *
      * {{{
      * val m = Matrix.fromRows(
      *   Array(1, 2, 3, 4),
      *   Array(5, 6, 7, 8),
      *   Array(9, 10, 11, 12)
      * )
      * m.diag(1, Horizontal.Left, Vertical.Top) // => [5, 2]
      * m.diag(2, Horizontal.Right, Vertical.Top) // => [12, 7, 2]
      * m.diag(0, Horizontal.Right, Vertical.Bottom) // => [4, 7, 10]
      *
      * // The diagonal down from row 1 is 5, 10. A view of the lower rows gives it.
      * m.diag(1, Horizontal.Left, Vertical.Bottom) // => [1, 6]
      * m(1 to 2, ::).diag // => [5, 10]
      * }}}
      *
      * @param row
      *   the row to start in, from 0 to `rows - 1`
      * @param startFrom
      *   the column to start in: `Horizontal.Left` is the first column, `Horizontal.Right` is the last
      * @param direction
      *   which way to move along the rows: `Vertical.Top` is up, `Vertical.Bottom` is down
      */
    inline def diag(row: Row, startFrom: Horizontal, direction: Vertical)(using ClassTag[A]): Array[A] =
      val minDim = direction match
        case Vertical.Top    => Math.min(m.cols, row + 1)
        case Vertical.Bottom => Math.min(m.rows - row, m.cols)
      val newArr = Array.ofDim[A](minDim)
      var i = 0
      while i < minDim do
        val thisCol = if startFrom == Horizontal.Right then m.cols - i - 1 else i
        val rowIdx = if direction == Vertical.Bottom then i else row - i
        newArr(i) = m((rowIdx, thisCol))
        i += 1
      end while
      newArr
    end diag

    /** Returns a row of the matrix as an Array.
      *
      * Note that this copies the data, so changing the array does not change the matrix. `m(i, ::)` returns a zero-copy
      * view, as a matrix with one row.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1, 2, 3), Array(4, 5, 6))
      * m.row(1) // => [4, 5, 6]
      * m.row(2) // throws IndexOutOfBoundsException
      * }}}
      *
      * Deliberately *not* written with `layout.foreach2D`: that traverses the whole matrix, so it would turn an
      * `O(cols)` read into an `O(rows * cols)` one. `foreach2D` is the right tool for whole-matrix passes, not for
      * extracting a single line out of one.
      *
      * The walk is a running index rather than `m((i, j))` per element. `linearIndex(i, j)` is
      * `offset + i * rowStride + j * colStride`, in which only the `j * colStride` term varies here — so the row's base
      * is hoisted and each step is one add, instead of a multiply-add plus the bounds check that `apply(RowCol)` runs
      * per element. When the row is contiguous (`colStride == 1`) it degenerates to a straight `arraycopy`.
      *
      * @param i
      *   the row, from 0
      * @throws java.lang.IndexOutOfBoundsException
      *   if `i` is negative or not less than `rows`
      */
    inline def row(i: Int)(using ClassTag[A]): Array[A] =
      // Validates `i` against `rows` only, rather than `indexCheckMat(m, (i, 0))`: the latter also demands
      // `0 < cols`, which would reject a legitimately empty (zero-column) matrix that the old per-element loop
      // simply returned an empty array for.
      if i < 0 || i >= m.rows then
        throw java.lang.IndexOutOfBoundsException(
          s"Tried to read row $i of a ${m.rows} x ${m.cols} matrix, which is not valid."
        )
      end if
      val newArr = Array.ofDim[A](m.cols)
      val base = m.layout.linearIndex(i, 0)
      if m.colStride == 1 then System.arraycopy(m.raw, base, newArr, 0, m.cols)
      else
        var j = 0
        var idx = base
        while j < m.cols do
          newArr(j) = m.raw(idx)
          idx += m.colStride
          j += 1
        end while
      end if
      newArr
    end row

    /** Renders the matrix as rows of space-separated elements, one row per line, via `toString` on each element.
      *
      * It returns the text, and does not print it. There is no newline after the last row.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1, 2, 3), Array(4, 5, 6))
      * println(m.printMat)
      * m.printMat.linesIterator.toArray // => [1 2 3, 4 5 6]
      * }}}
      *
      * Debug output, not a serialisation format: no alignment, no truncation of large matrices, and no stable contract
      * on the result. Reads every element generically and boxes as it goes, which is fine here and would not be on a
      * fast path. JS writes `1.0` as `1`.
      *
      * Appends into a `StringBuilder` rather than building nested collections and joining them, so it creates no
      * intermediate `Seq` per row and no closures.
      */
    def printMat(using ClassTag[A]): String =
      val sb = new StringBuilder
      var i = 0
      while i < m.rows do
        if i > 0 then sb.append('\n')
        end if
        var j = 0
        while j < m.cols do
          if j > 0 then sb.append(' ')
          end if
          sb.append(m((i, j)).toString())
          j += 1
        end while
        i += 1
      end while
      sb.toString
    end printMat

    /** Returns a column of the matrix as an Array.
      *
      * This copies the data, so changing the array does not change the matrix. `m(::, i)` returns a zero-copy view, as
      * a matrix with one column, which is probably more efficient.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1, 2, 3), Array(4, 5, 6))
      * m.col(1) // => [2, 5]
      * m.col(3) // throws IndexOutOfBoundsException
      * }}}
      *
      * Mirror of [[row]] — see there for why this is a strided walk rather than `layout.foreach2D`. Here only the
      * `i * rowStride` term varies, so the column's base is hoisted and each step adds `rowStride`; a contiguous column
      * (`rowStride == 1`, i.e. the column-major case) becomes an `arraycopy`.
      *
      * @param i
      *   the column, from 0
      * @throws java.lang.IndexOutOfBoundsException
      *   if `i` is negative or not less than `cols`
      */
    inline def col(i: Int)(using ClassTag[A]): Array[A] =
      // Validates `i` against `cols` only — see [[row]].
      if i < 0 || i >= m.cols then
        throw java.lang.IndexOutOfBoundsException(
          s"Tried to read column $i of a ${m.rows} x ${m.cols} matrix, which is not valid."
        )
      end if
      val newArr = Array.ofDim[A](m.rows)
      val base = m.layout.linearIndex(0, i)
      if m.rowStride == 1 then System.arraycopy(m.raw, base, newArr, 0, m.rows)
      else
        var j = 0
        var idx = base
        while j < m.rows do
          newArr(j) = m.raw(idx)
          idx += m.rowStride
          j += 1
        end while
      end if
      newArr
    end col

    /** Concatenates `m2` to the right of `m`, producing a `(m.rows, m.cols + m2.cols)` dense column-major matrix.
      *
      * Both matrices are copied. Joining many matrices one at a time copies the earlier ones again at each step.
      *
      * {{{
      * val a = Matrix.fromRows(Array(1, 2), Array(3, 4))
      * val b = Matrix.fromRows(Array(5), Array(6))
      * a.horzcat(b) // => [[1, 2, 5], [3, 4, 6]]
      * b.T.horzcat(a(1, ::)) // => [[5, 6, 3, 4]]
      * a.horzcat(b.T) // throws MatrixDimensionMismatch
      * }}}
      *
      * Works for any layout on either side — strided views, row-major, offset submatrices — because `blitInto` falls
      * back to reading through each operand's own `linearIndex`; see there for the copy strategy.
      *
      * `inline` for the reason documented on C6a in `bytecodeAudit`: the general path has to read `Array[A]` element by
      * element, and with `A` abstract that erases to `Object` and compiles to `ScalaRunTime.array_apply`/`array_update`
      * — boxing, and no vectorisable primitive array left to fall back to. Scala 3 has no `@specialized`, so `inline`
      * is the mechanism that recovers a concrete `double[]`/`int[]` at each call site. That is also why every other
      * element-touching method in this file is `inline`.
      *
      * @throws vecxt.MatrixDimensionMismatch
      *   if the two matrices do not have the same number of rows.
      */
    inline def horzcat(m2: Matrix[A])(using ct: ClassTag[A]): Matrix[A] =
      if m.rows != m2.rows then throw MatrixDimensionMismatch(m.rows, m.cols, m2.rows, m2.cols)
      end if

      val newRows = m.rows
      val newArr: Array[A] = Array.ofDim[A](newRows * (m.cols + m2.cols))

      blitInto(m, newArr, newRows, 0, 0)
      blitInto(m2, newArr, newRows, 0, m.cols)

      Matrix(newArr, (newRows, m.cols + m2.cols))
    end horzcat

    /** Concatenates `m2` underneath `m`, producing a `(m.rows + m2.rows, m.cols)` dense column-major matrix. Both
      * matrices are copied.
      *
      * {{{
      * val a = Matrix.fromRows(Array(1, 2), Array(3, 4))
      * val b = Matrix.fromRows(Array(5), Array(6))
      * a.vertcat(b.T) // => [[1, 2], [3, 4], [5, 6]]
      * a.vertcat(b) // throws MatrixDimensionMismatch
      * }}}
      *
      * Layout-agnostic, and `inline`, for the same reasons as [[horzcat]]. Note that neither operand can take
      * `blitInto`'s whole-matrix `arraycopy`: in column-major order the two interleave column by column, so
      * `destRows > src.rows` on both sides and the best available is one `arraycopy` per column.
      *
      * @throws vecxt.MatrixDimensionMismatch
      *   if the two matrices do not have the same number of columns.
      */
    inline def vertcat(m2: Matrix[A])(using ct: ClassTag[A]): Matrix[A] =
      if m.cols != m2.cols then throw MatrixDimensionMismatch(m.rows, m.cols, m2.rows, m2.cols)
      end if

      val newRows = m.rows + m2.rows
      val newArr: Array[A] = Array.ofDim[A](newRows * m.cols)

      blitInto(m, newArr, newRows, 0, 0)
      blitInto(m2, newArr, newRows, m.rows, 0)

      Matrix(newArr, (newRows, m.cols))
    end vertcat

  end extension

end matrixUtil
