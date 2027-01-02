package vecxt

import scala.annotation.targetName
import scala.reflect.ClassTag

import vecxt.MatrixHelper.zeros
import vecxt.matrix.*
import vecxt.rangeExtender.*

/** Indexing, updating and copying of a [[matrix.Matrix]]: `m(i, j)` reads an element, and `m(i, j) = x` and
  * `m(rows, cols) = values` write. It works for any element type and for any layout, views included.
  *
  * Rows and columns count from 0. A selection is `::` for all of them, a `Range`, or an `Array[Int]`, and in `m(0, ::)`
  * and `m(::, 0)` a single `Int` may stand for one row or one column.
  *
  * {{{
  * val m = Matrix.fromRows(
  *   Array(1, 2, 3, 4),
  *   Array(5, 6, 7, 8),
  *   Array(9, 10, 11, 12)
  * )
  * m(1, 2) // => 7
  * m(1, ::) // => [[5, 6, 7, 8]]
  * m(::, 1) // => [[2], [6], [10]]
  * m(0 to 1, 2 to 3) // => [[3, 4], [7, 8]]
  * m(Array(2, 0), ::) // => [[9, 10, 11, 12], [1, 2, 3, 4]]
  * m(m.rows - 1, m.cols - 1) // => 12
  * }}}
  *
  * Caveat: selecting with `::`, a `Range` or an `Int` gives a view, which shares its elements with `m`. Selecting with
  * an `Array[Int]` gives a copy. Use [[deepCopy]] on a view to get an independent matrix.
  */
object MatrixInstance:
  export vecxt.MatrixWriteGuards.*

  /** `m(rowRange, colRange)`: a view if both allow it, else a dense column-major copy. */
  private[vecxt] def select[A](m: Matrix[A], rowRange: RangeExtender, colRange: RangeExtender): Matrix[A] =
    selectionCheck(rowRange, m.rows)
    selectionCheck(colRange, m.cols)
    val nRows = selectedCount(rowRange, m.rows)
    val nCols = selectedCount(colRange, m.cols)
    val row = runStart(rowRange, m.rows)
    val col = runStart(colRange, m.cols)

    if row >= 0 && col >= 0 then
      Matrix(
        raw = m.raw,
        rows = nRows,
        cols = nCols,
        rowStride = m.rowStride * runStep(rowRange),
        colStride = m.colStride * runStep(colRange),
        offset = m.layout.linearIndex(row, col)
      )
    else
      val out = ClassTag[A](m.elementClass).newArray(nRows * nCols)
      val rows = IndexedCopy.offsets(range(rowRange, m.rows), m.rowStride)
      val cols = IndexedCopy.offsets(range(colRange, m.cols), m.colStride)
      IndexedCopy(m.raw, m.offset, Array(rows, cols), out)
      Matrix(out, (nRows, nCols))
    end if
  end select

  /** `m(rowRange, colRange) = values`. Everything is checked before the first write. */
  private[vecxt] def assignSelected[A](
      m: Matrix[A],
      rowRange: RangeExtender,
      colRange: RangeExtender,
      values: Matrix[A]
  ): Unit =
    selectionCheck(rowRange, m.rows)
    selectionCheck(colRange, m.cols)
    val nRows = selectedCount(rowRange, m.rows)
    val nCols = selectedCount(colRange, m.cols)
    if values.rows != nRows || values.cols != nCols then
      throw MatrixDimensionMismatch(nCols, nRows, values.cols, values.rows)
    end if
    val dense = values.isDenseColMajor && values.hasSimpleContiguousMemoryLayout && !(values.raw eq m.raw)
    val src = if dense then values.raw else values.deepCopy(using ClassTag(m.elementClass)).raw
    val rows = IndexedCopy.offsets(range(rowRange, m.rows), m.rowStride)
    val cols = IndexedCopy.offsets(range(colRange, m.cols), m.colStride)
    IndexedCopy.scatter(src, m.raw, m.offset, Array(rows, cols))
  end assignSelected

  extension [A](m: Matrix[A])
    /** Sets the element at `(row, col)`, with the position as a tuple.
      *
      * {{{
      * val m = Matrix.zeros[Int]((2, 3))
      * val position = (1, 2)
      * m(position) = 5
      * m // => [[0, 0, 0], [0, 0, 5]]
      * }}}
      *
      * @throws java.lang.IndexOutOfBoundsException
      *   if the position is outside the matrix
      */
    inline def update(rc: RowCol, value: A): Unit =
      update(rc._1, rc._2, value)
    end update

    /** Sets the element at `row` and `col`, which is what `m(row, col) = value` calls. On a view, this changes the
      * matrix it came from.
      *
      * {{{
      * val m = Matrix.zeros[Int]((2, 3))
      * m(0, 1) = 7
      * m.T(2, 1) = 8
      * m // => [[0, 7, 0], [0, 0, 8]]
      * m(2, 0) = 1 // throws IndexOutOfBoundsException
      * }}}
      *
      * The two branches this used to have — one for `offset == 0 && rowStride == 1 && colStride == rows`, one for
      * `offset == 0 && rowStride == cols && colStride == 1` — computed exactly what `linearIndex` computes under each
      * of those same guards (`0 + row*1 + col*rows` and `0 + row*cols + col*1` respectively, i.e. the same integer
      * `linearIndex` returns). Unlike the SIMD fast paths in e.g. `doublematrix.scala`, which trade a guard for a
      * genuinely cheaper bulk vectorised op, this guard bought nothing: `linearIndex` is `@Thin` (three field reads and
      * some arithmetic, asserted under `MaxInlineSize` by check C3), so it was already going to inline at this call
      * site for free. The two branches were strictly more bytecode — three comparisons and a duplicated arithmetic
      * expression — for the same result.
      *
      * @throws java.lang.IndexOutOfBoundsException
      *   if the position is outside the matrix
      */
    inline def update(row: Row, col: Col, value: A): Unit =
      indexCheckMat(m, (row, col))
      m.raw(m.layout.linearIndex(row, col)) = value
    end update

    /** Sets every element of `m` selected by `idx` to `value`.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1.0, -2.0, 3.0), Array(-4.0, 5.0, -6.0))
      * m(m < 0.0) = 0.0
      * m // => [[1.0, 0.0, 3.0], [0.0, 5.0, 0.0]]
      * }}}
      *
      * `idx` and `m` need only agree on shape, not on physical layout — a mask built from a row-major matrix applied to
      * a column-major target (or vice versa) is ordinary usage, since e.g. scalar arithmetic can return either layout
      * depending on its input (see `DoubleMatrix.*`). Reading `idx.raw(i)`/writing `m.raw(i)` at the same flat index
      * `i` is therefore only valid when both share one element order *and* both own their entire backing array
      * (`hasSimpleContiguousMemoryLayout`) — a view's `raw.length` can exceed its `numel`, and its `offset` is never
      * zero-safe to assume away. The fast path below is gated on exactly that; everything else goes through the same
      * `(i, j)` accessors as any other correct-by-construction indexing in this file.
      *
      * @param idx
      *   true where the value should change, in the same shape as `m`
      * @throws vecxt.MatrixDimensionMismatch
      *   if the shapes differ
      * @throws vecxt.UnsupportedLayoutException
      *   if `m` repeats a row or a column, as a broadcast matrix does
      */
    @targetName("updateIdx")
    inline def update(idx: Matrix[Boolean], value: A): Unit =
      inPlaceMatCheck(m)
      sameDimMatCheck(idx, m)
      val fastPath =
        m.layout.sameElementOrderAs(
          idx.layout
        ) && m.hasSimpleContiguousMemoryLayout && idx.hasSimpleContiguousMemoryLayout
      if fastPath then
        var i = 0
        val bound = m.numel
        while i < bound do
          // Always writes, so that the choice need not be a branch, which a random mask would mispredict.
          val old = m.raw(i)
          m.raw(i) = if idx.raw(i) then value else old
          i += 1
        end while
      else
        m.layout.foreach2D { (i, j) =>
          if idx(i, j) then m(i, j) = value
          end if
        }
      end if
    end update

    /** Sets the selected rows and columns to `values`, in place. `values` must have the shape of the selection; if it
      * does not, nothing is changed.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1, 2, 3), Array(4, 5, 6), Array(7, 8, 9))
      * m(Array(2, 0), 0 to 1) = Matrix.fromRows(Array(70, 80), Array(10, 20))
      * m // => [[10, 20, 3], [4, 5, 6], [70, 80, 9]]
      * m(0 to 1, ::) = Matrix.zeros[Int]((3, 3)) // throws MatrixDimensionMismatch
      * }}}
      *
      * @throws vecxt.MatrixDimensionMismatch
      *   if the shapes differ
      * @throws java.lang.IndexOutOfBoundsException
      *   if a selected position is outside the matrix
      */
    @targetName("updateSelected")
    def update(rows: RangeExtender, cols: RangeExtender, values: Matrix[A]): Unit =
      assignSelected(m, rows, cols, values)

    /** Sets any rows of one column, in place. `values` must have one column.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1, 2, 3), Array(4, 5, 6))
      * m(::, 1) = Matrix.fromRows(Array(20), Array(50))
      * m // => [[1, 20, 3], [4, 50, 6]]
      * }}}
      */
    @targetName("updateSelectedColumn")
    def update(rows: RangeExtender, col: Int, values: Matrix[A]): Unit =
      assignSelected(m, rows, Array(col), values)

    /** Sets any columns of one row, in place. `values` must have one row.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1, 2, 3), Array(4, 5, 6))
      * m(1, Array(2, 0)) = Matrix.fromRows(Array(60, 40))
      * m // => [[1, 2, 3], [40, 5, 60]]
      * }}}
      */
    @targetName("updateSelectedRow")
    def update(row: Int, cols: RangeExtender, values: Matrix[A]): Unit =
      assignSelected(m, Array(row), cols, values)

    /** Sets every element for which `fct` is true to `value`. Unlike a mask, this builds no intermediate matrix.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1, 2, 3), Array(4, 5, 6))
      * m((x: Int) => x % 2 == 0) = 0
      * m // => [[1, 0, 3], [0, 5, 0]]
      * }}}
      *
      * @param fct
      *   tested once on each element, in an order that depends on the layout
      * @throws vecxt.UnsupportedLayoutException
      *   if `m` repeats a row or a column, as a broadcast matrix does
      */
    @targetName("updateFct")
    inline def update(inline fct: A => Boolean, value: A): Unit =
      inPlaceMatCheck(m)
      m.layout.foreach2D { (i, j) =>
        if fct(m(i, j)) then m(i, j) = value
        end if
      }
    end update

    /** Overwrites a single row or column of `m` from `to`, in place. If anything is wrong with the arguments, it throws
      * and changes nothing.
      *
      * One selection must be `::`, and the other must select one position. Write that one as `Array(i)`: an `Int` is
      * not accepted here.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1, 2, 3), Array(4, 5, 6))
      * m.updateInPlace(Array(1), ::, Array(40, 50, 60))
      * m // => [[1, 2, 3], [40, 50, 60]]
      * m.updateInPlace(::, Array(0), Array(-1, -2))
      * m // => [[-1, 2, 3], [-2, 50, 60]]
      * m.updateInPlace(Array(1), ::, Array(4, 5)) // throws MatrixDimensionMismatch
      * m.updateInPlace(0 to 1, 0 to 1, Array(0, 0)) // throws UnsupportedOperationException
      * }}}
      *
      * To write a part of a row or column, or several of them, use `m(rows, cols) = values`.
      *
      * Indexes via `m.layout.linearIndex`, so this is correct for any offset/stride — a submatrix view included — not
      * just a dense column-major matrix. Uses a `while` loop rather than `Range#foreach`, since this is an
      * `inline def`: a `for`/`foreach` body is materialised (the `Range` object and the closure) at every call site,
      * not just once.
      *
      * @param to
      *   the new elements, exactly as many as the row or column has
      * @throws vecxt.MatrixDimensionMismatch
      *   if `to` has another length than the row or column
      * @throws java.lang.IndexOutOfBoundsException
      *   if a selected position is outside the matrix
      * @throws java.lang.UnsupportedOperationException
      *   if the selections are not one whole row or one whole column
      * @throws vecxt.UnsupportedLayoutException
      *   if `m` repeats a row or a column, as a broadcast matrix does
      */
    inline def updateInPlace(
        row: RangeExtender,
        col: RangeExtender,
        to: Array[A]
    ): Unit =
      inPlaceMatCheck(m)
      selectionCheck(row, m.rows)
      selectionCheck(col, m.cols)
      val cols = range(col, m.cols)
      val rows = range(row, m.rows)
      (row, col) match
        case (_: ::.type, _) if cols.length == 1 =>
          if to.length != m.rows then throw MatrixDimensionMismatch(m.rows, 1, to.length, 1)
          end if
          var i = 0
          while i < m.rows do
            m.raw(m.layout.linearIndex(i, cols.head)) = to(i)
            i += 1
          end while

        case (_, _: ::.type) if rows.length == 1 =>
          if to.length != m.cols then throw MatrixDimensionMismatch(1, m.cols, 1, to.length)
          end if
          var c = 0
          while c < m.cols do
            m.raw(m.layout.linearIndex(rows.head, c)) = to(c)
            c += 1
          end while

        case _ =>
          throw new UnsupportedOperationException(
            "Currently only allowed to update a single row or column. Use (Array(0), ::) to update the first row"
          )
      end match
    end updateInPlace

    /** Returns a dense column-major copy, which shares nothing with this matrix.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1, 2, 3), Array(4, 5, 6))
      * val copy = m(::, 1 to 2).deepCopy
      * copy(0, 0) = 20
      * copy // => [[20, 3], [5, 6]]
      * m // => [[1, 2, 3], [4, 5, 6]]
      * copy.raw // => [20, 5, 3, 6]
      *
      * Matrix.zeros[Int]((0, 3)).deepCopy.shape // => (0, 3)
      * }}}
      *
      * For a matrix of a mutable reference type, the elements themselves are shared.
      */
    def deepCopy(using ct: ClassTag[A]): Matrix[A] =
      deepCopy(asRowMajor = false)
    end deepCopy

    /** Returns a dense copy.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1, 2, 3), Array(4, 5, 6))
      * m.deepCopy(asRowMajor = true).raw // => [1, 2, 3, 4, 5, 6]
      * m.deepCopy(asRowMajor = false).raw // => [1, 4, 2, 5, 3, 6]
      * m.deepCopy(asRowMajor = true) // => [[1, 2, 3], [4, 5, 6]]
      * }}}
      *
      * @param asRowMajor
      *   If true, returns row-major layout; if false, returns column-major layout
      */
    def deepCopy(asRowMajor: Boolean)(using ct: ClassTag[A]): Matrix[A] =
      val l = m.layout
      val out = Array.ofDim[A](m.numel)
      if if asRowMajor then l.isDenseRowMajor else l.isDenseColMajor then System.arraycopy(m.raw, 0, out, 0, m.numel)
      else
        val rows = IndexedCopy.offsets(m.rows, m.rowStride)
        val cols = IndexedCopy.offsets(m.cols, m.colStride)
        // Row-major order is the column-major order of the transpose.
        IndexedCopy(m.raw, m.offset, if asRowMajor then Array(cols, rows) else Array(rows, cols), out)
      end if
      if asRowMajor then Matrix(out, m.rows, m.cols, m.cols, 1, 0)
      else Matrix(out, m.rows, m.cols, 1, m.rows, 0)
      end if
    end deepCopy

    /** Element retrieval, with the position as a tuple.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1, 2, 3), Array(4, 5, 6))
      * val position = (1, 2)
      * m(position) // => 6
      * }}}
      *
      * @throws java.lang.IndexOutOfBoundsException
      *   if the position is outside the matrix
      */
    transparent inline def apply(b: RowCol): A =
      indexCheckMat(m, b)
      apply(b._1, b._2)
    end apply

    /** The index in `raw` of the element at `row` and `col`. It is the checked version of `m.layout.linearIndex`.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1, 2, 3), Array(4, 5, 6))
      * m.elementIndex(0, 2) // => 4
      * m.raw(m.elementIndex(0, 2)) // => 3
      * m.elementIndex(0, 3) // throws IndexOutOfBoundsException
      * }}}
      *
      * @throws java.lang.IndexOutOfBoundsException
      *   if the position is outside the matrix
      */
    def elementIndex(row: Row, col: Col): Int =
      indexCheckMat(m, (row, col))
      // inline if boundsCheck == BoundsCheck.DoBoundsCheck.yes then
      // println(s"Element index for ($row, $col) in matrix with shape ${m.shape} is being checked")
      // println(s"Offset: ${m.offset}, Row stride: ${m.rowStride}, Col stride: ${m.colStride}")
      // println(s"Calculated index: ${m.layout.linearIndex(row, col)}")
      // println(s"element: ${m.raw(m.layout.linearIndex(row, col))}")
      // end if
      m.layout.linearIndex(row, col)

    end elementIndex

    /** The element at `row` and `col`, counting from 0. Negative positions do not count from the end.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1, 2, 3), Array(4, 5, 6))
      * m(1, 0) // => 4
      * m.T(1, 0) // => 2
      * m(0, 3) // throws IndexOutOfBoundsException
      * m(0, -1) // throws IndexOutOfBoundsException
      * }}}
      *
      * See `update(row, col, value)` above: the two layout-specific branches this used to have were provably dead —
      * arithmetically identical, under their own guards, to `linearIndex(row, col)` — and `linearIndex` being `@Thin`
      * means the guards weren't buying a cheaper op either. Since this is `transparent inline`, every one of those
      * redundant comparisons was replicated into every call site in the library and in every downstream user, not paid
      * once.
      *
      * @throws java.lang.IndexOutOfBoundsException
      *   if the position is outside the matrix. The message says "Tried to update", for a read as well.
      */
    transparent inline def apply(row: Row, col: Col): A =
      indexCheckMat(m, (row, col))
      m.raw(m.layout.linearIndex(row, col))
    end apply

    /** Returns a matrix of the same dimension, all elements are zero except those selected by the index, which keep
      * their value.
      *
      * This is not a way to collect the elements into an array: the result has the shape of `m`, and is always a dense
      * copy.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1, 2, 3), Array(4, 5, 6))
      * m(Array((0, 1), (1, 2))) // => [[0, 2, 0], [0, 0, 6]]
      * }}}
      *
      * @param indexes
      *   the positions to keep, as `(row, col)`
      * @throws java.lang.IndexOutOfBoundsException
      *   if a position is outside the matrix
      */
    inline def apply(
        indexes: Array[RowCol]
    )(using ct: ClassTag[A], onz: OneAndZero[A]): Matrix[A] =
      val newMat = Matrix.zeros(m.shape)
      var i = 0
      while i < indexes.length do
        val nextEntry = m(indexes(i))
        newMat(indexes(i)) = nextEntry
        i += 1
      end while
      newMat
    end apply

    /** The selected rows and columns, as a zero-copy view. Writing to it changes `m`; use [[deepCopy]] to avoid that.
      * An empty selection is a copy.
      *
      * `m(rowRange, colRange)` is the usual way to write it.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1, 2, 3), Array(4, 5, 6), Array(7, 8, 9))
      * val view = m.submatrix(0 to 1, 1 to 2)
      * view // => [[2, 3], [5, 6]]
      * view(0, 0) = 20
      * m(0, 1) // => 20
      *
      * m.submatrix(2 to 0 by -1, 0 to 2 by 2) // => [[7, 9], [4, 6], [1, 3]]
      * m.submatrix(0 to 3, ::) // throws IndexOutOfBoundsException
      * }}}
      *
      * Caveat: a view keeps the whole array of `m` in memory.
      *
      * @throws java.lang.IndexOutOfBoundsException
      *   if any selected position is outside the matrix
      */
    @targetName("submatrixSlice")
    def submatrix(rowRange: SliceExtender, colRange: SliceExtender): Matrix[A] = select(m, rowRange, colRange)

    /** The selected rows and columns, where an `Array[Int]` picks any positions in any order. The result is a dense
      * column-major copy, even if the indices are consecutive.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1, 2, 3), Array(4, 5, 6), Array(7, 8, 9))
      * val copy = m.submatrix(Array(2, 0), ::)
      * copy // => [[7, 8, 9], [1, 2, 3]]
      * copy(0, 0) = 70
      * m(2, 0) // => 7
      *
      * m.submatrix(::, Array(2, 2, 0)) // => [[3, 3, 1], [6, 6, 4], [9, 9, 7]]
      * }}}
      *
      * In-place operators and methods, such as `+=`, do not compile on the result, as they would change only the copy:
      * see [[SelectedMatrix]].
      *
      * Caveat: if a selection has the static type `RangeExtender`, and both turn out to be a `Range` or `::`, the
      * result is a view.
      *
      * @throws java.lang.IndexOutOfBoundsException
      *   if any selected position is outside the matrix
      */
    def submatrix(rowRange: RangeExtender, colRange: RangeExtender): SelectedMatrix[A] =
      SelectedMatrix(select(m, rowRange, colRange))

  end extension

end MatrixInstance
