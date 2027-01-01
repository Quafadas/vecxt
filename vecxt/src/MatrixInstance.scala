package vecxt

import scala.annotation.targetName
import scala.reflect.ClassTag

import vecxt.MatrixHelper.zeros
import vecxt.matrix.*
import vecxt.rangeExtender.*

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
    inline def update(rc: RowCol, value: A): Unit =
      update(rc._1, rc._2, value)
    end update

    /** The two branches this used to have — one for `offset == 0 && rowStride == 1 && colStride == rows`, one for
      * `offset == 0 && rowStride == cols && colStride == 1` — computed exactly what `linearIndex` computes under each
      * of those same guards (`0 + row*1 + col*rows` and `0 + row*cols + col*1` respectively, i.e. the same integer
      * `linearIndex` returns). Unlike the SIMD fast paths in e.g. `doublematrix.scala`, which trade a guard for a
      * genuinely cheaper bulk vectorised op, this guard bought nothing: `linearIndex` is `@Thin` (three field reads and
      * some arithmetic, asserted under `MaxInlineSize` by check C3), so it was already going to inline at this call
      * site for free. The two branches were strictly more bytecode — three comparisons and a duplicated arithmetic
      * expression — for the same result.
      */
    inline def update(row: Row, col: Col, value: A): Unit =
      indexCheckMat(m, (row, col))
      m.raw(m.layout.linearIndex(row, col)) = value
    end update

    /** Sets every element of `m` selected by `idx` to `value`.
      *
      * `idx` and `m` need only agree on shape, not on physical layout — a mask built from a row-major matrix applied to
      * a column-major target (or vice versa) is ordinary usage, since e.g. scalar arithmetic can return either layout
      * depending on its input (see `DoubleMatrix.*`). Reading `idx.raw(i)`/writing `m.raw(i)` at the same flat index
      * `i` is therefore only valid when both share one element order *and* both own their entire backing array
      * (`hasSimpleContiguousMemoryLayout`) — a view's `raw.length` can exceed its `numel`, and its `offset` is never
      * zero-safe to assume away. The fast path below is gated on exactly that; everything else goes through the same
      * `(i, j)` accessors as any other correct-by-construction indexing in this file.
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
      * @throws vecxt.MatrixDimensionMismatch
      *   if the shapes differ
      */
    @targetName("updateSelected")
    def update(rows: RangeExtender, cols: RangeExtender, values: Matrix[A]): Unit =
      assignSelected(m, rows, cols, values)

    /** Sets any rows of one column, in place. */
    @targetName("updateSelectedColumn")
    def update(rows: RangeExtender, col: Int, values: Matrix[A]): Unit =
      assignSelected(m, rows, Array(col), values)

    /** Sets any columns of one row, in place. */
    @targetName("updateSelectedRow")
    def update(row: Int, cols: RangeExtender, values: Matrix[A]): Unit =
      assignSelected(m, Array(row), cols, values)

    @targetName("updateFct")
    inline def update(inline fct: A => Boolean, value: A): Unit =
      inPlaceMatCheck(m)
      m.layout.foreach2D { (i, j) =>
        if fct(m(i, j)) then m(i, j) = value
        end if
      }
    end update

    /** Overwrites a single row or column of `m` from `to`, in place.
      *
      * Indexes via `m.layout.linearIndex`, so this is correct for any offset/stride — a submatrix view included — not
      * just a dense column-major matrix. Uses a `while` loop rather than `Range#foreach`, since this is an
      * `inline def`: a `for`/`foreach` body is materialised (the `Range` object and the closure) at every call site,
      * not just once.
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
          var i = 0
          while i < m.rows do
            m.raw(m.layout.linearIndex(i, cols.head)) = to(i)
            i += 1
          end while

        case (_, _: ::.type) if rows.length == 1 =>
          var c = 0
          while c < m.cols do
            m.raw(m.layout.linearIndex(rows.head, c)) = to(c)
            c += 1
          end while

        case _ =>
          throw new UnsupportedOperationException(
            "Currently only allowed to update a single row or column. Use (0,::) to update the first row"
          )
      end match
    end updateInPlace

    /** Returns a dense column-major copy. */
    def deepCopy(using ct: ClassTag[A]): Matrix[A] =
      deepCopy(asRowMajor = false)
    end deepCopy

    /** Returns a dense copy.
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

    /** Element retrieval
      */
    transparent inline def apply(b: RowCol): A =
      indexCheckMat(m, b)
      apply(b._1, b._2)
    end apply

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

    /** See `update(row, col, value)` above: the two layout-specific branches this used to have were provably dead —
      * arithmetically identical, under their own guards, to `linearIndex(row, col)` — and `linearIndex` being `@Thin`
      * means the guards weren't buying a cheaper op either. Since this is `transparent inline`, every one of those
      * redundant comparisons was replicated into every call site in the library and in every downstream user, not paid
      * once.
      */
    transparent inline def apply(row: Row, col: Col): A =
      indexCheckMat(m, (row, col))
      m.raw(m.layout.linearIndex(row, col))
    end apply

    /** Returns a matrix of the same dimension, all elements are zero except those selected by the index
      *
      * @param indexes
      * @param boundsCheck
      * @param ct
      * @return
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
      */
    @targetName("submatrixSlice")
    def submatrix(rowRange: SliceExtender, colRange: SliceExtender): Matrix[A] = select(m, rowRange, colRange)

    /** The selected rows and columns, where an `Array[Int]` picks any positions in any order: a zero-copy view if those
      * are consecutive, else a dense column-major copy.
      *
      * As this may be a copy, in-place operators and methods do not compile on the result: see [[SelectedMatrix]].
      */
    def submatrix(rowRange: RangeExtender, colRange: RangeExtender): SelectedMatrix[A] =
      SelectedMatrix(select(m, rowRange, colRange))

  end extension

end MatrixInstance
