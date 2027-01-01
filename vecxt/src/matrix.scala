package vecxt
import scala.annotation.publicInBinary
import scala.annotation.targetName

import vecxt.annotations.Thin
import vecxt.rangeExtender.MatrixRange.RangeExtender
import vecxt.rangeExtender.MatrixRange.SliceExtender

/** The [[Matrix]] type, and the [[Layout]] that says how its elements are arranged in the array behind it.
  *
  * `import vecxt.all.*` brings both into scope, along with the operations on them.
  */
object matrix:

  /** Describes the memory layout of a [[Matrix]]: dimensions, strides, offset, and the length of the backing array.
    *
    * The element at `(row, col)` is at index `offset + row * rowStride + col * colStride` of the backing array. That
    * one formula covers a dense matrix, its transpose, and a window onto a larger matrix, which is why those operations
    * can share the array instead of copying it.
    *
    * {{{
    * val m = Matrix.fromRows(Array(1, 2, 3), Array(4, 5, 6))
    * m.layout // => rows: 2, cols: 3, rowStride: 1, colStride: 2, offset: 0, data length: 6
    *
    * val window = m(::, 1 to 2)
    * window // => [[2, 3], [5, 6]]
    * window.layout // => rows: 2, cols: 2, rowStride: 1, colStride: 2, offset: 2, data length: 6
    * }}}
    *
    * Two layouts are equal if all their fields are. Caveat: `numel` is an `Int` product, so it wraps if there are more
    * than `Int.MaxValue` elements.
    *
    * This is a `final class` (not a `case class` and not a `sealed trait`) for performance reasons:
    *   - `case class` synthesises `productElement: Int => Object`, which boxes — unacceptable on the central layout
    *     type of a performance library (vecxt/issues/105).
    *   - A `sealed trait` makes all field reads `invokeinterface`, which defeats C2's escape analysis and blocks scalar
    *     replacement of `FloatVector`/`VectorMask` temporaries.
    *   - `final class` gives 5-byte getters, under `MaxTrivialSize` (6) — the strongest inline category.
    *
    * The `kind` field is reserved for Phase 3 structured layouts (Diagonal, Triangular, etc.). In Phase 1/2 it is
    * always [[Layout.Strided]]. Do not branch on `kind` yet.
    *
    * Invariant enforced by every checked factory: `raw.length == dataLength`. This is what makes a shared `Layout` safe
    * — the array length is baked in, not re-read from the array. `dataLength` is set by the concrete factory overloads
    * with `raw.length` (one `arraylength` instruction), and by the generic ones with `genericArray.length` — never
    * `raw.size`, which routes even a concrete `Array[Double]` through `ArrayOps.size$extension` and
    * `ScalaRunTime$.array_length` (vecxt/issues/105, checks C6a and C6b). The predicate
    * `hasSimpleContiguousMemoryLayout` is computed entirely from `Layout` fields and is not generic.
    *
    * @param rows
    *   the number of rows
    * @param cols
    *   the number of columns
    * @param rowStride
    *   how far apart in the array two vertically adjacent elements are. It may be negative (rows reversed) or zero (one
    *   row repeated).
    * @param colStride
    *   how far apart in the array two horizontally adjacent elements are, with the same freedom
    * @param offset
    *   the array index of element `(0, 0)`
    * @param dataLength
    *   the length of the whole backing array, which for a view may differ from `numel`
    * @param kind
    *   reserved, always [[Layout.Strided]]
    */
  final class Layout @publicInBinary() private[matrix] (
      val rows: Row,
      val cols: Col,
      val rowStride: Int,
      val colStride: Int,
      val offset: Int,
      val dataLength: Int,
      val kind: Byte
  ):
    /** The number of elements, `rows * cols`. For a view this may differ from `dataLength`. */
    val numel: Int = rows * cols

    /** Whether the columns follow one another from the start of the array with no gaps, which is the default order.
      *
      * Caveat: this does not say that the array ends with the last column. The leading columns of a larger matrix are
      * dense too, so a loop over the whole array needs [[hasSimpleContiguousMemoryLayout]].
      *
      * {{{
      * val m = Matrix.fromRows(Array(1, 2, 3), Array(4, 5, 6))
      * m.isDenseColMajor // => true
      * m(::, 0 to 1).isDenseColMajor // => true
      * m(::, 0 to 1).hasSimpleContiguousMemoryLayout // => false
      * m(::, 1 to 2).isDenseColMajor // => false
      * }}}
      */
    val isDenseColMajor: Boolean = rowStride == 1 && colStride == rows && offset == 0

    /** Whether the rows follow one another from the start of the array with no gaps, as in the transpose of a dense
      * column-major matrix. The caveat on [[isDenseColMajor]] applies here too.
      *
      * {{{
      * Matrix.fromRows(Array(1, 2, 3), Array(4, 5, 6)).T.isDenseRowMajor // => true
      * }}}
      */
    val isDenseRowMajor: Boolean = rowStride == cols && colStride == 1 && offset == 0

    /** Whether the matrix is dense, in either order, and fills its array exactly. Only then does a loop over the raw
      * array visit every element of the matrix and nothing else.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1, 2, 3), Array(4, 5, 6))
      * m.T.layout.hasSimpleContiguousMemoryLayout // => true
      * m(0, ::).layout.hasSimpleContiguousMemoryLayout // => false
      * }}}
      */
    val hasSimpleContiguousMemoryLayout: Boolean =
      (isDenseRowMajor || isDenseColMajor) && dataLength == numel

    /** Computes the linear (flat) index into the backing array for element at (row, col).
      *
      * It does not check `row` and `col`, so an index outside the matrix can give the position of some other element.
      * `elementIndex` on a matrix is the checked version.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1, 2, 3), Array(4, 5, 6))
      * m.layout.linearIndex(0, 2) // => 4
      * m.raw(m.layout.linearIndex(0, 2)) // => 3
      * m.T.layout.linearIndex(2, 0) // => 4
      * }}}
      *
      * A plain `def`, not `inline`: three field reads and some integer arithmetic is well inside `MaxInlineSize`, so C2
      * inlines it at every call site including the cold ones, with better information than the compiler has. `@Thin` is
      * what asserts that (vecxt/issues/105, check C3) rather than leaving it to a comment.
      */
    @Thin
    def linearIndex(row: Int, col: Int): Int = offset + row * rowStride + col * colStride

    /** Returns the axis that carries unit stride, i.e. the axis along which consecutive indices are adjacent in the
      * backing array: `0` if `rowStride == 1` (rows), `1` if `colStride == 1` (cols), or `-1` if neither axis is
      * contiguous. If both strides are 1 the answer is `0`. Used to order traversals so the innermost loop walks the
      * contiguous axis, e.g. [[foreach2D]].
      *
      * {{{
      * val m = Matrix.fromRows(Array(1, 2, 3), Array(4, 5, 6), Array(7, 8, 9))
      * m.layout.unitStrideAxis // => 0
      * m.T.layout.unitStrideAxis // => 1
      * m(0 to 2 by 2, ::).layout.unitStrideAxis // => -1
      * }}}
      */
    def unitStrideAxis: Int =
      if rowStride == 1 then 0
      else if colStride == 1 then 1
      else -1

    /** Traverses every `(row, col)` pair exactly once, ordering the loop nest so the unit-stride axis (per
      * [[unitStrideAxis]]) is innermost. This keeps both the read from a layout with `rowStride == 1` and the write
      * into a column-major destination (whose own unit-stride axis is always rows) cache-friendly, instead of the "rows
      * outer, cols inner" order that strides by `colStride`/`rows` on every innermost step.
      *
      * Caveat: the order of the visits therefore depends on the layout, so use it only where the order does not matter.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1, 2, 3), Array(4, 5, 6))
      * val seen = scala.collection.mutable.ArrayBuffer.empty[(Int, Int)]
      * m.layout.foreach2D((i, j) => seen += ((i, j)))
      * seen.take(3).toArray // => [(0, 0), (1, 0), (0, 1)]
      * }}}
      *
      * `inline` with an `inline` body so no closure is allocated per element — mirrors the pattern already used by
      * `DoubleMatrix.reduceAlongDimension`.
      */
    inline def foreach2D(inline body: (Int, Int) => Unit): Unit =
      if unitStrideAxis == 1 then
        var i = 0
        while i < rows do
          var j = 0
          while j < cols do
            body(i, j)
            j += 1
          end while
          i += 1
        end while
      else
        var j = 0
        while j < cols do
          var i = 0
          while i < rows do
            body(i, j)
            i += 1
          end while
          j += 1
        end while
      end if
    end foreach2D

    /** Number of contiguous segments this layout decomposes into along the unit-stride axis: one segment per coordinate
      * of the *other* axis, since every coordinate along [[unitStrideAxis]] is contiguous in the backing array. `-1`
      * when [[unitStrideAxis]] is `-1` (no useful decomposition — both strides are non-unit).
      *
      * {{{
      * val l = Matrix.fromRows(Array(1, 2, 3), Array(4, 5, 6)).layout
      * l.segmentCount // => 3
      * l.segmentLength // => 2
      * l.segmentStart(2) // => 4
      * }}}
      */
    def segmentCount: Int =
      if unitStrideAxis == 0 then cols
      else if unitStrideAxis == 1 then rows
      else -1

    /** Length of each contiguous segment — the extent of the unit-stride axis. `-1` when [[unitStrideAxis]] is `-1`.
      * See [[segmentCount]] for an example.
      */
    def segmentLength: Int =
      if unitStrideAxis == 0 then rows
      else if unitStrideAxis == 1 then cols
      else -1

    /** Start offset (into the backing array) of segment `idx` along the non-unit-stride axis, i.e. `linearIndex` with
      * the unit-stride coordinate fixed at `0`. Only meaningful when [[unitStrideAxis]] is `0` or `1`, and `idx` is not
      * checked. See [[segmentCount]] for an example.
      */
    def segmentStart(idx: Int): Int =
      if unitStrideAxis == 0 then linearIndex(0, idx) else linearIndex(idx, 0)

    /** Returns the transposed layout: rows ↔ cols, rowStride ↔ colStride. Shares the same backing data.
      *
      * {{{
      * val l = Matrix.fromRows(Array(1, 2, 3), Array(4, 5, 6)).layout
      * l.transpose // => rows: 3, cols: 2, rowStride: 2, colStride: 1, offset: 0, data length: 6
      * }}}
      */
    def transpose: Layout = new Layout(cols, rows, colStride, rowStride, offset, dataLength, kind)

    /** Returns a copy of this layout with a different `dataLength`. Use when constructing a matrix backed by an array
      * of a different size than the original (e.g., after slicing or materialising a submatrix).
      *
      * Nothing is checked here. `Matrix(raw, layout)` checks that the layout fits the array.
      *
      * {{{
      * val l = Matrix.zeros[Int]((2, 3)).layout.withDataLength(10)
      * l.dataLength // => 10
      * Matrix(new Array[Int](10), l).shape // => (2, 3)
      * }}}
      */
    def withDataLength(newLength: Int): Layout =
      new Layout(rows, cols, rowStride, colStride, offset, newLength, kind)

    /** Returns true if this layout and `that` layout have the same element traversal order, which allows elementwise
      * operations to proceed directly over the raw arrays without reindexing.
      *
      * Caveat: the dimensions are not compared, so check the shapes first. It is conservative too: false means only
      * that the fast path may not be used.
      *
      * {{{
      * val a = Matrix.zeros[Int]((2, 3))
      * a.layout.sameElementOrderAs(Matrix.zeros[Int]((2, 3)).layout) // => true
      * a.layout.sameElementOrderAs(Matrix.zeros[Int]((3, 2)).T.layout) // => false
      * a.layout.sameElementOrderAs(Matrix.zeros[Int]((3, 2)).layout) // => true
      * }}}
      *
      * Requires `dataLength == numel` on both sides, same as [[hasSimpleContiguousMemoryLayout]]: without it, a view
      * that is dense and offset-0 but doesn't own its entire backing array (e.g. the leading columns of a larger
      * col-major matrix via `submatrix`) would satisfy the orientation/stride check while raw-array operations reach
      * past what the view logically owns.
      */
    def sameElementOrderAs(that: Layout): Boolean =
      (isDenseColMajor && that.isDenseColMajor && rowStride == that.rowStride || isDenseRowMajor && that.isDenseRowMajor && colStride == that.colStride) &&
        dataLength == numel && that.dataLength == that.numel

    /** Reproduces the original `Matrix#layout` string byte-for-byte so no test or `experiments` output changes. */
    override def toString: String =
      s"rows: $rows, cols: $cols, rowStride: $rowStride, colStride: $colStride, " +
        s"offset: $offset, data length: $dataLength"

    override def equals(that: Any): Boolean = that match
      case l: Layout =>
        rows == l.rows && cols == l.cols && rowStride == l.rowStride &&
        colStride == l.colStride && offset == l.offset && dataLength == l.dataLength && kind == l.kind
      case _ => false

    override def hashCode: Int =
      var h = rows.hashCode()
      h = 31 * h + cols.hashCode()
      h = 31 * h + rowStride.hashCode()
      h = 31 * h + colStride.hashCode()
      h = 31 * h + offset.hashCode()
      h = 31 * h + dataLength.hashCode()
      h = 31 * h + kind.hashCode()
      h
    end hashCode
  end Layout

  /** Holds the factory for [[Layout]]. Most code never needs it, because every `Matrix` factory and view makes its own.
    */
  object Layout:
    /** Standard strided layout — the only kind used in Phase 1 and Phase 2. */
    val Strided: Byte = 0

    /** Public factory for creating [[Layout]] instances. The constructor is `private[matrix]` to prevent bypassing the
      * checked `Matrix` factories; this companion factory allows direct construction for testing and internal tooling.
      *
      * Nothing is checked here. `Matrix(raw, layout)` checks that the layout fits the array.
      *
      * {{{
      * // The two rows of a row-major array.
      * val l = Layout(rows = 2, cols = 3, rowStride = 3, colStride = 1, offset = 0, dataLength = 6)
      * Matrix(Array(1, 2, 3, 4, 5, 6), l) // => [[1, 2, 3], [4, 5, 6]]
      * }}}
      */
    def apply(
        rows: Row,
        cols: Col,
        rowStride: Int,
        colStride: Int,
        offset: Int,
        dataLength: Int,
        kind: Byte = Strided
    ): Layout =
      new Layout(rows, cols, rowStride, colStride, offset, dataLength, kind)
  end Layout

  /** A two-dimensional matrix, backed by one flat array.
    *
    * Make one with `Matrix(raw, rows, cols)`, which wraps an array in column-major order, or with a factory such as
    * `Matrix.fromRows`, `Matrix.zeros` or `Matrix.eye`. The constructor is private so that every matrix has had its
    * layout checked against its array.
    *
    * {{{
    * val m = Matrix.fromRows(Array(1, 2, 3), Array(4, 5, 6))
    * m.shape // => (2, 3)
    * m(1, 0) // => 4
    * m.raw // => [1, 4, 2, 5, 3, 6]
    * }}}
    *
    * Things to know:
    *   - It is mutable. `m(1, 0) = 7` changes the matrix in place.
    *   - Transposes and slices are views, which share `raw`. Writing to a view changes the matrix it came from, and the
    *     other way round. `deepCopy` gives an independent matrix.
    *   - Selecting with an `Array[Int]`, as in `m(Array(0, 2), ::)`, gives a copy. Even so, `m(Array(0, 2), ::) += x`
    *     changes `m`: see [[SelectedMatrix]].
    *   - For a view, `raw` is the array of the *whole* original matrix. Use `m.deepCopy.raw` for just the elements of
    *     `m`.
    *   - `==` compares references, not elements, so two matrices with the same contents are not equal.
    *   - `toString` does not show the elements. Use `printMat`.
    *
    * {{{
    * val m = Matrix.fromRows(Array(1, 2, 3), Array(4, 5, 6))
    * val column = m(::, 1)
    * column(0, 0) = 20
    * m // => [[1, 20, 3], [4, 5, 6]]
    * column.raw.length // => 6
    * column.deepCopy.raw // => [20, 5]
    *
    * m == m.deepCopy // => false
    * m.printMat == m.deepCopy.printMat // => true
    * }}}
    *
    * @param raw
    *   The underlying array that holds the matrix data.
    * @param layout
    *   The memory layout describing dimensions, strides, offset and data length.
    * @tparam A
    *   The type of elements in the matrix. Arithmetic is provided for `Double`, `Float` and `Int`, and logic for
    *   `Boolean`. A matrix of any other type can be built, indexed, sliced and transposed.
    */
  final class Matrix[A] @publicInBinary() private[matrix] (
      val raw: Array[A],
      val layout: Layout
  ):
    // Plain `def`s, not `inline`. Each is one field read on `layout` reaching one field read on `Layout` — both
    // `final class`, so both getters are trivial and monomorphic by construction. `inline` here bought nothing the JIT
    // could not recover and spent C2's inlining budget in every caller that touched a matrix, which is the case
    // site/docs/blog/2026-07-28-Inlining.md rules out ("do not use `inline` merely to avoid a call"). `@Thin` asserts
    // what the comment used to claim: inside `MaxInlineSize`, no backward branch (vecxt/issues/105, check C3).
    /** The number of rows. */
    @Thin
    def rows: Row = layout.rows

    /** The number of columns. */
    @Thin
    def cols: Col = layout.cols

    /** How far apart in `raw` two vertically adjacent elements are: 1 for a column-major matrix.
      *
      * {{{
      * val m = Matrix.zeros[Double]((2, 3))
      * (m.rowStride, m.colStride) // => (1, 2)
      * (m.T.rowStride, m.T.colStride) // => (2, 1)
      * }}}
      */
    @Thin
    def rowStride: Int = layout.rowStride

    /** How far apart in `raw` two horizontally adjacent elements are: `rows` for a dense column-major matrix. */
    @Thin
    def colStride: Int = layout.colStride

    /** The index in `raw` of element `(0, 0)`. It is 0 unless the matrix is a view that starts further in.
      *
      * {{{
      * Matrix.zeros[Double]((2, 3))(1 to 1, 1 to 2).offset // => 3
      * }}}
      */
    @Thin
    def offset: Int = layout.offset

    /** The number of elements, `rows * cols`. For a view this may differ from `raw.length`.
      *
      * {{{
      * val m = Matrix.zeros[Double]((2, 3))
      * m.numel // => 6
      * m(0, ::).numel // => 3
      * }}}
      */
    @Thin
    def numel: Int = layout.numel

    /** Whether the columns follow one another from the start of `raw` with no gaps. `raw` may still be longer than the
      * matrix: see [[Layout.isDenseColMajor]].
      */
    @Thin
    def isDenseColMajor: Boolean = layout.isDenseColMajor

    /** Whether the rows follow one another from the start of `raw` with no gaps. `raw` may still be longer than the
      * matrix: see [[Layout.isDenseColMajor]].
      */
    @Thin
    def isDenseRowMajor: Boolean = layout.isDenseRowMajor

    /** If the matrix is dense and contiguous, it means that the data is stored in a single block of memory in row or
      * column major order, with the exact number of elements matching the number of rows and columns.
      *
      * We can take advantage of this for performance: a loop over `raw` then visits every element exactly once.
      *
      * {{{
      * val m = Matrix.zeros[Double]((2, 3))
      * m.hasSimpleContiguousMemoryLayout // => true
      * m(::, 0 to 1).hasSimpleContiguousMemoryLayout // => false
      * }}}
      *
      * Originally checked `(isDenseRowMajor || isDenseColMajor) && raw.size == numel`. The array length is now baked
      * into `layout.dataLength` at construction time (vecxt/issues/105, check C6a): every checked factory reads it once
      * and stores it in the `Layout`, so this predicate is no longer generic — it reads only `Int` fields.
      */
    @Thin
    def hasSimpleContiguousMemoryLayout: Boolean = layout.hasSimpleContiguousMemoryLayout

    /** Runtime element type of the backing store - `double` for a specialised `Matrix[Double]`, `java.lang.Object` for
      * one whose data got boxed into an `Object[]`. See `NDArray#elementClass` for why this is exposed rather than
      * asserted in the constructor, and `specialisation.test.scala` for what asserts it.
      *
      * {{{
      * Matrix.zeros[Double]((2, 2)).elementClass // => double
      * Matrix.zeros[Int]((2, 2)).elementClass // => int
      * }}}
      *
      * For a reference type such as `BigInt`, it is that class on the JVM and JS, and `java.lang.Object` on Native.
      */
    def elementClass: Class[?] = raw.getClass.getComponentType

    /** Returns the layout description string. Delegates to [[Layout.toString]].
      *
      * {{{
      * val m = Matrix.zeros[Int]((2, 3))
      * m.T.layoutString // => rows: 3, cols: 2, rowStride: 2, colStride: 1, offset: 0, data length: 6
      * }}}
      *
      * Renamed from `layout` (which now refers to the [[Layout]] value) to `layoutString`. The string format is
      * unchanged: "rows: …, cols: …, rowStride: …, colStride: …, offset: …, data length: …".
      */
    def layoutString: String = layout.toString

    // Selections are members, with no `using` clause, because the compiler rewrites `m(rows, cols) += x` to
    // `m(rows, cols) = m(rows, cols) + x` only for members. As extension methods they would not take part.

    /** The selected rows and columns, as a view: writing to it changes this matrix. An empty selection is a copy. */
    @targetName("slice")
    def apply(rows: SliceExtender, cols: SliceExtender): Matrix[A] = MatrixInstance.select(this, rows, cols)

    /** One column, as a view. */
    @targetName("sliceColumn")
    def apply(rows: SliceExtender, col: Int): Matrix[A] = MatrixInstance.select(this, rows, col to col)

    /** One row, as a view. */
    @targetName("sliceRow")
    def apply(row: Int, cols: SliceExtender): Matrix[A] = MatrixInstance.select(this, row to row, cols)

    /** Selects any rows and columns: an `Array[Int]` may be out of order, repeated or sparse. The result is a dense
      * column-major copy, even if the indices are consecutive.
      *
      * Still, `m(Array(0, 2), ::) += x` changes `m`, as do `-=`, `*=` and `/=`: see [[SelectedMatrix]]. A position
      * selected twice is changed once.
      *
      * {{{
      * val m = Matrix(Array(1.0, 2.0, 3.0, 4.0, 5.0, 6.0), 3, 2)
      * m(Array(0, 2), ::) += 10.0
      * m // => [[11.0, 14.0], [2.0, 5.0], [13.0, 16.0]]
      * }}}
      */
    @targetName("select")
    def apply(rows: RangeExtender, cols: RangeExtender): SelectedMatrix[A] = MatrixInstance.select(this, rows, cols)

    /** Any rows of one column. */
    @targetName("selectColumn")
    def apply(rows: RangeExtender, col: Int): SelectedMatrix[A] = MatrixInstance.select(this, rows, Array(col))

    /** Any columns of one row. */
    @targetName("selectRow")
    def apply(row: Int, cols: RangeExtender): SelectedMatrix[A] = MatrixInstance.select(this, Array(row), cols)
  end Matrix

  /** What `m(Array(0, 2), ::)` returns: an ordinary `Matrix`, which is a copy of the selected elements.
    *
    * Its type differs only so that `m(Array(0, 2), ::) += x` can change `m`, as [[vecxt.ndarray.SelectedNDArray]] does
    * for `NDArray`. After `val s = m(Array(0, 2), ::)`, `s += x` is a compile error. To change only the copy, give it
    * the type `Matrix`: `val s: Matrix[Double] = m(Array(0, 2), ::)`.
    *
    * It is a view only if what it was selected with has the type `RangeExtender`, and turns out to be a `Range` or
    * `::`.
    */
  opaque type SelectedMatrix[A] <: Matrix[A] = Matrix[A]

  private[vecxt] object SelectedMatrix:
    def apply[A](m: Matrix[A]): SelectedMatrix[A] = m
  end SelectedMatrix

  /** Factories that wrap an existing array as a [[Matrix]].
    *
    * None of them copies: the matrix and the array share their elements from then on. Without strides, the array is
    * read in column-major order. `MatrixHelper` adds factories that allocate, such as `Matrix.fromRows` and
    * `Matrix.zeros`.
    *
    * {{{
    * val raw = Array(1, 2, 3, 4, 5, 6)
    * val m = Matrix(raw, 2, 3)
    * m // => [[1, 3, 5], [2, 4, 6]]
    * raw(0) = 10
    * m(0, 0) // => 10
    * }}}
    */
  object Matrix:

    /** Wraps `raw` with any strides and offset, without copying it. The element at `(row, col)` is
      * `raw(offset + row * rowStride + col * colStride)`.
      *
      * {{{
      * val raw = Array(1, 2, 3, 4, 5, 6)
      * Matrix(raw, 2, 3, rowStride = 3, colStride = 1) // => [[1, 2, 3], [4, 5, 6]]
      * Matrix(raw, 2, 2, rowStride = 3, colStride = 1, offset = 1) // => [[2, 3], [5, 6]]
      *
      * // A negative stride reverses an axis, and a zero stride repeats it.
      * Matrix(raw, 2, 3, rowStride = -3, colStride = 1, offset = 3) // => [[4, 5, 6], [1, 2, 3]]
      * Matrix(raw, 2, 3, rowStride = 1, colStride = 0) // => [[1, 1, 1], [2, 2, 2]]
      *
      * Matrix(raw, 3, 3, rowStride = 3, colStride = 1) // throws IndexOutOfBoundsException
      * }}}
      *
      * With a zero stride, several elements of the matrix are the same element of `raw`, so setting one changes them
      * all. Methods that change the whole matrix in place, such as `+=`, throw [[UnsupportedLayoutException]] instead.
      * Use `deepCopy` first.
      *
      * {{{
      * val repeated = Matrix(Array(1.0, 2.0), 3, 2, rowStride = 0, colStride = 1)
      * repeated += 1.0 // throws UnsupportedLayoutException
      * repeated + 1.0 // => [[2.0, 3.0], [2.0, 3.0], [2.0, 3.0]]
      * }}}
      *
      * Caveat: a matrix with no rows or no columns is rejected, unless `raw` is empty and `offset` is 0.
      *
      * @param rowStride
      *   how far apart in `raw` two vertically adjacent elements are
      * @param colStride
      *   how far apart in `raw` two horizontally adjacent elements are
      * @param offset
      *   the index in `raw` of element `(0, 0)`
      * @throws vecxt.InvalidMatrix
      *   if `rows` or `cols` is negative, or is 0 when `raw` is not empty
      * @throws java.lang.IndexOutOfBoundsException
      *   if any element would be outside `raw`
      */
    def apply[A](
        raw: Array[A],
        rows: Row,
        cols: Col,
        rowStride: Int,
        colStride: Int,
        offset: Int = 0
    ): Matrix[A] =
      strideMatInstantiateCheck(raw, rows, cols, rowStride, colStride, offset)
      new Matrix(
        raw = raw,
        layout = new Layout(rows, cols, rowStride, colStride, offset, genericArray.length(raw), Layout.Strided)
      )
    end apply

    // Concrete overloads of the constructor above (vecxt/issues/105, check C6a): overload resolution
    // picks these over the generic `apply[A]` whenever the caller already holds a concretely-typed
    // array, which routes the call into strideMatInstantiateCheck's matching concrete overload instead
    // of its generic one. This only fixes the check *inside this factory* - Matrix's own constructor
    // body (`hasSimpleContiguousMemoryLayout`) stays generic regardless, since it's the same single
    // compiled class either way; see the comment on that field.
    /** The `Double` version of the strided factory above, chosen automatically. `offset` has no default here.
      *
      * {{{
      * Matrix(Array(1.0, 2.0, 3.0, 4.0), 2, 2, 2, 1, 0) // => [[1.0, 2.0], [3.0, 4.0]]
      * }}}
      */
    def apply(raw: Array[Double], rows: Row, cols: Col, rowStride: Int, colStride: Int, offset: Int): Matrix[Double] =
      strideMatInstantiateCheck(raw, rows, cols, rowStride, colStride, offset)
      new Matrix(raw = raw, layout = new Layout(rows, cols, rowStride, colStride, offset, raw.length, Layout.Strided))
    end apply

    /** The `Float` version of the strided factory above, chosen automatically. `offset` has no default here.
      *
      * {{{
      * Matrix(Array(1.0f, 2.0f, 3.0f, 4.0f), 2, 2, 2, 1, 0) // => [[1.0, 2.0], [3.0, 4.0]]
      * }}}
      */
    def apply(raw: Array[Float], rows: Row, cols: Col, rowStride: Int, colStride: Int, offset: Int): Matrix[Float] =
      strideMatInstantiateCheck(raw, rows, cols, rowStride, colStride, offset)
      new Matrix(raw = raw, layout = new Layout(rows, cols, rowStride, colStride, offset, raw.length, Layout.Strided))
    end apply

    /** The `Int` version of the strided factory above, chosen automatically. `offset` has no default here.
      *
      * {{{
      * Matrix(Array(1, 2, 3, 4), 2, 2, 2, 1, 0) // => [[1, 2], [3, 4]]
      * }}}
      */
    def apply(raw: Array[Int], rows: Row, cols: Col, rowStride: Int, colStride: Int, offset: Int): Matrix[Int] =
      strideMatInstantiateCheck(raw, rows, cols, rowStride, colStride, offset)
      new Matrix(raw = raw, layout = new Layout(rows, cols, rowStride, colStride, offset, raw.length, Layout.Strided))
    end apply

    /** The `Long` version of the strided factory above, chosen automatically. `offset` has no default here.
      *
      * {{{
      * Matrix(Array(1L, 2L, 3L, 4L), 2, 2, 2, 1, 0) // => [[1, 2], [3, 4]]
      * }}}
      */
    def apply(raw: Array[Long], rows: Row, cols: Col, rowStride: Int, colStride: Int, offset: Int): Matrix[Long] =
      strideMatInstantiateCheck(raw, rows, cols, rowStride, colStride, offset)
      new Matrix(raw = raw, layout = new Layout(rows, cols, rowStride, colStride, offset, raw.length, Layout.Strided))
    end apply

    /** The `Boolean` version of the strided factory above, chosen automatically. `offset` has no default here.
      *
      * {{{
      * Matrix(Array(true, false, false, false), 2, 2, 2, 1, 0) // => [[true, false], [false, false]]
      * }}}
      */
    def apply(
        raw: Array[Boolean],
        rows: Row,
        cols: Col,
        rowStride: Int,
        colStride: Int,
        offset: Int
    ): Matrix[Boolean] =
      strideMatInstantiateCheck(raw, rows, cols, rowStride, colStride, offset)
      new Matrix(raw = raw, layout = new Layout(rows, cols, rowStride, colStride, offset, raw.length, Layout.Strided))
    end apply

    /** Constructs a checked `Matrix` from an existing [[Layout]]. Throws `IllegalArgumentException` if
      * `raw.length != layout.dataLength` — that mismatch would mean the array is too small (or too large) for the
      * layout that was promised at construction time. Also delegates to [[strideMatInstantiateCheck]] to verify that
      * every element reachable via the layout's strides and offset falls within `raw`'s bounds.
      *
      * It is useful for giving new data the layout of an existing matrix. `raw` is shared, not copied.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1, 2, 3), Array(4, 5, 6)).T
      * Matrix(m.raw.map(_ * 10), m.layout) // => [[10, 40], [20, 50], [30, 60]]
      * Matrix(Array(1, 2), m.layout) // throws IllegalArgumentException
      * }}}
      */
    def apply[A](raw: Array[A], layout: Layout): Matrix[A] =
      val len = genericArray.length(raw)
      if len != layout.dataLength then
        throw new IllegalArgumentException(
          s"raw array length $len does not match layout.dataLength ${layout.dataLength}"
        )
      end if
      strideMatInstantiateCheck(raw, layout.rows, layout.cols, layout.rowStride, layout.colStride, layout.offset)
      new Matrix(raw, layout)
    end apply

    /** Wraps `raw` as a dense column-major matrix. The same as `Matrix(raw, rows, cols)`, with the dimensions as a
      * tuple.
      *
      * {{{
      * Matrix(Array(1, 2, 3, 4, 5, 6), (2, 3)) // => [[1, 3, 5], [2, 4, 6]]
      * }}}
      *
      * @param dim
      *   `(rows, cols)`
      * @throws vecxt.InvalidMatrix
      *   if a dimension is negative, or `rows * cols` is not the length of `raw`
      */
    def apply[A](raw: Array[A], dim: RowCol): Matrix[A] =
      dimMatInstantiateCheck(raw, dim)

      new Matrix(
        raw = raw,
        layout = new Layout(dim._1, dim._2, 1, dim._1, 0, genericArray.length(raw), Layout.Strided)
      )
    end apply

    /** Wraps `raw` as a dense matrix. Assumes column major order, so the first `rows` elements are the first column.
      *
      * To write the elements row by row, use `Matrix.fromRows`. To wrap a row-major array, pass strides:
      * `Matrix(raw, rows, cols, cols, 1, 0)`.
      *
      * {{{
      * val m = Matrix(Array(1, 2, 3, 4, 5, 6), 2, 3)
      * m // => [[1, 3, 5], [2, 4, 6]]
      * Matrix(Array(1, 2, 3, 4, 5, 6), 2, 3, 3, 1, 0) // => [[1, 2, 3], [4, 5, 6]]
      * Matrix(Array(1, 2, 3, 4, 5), 2, 3) // throws InvalidMatrix
      * }}}
      *
      * @param raw
      *   the elements, which are shared with the matrix and not copied
      * @param rows
      *   the number of rows, which may be 0
      * @param cols
      *   the number of columns, which may be 0
      * @throws vecxt.InvalidMatrix
      *   if a dimension is negative, or `rows * cols` is not the length of `raw`
      */
    def apply[A](raw: Array[A], rows: Row, cols: Col): Matrix[A] =
      dimMatInstantiateCheck(raw, (rows, cols))
      new Matrix(
        raw = raw,
        layout = new Layout(rows, cols, 1, rows, 0, genericArray.length(raw), Layout.Strided)
      )
    end apply

    /** The same as `Matrix(raw, rows, cols)`, with the dimensions first.
      *
      * {{{
      * Matrix((2, 3), Array(1, 2, 3, 4, 5, 6)) // => [[1, 3, 5], [2, 4, 6]]
      * }}}
      */
    def apply[A](dim: RowCol, raw: Array[A]): Matrix[A] =
      Matrix(raw, dim._1, dim._2)
    end apply

    /** Unchecked internal constructor — use only when the invariant `raw.length == layout.dataLength` has already been
      * proven at the call site (e.g., the array was just created with exactly that length, or it comes from an existing
      * checked `Matrix`). Mirrors `ndarray.mkNDArray`.
      */
    private[vecxt] def mkMatrix[A](raw: Array[A], layout: Layout): Matrix[A] = new Matrix(raw, layout)
  end Matrix

  extension [A](m: Matrix[A])

    // transparent inline def refinedRaw = m.raw

    /** The dimensions, as `(rows, cols)`.
      *
      * {{{
      * val m = Matrix.fromRows(Array(1, 2, 3), Array(4, 5, 6))
      * m.shape // => (2, 3)
      * m.T.shape // => (3, 2)
      * }}}
      */
    def shape: RowCol = (m.rows, m.cols)

    // inline def rows: Row = m._2

    // inline def cols: Col = m._3

    // inline def numel: Int = m.raw.length

  end extension

end matrix
