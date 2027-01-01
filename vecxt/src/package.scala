package vecxt

/** A number of rows, or the position of a row, counting from 0.
  *
  * It is another name for `Int`, so it documents a signature but the compiler does not tell a `Row` from a [[Col]].
  * These aliases are in the package `vecxt`, and are not part of `vecxt.all`.
  *
  * {{{
  * val lastRow: vecxt.Row = 1
  * Matrix.fromRows(Array(1, 2, 3), Array(4, 5, 6)).row(lastRow) // => [4, 5, 6]
  * }}}
  */
type Row = Int

/** A number of columns, or the position of a column, counting from 0. Like [[Row]], it is another name for `Int`.
  *
  * {{{
  * val lastCol: vecxt.Col = 2
  * Matrix.fromRows(Array(1, 2, 3), Array(4, 5, 6)).col(lastCol) // => [3, 6]
  * }}}
  */
type Col = Int

/** A shape, as `(rows, cols)`, or a position, as `(row, col)`. The row always comes first.
  *
  * {{{
  * val shape: vecxt.RowCol = (2, 3)
  * val m = Matrix.zeros[Int](shape)
  * m.shape // => (2, 3)
  *
  * val position: vecxt.RowCol = (1, 2)
  * m(position) = 5
  * m // => [[0, 0, 0], [0, 0, 5]]
  * }}}
  */
type RowCol = Tuple2[Row, Col]
