package vecxt

import scala.reflect.ClassTag

import vecxt.MatrixInstance.apply
import vecxt.matrix.*

/** Factories for [[matrix.Matrix]], called on the `Matrix` companion: `Matrix.zeros[Double]((2, 3))`.
  *
  * Every factory here allocates a new dense column-major matrix, so none of them shares memory with its arguments. A
  * dimension is a `RowCol`, which is `(rows, cols)`.
  *
  * To wrap an existing flat array without copying it, use `Matrix(raw, rows, cols)` instead.
  *
  * In the examples a matrix is written as its rows, so `[[1, 2], [3, 4]]` has the first row `1, 2`. Its `raw` array is
  * column-major: `1, 3, 2, 4`.
  */
object MatrixHelper:
  extension (m: Matrix.type)

    /** Builds a matrix from an array of rows. The same as [[fromRows]], for rows that are already in an array.
      *
      * {{{
      * val rows = Array(Array(1.0, 2.0), Array(3.0, 4.0))
      * Matrix.fromRowsArray(rows) // => [[1.0, 2.0], [3.0, 4.0]]
      * }}}
      *
      * @param a
      *   the rows, which must all have the same length
      * @throws java.util.NoSuchElementException
      *   if there are no rows
      * @throws java.lang.AssertionError
      *   if the rows differ in length
      */
    inline def fromRowsArray[A](
        a: Array[Array[A]]
    )(using classTag: ClassTag[A]): Matrix[A] =
      Matrix.fromRows(a.toSeq*)
    end fromRowsArray

    /** Builds a matrix from its rows, which is the order a matrix is normally written in.
      *
      * The elements are copied into column-major order, so changing a row array later does not change the matrix.
      *
      * {{{
      * val m = Matrix.fromRows(
      *   Array(1.0, 2.0, 3.0),
      *   Array(4.0, 5.0, 6.0)
      * )
      * m.shape // => (2, 3)
      * m(1, 0) // => 4.0
      * m.raw // => [1.0, 4.0, 2.0, 5.0, 3.0, 6.0]
      *
      * Matrix.fromRows(Array(1, 2), Array(3)) // throws AssertionError
      * }}}
      *
      * @param a
      *   the rows, which must all have the same length
      * @throws java.util.NoSuchElementException
      *   if there are no rows
      * @throws java.lang.AssertionError
      *   if the rows differ in length
      */
    inline def fromRows[A](
        a: Array[A]*
    )(using classTag: ClassTag[A]): Matrix[A] =
      val rows = a.length
      val cols = a.head.length

      assert(a.forall(_.length == cols))

      val newArr = Array.ofDim[A](rows * cols)
      var idx = 0
      var i = 0
      while i < cols do
        var j = 0
        while j < rows do
          newArr(idx) = a(j)(i)
          // println(s"row: $i || col: $j || ${a(j)(i)} entered at index ${idx}")
          j += 1
          idx += 1
        end while
        i += 1
      end while
      Matrix(newArr, rows, cols)
    end fromRows

    /** Builds a matrix from its columns.
      *
      * The elements are copied, so changing a column array later does not change the matrix.
      *
      * {{{
      * val m = Matrix.fromColumns(
      *   Array(1.0, 2.0, 3.0),
      *   Array(4.0, 5.0, 6.0)
      * )
      * m // => [[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]]
      * m.raw // => [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
      * }}}
      *
      * @param a
      *   the columns, which must all have the same length
      * @throws java.util.NoSuchElementException
      *   if there are no columns
      * @throws java.lang.AssertionError
      *   if the columns differ in length
      */
    inline def fromColumns[A](
        a: Array[A]*
    )(using classTag: ClassTag[A]): Matrix[A] =
      val cols = a.length
      val rows = a.head.length
      assert(a.forall(_.length == rows))
      val newArr = Array.ofDim[A](rows * cols)
      var idx = 0
      var i = 0
      while i < cols do
        var j = 0
        while j < rows do
          newArr(idx) = a(i)(j)
          // println(s"i: $i || j: $j || ${a(i)(j)} entered at index ${idx}")
          j += 1
          idx += 1
        end while
        i += 1
      end while
      Matrix(newArr, (rows, cols))
    end fromColumns

    /** Builds a matrix from an array of columns. The same as [[fromColumns]], for columns that are already in an array.
      *
      * {{{
      * val columns = Array(Array(1, 2), Array(3, 4))
      * Matrix.fromColumnsArray(columns) // => [[1, 3], [2, 4]]
      * }}}
      *
      * @param a
      *   the columns, which must all have the same length
      * @throws java.util.NoSuchElementException
      *   if there are no columns
      * @throws java.lang.AssertionError
      *   if the columns differ in length
      */
    inline def fromColumnsArray[A](
        a: Array[Array[A]]
    )(using classTag: ClassTag[A]): Matrix[A] =
      val cols = a.length
      val rows = a.head.length
      assert(a.forall(_.length == rows))
      val newArr = Array.ofDim[A](rows * cols)
      var idx = 0
      var i = 0
      while i < cols do
        var j = 0
        while j < rows do
          newArr(idx) = a(i)(j)
          // println(s"i: $i || j: $j || ${a(i)(j)} entered at index ${idx}")
          j += 1
          idx += 1
        end while
        i += 1
      end while
      Matrix(newArr, (rows, cols))
    end fromColumnsArray

    /** The `dim` x `dim` identity matrix.
      *
      * {{{
      * Matrix.eye[Double](2) // => [[1.0, 0.0], [0.0, 1.0]]
      * Matrix.eye[Int](2) // => [[1, 0], [0, 1]]
      * }}}
      *
      * @param dim
      *   the number of rows and of columns
      */
    transparent inline def eye[A: ClassTag](dim: Int)(using inline onz: OneAndZero[A]): Matrix[A] =
      eyeOf(onz.one, dim)(onz.zero)

    /** A matrix with ones on its main diagonal and zeros elsewhere, which need not be square.
      *
      * Caveat: this works only if there are at least as many columns as rows. A matrix with more rows than columns
      * currently throws, although it has a well-defined diagonal. `Matrix.eye[Double]((2, 3)).T` gives the 3 x 2 case.
      *
      * {{{
      * Matrix.eye[Double]((2, 3)) // => [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
      * Matrix.eye[Double]((2, 3)).T // => [[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]]
      * Matrix.eye[Double]((3, 2)) // throws ArrayIndexOutOfBoundsException
      * }}}
      *
      * @param dim
      *   `(rows, cols)`, with `rows <= cols`
      */
    transparent inline def eye[A: ClassTag](dim: RowCol)(using inline onz: OneAndZero[A]): Matrix[A] =
      eyeOf(onz.one, dim)(onz.zero)

    /** A matrix in which every element is one.
      *
      * {{{
      * Matrix.ones[Double]((2, 3)) // => [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]
      * }}}
      *
      * @param dim
      *   `(rows, cols)`
      */
    def ones[A: ClassTag](dim: RowCol)(using onz: OneAndZero[A]): Matrix[A] =
      fill(onz.one, dim)

    /** A matrix in which every element is `singleton`.
      *
      * `singleton` is evaluated once. If `A` is a mutable reference type, every element is the same object.
      *
      * {{{
      * Matrix.fill(7.5, (2, 2)) // => [[7.5, 7.5], [7.5, 7.5]]
      * Matrix.fill(true, (1, 3)) // => [[true, true, true]]
      * }}}
      *
      * @param singleton
      *   the value of every element
      * @param dim
      *   `(rows, cols)`
      */
    def fill[A](singleton: A, dim: RowCol)(using ClassTag[A]): Matrix[A] =
      val (rows, cols) = dim
      val newArr = genericArray.filled[A](rows * cols, singleton)
      Matrix(newArr, dim)
    end fill

    /** A `dim` x `dim` matrix with `singleton` on its main diagonal and `zero` elsewhere.
      *
      * [[eye]] is simpler when the element type has a [[OneAndZero]]. This is for types without one, or for a multiple
      * of the identity. Note that `zero` comes in a second parameter list.
      *
      * {{{
      * Matrix.eyeOf(3.0, 2)(0.0) // => [[3.0, 0.0], [0.0, 3.0]]
      * }}}
      *
      * @param singleton
      *   the value on the diagonal
      * @param dim
      *   the number of rows and of columns
      * @param zero
      *   the value everywhere else
      */
    transparent inline def eyeOf[A: ClassTag](singleton: A, dim: Int)(zero: A): Matrix[A] =
      val size = dim * dim
      val newArr: Array[A] = Array.ofDim[A](size)
      var j = 0
      while j < size do
        newArr(j) = zero
        j += 1
      end while

      var i = 0
      while i < dim do
        newArr(i * dim + i) = singleton
        i += 1
      end while
      Matrix[A](newArr, (dim, dim))
    end eyeOf

    /** A matrix with `singleton` on its main diagonal and `zero` elsewhere, which need not be square.
      *
      * Caveat: like [[eye]], this currently throws if there are more rows than columns.
      *
      * {{{
      * Matrix.eyeOf(3.0, (2, 3))(0.0) // => [[3.0, 0.0, 0.0], [0.0, 3.0, 0.0]]
      * Matrix.eyeOf(3.0, (3, 2))(0.0) // throws ArrayIndexOutOfBoundsException
      * }}}
      *
      * @param singleton
      *   the value on the diagonal
      * @param row_col
      *   `(rows, cols)`, with `rows <= cols`
      * @param zero
      *   the value everywhere else
      */
    transparent inline def eyeOf[A: ClassTag: OneAndZero](singleton: A, row_col: RowCol)(zero: A): Matrix[A] =
      val size = row_col._1 * row_col._2
      val newArr: Array[A] = Array.ofDim[A](size)
      var j = 0
      while j < size do
        newArr(j) = zero
        j += 1
      end while

      var i = 0
      while i < row_col._1 do
        newArr(i * row_col._1 + i) = singleton
        i += 1
      end while
      Matrix[A](newArr, row_col)
    end eyeOf

    /** A matrix in which every element is zero.
      *
      * {{{
      * Matrix.zeros[Double]((2, 3)) // => [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
      * Matrix.zeros[Boolean]((1, 2)) // => [[false, false]]
      * }}}
      *
      * @param dim
      *   `(rows, cols)`
      */
    def zeros[A: ClassTag](dim: RowCol)(using onz: OneAndZero[A]): Matrix[A] = fill(onz.zero, dim)

    /** A matrix in which every element is `zero`. Prefer [[zeros]], or [[fill]] for any other value.
      *
      * {{{
      * Matrix.zerosOf(0.0, (1, 2)) // => [[0.0, 0.0]]
      * }}}
      *
      * @param zero
      *   the value of every element
      * @param dim
      *   `(rows, cols)`
      */
    transparent inline def zerosOf[A: ClassTag: OneAndZero](zero: A, dim: RowCol): Matrix[A] =
      val (rows, cols) = dim
      val size = rows * cols
      val newArr = Array.ofDim[A](size)
      var j = 0
      while j < size do
        newArr(j) = zero
        j += 1
      end while
      Matrix(newArr, dim)
    end zerosOf

    /** A matrix of random numbers, uniformly distributed from 0 (inclusive) to 1 (exclusive).
      *
      * Each call makes its own generator and there is no way to pass a seed, so the values cannot be reproduced. For
      * repeatable values, fill an array from a seeded `scala.util.Random` and wrap it in a `Matrix`.
      *
      * {{{
      * Matrix.rand(2, 3).shape // => (2, 3)
      *
      * val rng = new scala.util.Random(42)
      * val repeatable = Matrix(Array.fill(6)(rng.nextDouble()), 2, 3)
      * }}}
      */
    def rand(rows: Int, cols: Int): Matrix[Double] =
      val size = rows * cols
      val newArr = Array.ofDim[Double](size)
      val rng = new scala.util.Random()
      var i = 0
      while i < size do
        newArr(i) = rng.nextDouble()
        i += 1
      end while
      Matrix[Double](newArr, (rows, cols))
    end rand

    /** The same as `rand(rows, cols)`, with the dimensions as a tuple.
      *
      * {{{
      * Matrix.rand((2, 3)).shape // => (2, 3)
      * }}}
      */
    def rand(dim: RowCol): Matrix[Double] =
      rand(dim._1, dim._2)
    end rand

    /** A matrix of random integers, uniformly distributed from `minVal` (inclusive) to `maxVal` (exclusive).
      *
      * As with [[rand]], there is no way to pass a seed.
      *
      * {{{
      * val dice = Matrix.randInt(2, 3, 1, 7)
      * dice.raw.forall(d => d >= 1 && d <= 6) // => true
      * Matrix.randInt(2, 2, 5, 5) // throws IllegalArgumentException
      * }}}
      *
      * @param minVal
      *   the smallest possible value
      * @param maxVal
      *   one more than the largest possible value
      * @throws java.lang.IllegalArgumentException
      *   if the matrix has any elements and `maxVal - minVal` is not positive. That includes a range too wide for an
      *   `Int`, such as `Int.MinValue` to `Int.MaxValue`.
      */
    def randInt(rows: Int, cols: Int, minVal: Int, maxVal: Int): Matrix[Int] =
      val size = rows * cols
      val newArr = Array.ofDim[Int](size)
      val rng = new scala.util.Random()
      val range = maxVal - minVal
      var i = 0
      while i < size do
        newArr(i) = minVal + rng.nextInt(range)
        i += 1
      end while
      Matrix[Int](newArr, (rows, cols))
    end randInt

    /** A matrix of random integers from 0 to 99.
      *
      * {{{
      * Matrix.randInt(2, 3).raw.forall(i => i >= 0 && i < 100) // => true
      * }}}
      */
    def randInt(rows: Int, cols: Int): Matrix[Int] =
      randInt(rows, cols, 0, 100)
    end randInt

    /** The same as `randInt(rows, cols, minVal, maxVal)`, with the dimensions as a tuple. `maxVal` is exclusive.
      *
      * {{{
      * Matrix.randInt((2, 3), 1, 7).shape // => (2, 3)
      * }}}
      */
    def randInt(dim: RowCol, minVal: Int, maxVal: Int): Matrix[Int] =
      randInt(dim._1, dim._2, minVal, maxVal)
    end randInt

    /** A matrix of random integers from 0 to 99, with the dimensions as a tuple.
      *
      * {{{
      * Matrix.randInt((2, 3)).shape // => (2, 3)
      * }}}
      */
    def randInt(dim: RowCol): Matrix[Int] =
      randInt(dim._1, dim._2, 0, 100)
    end randInt

    /** Tiles a matrix by repeating it in a grid pattern.
      *
      * Creates a new matrix by replicating the input matrix `rowsN` times vertically and `colsN` times horizontally.
      * The resulting matrix will have dimensions `(inM.rows * rowsN, inM.cols * colsN)`.
      *
      * @tparam A
      *   the type of elements in the matrix
      * @param inM
      *   the input matrix to be tiled
      * @param rowsN
      *   the number of times to repeat the matrix vertically
      * @param colsN
      *   the number of times to repeat the matrix horizontally
      * @return
      *   a new matrix containing the tiled pattern
      * @example
      *   {{{
      * val m = Matrix(Array(1, 2, 3, 4), 2, 2)
      * m // => [[1, 3], [2, 4]]
      * Matrix.tile(m, 2, 1) // => [[1, 3], [2, 4], [1, 3], [2, 4]]
      * Matrix.tile(m, 1, 2) // => [[1, 3, 1, 3], [2, 4, 2, 4]]
      *   }}}
      */
    inline def tile[A](inM: Matrix[A], rowsN: Int, colsN: Int)(using ClassTag[A]): Matrix[A] =

      val newArr = Array.ofDim[A](inM.numel * rowsN * colsN)
      var r = 0
      while r < rowsN do
        var c = 0
        while c < colsN do
          var i = 0
          while i < inM.rows do
            var j = 0
            while j < inM.cols do
              val destRow = r * inM.rows + i
              val destCol = c * inM.cols + j
              newArr(destCol * (inM.rows * rowsN) + destRow) = inM(i, j)
              j += 1
            end while
            i += 1
          end while
          c += 1
        end while
        r += 1
      end while

      Matrix(newArr, inM.rows * rowsN, inM.cols * colsN)
    end tile

    /** A square matrix with the elements of `v` on its main diagonal and zeros elsewhere.
      *
      * `m.diag` goes the other way, from a matrix to its diagonal. The result is dense, so it stores all `n * n`
      * elements: to scale the rows or columns of a large matrix, multiplying them directly is much cheaper than a
      * matrix product.
      *
      * {{{
      * val d = Matrix.createDiagonal(Array(1.0, 2.0))
      * d // => [[1.0, 0.0], [0.0, 2.0]]
      * d.diag // => [1.0, 2.0]
      * }}}
      *
      * @param v
      *   the diagonal
      */
    def createDiagonal(v: Array[Double]): Matrix[Double] =
      val size = v.length
      val newArr = Array.ofDim[Double](size * size)
      var j = 0
      while j < newArr.length do
        newArr(j) = 0.0
        j += 1
      end while

      var i = 0
      while i < size do
        newArr(i * size + i) = v(i)
        i += 1
      end while
      Matrix[Double](newArr, (size, size))
    end createDiagonal

  end extension

end MatrixHelper
