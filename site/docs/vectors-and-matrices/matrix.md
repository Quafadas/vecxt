# Matrix Examples

Some examples. You shouldn't use `toString()` to find out about matricies. Mdoc calls it on each line anyway - not much i can do about that.

```scala mdoc:to-string

import vecxt.all.*


val nestedArr = Array(
  Array[Double](1.0, 2.0, 3.5),
  Array[Double](3.0, 4.0, 5.0),
  Array[Double](6.0, 7.0, 8.0)
)

val matInt = Matrix.fromRows(
  Array[Int](1,2),
  Array[Int](3,4)
)

val matrix = Matrix.fromRowsArray(nestedArr)
val matrix2 = Matrix.fromColumnsArray(nestedArr)

matrix.shape

matrix.printMat

matrix2.printMat

matrix.col(1).printArr

matrix.row(2).printArr

// Note that indexing is done via a tuple.
matrix((1, 2))

```
More matrix operations...

```scala mdoc:to-string

import vecxt.all.*


val mat1 = Matrix.fromRows(
  Array(1.0, 4.0, 2.0),
  Array(5.0, 3.0, 6.0)
)

println(mat1.printMat)

val mat2 = Matrix.fromRows(
  Array(7.0, 9.0),
  Array(8.0, 11.0),
  Array(10, 12.0)
)

println(mat2.printMat)

val result = mat1.matmul(mat2)

result.printMat

// @ is a reserved character, so we can't just copy numpy syntax... experimental
val result2 = mat1 @@ mat2

result2.printMat

// matmul / @@ always allocate a fresh, correctly shaped, dense column-major output matrix for you.

// opperator precedence...
val result3 = Matrix.eye[Double](2) + mat1 @@ mat2

result3.printMat

// TODO
// val mat3 = mat2.transpose + mat1
// mat3.printMat
// (mat2.transpose - mat1).printMat


// TODO: Check performance of vectorised version on JVM
mat1.exp.printMat

// TODO: Check performance of vectorised version on JVM
mat1.log.printMat

(mat1.sum(Dimension.Rows).printMat)
(mat1.max(Dimension.Cols).printMat)
(mat1.min(Dimension.Rows).printMat)
(mat1.product(Dimension.Cols).printMat)

(mat1.mapRowsToScalar(_.sum).printMat)
(mat1.mapRows(r => r / r.sum).printMat)

(mat1.mapColsToScalar(_.sum).printMat)
(mat1.mapCols(r => r / r.sum).printMat)

mat1.horzcat(mat1).printMat
mat2.vertcat(mat2).printMat

mat1.hadamard(mat1).printMat

```

### `matmulInPlace!`

`matmul`/`@@` allocate their own output matrix, so they always hand BLAS something safe to write into. If you call
the lower-level `matmulInPlace!` directly with your own output matrix `c` — for example to accumulate into an
existing matrix via `beta`, or to avoid an allocation on a hot path — `c` must already be shaped exactly
`(m.rows, b.cols)` and be dense column-major. `matmulInPlace!` throws `MatrixDimensionMismatch` if the shape is
wrong, and `UnsupportedLayoutException` if `c` has any other layout (including a fully dense row-major matrix of
the right shape) — otherwise it would silently write (or, whenever `beta != 0`, also read) through the wrong
strides.

The operands `m` and `b` can have any layout. For `Double` and `Float`, BLAS cannot address some views, such as every
second row or a broadcast, so those are copied first; that allocates even in `matmulInPlace!`.

### Slices are views

Selecting with `::` or a `Range`, with any step and also backwards, gives a view: writing to it changes the original
matrix. Selecting with an index array always copies, as in NumPy, so use a `Range` for consecutive rows or columns. Use
`deepCopy` for an independent matrix.

`m(Array(0, 2), ::) += 1.0` still changes `m`. After `val s = m(Array(0, 2), ::)`, `s += 1.0` does not compile, as it
could only change the copy. If that is what you want, write `val s: Matrix[Double] = m(Array(0, 2), ::)`.

```scala mdoc:reset:to-string
import vecxt.all.*

val m = Matrix[Double](Array.tabulate(12)(_.toDouble), 4, 3)
val everySecond = m(0 until 4 by 2, ::)
everySecond.printMat
everySecond.raw eq m.raw // true: same backing array

val independent = everySecond.deepCopy
independent.raw eq m.raw // false
```

### Integer matrices

`Matrix[Int]` has `@@`, `matmul` and `matmulInPlace!` too, on every platform. BLAS has no integer product, so these run
on vecxt's own kernel (SIMD on the JVM, plain loops on JS and Native), and the operands may have any layout.

Overflow wraps silently, as it does for `Int` arithmetic everywhere else. If an entry of the result might not fit in an
`Int`, multiply as `Matrix[Double]`, which is exact up to 2^53.

`+`, `-` and `*`, with another `Matrix[Int]` of the same shape or with an `Int`, work element by element, and `+=`, `-=`
and `*=` do so in place. `*` is not the matrix product. They wrap on overflow too.

Division by a `Double` or `Float`, the comparisons `<`, `<=`, `>` and `>=` with an `Int`, masking with `*:*` and
`*:*=`, and `sum`, `max`, `min` and `product`, of everything or along a dimension, are on every platform too.

### Elementwise scalar ops (`*`, `/`, `+`, `-`) and physical layout

`Matrix[Double]`'s elementwise scalar operators preserve `m`'s own physical orientation rather than always
normalising to column-major: the result is row-major whenever `m`'s unit-stride axis is columns (a dense row-major
matrix, or a view/padded layout that is still effectively row-major), and column-major otherwise — including
whenever `m` has no unit-stride axis at all (doubly strided). This was chosen over always normalising to
column-major because it's both faster (no reshuffle needed for a row-major input, dense or not) and more
predictable than the layout previously depending on whether `m` happened to be exactly dense rather than on `m`'s
own orientation. Either way, the *logical* result — what you read back via `(row, col)` — is identical; only the
backing array's physical order can differ, which normally only matters if you go on to inspect `.raw` directly or
depend on hitting a same-layout fast path in a later op.

## Slicing

Index via a `Int`, `Array[Int]` or a `Range` to slice a matrix. The `::` operator is used to select all elements in a dimension.

```scala mdoc:to-string
import vecxt.all.*


val mat = Matrix.fromRows(
  Array[Double](1.0, 2.0, 3.0),
  Array[Double](4.0, 5.0, 6.0),
  Array[Double](7.0, 8.0, 9.0)
)
mat(::, ::).printMat
mat(Array(1), ::).printMat
mat(::, Array(1)).printMat
mat(Array(1), Array(1)).printMat
mat(0 to 1, 0 to 1).printMat
mat(Array(0, 2), 0 to 1).printMat

```

## Indexing

```scala mdoc:to-string
import vecxt.all.*


val mat4 = Matrix.fromRows(
  Array[Double](1.0, 2.0, 3.0),
  Array[Double](4.0, 5.0, 6.0),
  Array[Double](7.0, 8.0, 9.0)
)

mat4((1,1))

mat4(Array((1,1), (2,2))).printMat

```