# NDArray Cheatsheet

## vecxt NDArray vs NumPy vs MATLAB

This cheatsheet compares common N-dimensional array operations across vecxt (Scala 3), NumPy (Python), and MATLAB. Scala 3.7.3+ is assumed for vecxt.

```scala
//> using scala 3.7.3 // or greater
import vecxt.all.{*, given}

```

## Construction

| Operation | vecxt | NumPy | MATLAB |
|-----------|-------|-------|--------|
| 1D from data | `NDArray.fromArray(Array(1.0, 2.0, 3.0))` | `np.array([1., 2., 3.])` | `[1 2 3]` |
| N-D from flat data + shape | `NDArray(data, Array(2, 3, 4))` | `np.array(data).reshape(2, 3, 4)` | `reshape(data, [2 3 4])` |
| Array of zeros | `NDArray.zeros[Double](Array(2, 3, 4))` | `np.zeros((2, 3, 4))` | `zeros(2,3,4)` |
| Array of ones | `NDArray.ones[Double](Array(2, 3, 4))` | `np.ones((2, 3, 4))` | `ones(2,3,4)` |
| Fill with value | `NDArray.fill(Array(2, 3), 7.0)` | `np.full((2, 3), 7.0)` | `repmat(7, [2 3])` |
| With explicit strides | `NDArray(data, shape, strides, offset)` | `np.lib.stride_tricks.as_strided(...)` | N/A |

**Layout:** vecxt NDArray defaults to **column-major (Fortran-order)** — the first index varies fastest in memory. This matches the existing `Matrix[A]` convention and is BLAS-native.

## Properties

| Property | vecxt | NumPy | MATLAB |
|----------|-------|-------|--------|
| Number of dimensions | `arr.ndim` | `a.ndim` | `ndims(a)` |
| Shape | `arr.shape` | `a.shape` | `size(a)` |
| Total elements | `arr.numel` | `a.size` | `numel(a)` |
| Strides | `arr.strides` | `a.strides` | N/A |
| Memory offset | `arr.offset` | N/A | N/A |
| Layout string | `arr.layout` | N/A | N/A |
| Is column-major | `arr.isColMajor` | `a.flags['F_CONTIGUOUS']` | N/A |
| Is row-major | `arr.isRowMajor` | `a.flags['C_CONTIGUOUS']` | N/A |
| Is contiguous | `arr.isContiguous` | `a.flags['C_CONTIGUOUS'] or a.flags['F_CONTIGUOUS']` | N/A |
| Element type of backing store | `arr.elementClass` | `a.dtype` | `class(a)` |

`elementClass` reports the *runtime* element type, so it is the way to confirm your data is specialised: an `NDArray[Double]` should report `double`, and `java.lang.Object` means the values have been boxed into an `Object[]` somewhere upstream — which every downstream operation then inherits. It describes the representation, not whether your own generic code avoids boxing.

## Indexing

NDArray uses **0-based indexing**. Element at `(i₀, i₁, …, iₙ₋₁)` lives at `offset + Σ(iₖ × stridesₖ)`.

| Operation | vecxt | NumPy | MATLAB |
|-----------|-------|-------|--------|
| Read 1D element | `arr(i)` | `a[i]` | `a(i+1)` |
| Read 2D element | `arr(row, col)` | `a[row, col]` | `a(row+1, col+1)` |
| Read 3D element | `arr(i, j, k)` | `a[i, j, k]` | `a(i+1,j+1,k+1)` |
| Read 4D element | `arr(i, j, k, l)` | `a[i, j, k, l]` | `a(i+1,j+1,k+1,l+1)` |
| Read by coordinates, any number of axes | `arr.at(Array(i, j, k))` | `a[i, j, k]` | `a(i+1,j+1,k+1)` |
| Write 1D element | `arr.update(i, v)` | `a[i] = v` | `a(i+1) = v` |
| Write 2D element | `arr.update(i, j, v)` | `a[i, j] = v` | `a(i+1,j+1) = v` |
| Write by coordinates, any number of axes | `arr.setAt(Array(i, j, k), v)` | `a[i, j, k] = v` | `a(i+1,j+1,k+1) = v` |

## Slicing and Views

Slices, transposes and permutations return zero-copy views sharing the backing array — mutation is visible in the original. Gathering by an index array or a mask always copies, even if the indices are consecutive. Use `deepCopy` when you need an independent array.

| Operation | vecxt | NumPy | MATLAB |
|-----------|-------|-------|--------|
| Keep all elements (1D) | `arr(::)` | `a[:]` | `a(:)` |
| Range slice | `arr(1 until 4)` | `a[1:4]` | `a(2:4)` |
| Every second row | `arr(0 until n by 2, ::)` | `a[::2, :]` | `a(1:2:end, :)` |
| Reverse (1D) | `arr(n - 1 to 0 by -1)` | `a[::-1]` | `a(end:-1:1)` |
| Independent copy | `arr.deepCopy` | `a.copy()` | `b = a` |
| Slice along dimension `d` | `arr.slice(d, start, end)` | `np.take(a, range(start,end), axis=d)` | N/A |
| Multi-dim: keep all rows, slice cols | `arr(::, 1 until 3)` | `a[:, 1:3]` | `a(:, 2:3)` |
| Gather from 1D by index array | `arr(Array(0, 2))` or `arr.gather(Array(0, 2))` | `a[[0, 2]]` | `a([1 3])` |
| Gather rows by index array | `arr(Array(0, 2), ::)` | `a[[0, 2], :]` | `a([1 3], :)` |
| Transpose (2D) | `arr.T` | `a.T` | `a.'` |
| N-D permutation | `arr.transpose(Array(2,0,1))` | `np.transpose(a, (2,0,1))` | `permute(a, [3 1 2])` |

## Reshaping and Shape Manipulation

| Operation | vecxt | NumPy | MATLAB |
|-----------|-------|-------|--------|
| Reshape | `arr.reshape(Array(4, 3))` | `a.reshape(4, 3)` | `reshape(a, 4, 3)` |
| Flatten to 1D | `arr.flatten` | `a.flatten()` | `a(:)` |
| Remove size-1 dims | `arr.squeeze` | `a.squeeze()` | `squeeze(a)` |
| Remove specific dim | `arr.squeeze(0)` | `a.squeeze(axis=0)` | N/A |
| Insert size-1 dim | `arr.unsqueeze(0)` | `np.expand_dims(a, 0)` | N/A |
| Alias for unsqueeze | `arr.expandDims(0)` | `np.expand_dims(a, 0)` | N/A |
| To flat `Array[A]` | `arr.toArray` | `a.ravel()` | `a(:)` |
| 2D to `Matrix[A]` | `arr.toMatrix` | N/A | N/A |
| From `Matrix[A]` | `m.toNDArray` | N/A | N/A |

**Zero-copy vs copy:**
- `reshape` on a contiguous array returns a zero-copy view; on a non-contiguous array (e.g. transposed) it copies.
- `flatten` on a contiguous array is zero-copy; otherwise copies.
- `squeeze` / `unsqueeze` are always zero-copy.
- `toMatrix` / `toNDArray` are always zero-copy, for any strides. `toMatrix` needs a 2D array: use `unsqueeze(0)` or `unsqueeze(1)` first to make a 1D array a row or a column.

## Element-wise Operations (`NDArray[Double]`)

| Operation | vecxt | NumPy | MATLAB |
|-----------|-------|-------|--------|
| Addition | `a + b` | `a + b` | `a + b` |
| Subtraction | `a - b` | `a - b` | `a - b` |
| Multiplication | `a * b` | `a * b` | `a .* b` |
| Division | `a / b` | `a / b` | `a ./ b` |
| Scalar addition | `a + 2.0` | `a + 2.0` | `a + 2` |
| Scalar subtraction | `a - 2.0` | `a - 2.0` | `a - 2` |
| Scalar multiply | `a * 3.0` or `3.0 * a` | `a * 3` | `a * 3` |
| Scalar divide | `a / 3.0` | `a / 3` | `a / 3` |
| Scalar divide (left) | `6.0 / a` | `6 / a` | `6 ./ a` |

**Shape requirement:** Binary ops require **same shape**. Use `broadcastTo` or `broadcastPair` to align shapes first.

### Element types

`+`, `-`, `*`, `/`, `abs`, the comparisons and the reductions work on `NDArray[Double]`, `NDArray[Float]` and `NDArray[Int]`. Both operands must have the same element type.

| Operation | vecxt | NumPy | MATLAB |
|-----------|-------|-------|--------|
| Power (`Double`, `Float`) | `a ** 2.0` | `a ** 2` | `a .^ 2` |
| Integer division (`Int`) | `i / 2` | `np.trunc(i / 2)` | `idivide(i, int32(2))` |
| Remainder (`Int`) | `i % 3` | `np.fmod(i, 3)` | `rem(i, 3)` |
| Negation (`Int`) | `i.neg` | `-i` | `-i` |

For `Int`, `/` rounds towards zero, `%` has the sign of the left operand, dividing by zero throws, and overflow wraps. The functions in the next section, apart from negation and `abs`, need `Double` or `Float`.

## Unary Operations

| Operation | vecxt | NumPy | MATLAB |
|-----------|-------|-------|--------|
| Negation | `-a` or `a.neg` | `-a` | `-a` |
| Absolute value | `a.abs` | `np.abs(a)` | `abs(a)` |
| Exponential | `a.exp` | `np.exp(a)` | `exp(a)` |
| Natural log | `a.log` | `np.log(a)` | `log(a)` |
| Square root | `a.sqrt` | `np.sqrt(a)` | `sqrt(a)` |
| Hyperbolic tangent | `a.tanh` | `np.tanh(a)` | `tanh(a)` |
| Sigmoid | `a.sigmoid` | `1 / (1 + np.exp(-a))` | `1 ./ (1 + exp(-a))` |
| Trigonometric | `a.sin`, `a.cos`, `a.tan`, `a.asin`, `a.acos`, `a.atan` | `np.sin(a)`, ..., `np.arctan(a)` | `sin(a)`, ..., `atan(a)` |
| Hyperbolic | `a.sinh`, `a.cosh` | `np.sinh(a)`, `np.cosh(a)` | `sinh(a)`, `cosh(a)` |
| Other logs and powers | `a.log10`, `a.log1p`, `a.expm1`, `a.cbrt` | `np.log10(a)`, `np.log1p(a)`, `np.expm1(a)`, `np.cbrt(a)` | `log10(a)`, `log1p(a)`, `expm1(a)`, `nthroot(a,3)` |
| Clip | `a.clamp(lo, hi)` | `np.clip(a, lo, hi)` | `min(max(a, lo), hi)` |
| Element-wise max / min | `a.maximum(b)`, `a.minimum(b)` | `np.maximum(a, b)`, `np.minimum(a, b)` | `max(a, b)`, `min(a, b)` |

## In-place Operations

In-place ops mutate the array in-place. The array must be **contiguous**, or they throw `InvalidNDArray`; shapes must match.

| Operation | vecxt | NumPy | MATLAB |
|-----------|-------|-------|--------|
| In-place add | `a += b` | `a += b` | N/A |
| In-place subtract | `a -= b` | `a -= b` | N/A |
| In-place multiply | `a *= b` | `a *= b` | N/A |
| In-place divide | `a /= b` | `a /= b` | N/A |
| In-place scalar add | `a += 2.0` | `a += 2.0` | N/A |
| In-place scalar mul | `a *= 3.0` | `a *= 3.0` | N/A |
| In-place function | ``a.`exp!` `` | `np.exp(a, out=a)` | N/A |

## Comparison Operations

Comparison ops return `NDArray[Boolean]` of the same shape.

| Operation | vecxt | NumPy | MATLAB |
|-----------|-------|-------|--------|
| Greater than (scalar) | `a > 2.0` | `a > 2.0` | `a > 2` |
| Less than (scalar) | `a < 2.0` | `a < 2.0` | `a < 2` |
| Greater or equal | `a >= 2.0` | `a >= 2.0` | `a >= 2` |
| Less or equal | `a <= 2.0` | `a <= 2.0` | `a <= 2` |
| Equal | `a =:= 2.0` | `a == 2.0` | `a == 2` |
| Not equal | `a !:= 2.0` | `a != 2.0` | `a ~= 2` |
| Greater than (array) | `a > b` | `a > b` | `a > b` |
| Equal (array) | `a =:= b` | `a == b` | `a == b` |

## Logical Operations (`NDArray[Boolean]`)

| Operation | vecxt | NumPy | MATLAB |
|-----------|-------|-------|--------|
| And, or | `p && q`, `p \|\| q` | `p & q`, `p \| q` | `p & q`, `p \| q` |
| Not | `p.not`, in place ``p.`not!` `` | `~p` | `~p` |
| Any, all | `p.any`, `p.all` | `p.any()`, `p.all()` | `any(p(:))`, `all(p(:))` |
| Any, all along an axis | `p.any(axis)`, `p.all(axis)` | `p.any(axis)`, `p.all(axis)` | `any(p, axis+1)`, `all(p, axis+1)` |
| Count true values | `p.countTrue`, `p.countTrue(axis)` | `np.count_nonzero(p)`, `np.count_nonzero(p, axis)` | `nnz(p)`, `sum(p, axis+1)` |

## Selecting by a Condition

| Operation | vecxt | NumPy | MATLAB |
|-----------|-------|-------|--------|
| Choose between two arrays | `where(a > 2.0, a, b)` | `np.where(a > 2, a, b)` | N/A |
| Choose between an array and a number | `where(a > 2.0, a, 0.0)` or `where(a > 2.0, 0.0, a)` | `np.where(a > 2, a, 0)` | N/A |
| Choose between two numbers | `where(a > 2.0, 1.0, -1.0)` | `np.where(a > 2, 1, -1)` | N/A |
| Select where true | `a(a > 2.0)` | `a[a > 2]` | `a(a > 2)` |
| Set where true | `a(a > 2.0) = 0.0` | `a[a > 2] = 0` | `a(a > 2) = 0` |
| Change where true | `a(a > 2.0) += 1.0` | `a[a > 2] += 1` | `a(a > 2) = a(a > 2) + 1` |

`where` does not broadcast: the arrays must have the same shape as the condition. A number must have the element type of the array, so write `0.0` for an `NDArray[Double]`. `a(mask)` returns its elements in column-major order.

## Reductions

Without an argument these reduce the whole array, and with one they reduce that axis. `axis` means what it does in NumPy. The whole-array `argmax` and `argmin` count in column-major order, where NumPy counts in row-major order.

| Operation | vecxt | NumPy | MATLAB |
|-----------|-------|-------|--------|
| Sum, product | `a.sum(axis)`, `a.product(axis)` | `a.sum(axis)`, `a.prod(axis)` | `sum(a, axis+1)`, `prod(a, axis+1)` |
| Mean | `a.mean(axis)` | `a.mean(axis)` | `mean(a, axis+1)` |
| Variance, standard deviation (population) | `a.variance(axis)`, `a.std(axis)` | `a.var(axis)`, `a.std(axis)` | `var(a, 1, axis+1)`, `std(a, 1, axis+1)` |
| L2 norm | `a.norm(axis)` | `np.linalg.norm(a, axis=axis)` | `vecnorm(a, 2, axis+1)` |
| Max, min | `a.max(axis)`, `a.min(axis)` | `a.max(axis)`, `a.min(axis)` | `max(a, [], axis+1)`, `min(a, [], axis+1)` |
| Argmax, argmin | `a.argmax(axis)`, `a.argmin(axis)` | `a.argmax(axis)`, `a.argmin(axis)` | N/A |
| Matrix multiply (2D) | `a @@ b` | `a @ b` | `a * b` |
| Dot product (1D) | `arr1.dot(arr2)` | `a @ b` | `dot(a, b)` |

## Broadcasting

Broadcasting in vecxt is **explicit** (unlike NumPy's implicit broadcasting). Use `broadcastTo` or `broadcastPair` before binary ops.

| Operation | vecxt | NumPy | MATLAB |
|-----------|-------|-------|--------|
| Broadcast to target shape | `a.broadcastTo(Array(4, 3))` | N/A (implicit) | N/A (implicit) |
| Broadcast pair to common shape | `broadcastPair(a, b)` | N/A (implicit) | N/A (implicit) |
| Compute broadcast shape | `broadcastShape(s1, s2)` | `np.broadcast_shapes(s1, s2)` | N/A |

Broadcasting follows NumPy semantics:
1. Shapes are right-aligned
2. Dimensions are compatible if equal or one of them is 1
3. A dimension of 1 expands via stride-0 (zero-copy view)

## Notes

- **vecxt**: Column-major (Fortran-order) layout by default. N-dimensional generalisation of `Matrix[A]`.
- **NumPy**: Row-major (C-order) by default. N-dimensional.
- **MATLAB**: Column-major by default. N-dimensional.
- **Indexing**: vecxt and NumPy use 0-based indexing; MATLAB uses 1-based.
- **Broadcasting**: vecxt is explicit; NumPy and MATLAB are implicit.
- **Views**: slice, reshape (contiguous), T, transpose, squeeze, unsqueeze, flatten (contiguous) all return zero-copy views sharing the backing `Array[A]`.
- **Mutation**: Views share backing data — mutation through a view is visible in the original.
