# Cheatsheet

## vecxt vs NumPy vs MATLAB

This cheatsheet compares common linear algebra operations across vecxt (Scala 3), NumPy (Python), and MATLAB. Scala 3.7.3+ is assumed for vecxt.

```scala
//> using scala 3.7.3 // or greater
import vecxt.all.{*, given}


```

## Array/Vector Creation and Basic Operations

| Operation | vecxt | NumPy | MATLAB |
|-----------|-------|-------|--------|
| Create a 1D array | `Array(1.0, 2.0, 3.0)` | `np.array([1., 2., 3.])` | `[1 2 3]` |
| Create a 2D array/matrix | `Matrix.fromRows(Array(1.0, 2.0, 3.0), Array(4.0, 5.0, 6.0))` | `np.array([[1., 2., 3.], [4., 5., 6.]])` | `[1 2 3; 4 5 6]` |
| Array of zeros | `Matrix.zeros[Double]((3, 4))` | `np.zeros((3, 4))` | `zeros(3,4)` |
| Array of ones | `Matrix.ones[Double]((3, 4))` | `np.ones((3, 4))` | `ones(3,4)` |
| Random matrix | `Matrix.rand(12, 1)` | `np.random.rand(12, 1)` | `rand(12,1)` |
| Identity matrix | `Matrix.eye[Double](3)` | `np.eye(3)` | `eye(3)` |
| Get array dimensions | `m.rows, m.cols` or `m.shape` | `a.shape` | `size(a)` |
| Number of elements | `m.numel` | `a.size` | `numel(a)` |
| Element type of backing store | `m.elementClass` | `a.dtype` | `class(a)` |

`Matrix(array, rows, cols)` takes its elements in column-major order: `Matrix(Array(1.0, 4.0, 2.0, 5.0, 3.0, 6.0), 2, 3)` is the 2D example above.

`elementClass` reports the *runtime* element type, so it is the way to confirm your data is specialised: a `Matrix[Double]` should report `double`, and `java.lang.Object` means the values have been boxed into an `Object[]` somewhere upstream — which every downstream operation then inherits. It describes the representation, not whether your own generic code avoids boxing.

## Indexing and Slicing

| Operation | vecxt | NumPy | MATLAB |
|-----------|-------|-------|--------|
| Access single element | `m(i, j)` | `a[i, j]` | `a(i,j)` |
| Access last element (vector) | `vec.last` | `a[-1]` | `a(end)` |
| Access entire row | `m.row(i)` | `a[i]` or `a[i, :]` | `a(i,:)` |
| Access entire column | `m.col(j)` | `a[:, j]` | `a(:,j)` |
| First 5 rows | `m(0 until 5, ::)` | `a[:5]` or `a[0:5, :]` | `a(1:5,:)` |
| Last 5 rows | `m((m.rows-5) until m.rows, ::)` | `a[-5:]` | `a(end-4:end,:)` |
| Submatrix | `m(0 until 3, 4 until 9)` | `a[0:3, 4:9]` | `a(1:3,5:9)` |
| Reverse rows | `m(m.rows - 1 to 0 by -1, ::)` | `a[::-1,:]` | `a(end:-1:1,:)` or `flipud(a)` |
| Transpose | `m.transpose` or `m.T` | `a.transpose()` or `a.T` | `a.'` |

## Element-wise Operations

| Operation | vecxt | NumPy | MATLAB |
|-----------|-------|-------|--------|
| Element-wise addition | `m + n` or `m +:+ n`, in place `m += n` | `a + b` | `a + b` |
| Element-wise subtraction | `m - n` or `m -:- n`, in place `m -= n` | `a - b` | `a - b` |
| Element-wise multiply | `m * n` or `m.hadamard(n)`, in place `m *= n` | `a * b` | `a .* b` |
| Element-wise divide | `m / n` or `m /:/ n`, in place `m /= n` | `a / b` | `a ./ b` |
| Scalar addition | `m + scalar` | `a + scalar` | `a + scalar` |
| Scalar multiplication | `m * scalar` or `scalar * m` | `a * scalar` | `a * scalar` |
| Scalar division | `m / scalar` | `a / scalar` | `a / scalar` |
| Element-wise power | `vec ** 3.0` or `m ** 3.0` | `a**3` | `a.^3` |
| Negate | `-vec` or `-m` | `-a` | `-a` |
| Absolute value | `vec.abs` or `m.abs` | `np.abs(a)` | `abs(a)` |
| Clip/clamp values | `vec.clamp(min, max)` or `m.clamp(min, max)` | `np.clip(a, min, max)` | `max(min, min(a, max))` |


### `Matrix[Int]`

`+`, `-`, `*`, `+=`, `-=`, `*=`, unary `-` and the matrix product `@@` work on a `Matrix[Int]` too. `*` is element-wise, and overflow wraps. `m / 2.0` gives a `Matrix[Double]` and `m / 2.0f` a `Matrix[Float]`; there is no integer division of matrices. The comparisons with a number, and `sum`, `product`, `max` and `min`, whole or along a dimension, work as for `Double`.

## Matrix Operations

| Operation | vecxt | NumPy | MATLAB |
|-----------|-------|-------|--------|
| Matrix multiplication | `m @@ n` or `m.matmul(n)` | `a @ b` | `a * b` |
| Matrix-vector multiply | `m * v` | `a @ v` | `a * v` |
| Dot product | `vec.dot(vec2)` | `np.dot(a, b)` or `a @ b` | `dot(a,b)` |
| Outer product | `vec.outer(vec2)` | `np.outer(a, b)` | `a * b.'` or `a(:) * b(:).'` |
| Determinant | `m.det` | `np.linalg.det(a)` | `det(a)` |
| Trace | `m.trace` | `np.trace(a)` | `trace(a)` |
| Matrix inverse | `m.inv` | `np.linalg.inv(a)` | `inv(a)` |
| SVD | `val (u, s, v_t) = svd(m)` | `U, S, Vh = np.linalg.svd(a)` | `[U,S,V]=svd(a)` |
| Pseudo-inverse | `pinv(m)` | `np.linalg.pinv(a)` | `pinv(a)` |
| Matrix rank | `rank(m)` | `np.linalg.matrix_rank(a)` | `rank(a)` |
| Solve linear system | `solve(a,b)` | `np.linalg.solve(a, b)` | `a\b` |
| Eigenvalues/vectors | `eig(m)` | `D, V = np.linalg.eig(a)` | `[V,D]=eig(a)` |
| Cholesky decomposition | `cholesky(m)` | `np.linalg.cholesky(a)` | `chol(a)` |
| LU decomposition (`p` holds row swaps, not a matrix) | `val (l, u, p) = lu(m)` | `P, L, U = scipy.linalg.lu(a)` | `[L,U,P]=lu(a)` |
| QR decomposition | `val (q, r) = qr(m)` | `Q, R = np.linalg.qr(a, mode='complete')` | `[Q,R]=qr(a)` |

These take a `Matrix[Double]` or a `Matrix[Float]`, which uses the single precision LAPACK routines. `svd`, `pinv`, `rank`, `solve`, `eig`, `cholesky`, `lu` and `qr` are only on the JVM so far: on JS and Native they are compile errors.


## Reductions and Aggregations

| Operation | vecxt | NumPy | MATLAB |
|-----------|-------|-------|--------|
| Sum all elements | `m.sum` or `vec.sumSIMD` | `a.sum()` | `sum(a(:))` |
| Sum of each row | `m.sum(Dimension.Rows)` or `m.sum(1)` | `a.sum(axis=1, keepdims=True)` | `sum(a,2)` |
| Sum of each column | `m.sum(Dimension.Cols)` or `m.sum(0)` | `a.sum(axis=0, keepdims=True)` | `sum(a,1)` |
| Mean | `m.mean` | `a.mean()` | `mean(a(:))` |
| Max | `m.max` or `vec.max` | `a.max()` | `max(a(:))` |
| Max of each row | `m.max(Dimension.Rows)` | `a.max(axis=1, keepdims=True)` | `max(a,[],2)` |
| Max of each column | `m.max(Dimension.Cols)` | `a.max(axis=0, keepdims=True)` | `max(a,[],1)` |
| Element-wise max | `m.maximum(b)` | `np.maximum(a, b)` | `max(a,b)` |
| Element-wise min | `m.minimum(b)` | `np.minimum(a, b)` | `min(a,b)` |
| Min | `m.min` or `vec.min` | `a.min()` | `min(a(:))` |
| Min of each row | `m.min(Dimension.Rows)` | `a.min(axis=1, keepdims=True)` | `min(a,[],2)` |
| Variance, standard deviation (population) | `m.variance`, `m.std` or `vec.variance`, `vec.std` | `a.var()`, `a.std()` | `var(a(:),1)`, `std(a(:),1)` |
| Argmax | `vec.argmax` or `m.argmax` | `a.argmax()` | `[~,idx]=max(a(:))` |
| Argmin | `vec.argmin` or `m.argmin` | `a.argmin()` | `[~,idx]=min(a(:))` |
| Cumulative sum | `vec.cumsum` | `np.cumsum(a)` | `cumsum(a)` |
| Covariance (sample) | `vec.covariance(vec2)` | `np.cov(a, b)[0, 1]` | `cov(a,b)` (off-diagonal) |
| Pearson correlation | `vec.pearsonCorrelationCoefficient(vec2)` | `np.corrcoef(a, b)[0, 1]` | `corr(a,b)` |
| Spearman correlation | `vec.spearmansRankCorrelation(vec2)` | `scipy.stats.spearmanr(a, b)` | `corr(a,b,'Type','Spearman')` |
| Ranks (ties averaged) | `vec.elementRanks` | `scipy.stats.rankdata(a)` | `tiedrank(a)` |
| Argsort | `vec.argsort` | `a.argsort()` | `[~,idx]=sort(a(:))` |

`mean`, `product`, `variance`, `std`, `norm`, `argmax` and `argmin` take a dimension too.

A number is NumPy's `axis`, the one the reduction removes, for both `Matrix` and `NDArray`: `m.sum(0)` gives one result per column. `Dimension.Rows` and `Dimension.Cols` say what there is a result *for*, so `Dimension.Rows` is the same as `1`. A `Matrix` stays 2D, as with `keepdims=True`.

**Changed:** before this, the numbers on `Matrix` were the other way round. `Dimension.Rows` and `Dimension.Cols` give what they always did.

`m.argmax` counts in column-major order, where NumPy counts in row-major order.

## Norms and Distances

| Operation | vecxt | NumPy | MATLAB |
|-----------|-------|-------|--------|
| L2 norm (vector) | `vec.norm` | `np.linalg.norm(v)` | `norm(v)` |
| Frobenius norm | `mat.norm` | `np.linalg.norm(a)` | `norm(a,'fro')` |
| Cosine similarity | `cosineSimilarity(v1, v2)` | `np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b))` | `dot(a,b)/(norm(a)*norm(b))` |

## Mathematical Functions (Element-wise)

| Operation | vecxt | NumPy | MATLAB |
|-----------|-------|-------|--------|
| Exponential | `vec.exp` or `m.exp` | `np.exp(a)` | `exp(a)` |
| Natural logarithm | `vec.log` or `m.log` | `np.log(a)` | `log(a)` |
| Log base 10 | `vec.log10` or `m.log10` | `np.log10(a)` | `log10(a)` |
| Square root | `vec.sqrt` or `m.sqrt` | `np.sqrt(a)` | `sqrt(a)` |
| Sine | `vec.sin` or `m.sin` | `np.sin(a)` | `sin(a)` |
| Cosine | `vec.cos` or `m.cos` | `np.cos(a)` | `cos(a)` |
| Tangent | `vec.tan` or `m.tan` | `np.tan(a)` | `tan(a)` |
| Arcsine | `vec.asin` or `m.asin` | `np.arcsin(a)` | `asin(a)` |
| Arccosine | `vec.acos` or `m.acos` | `np.arccos(a)` | `acos(a)` |
| Arctangent | `vec.atan` or `m.atan` | `np.arctan(a)` | `atan(a)` |
| Hyperbolic sine | `vec.sinh` or `m.sinh` | `np.sinh(a)` | `sinh(a)` |
| Hyperbolic cosine | `vec.cosh` or `m.cosh` | `np.cosh(a)` | `cosh(a)` |
| Hyperbolic tangent | `vec.tanh` or `m.tanh` | `np.tanh(a)` | `tanh(a)` |
| `exp(x) - 1`, `log(1 + x)` | `vec.expm1`, `vec.log1p` | `np.expm1(a)`, `np.log1p(a)` | `expm1(a)`, `log1p(a)` |
| Cube root | `vec.cbrt` or `m.cbrt` | `np.cbrt(a)` | `nthroot(a,3)` |
| Sigmoid | `vec.sigmoid` or `m.sigmoid` | `scipy.special.expit(a)` | `1 ./ (1 + exp(-a))` |



In vecxt, each of these functions has an "in-place" counterpart that returns unit, e.g. ``vec.`sin!` `` (the backticks are needed), which modifies the original vector in place. This may be helpful for performance reasons to avoid memory allocation.

Such operations can also be called via `tan(vec)`, `exp(matrix)`, etc.

## Broadcasting

Is not supported in an "implicit" fashion. Look at the methods;

`mapRows`, `mapCols`, `mapRowsToScalar`, `mapColsToScalar`, etc. for explict alternatives to broadcasting. Jury still out on this but I never liked implicit broadcasting so it isn't implemented.

## Logical Operations

| Operation | vecxt | NumPy | MATLAB |
|-----------|-------|-------|--------|
| Element-wise AND | `a && b` | `np.logical_and(a,b)` | `a & b` |
| Element-wise OR | `a \|\| b` | `np.logical_or(a,b)` | `a \| b` |
| Element-wise NOT | `not(a)` | `np.logical_not(a)` | `~a` |
| Element-wise comparison > | `a > b` | `a > b` | `a > b` |
| Element-wise comparison < | `a < b` | `a < b` | `a < b` |
| Element-wise comparison >= | `a >= b` | `a >= b` | `a >= b` |
| Element-wise comparison <= | `a <= b` | `a <= b` | `a <= b` |
| Element-wise equality | `a =:= b` | `a == b` | `a == b` |
| Element-wise inequality | `a !:= b` | `a != b` | `a ~= b` |
| Find indices where true | `idx.indices.filter(idx(_))` | `np.nonzero(a > 0.5)` | `find(a > 0.5)` |
| Boolean indexing | `a.mask(a > 2.0)` | `a[a > 0.5]` | `a(a > 0.5)` |
| Update where true (`NDArray`) | `a(a > 0.5) += 1.0` | `a[a > 0.5] += 1` | `a(a > 0.5) = a(a > 0.5) + 1` |
| Update chosen rows (`Matrix`, `NDArray`) | `m(Array(0, 2), ::) += 1.0` | `a[[0, 2], :] += 1` | `a([1 3], :) = a([1 3], :) + 1` |
| Any, all | `mask.any`, `mask.allTrue` | `np.any(mask)`, `np.all(mask)` | `any(mask(:))`, `all(mask(:))` |
| Choose by a condition (`NDArray`) | `where(a > 2.0, a, 0.0)` | `np.where(a > 2, a, 0)` | N/A |
| Count true values | `(a > 2.0).trues` | `np.sum(a > 0.5)` | `sum(a > 0.5)` |

## Array / Matrix Manipulation

| Operation | vecxt | NumPy | MATLAB |
|-----------|-------|-------|--------|
| Extract diagonal | `m.diag` | `np.diag(a)` | `diag(a)` |
| Create diagonal matrix | `Matrix.createDiagonal(a)` | `np.diag(v)` | `diag(v,0)` |
| Tile Matrix | `Matrix.tile(m, m, n)` | `np.tile(a, (m, n))` | `repmat(a, m, n)` |
| Unique values | `vec.unique` | `np.unique(a)` | `unique(a)` |
| Sort | `vec.sorted` | `np.sort(a)` | `sort(a)` |
| Horizontal concatenation | `m.horzcat(n)` | `np.hstack([a, b])` or `np.concatenate([a,b], axis=1)` | `horzcat(a,b)` or `[a b]` |
| Vertical concatenation | `m.vertcat(n)` | `np.vstack([a, b])` or `np.concatenate([a,b], axis=0)` | `vertcat(a,b)` or `[a; b]` |
| Select by index (vector) | `vec.gather(Array(2, 0))` | `a[[2, 0]]` | `a([3 1])` |
| View as an `NDArray`, and back | `m.toNDArray`, `arr.toMatrix` | N/A | N/A |
| Repeat array | `Array.tabulate(vec.length * n)(i => vec(i % vec.length))` | `np.tile(a, n)` | `repmat(a, 1, n)` |


## Special Operations

| Operation | vecxt | NumPy | MATLAB |
|-----------|-------|-------|--------|
| Copy array | `vec.clone()` or `m.deepCopy` | `a.copy()` | `b = a` (MATLAB copies by value) |
| Copy assignment (view vs copy) | `val b = a` (reference) | `b = a` (reference) | `b = a` (copy) |
| Linspace | `linspace(1,3,4)` | `np.linspace(1, 3, 4)` | `linspace(1,3,4)` |
| Increments (diff) | `vec.increments` (keeps the first element) | `np.diff(a, prepend=0)` | `diff([0 a])` |
| Multiply, then add | `vec.fma(2.0, 1.0)` | `a * 2 + 1` | `a * 2 + 1` |
| Log-sum-exp | `vec.logSumExp` | `scipy.special.logsumexp(a)` | N/A |
| Product except self| `vec.productExceptSelf` | `np.prod(a) / a` | `prod(a) ./ a` |

## Notes

- **vecxt**: Cross-platform (JVM, JS, Native) Scala 3 library optimizing for SIMD on JVM
- **NumPy**: Python's numerical computing library
- **MATLAB**: Commercial numerical computing environment
- **Indexing**: vecxt and NumPy use 0-based indexing; MATLAB uses 1-based indexing
- **Copy semantics**: vecxt and NumPy use reference semantics by default (need explicit copy); MATLAB copies by value
- **Column vs Row major**: vecxt uses column-major by default, NumPy uses row-major by default
- **In-place operations**: vecxt supports in-place operations with `!` suffix (e.g., ``vec.`abs!` ``, ``vec.`exp!` ``)
