package vecxt

import scala.annotation.targetName

import vecxt.dimensionExtender.DimensionExtender.*
import vecxt.matrix.*

import jdk.incubator.vector.IntVector
import jdk.incubator.vector.VectorMask

object JvmIntMatrix:
  export vecxt.IntMatrixPlatformGuards.*

  extension (m: Matrix[Int])

    @targetName("intMatrixMaskInPlace")
    def *:*=(bmat: Matrix[Boolean]): Unit =
      inPlaceMatCheck(m)
      sameDimMatCheck(m, bmat)
      if sameDenseElementWiseMemoryLayoutCheck(m, bmat) then
        val spi = IntVector.SPECIES_PREFERRED
        val spil = spi.length()
        val zero = IntVector.zero(spi)
        var i = 0
        while i < spi.loopBound(m.raw.length) do
          val mask = VectorMask.fromArray(spi, bmat.raw, i)
          zero.blend(IntVector.fromArray(spi, m.raw, i), mask).intoArray(m.raw, i)
          i += spil
        end while
        while i < m.raw.length do
          if !bmat.raw(i) then m.raw.update(i, 0)
          end if
          i += 1
        end while
      else
        m.layout.foreach2D { (i, j) =>
          val mIdx = m.layout.linearIndex(i, j)
          val bIdx = bmat.layout.linearIndex(i, j)
          if !bmat.raw(bIdx) then m.raw(mIdx) = 0
          end if
        }
      end if
    end *:*=

    /** Reads every element through `m.layout.linearIndex`, which is just `offset + row * rowStride + col * colStride` —
      * valid for any layout, dense or strided, row-major or column-major. So unlike the element-wise SIMD ops in this
      * file (which need a simple contiguous layout to hand `m.raw` to a vectorized loop), this needs no
      * `hasSimpleContiguousMemoryLayout` guard: there's no fast path to fall back from, just this one loop. `foreach2D`
      * picks whichever of row-major/column-major traversal order is cache-friendly for `m`'s own layout; which order it
      * picks doesn't matter for correctness here since `op` (max/min/sum/product) is always commutative and
      * associative.
      */
    private inline def reduceAlongDimension(
        dim: DimensionExtender,
        inline op: (Int, Int) => Int,
        inline initial: Int
    ): Matrix[Int] =
      val whichDim = dim.asInt
      val newShape = m.shape match
        case (r, c) if whichDim == 1 => (r, 1)
        case (r, c) if whichDim == 0 => (1, c)
        case _                       => throw InvalidDimensionException(whichDim)

      val newArr = new Array[Int](newShape._1 * newShape._2)

      java.util.Arrays.fill(newArr, initial)
      m.layout.foreach2D { (i, j) =>
        val idx = m.layout.linearIndex(i, j)
        if whichDim == 1 then newArr(i) = op(newArr(i), m.raw(idx))
        end if
        if whichDim == 0 then newArr(j) = op(newArr(j), m.raw(idx))
        end if
      }

      Matrix[Int](newArr, newShape)
    end reduceAlongDimension

    @targetName("intMatrixMax")
    def max(dim: DimensionExtender): Matrix[Int] =
      reduceAlongDimension(dim, math.max, Int.MinValue)
    end max

    @targetName("intMatrixMin")
    def min(dim: DimensionExtender): Matrix[Int] =
      reduceAlongDimension(dim, math.min, Int.MaxValue)
    end min

    @targetName("intMatrixSum")
    def sum(dim: DimensionExtender): Matrix[Int] =
      reduceAlongDimension(dim, _ + _, 0)
    end sum

    @targetName("intMatrixProduct")
    def product(dim: DimensionExtender): Matrix[Int] =
      reduceAlongDimension(dim, _ * _, 1)
    end product

  end extension
end JvmIntMatrix

object NativeIntMatrix:

end NativeIntMatrix
