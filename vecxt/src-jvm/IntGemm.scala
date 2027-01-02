package vecxt

import vecxt.annotations.AllocFree
import vecxt.annotations.HotPath

import jdk.incubator.vector.IntVector

/** SIMD integer matrix product: `C += alpha * A * B`, with `C` dense column-major. BLAS has no integer `gemm`, so this
  * is the usual blocked algorithm written out.
  *
  * `A` and `B` are copied ("packed") a cache-sized block at a time into the exact order the kernel reads them, and the
  * kernel computes a `MR x NR` tile of `C` while holding it in registers. Packing goes through the strides, so any
  * layout of `A` and `B` works. Both are padded with zeros to whole tiles; a tile that overhangs the edge of `C` goes
  * through a small buffer.
  *
  * `C` must not share storage with `A` or `B`. The caller checks dimensions.
  */
private[vecxt] object IntGemm:

  /** The preferred `Int` vector species of this machine. */
  private final val spi = IntVector.SPECIES_PREFERRED

  /** The number of `Int` lanes in [[spi]]. */
  private final val spil = spi.length()

  // Three vectors by four columns is twelve accumulators. With three registers for A and one for B that is sixteen, all
  // that AVX2 has.
  private final val MR = 3 * spil
  private final val NR = 4

  // Block sizes: a KC x NR sliver of B stays in L1, an MC x KC block of A in L2. MC is a multiple of MR for 128, 256 and
  // 512 bit vectors.
  private final val KC = 256
  private final val MC = 192
  private final val NC = 1024

  /** Below this many multiplications, packing costs more than it saves. Measured: break-even is near 8 x 8 x 8. */
  private final val PACKING_THRESHOLD = 500L

  /** `C += alpha * A * B`. It adds to `C`, so the caller clears or scales `C` first.
    *
    * A small product, or one with a single column, goes to [[IntGemmLoops]]. Both give the same answer, because `Int`
    * arithmetic wraps modulo 2^32 in whichever order it is done. It allocates the two packing buffers, whose size is
    * bounded by the block sizes.
    *
    * @param rows
    *   the rows of `A` and of `C`, which is also the leading dimension of `C`
    * @param cols
    *   the columns of `B` and of `C`
    * @param inner
    *   the columns of `A`, equal to the rows of `B`
    */
  def apply(
      rows: Int,
      cols: Int,
      inner: Int,
      alpha: Int,
      a: Array[Int],
      aOffset: Int,
      aRowStride: Int,
      aColStride: Int,
      b: Array[Int],
      bOffset: Int,
      bRowStride: Int,
      bColStride: Int,
      c: Array[Int],
      cOffset: Int
  ): Unit =
    // Packing A is not repaid by a single column of B.
    if cols == 1 || rows.toLong * cols * inner < PACKING_THRESHOLD then
      IntGemmLoops(
        rows,
        cols,
        inner,
        alpha,
        a,
        aOffset,
        aRowStride,
        aColStride,
        b,
        bOffset,
        bRowStride,
        bColStride,
        c,
        cOffset
      )
    else
      val packedA = new Array[Int](roundUp(math.min(MC, rows), MR) * math.min(KC, inner))
      val packedB = new Array[Int](roundUp(math.min(NC, cols), NR) * math.min(KC, inner))
      val edge = new Array[Int](MR * NR)

      var jc = 0
      while jc < cols do
        val nc = math.min(NC, cols - jc)
        var pc = 0
        while pc < inner do
          val kc = math.min(KC, inner - pc)
          packB(kc, nc, alpha, b, bOffset + pc * bRowStride + jc * bColStride, bRowStride, bColStride, packedB)
          var ic = 0
          while ic < rows do
            val mc = math.min(MC, rows - ic)
            packA(mc, kc, a, aOffset + ic * aRowStride + pc * aColStride, aRowStride, aColStride, packedA)
            block(mc, nc, kc, packedA, packedB, c, cOffset + ic + jc * rows, rows, edge)
            ic += MC
          end while
          pc += KC
        end while
        jc += NC
      end while
    end if
  end apply

  /** The smallest multiple of `multiple` that is at least `n`, for `n >= 0`. */
  private def roundUp(n: Int, multiple: Int): Int = (n + multiple - 1) / multiple * multiple

  /** Panels of `MR` rows, each stored column by column. */
  @AllocFree
  @HotPath
  private[vecxt] def packA(
      mc: Int,
      kc: Int,
      a: Array[Int],
      offset: Int,
      rowStride: Int,
      colStride: Int,
      out: Array[Int]
  ): Unit =
    var o = 0
    var i = 0
    while i < mc do
      val height = math.min(MR, mc - i)
      var k = 0
      while k < kc do
        val p = offset + i * rowStride + k * colStride
        if rowStride == 1 && height == MR then
          IntVector.fromArray(spi, a, p).intoArray(out, o)
          IntVector.fromArray(spi, a, p + spil).intoArray(out, o + spil)
          IntVector.fromArray(spi, a, p + 2 * spil).intoArray(out, o + 2 * spil)
        else
          var r = 0
          while r < height do
            out(o + r) = a(p + r * rowStride)
            r += 1
          end while
          while r < MR do
            out(o + r) = 0
            r += 1
          end while
        end if
        o += MR
        k += 1
      end while
      i += MR
    end while
  end packA

  /** Panels of `NR` columns, each stored row by row and scaled by `alpha`. */
  @AllocFree
  @HotPath
  private[vecxt] def packB(
      kc: Int,
      nc: Int,
      alpha: Int,
      b: Array[Int],
      offset: Int,
      rowStride: Int,
      colStride: Int,
      out: Array[Int]
  ): Unit =
    var j = 0
    while j < nc do
      var r = 0
      while r < NR do
        var o = j * kc + r
        var k = 0
        if j + r < nc then
          var p = offset + (j + r) * colStride
          while k < kc do
            out(o) = alpha * b(p)
            o += NR
            p += rowStride
            k += 1
          end while
        else
          while k < kc do
            out(o) = 0
            o += NR
            k += 1
          end while
        end if
        r += 1
      end while
      j += NR
    end while
  end packB

  /** Adds the product of one packed block of `A` and one of `B` into `C`, tile by tile. */
  @HotPath
  private def block(
      mc: Int,
      nc: Int,
      kc: Int,
      packedA: Array[Int],
      packedB: Array[Int],
      c: Array[Int],
      cOffset: Int,
      ldc: Int,
      edge: Array[Int]
  ): Unit =
    var j = 0
    while j < nc do
      val width = math.min(NR, nc - j)
      var i = 0
      while i < mc do
        val height = math.min(MR, mc - i)
        val cij = cOffset + i + j * ldc
        if width == NR && height == MR then tile(kc, packedA, i * kc, packedB, j * kc, c, cij, ldc)
        else
          java.util.Arrays.fill(edge, 0)
          tile(kc, packedA, i * kc, packedB, j * kc, edge, 0, MR)
          var q = 0
          while q < width do
            var r = 0
            while r < height do
              c(cij + r + q * ldc) += edge(r + q * MR)
              r += 1
            end while
            q += 1
          end while
        end if
        i += MR
      end while
      j += NR
    end while
  end block

  /** `C += A * B` for one `MR x NR` tile. `sRC` accumulates vector `R` of column `C`.
    *
    * The twelve stores are written out on purpose. Behind a helper method that C2 declines to inline, the accumulators
    * have to exist as objects, and the whole kernel runs about five times slower.
    *
    * Not `@AllocFree`: C2 sometimes leaves one vector per call on the heap, depending on what it compiled before.
    */
  private def tile(
      kc: Int,
      a: Array[Int],
      aOffset: Int,
      b: Array[Int],
      bOffset: Int,
      c: Array[Int],
      cOffset: Int,
      ldc: Int
  ): Unit =
    var s00, s10, s20 = IntVector.zero(spi)
    var s01, s11, s21 = IntVector.zero(spi)
    var s02, s12, s22 = IntVector.zero(spi)
    var s03, s13, s23 = IntVector.zero(spi)
    var p = aOffset
    var q = bOffset
    val end = bOffset + kc * NR
    while q < end do
      val a0 = IntVector.fromArray(spi, a, p)
      val a1 = IntVector.fromArray(spi, a, p + spil)
      val a2 = IntVector.fromArray(spi, a, p + 2 * spil)
      val b0 = IntVector.broadcast(spi, b(q))
      s00 = s00.add(a0.mul(b0))
      s10 = s10.add(a1.mul(b0))
      s20 = s20.add(a2.mul(b0))
      val b1 = IntVector.broadcast(spi, b(q + 1))
      s01 = s01.add(a0.mul(b1))
      s11 = s11.add(a1.mul(b1))
      s21 = s21.add(a2.mul(b1))
      val b2 = IntVector.broadcast(spi, b(q + 2))
      s02 = s02.add(a0.mul(b2))
      s12 = s12.add(a1.mul(b2))
      s22 = s22.add(a2.mul(b2))
      val b3 = IntVector.broadcast(spi, b(q + 3))
      s03 = s03.add(a0.mul(b3))
      s13 = s13.add(a1.mul(b3))
      s23 = s23.add(a2.mul(b3))
      p += MR
      q += NR
    end while
    s00.add(IntVector.fromArray(spi, c, cOffset)).intoArray(c, cOffset)
    s10.add(IntVector.fromArray(spi, c, cOffset + spil)).intoArray(c, cOffset + spil)
    s20.add(IntVector.fromArray(spi, c, cOffset + 2 * spil)).intoArray(c, cOffset + 2 * spil)
    val c1 = cOffset + ldc
    s01.add(IntVector.fromArray(spi, c, c1)).intoArray(c, c1)
    s11.add(IntVector.fromArray(spi, c, c1 + spil)).intoArray(c, c1 + spil)
    s21.add(IntVector.fromArray(spi, c, c1 + 2 * spil)).intoArray(c, c1 + 2 * spil)
    val c2 = c1 + ldc
    s02.add(IntVector.fromArray(spi, c, c2)).intoArray(c, c2)
    s12.add(IntVector.fromArray(spi, c, c2 + spil)).intoArray(c, c2 + spil)
    s22.add(IntVector.fromArray(spi, c, c2 + 2 * spil)).intoArray(c, c2 + 2 * spil)
    val c3 = c2 + ldc
    s03.add(IntVector.fromArray(spi, c, c3)).intoArray(c, c3)
    s13.add(IntVector.fromArray(spi, c, c3 + spil)).intoArray(c, c3 + spil)
    s23.add(IntVector.fromArray(spi, c, c3 + 2 * spil)).intoArray(c, c3 + 2 * spil)
  end tile
end IntGemm
