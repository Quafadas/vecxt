package vecxt.annotations

/** Marks an inner-loop kernel, which runs once for each element. It does nothing on JS and Native: see the Java
  * annotation of the same name for what the bytecode audit checks on the JVM.
  *
  * These are no-op JS/Native counterparts of the JVM audit annotations, [[HotPath]], [[Thin]] and [[AllocFree]].
  *
  * The annotations are Java declarations under `vecxt/src-jvm/java/vecxt/annotations/` so that they reach
  * `RuntimeVisibleAnnotations` and the bytecode audit can read them — Scala 3 dropped `ClassfileAnnotation`, so a
  * Scala-declared annotation would live in TASTy only. That leaves JS and Native with no such class, which would make
  * any annotated source under `vecxt/src/` fail to compile on those platforms.
  *
  * Declaring no-op equivalents here rather than confining every annotated method to `src-jvm` is the maintainer's
  * choice, recorded in https://github.com/Quafadas/vecxt/issues/105: the alternative forces a kernel to move platforms
  * for the sake of the audit, which is the audit dictating the source layout rather than describing it.
  *
  * They carry no meaning on these platforms and no check reads them. Neither Scala.js nor Scala Native has HotSpot's
  * inlining budgets — the equivalent questions there are the linker's and LLVM's, and are Phase 3's (Tier 3) business.
  *
  * {{{
  * import vecxt.annotations.HotPath
  *
  * @HotPath
  * def sumOfSquares(x: Array[Double]): Double =
  *   var total = 0.0
  *   var i = 0
  *   while i < x.length do
  *     total += x(i) * x(i)
  *     i += 1
  *   end while
  *   total
  * end sumOfSquares
  *
  * sumOfSquares(Array(1.0, 2.0, 3.0)) // => 14.0
  * }}}
  */
final class HotPath extends scala.annotation.StaticAnnotation

/** Marks a small method that only forwards to the one doing the work, so that calling it should cost nothing. It does
  * nothing on JS and Native. On the JVM, the audit checks that the method fits HotSpot's `MaxInlineSize` and has no
  * loop.
  */
final class Thin extends scala.annotation.StaticAnnotation

/** Marks a kernel that should allocate nothing. It does nothing on JS and Native. On the JVM it is a promise about the
  * compiled code, which the bytecode audit cannot check.
  */
final class AllocFree extends scala.annotation.StaticAnnotation
