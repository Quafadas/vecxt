package vecxt

// Used only inside `compileErrors`, so the compiler calls it unused. Without it this suite would check nothing.
import all.*

/** `vecxt.all` exports whole objects, so a public constant in one of them becomes a bare name for every user. */
class AllExportsSuite extends munit.FunSuite:

  test("vecxt.all does not export the SIMD constants of the Double kernels"):
    assertNoDiff(missing(compileErrors("val x = spi")), "spi")
    assertNoDiff(missing(compileErrors("val x = spd")), "spd")
    assertNoDiff(missing(compileErrors("val x = spb")), "spb")
    assertNoDiff(missing(compileErrors("val x = spil")), "spil")
    assertNoDiff(missing(compileErrors("val x = spdl")), "spdl")
    assertNoDiff(missing(compileErrors("val x = spbl")), "spbl")
    assertNoDiff(missing(compileErrors("val x = iota")), "iota")
    assertNoDiff(missing(compileErrors("val x = sp_int_doubleLanes")), "sp_int_doubleLanes")

  /** The name the compiler could not find, or the whole message if it failed, or did not fail, in some other way. */
  private def missing(errors: String): String =
    "Not found: (\\w+)".r.findFirstMatchIn(errors).fold(s"no 'Not found' error in: [$errors]")(_.group(1))

end AllExportsSuite
