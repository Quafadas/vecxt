package vecxt_re

import vecxt.jit.AllocSuite

/** D1 for the reinsurance kernels annotated `@AllocFree`. In this package because they are private to it. */
abstract class ReinsuranceAllocSuite(scope: String) extends AllocSuite(scope):

  private val years = Array.tabulate(N)(_ / 10)
  private val splits = Array(xd, yd, xd)
  private val retained = new Array[Double](N)

  test(s"$scope: SplitKernels.scale") {
    assertAllocFree("SplitKernels.scale")(SplitKernels.scale(xd, od, 0.9))
  }

  test(s"$scope: SplitKernels.limit") {
    assertAllocFree("SplitKernels.limit")(SplitKernels.limit(xd, od, 4.0, 0.9))
  }

  test(s"$scope: SplitKernels.retention") {
    assertAllocFree("SplitKernels.retention")(SplitKernels.retention(xd, od, 2.0, 0.9))
  }

  test(s"$scope: SplitKernels.retentionAndLimit") {
    assertAllocFree("SplitKernels.retentionAndLimit")(SplitKernels.retentionAndLimit(xd, od, 2.0, 3.0, 0.9))
  }

  test(s"$scope: SplitKernels.franchise") {
    assertAllocFree("SplitKernels.franchise")(SplitKernels.franchise(xd, od, 2.0, 0.9))
  }

  test(s"$scope: SplitKernels.franchiseAndLimit") {
    assertAllocFree("SplitKernels.franchiseAndLimit")(SplitKernels.franchiseAndLimit(xd, od, 2.0, 3.0, 0.9))
  }

  test(s"$scope: SplitKernels.reverseFranchise") {
    assertAllocFree("SplitKernels.reverseFranchise")(SplitKernels.reverseFranchise(xd, od, 5.0, 0.9))
  }

  test(s"$scope: SplitKernels.reverseFranchiseAndLimit") {
    assertAllocFree("SplitKernels.reverseFranchiseAndLimit")(
      SplitKernels.reverseFranchiseAndLimit(xd, od, 5.0, 3.0, 0.9)
    )
  }

  test(s"$scope: SplitKernels.aggLimit") {
    assertAllocFree("SplitKernels.aggLimit")(SplitKernels.aggLimit(years, xd, od, 40.0, 0.9))
  }

  test(s"$scope: SplitKernels.aggRetention") {
    assertAllocFree("SplitKernels.aggRetention")(SplitKernels.aggRetention(years, xd, od, 10.0, 0.9))
  }

  test(s"$scope: SplitKernels.aggRetentionAndLimit") {
    assertAllocFree("SplitKernels.aggRetentionAndLimit")(
      SplitKernels.aggRetentionAndLimit(years, xd, od, 10.0, 20.0, 0.9)
    )
  }

  test(s"$scope: SplitKernels.aggFranchise") {
    assertAllocFree("SplitKernels.aggFranchise")(SplitKernels.aggFranchise(years, xd, od, 10.0, 0.9))
  }

  test(s"$scope: SplitKernels.aggFranchiseAndLimit") {
    assertAllocFree("SplitKernels.aggFranchiseAndLimit")(
      SplitKernels.aggFranchiseAndLimit(years, xd, od, 10.0, 20.0, 0.9)
    )
  }

  test(s"$scope: SplitKernels.aggReverseFranchise") {
    assertAllocFree("SplitKernels.aggReverseFranchise")(SplitKernels.aggReverseFranchise(years, xd, od, 30.0, 0.9))
  }

  test(s"$scope: SplitKernels.aggReverseFranchiseAndLimit") {
    assertAllocFree("SplitKernels.aggReverseFranchiseAndLimit")(
      SplitKernels.aggReverseFranchiseAndLimit(years, xd, od, 30.0, 20.0, 0.9)
    )
  }

  test(s"$scope: SplitKernels.totals") {
    assertAllocFree("SplitKernels.totals")(SplitKernels.totals(splits, xd, od, retained))
  }

  test(s"$scope: SplitKernels.isSorted") {
    assertAllocFree("SplitKernels.isSorted") { booleanSink = SplitKernels.isSorted(years) }
  }

  test(s"$scope: rpt.reinsuranceBoth") {
    assertAllocFree("rpt.reinsuranceBoth") {
      System.arraycopy(xd, 0, od, 0, N)
      rpt.reinsuranceBoth(od, 4.0, 2.0, 0.9)
    }
  }

  test(s"$scope: rpt.reinsuranceRetentionOnly") {
    assertAllocFree("rpt.reinsuranceRetentionOnly") {
      System.arraycopy(xd, 0, od, 0, N)
      rpt.reinsuranceRetentionOnly(od, 2.0, 0.9)
    }
  }

  test(s"$scope: rpt.reinsuranceLimitOnly") {
    assertAllocFree("rpt.reinsuranceLimitOnly") {
      System.arraycopy(xd, 0, od, 0, N)
      rpt.reinsuranceLimitOnly(od, 4.0, 0.9)
    }
  }

  test(s"$scope: rpt.scaleInPlace") {
    assertAllocFree("rpt.scaleInPlace") {
      System.arraycopy(xd, 0, od, 0, N)
      rpt.scaleInPlace(od, 0.9)
    }
  }

  test(s"$scope: rpt.franchiseBoth") {
    assertAllocFree("rpt.franchiseBoth") {
      System.arraycopy(xd, 0, od, 0, N)
      rpt.franchiseBoth(od, 4.0, 2.0)
    }
  }

  test(s"$scope: rpt.franchiseRetentionOnly") {
    assertAllocFree("rpt.franchiseRetentionOnly") {
      System.arraycopy(xd, 0, od, 0, N)
      rpt.franchiseRetentionOnly(od, 2.0)
    }
  }

  test(s"$scope: rpt.franchiseLimitOnly") {
    assertAllocFree("rpt.franchiseLimitOnly") {
      System.arraycopy(xd, 0, od, 0, N)
      rpt.franchiseLimitOnly(od, 4.0)
    }
  }
end ReinsuranceAllocSuite
