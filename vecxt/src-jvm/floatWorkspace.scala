package vecxt

/** The size of a LAPACK workspace, from the `Float` which a single precision workspace query gives.
  *
  * A `Float` cannot hold every integer above 2^24, so the answer may have been rounded down. The next one up is enough.
  */
private[vecxt] def workspaceSize(reported: Float): Int =
  Math.max(1, Math.ceil(Math.nextUp(reported).toDouble).toInt)
