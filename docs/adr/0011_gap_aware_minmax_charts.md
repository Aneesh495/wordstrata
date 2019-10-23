# ADR-0011: Spike-Preserving Min-Max Decimation with Explicit Gap Breaks in SVG Atlas

- **Status**: Accepted
- **Context**: Standard downsampling or linear chart interpolation either erases single-year historical spikes (such as `pandemic` in 1918) or bridges linearly across censored/unavailable gaps, misleading readers into assuming continuous observation.
- **Decision**: Implement `decimateGapAware` and `minMaxBucketDecimate` (`web/src/decimate.ts`) emitting separate contiguous SVG `<path>` segments per observed run, rendering censored ranges as shaded amber bands and unavailable ranges as hatched gaps.
- **Consequences**: Historical shocks remain visible at any zoom span, and every visual figure corresponds strictly to non-interpolated raw records.
