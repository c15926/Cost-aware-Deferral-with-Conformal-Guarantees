# Publication Figures Guide

**Generated:** 2025-11-01  
**Format:** PNG (300 DPI) + PDF (vector)  
**Purpose:** Publication-ready individual figures

---

## Figure List

### Basic Experiment Results

**Figure 1: Risk-Coverage Curve**
- File: `fig1_risk_coverage_curve.png/.pdf`
- Description: Trade-off between coverage (fraction of predictions made) and risk (error rate)
- Shows: ID vs OOD performance with selective prediction
- Use: Demonstrates benefit of deferral policy

**Figure 2: Expected Cost Comparison**
- File: `fig2_expected_cost.png/.pdf`
- Description: Clinical cost comparison between ID and OOD test sets
- Shows: Expected cost using optimal tau threshold (0.8)
- Use: Quantifies clinical harm with cost matrix (FN=10, FP=1, Defer=2)

**Figure 3: Calibration (ECE)**
- File: `fig3_calibration_ece.png/.pdf`
- Description: Expected Calibration Error for model predictions
- Shows: ECE with reference lines (Excellent <0.05, Good <0.1)
- Use: Demonstrates temperature scaling effectiveness

**Figure 4: Clinical Safety Metrics**
- File: `fig4_clinical_safety.png/.pdf`
- Description: NPV, Sensitivity, Specificity at target sensitivity (95%)
- Shows: ID vs OOD performance on safety-critical metrics
- Use: Validates patient safety guarantees

**Figure 5: OOD Robustness**
- File: `fig5_ood_robustness.png/.pdf`
- Description: Impact of distribution shift (ID→OOD)
- Shows: Relative increase in cost and calibration degradation
- Use: Quantifies OOD robustness

---

### Advanced CP Methods Comparison

**Figure 6: CP Methods Coverage**
- File: `fig6_cp_coverage_comparison.png/.pdf`
- Description: Coverage comparison (Vanilla, Mondrian, Weighted CP)
- Shows: ID vs OOD coverage with 90% target line
- Use: Compare coverage guarantees across methods

**Figure 7: Mondrian Fairness**
- File: `fig7_mondrian_fairness.png/.pdf`
- Description: Gender-stratified coverage with Mondrian CP
- Shows: Female vs Male coverage (ID and OOD)
- Use: Demonstrates fairness benefits

**Figure 8: CP OOD Robustness**
- File: `fig8_cp_ood_robustness.png/.pdf`
- Description: Coverage drop from ID to OOD for each CP method
- Shows: Vanilla (2.7pp), Mondrian (2.2pp), Weighted (1.8pp)
- Use: Compare OOD robustness across methods

**Figure 9: Prediction Set Size**
- File: `fig9_prediction_set_size.png/.pdf`
- Description: Average prediction set size (efficiency metric)
- Shows: All methods maintain ~0.94-0.95 average size
- Use: Demonstrates efficiency (no bloated prediction sets)

---

## Usage Guidelines

### For LaTeX Papers

```latex
\begin{figure}[t]
  \centering
  \includegraphics[width=0.8\columnwidth]{fig1_risk_coverage_curve.pdf}
  \caption{Risk-Coverage trade-off showing the benefit of selective 
           prediction. By deferring 20\% of uncertain cases, risk 
           reduces by nearly 50\%.}
  \label{fig:risk_coverage}
\end{figure}
```

### For PowerPoint/Keynote

Use PNG files (300 DPI) for presentations:
- Drag and drop `fig*.png` files directly
- High resolution ensures clarity on projectors
- All text is large enough for readability

### For Journals

- **Submit PDF files** when possible (vector graphics, infinite zoom)
- **PNG at 300 DPI** is acceptable for most journals
- Figures are sized for single-column or double-column layouts
- Font sizes (14-18pt) are suitable for standard journals

---

## Figure Dimensions

All figures are optimized for publication:
- **Aspect ratios:** Carefully chosen for each plot type
- **Font sizes:** 14-18pt (readable in print)
- **Line widths:** 1.5-3.0pt (visible but not chunky)
- **Colors:** Publication-safe palette (colorblind-friendly)
- **DPI:** 300 (journal standard)

---

## Color Palette

- **ID Test:** Blue (#2E86AB)
- **OOD Test:** Purple/Magenta (#A23B72)
- **Success/Good:** Green (#06A77D)
- **Warning:** Orange (#F77F00)
- **Error:** Red (#D62828)

All colors tested for colorblind accessibility.

---

## Regeneration

To regenerate all figures:

```bash
conda activate hk39
python scripts/generate_individual_plots.py
```

This will:
1. Delete old PNG files (not PDFs or reports)
2. Load results from JSON files
3. Generate all 9 figures in PNG and PDF formats
4. Apply publication-quality formatting

---

## File Sizes

Typical file sizes:
- PNG: 50-250 KB each
- PDF: 10-50 KB each (vector, much smaller!)

Total: ~2-3 MB for all figures

---

**Last Updated:** 2025-11-01  
**Contact:** See main README for questions
