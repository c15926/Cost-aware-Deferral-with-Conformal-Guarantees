# LaTeX Usage Guide for Paper

**Files Generated:**
- `paper_experiments_section.tex` - Complete experiments section with all figures
- `paper_references.bib` - Bibliography entries for citations

---

## How to Use in Your Paper

### 1. Include the Experiments Section

In your main LaTeX document:

```latex
\documentclass{article}  % or your journal's class

% ... preamble ...

\begin{document}

% ... introduction, related work, methods ...

% Include the experiments section
\input{experiments/ehr_sepsis2019/paper_experiments_section}

% ... conclusion ...

\bibliographystyle{plain}  % or your journal's style
\bibliography{paper_references}  % or merge into your main .bib file

\end{document}
```

### 2. Copy Figure Files

Make sure all figure files are accessible:

```bash
# Option A: Keep figures in experiments folder (recommended)
# LaTeX will find them if you compile from project root

# Option B: Copy to standard figures folder
mkdir -p figures
cp experiments/ehr_sepsis2019/fig*.pdf figures/
```

If using Option B, update the figure paths in the .tex file:
```latex
% Change from:
\includegraphics[width=0.9\columnwidth]{fig1_risk_coverage_curve.pdf}

% To:
\includegraphics[width=0.9\columnwidth]{figures/fig1_risk_coverage_curve.pdf}
```

### 3. Add Bibliography

**Option A: Merge with existing .bib file**
```bash
cat paper_references.bib >> your_paper.bib
```

**Option B: Use separate .bib file**
```latex
\bibliography{your_paper,paper_references}
```

---

## Customization Tips

### Adjust Figure Widths

For single-column journals:
```latex
\includegraphics[width=0.9\columnwidth]{...}  % Current (90% width)
```

For double-column journals:
```latex
% For full-width figures
\begin{figure*}[t]
  \centering
  \includegraphics[width=0.9\textwidth]{...}
  ...
\end{figure*}

% For single-column figures
\begin{figure}[t]
  \centering
  \includegraphics[width=\columnwidth]{...}
  ...
\end{figure}
```

### Caption Length

Current captions are detailed for clarity. If your journal prefers shorter captions:

**Current (detailed):**
```latex
\caption{\textbf{Risk-Coverage curves for ID and OOD test sets.} 
The curve shows the trade-off between coverage (fraction of 
predictions made by the model) and risk (error rate). By 
selectively deferring uncertain cases, risk can be reduced 
substantially...}
```

**Shorter version:**
```latex
\caption{\textbf{Risk-Coverage curves for ID and OOD test sets.} 
By selectively deferring uncertain cases, risk reduces by nearly 
50\% at 80\% coverage.}
```

And move detailed explanation to the main text.

### Figure Placement

Control figure positioning:
```latex
[t]  % top of page
[h]  % here (approximately)
[b]  % bottom of page
[p]  % on a separate page
[!]  % override internal parameters
[H]  % exactly here (requires \usepackage{float})
```

Current: `[t]` (top of page, standard for journals)

---

## Required LaTeX Packages

Make sure you have these in your preamble:

```latex
\usepackage{graphicx}   % For \includegraphics
\usepackage{amsmath}    % For math (if not already included)
\usepackage{booktabs}   % For tables (optional, for better tables)
\usepackage{hyperref}   % For cross-references (optional)
```

For citation style, use what your journal requires:
```latex
\usepackage{natbib}     % For author-year citations
% or
\usepackage{cite}       % For numbered citations
```

---

## Section Structure

The generated file includes:

```
\section{Experiments}
├── \subsection{Experimental Setup}
│   ├── Dataset and Preprocessing
│   ├── Model Architecture and Training
│   ├── Conformal Prediction Methods
│   └── Deferral Policy and Cost Matrix
│
├── \subsection{Results: Basic Triage-CP Framework}
│   ├── Risk-Coverage Trade-off (Figure 1)
│   ├── Clinical Cost Analysis (Figure 2)
│   ├── Calibration Quality (Figure 3)
│   ├── Clinical Safety Metrics (Figure 4)
│   └── OOD Robustness Analysis (Figure 5)
│
├── \subsection{Results: Advanced CP Methods Comparison}
│   ├── Coverage Guarantees Across Methods (Figure 6)
│   ├── Fairness via Mondrian CP (Figure 7)
│   ├── OOD Robustness Comparison (Figure 8)
│   └── Prediction Efficiency (Figure 9)
│
└── \subsection{Discussion}
    ├── Key findings summary
    └── Limitations
```

---

## Compiling Your Paper

```bash
# Standard compilation
pdflatex your_paper.tex
bibtex your_paper
pdflatex your_paper.tex
pdflatex your_paper.tex

# Or use latexmk for automatic compilation
latexmk -pdf your_paper.tex
```

---

## Troubleshooting

**Problem: Figures not found**
```
! LaTeX Error: File `fig1_risk_coverage_curve.pdf' not found.
```
Solution: Check figure paths and make sure PDF files exist

**Problem: Citation undefined**
```
LaTeX Warning: Citation `reyna2020sepsis' undefined
```
Solution: Run bibtex and compile again

**Problem: Figures appear in wrong location**
Solution: Try different placement specifiers or use `\usepackage{placeins}` and `\FloatBarrier`

---

## Journal-Specific Adjustments

### IEEE Transactions
- Use `\documentclass{IEEEtran}`
- Two-column format: use `figure*` for full-width figures
- Citation style: `\usepackage{cite}`

### Springer (e.g., Nature Communications)
- Use journal's template
- Often prefers shorter captions with details in main text
- May require specific figure formats

### ACM Conferences
- Use `\documentclass{acmart}`
- Follow ACM's figure guidelines
- Use `\Description{}` for accessibility

### Medical Journals (JAMA, NEJM, Lancet)
- Often require figures submitted separately
- May have strict figure dimension requirements
- Captions may need to be in a separate file

---

**Last Updated:** 2025-11-01  
**Generated By:** Claude Code Assistant
