# Experiment Design: ML/DL Replacement of Manual Volume-Curve Calibration in the Coal Plastic Layer Test

platform: GPU
## 0. Dataset understanding (verified on the uploaded files)

The dataset is a coal **plastic-layer test** (GB/T 479-2016, Sapozhnikov-type dual-furnace instrument). Each XML file in `data/train` or `data/test` normally represents one coal-sample test and contains two volume (displacement) curves: one measured in the Front furnace and one in the Back furnace. The authoritative labeled cohort is the database: all 4,569 rows have an expert `type_info` label and a non-empty `xml_data` displacement series. `type_info` is the ground truth and the only label used for model training, validation, and evaluation. `Invalid` is one of the nine ground-truth classes and must be retained as a supervised class, not treated as a missing or unusable label. Individual evaluator labels are used only for the model-versus-manual comparison in E4; evaluator labels and their aggregate ratios are not used in any other experiment.

One database row represents one furnace curve. The two rows sharing an XML `file_name` correspond to the Front/Back measurements of one test case. The current folders assign 3,768 rows to `train` and 800 to `test`; the one labeled row without an XML file is assigned to `train`. A row must never be omitted merely because its XML is absent, its trace is short, or its class is Invalid. During validation, rows are grouped by `SampleNumber` to prevent coal-sample leakage.

### Raw XML (`data/train`, `data/test`; one coal test case per XML)

Each XML contains both furnace-specific measurements. `Front...` elements describe one curve, and `Back...` elements describe the other curve from the same coal sample.

| Element | Meaning | Observed in the two example files |
| --- | --- | --- |
| SampleNumber / SampleName | Coal sample ID | 20231124-006x, 20240619-001x |
| ExperimentDate, Start/EndTime | Test timing | \~3 h 10 min per test |
| SelectedFurnaceIndex | Furnaces used | 2 (both) |
| ExperimentStatus | Run completed flag | 1 |
| Front/BackFurnaceVolumeCurve | Curve-type code stored by the instrument software | 4 (train file), 0 (test file); meaning to confirm |
| Front/BackDisplacementData | Volume curve: X = time (min), Y = probe displacement (mm) | \~11,300 points, Δt ≈ 1 s, 0–189 min |
| Front/BackTemperatureData | Furnace temperature: X = time (min), Y = °C | 19 → 253 °C in 30 min, then \~3 °C/min to 730 °C |
| Front/BackGumLayerData | Manual probe readings of the plastic layer: Time (min), UpLayerData, DownLayerData (mm) | 6–13 readings; some DownLayer values missing |

### Database columns (`recipes_data_mingxi`)

| Column | Meaning |
| --- | --- |
| id | Row ID for one furnace curve; two rows associated with the same XML form its Front/Back pair |
| xml\_data | Displacement series re-zeroed at 30 min and sampled at 1 Hz; variable length; authoritative model-input source |
| type\_info | Ground-truth curve type (actual label, set by experts with a German reference instrument, not derived from the 10 evaluator labels); the training and evaluation target |
| file\_name | Source XML containing both Front and Back furnace curves; its parent folder (`data/train` or `data/test`) identifies the official split |
| data\_length | Number of points in xml\_data (observed range: 2,562–9,601) |
| is\_audit | Reviewed flag (1 = audited) |
| Rizhao\_5002 … Caofeidian\_5009 | Individual manual label from one of 10 evaluator sites; comparison-only in E4, never used to fit or select a model |
| Smooth\_descending\_ratio … Invalid\_ratio | Stored aggregate of evaluator labels; not used in any experiment |
| max\_ratio | Share of the most frequent evaluator label; not used in any experiment |
| tijiaoshijian | Submission time of the labels |
| furnace | Front or Back |

### Label set (9 classes)

| Stored ratio field (not used) | Chinese name | English name | Definition (industry experts, per GB/T 479-2016) |
| --- | --- | --- | --- |
| Zigzag\_ratio | 之字型 | Zigzag | Periodic sawtooth oscillation with pronounced alternating peaks and valleys; reflects repeated swelling and shrinking of the plastic layer |
| Mountain\_ratio | 山型 | Mountain | Single peak: rapid rise to the apex, then slow decline; sharp apex with good left–right symmetry |
| shanzhi\_hunhe\_ratio | 山之混合型 | Mountain–zigzag mixed | Main peak outline like Mountain, with local disturbances at the peak or valleys: dominant trend plus secondary oscillation |
| Smooth\_descending\_ratio | 平滑下降型 | Smooth descending | Monotonic decrease from the start at a fairly uniform rate; no clear peak |
| Microwave\_type\_ratio | 微波型 | Micro-wave | High-frequency, low-amplitude slight swings around the baseline; small overall displacement |
| Waveform\_ratio | 波型 | Waveform | Regular periodic, sine-like fluctuation with stable amplitude and frequency |
| Smooth\_sloping\_ratio | 平滑斜降型 | Smooth sloping | Same overall trend as Smooth descending but with a larger slope; steeper shape |
| zhishan\_hunhe\_ratio | 之山混合型 | Zigzag–mountain mixed | Zigzag sawtooth base with a prominent swelling peak superimposed |
| Invalid\_ratio | 无效数据 | Invalid | Severely distorted curve caused by sensor fault, operating error or abnormal coal sample |

The example pair shows how unreliable manual calibration is: on both furnaces the 10 evaluators split 6/4 between Zigzag and Waveform, so at least 4 of 10 manual labels are wrong on each curve. This evaluator error rate is the baseline the model is compared against.

## 1. Task

The paper proposes a domain-specific deep model that replaces manual curve-type calibration, and introduces the dataset behind it: coal plastic-layer volume curves with expert ground truth and 10 evaluators' manual labels (public release subject to company approval). The sole prediction task uses expert ground truth; individual evaluator labels provide a manual baseline in E4 and otherwise remain outside model fitting and selection.

| Task | Input | Output | Why it matters for the paper |
| --- | --- | --- | --- |
| T1 Curve-type classification | Database `xml_data` on a common elapsed-time grid | 1 of 9 classes (ground truth `type_info`) | Direct replacement of manual calibration |

The prediction and evaluation unit is one database furnace-curve row. Each available XML supplies the official split and groups its Front/Back rows together; the single row without an XML is assigned to train. Grouped validation keeps every test case from the same coal `SampleNumber` in one fold. The master cache must contain each of the 4,569 database IDs exactly once.

## 2. Experiment content

Seven experiment groups: E1 characterises the dataset, E2 benchmarks T1, E4 compares the model with manual calibration, and E5–E8 evaluate design choices and robustness. Every model result is reported as mean ± std over 5 seeds, with 95% bootstrap CIs for the aggregate prediction reported alongside its point estimate; paired model-vs-evaluator comparisons use McNemar tests. Invalid-excluded Macro-F1 is computed on test records whose ground-truth class is not Invalid and averages the eight remaining classes; predicting Invalid for one of those records counts as an error.

### 2.1 Data protocol

1. **Split.** Use the XML-folder temporal hold-out for records whose files are present: 3,768 train rows and 800 test rows. Assign the one labeled row without an XML to train and use its database `xml_data`. Inside train, 5-fold validation groups all curves by `SampleNumber` and stratifies by majority class, for model selection only.
2. **Source and window.** Use `recipes_data_mingxi.xml_data` for every record. It is the displacement series re-zeroed at 30 minutes and sampled at 1 Hz. XML temperature coverage and XML presence are not prerequisites.
3. **Resampling.** Main setting: interpolate the 1 Hz series onto elapsed time 0–160 minutes every 10 seconds (961 points). For short records, endpoint-pad after the final observation and include an observation-mask channel to distinguish measured values from padding. This is a time-axis input, not an exact temperature-aligned input.
4. **Scaling.** Preserve physical displacement amplitude with one global scale; do not use per-curve z-score normalization. Derive displacement rate per elapsed minute. Fit robust median/IQR scaling for displacement and its derivative on the training split/fold only; reuse it unchanged for validation/test and leave the observation mask unscaled. The XGBoost branch uses fixed, label-free curve descriptors without learned feature scaling.
5. **Completeness.** Cache construction must fail loudly on malformed required database fields rather than silently skip rows. On every load, verify all unique database IDs are represented, all features are finite, and every record belongs to exactly one split. Never remove a curve for short duration, missing XML, temperature coverage, or Invalid label.
6. **Label use.** `type_info` is the sole target for T1 training, grouped validation/model selection, and final evaluation. Evaluator labels and the aggregate ratio columns are excluded from all model inputs, training targets, validation metrics, and model-selection decisions. Individual evaluator labels are compared with `type_info` only in E4.
7. **Invalid class.** Kept as a class in the main runs; reported with and without it.

### 2.2 Metrics

| Task | Primary | Secondary |
| --- | --- | --- |
| T1 | Macro-F1 | Accuracy, balanced accuracy, Cohen's κ vs `type_info`, per-class F1, confusion matrix |
| Manual comparison (E4) | Accuracy vs `type_info` | Macro-F1, per-class error rate, McNemar test model vs each evaluator |

Manual baseline: each evaluator is scored against `type_info` wherever that evaluator supplied a label; the model is scored on every test curve. Report evaluator-specific sample counts and use the paired available-label subset for McNemar tests. Do not discard curves from model training or testing because evaluator labels are absent; missing evaluator labels affect only that evaluator's comparison count.

### 2.3 Experiment groups

| ID | Experiment | Content | Main output (figure/table) |
| --- | --- | --- | --- |
| E1 | Dataset and curve statistics | Class counts of `type_info`; curve length and temperature profiles; mean curve ± std per expert-defined class | Tab. 1 dataset summary; Fig. 1 example curve per class |
| E2 | Main benchmark (T1) | All baselines + CoalCurve-ST on the official temporal test set, target `type_info` | Tab. 2 main results |
| E4 | Model vs manual calibration | Model metrics on all test curves; evaluator metrics on all available annotations, with per-evaluator sample counts; paired McNemar test on each evaluator's available subset | Fig. 3 bar/strip plot of 10 evaluators + model; Tab. 4 per-class error comparison |
| E5 | CoalCurve-ST component ablation | Compare the complete sequence–XGBoost fusion against sequence-only, XGBoost-only, fixed-weight fusion, and an XGBoost branch using only the hand-crafted descriptors | Tab. 5 component ablation |
| E6 | Input design | Elapsed-time vs nominal-temperature parameterization; sampling resolution; nominal window start 250 vs 300 vs 350 °C. Temperature variants use the documented 3 °C/min nominal schedule because `xml_data` is the unified source. Every condition uses all rows. | Tab. 6 |
| E7 | Interpretability  | Analyse XGBoost descriptor importance and Integrated Gradients over the sequence branch against GB/T 479 shape cues; visualize sequence embeddings with t-SNE; report parameters and FLOPs per curve | Fig. 6 feature attribution and saliency examples |
| E8 | Label efficiency | Train CoalCurve-ST with 10/25/50/100% of labelled cases against the two best baselines; compare sequence-only, XGBoost-only, and validation-selected probability fusion | Fig. 7 macro-F1 vs label fraction |

## 3. Model

The current proposed T1 model is **CoalCurve-ST** (**Coal Curve Sequence–Tree Fusion**), trained on the expert ground-truth `type_info`. It combines a sequence-only neural classifier with an XGBoost classifier over fixed curve descriptors. Their class-probability outputs are fused with a weight selected from grouped validation predictions inside the official training split. This design combines learned temporal shape representations with the tree model's decision boundaries over interpretable curve statistics. CoalCurve-ST is compared against the benchmark model families and the 10 evaluators' manual calibration (E4); its performance claims are based on held-out evaluation, not on the architecture alone.

### 3.1 Baselines

| Family | Models | Input |
| --- | --- | --- |
| Rule-based | GB/T 479 heuristics: peak/valley count, oscillation amplitude, monotonicity of the trend | Curve |
| Feature + classical ML | catch22 / tsfresh + hand features (peak count, mean oscillation amplitude, final contraction, slope by time segment, FFT band energy) → Random Forest, XGBoost, LightGBM, SVM | Features |
| Time-series classifiers | DTW-1NN, MiniRocket, MultiRocket-Hydra | Curve |
| Deep 1D models | FCN, ResNet1D, InceptionTime, PatchTST, TimesNet | Elapsed-time displacement, derivative, and observation mask |
| Image-based (mimics human reading) | ViT | curve |
| Foundation model (optional) | MOMENT or Chronos embeddings + linear probe | Curve |

### 3.2 Proposed model (CoalCurve-ST)

Each database row supplies one example to CoalCurve-ST. When both furnace
rows have XML source files, they form paired Front/Back measurements; the
single row without an XML is retained from `xml_data`. CoalCurve-ST processes each curve independently;
Front/Back identity, paired-curve measurements, and evaluator labels are not
model inputs. The sequence and XGBoost branches are trained separately, and
no cross-furnace or contrastive pre-training objective is used. During
training and validation, curves from the same XML are kept together in the
same batch/fold as applicable.

1. **Sequence input:** the 961-point elapsed-time grid from 0 to 160 minutes.
   The sequence classifier uses displacement `d(t)`, its first derivative
   `d′(t)`, and a binary observation mask, shaped `(3, 961)`. Short records
   remain in the cohort; the mask identifies endpoint padding.
2. **Sequence preprocessing:** displacement and derivative are each centered
   by their training-fold median and scaled by their training-fold
   interquartile range (IQR), replacing degenerate IQRs by 1 and clipping
   normalized values to `[-10, 10]`. The observation mask remains unscaled.
   The same fold-fitted transformation is reused unchanged for validation and
   test inputs.
3. **Sequence classifier:** three parallel 1D convolutions with kernel sizes
   7, 21, and 51 each produce 32 channels. Their 96-channel concatenation is
   fused by a 1×1 convolution and average-pooled by a factor of four. Four
   residual temporal blocks use depthwise 5-point convolutions with dilation
   rates 1, 2, 4, and 8, pointwise channel mixing, normalization, GELU, and
   dropout. A bidirectional GRU (96 input channels, 64 hidden units per
   direction) encodes the pooled sequence. Concatenated temporal mean and max
   pooling are projected to a 128-dimensional embedding and classified by an
   MLP (`128 → 96 → 9`).
4. **XGBoost input:** 136 fixed, label-free descriptors per curve: the existing
   hand-crafted feature set plus the 89 trend/residual morphology descriptors.
   These include segment means, global range and extremum locations, residual
   RMS, total variation, monotonicity fractions, approximate peak/trough
   counts, segment slopes, and spectral-band energies. The descriptors are
   computed independently for each curve; no test labels or fitted test
   statistics enter this branch.
5. **XGBoost classifier:** multiclass `softprob` boosting with maximum tree
   depth 5, minimum child weight 2, learning rate 0.04, row and feature
   subsampling of 0.85, and L2 regularization 2.0. The boosting-round count is
   selected with early stopping on grouped validation data within the
   official training split, then refit on the full training split.
6. **Probability fusion:** average each branch's probabilities over five
   training seeds, then combine them as
   `P(class) = 0.05 × P_XGBoost(class) + 0.95 × P_sequence(class)`.
   The tree weight is selected from grouped training-validation predictions
   only (grid search from 0 to 1); the official test split is not used to tune
   the fusion weight.

### 3.3 Training setup

| Item | Setting |
| --- | --- |
| Sequence optimiser | AdamW, lr 7e-4, weight decay 1e-3, cosine annealing |
| Sequence epochs / batch | Maximum 150 epochs / up to 32 XML test cases per batch (up to 64 furnace curves), early stopping on grouped validation Macro-F1 (patience 20) |
| Sequence loss | Cross-entropy with label smoothing 0.02 and uniform class weights |
| Sequence augmentation | Displacement amplitude scaling ±10%; elapsed-time shift; displacement noise at the sensor's 0.053 mm quantisation step; shift the observation mask together with its curve |
| XGBoost selection | Grouped validation early stopping, maximum 800 rounds, patience 50 |
| Probability fusion | Five-seed probability averaging; fixed tree/sequence weights 0.05/0.95 selected using grouped training-validation predictions |
| Hardware / seeds | 1 GPU; 5 seeds; all baselines get the same tuning budget |
| Release | Code, splits, preprocessing scripts and trained weights published with the dataset |