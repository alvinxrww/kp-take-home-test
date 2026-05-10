# Take-Home Test: AI/ML Engineer  
## Universal Model Design  
**2026 April**

---

# 01 Project Brief

## 1. Introduction

In real-world deployments, computer vision systems for safety monitoring operate under highly variable and imperfect conditions. Cameras differ in resolution, placement, and viewing angle; lighting and environments vary across sites; PPE styles differ by company and region; and people appear differently across countries. At scale, these systems must operate reliably across thousands of cameras and locations, not just in controlled environments.

This take-home test simulates that reality. You are provided with multiple datasets collected from different sources and are asked to design and build a robust detection solution for identifying people and PPE (safety helmets and safety vests). The focus is not on achieving perfect accuracy, but on demonstrating practical decision-making, data-centric thinking, and the ability to design a solution that can generalize beyond a single dataset.

---

## 2. Problem

a. Manual QA processes are resource-intensive and do not scale efficiently.  
b. Approximately 10,000 cameras are currently deployed.  
c. An estimated 5,000 additional cameras are expected to be added over a 2-year horizon.  
d. The dataset is imbalanced.  
e. There is high variability across environments, skin tones, PPE colors, and PPE types.  
f. Camera quality is inconsistent, including differences in angles and resolutions.

---

## 3. Objectives

1. Design and build a universal computer vision model to identify PPE non-compliance by detecting people and determining whether a safety helmet and/or safety vest is missing.

2. Design an automated QA pipeline for continuous universal model improvement.

3. Propose an approach to automatically integrate data from newly added cameras into the pipeline without manual QA or intervention.

---

# 02 Take-Home Test Task

## 1. Constraints and Limitation

This exercise is intentionally scoped to reflect real-world constraints such as limited time, imperfect data, and the need to prioritize practical decisions over exhaustive optimization.

---

## 2. Model Constraint

For this exercise, please use a YOLO-based object detection model for both person detection and PPE detection. You may choose the specific YOLO version, configuration, and training setup.

Person detection and PPE detection may be implemented as separate models or as a multi-head architecture, provided a YOLO-based detector is used.

---

## 3. Data Constraints

You will be given data collected from different camera sources and operating conditions. The data reflects real-world variability and is intentionally unbalanced.

a. 4 camera source variants with multiple camera angles.  
b. Raw image data collected under multiple operating conditions.  
c. The data is unbalanced and contains natural variability across sources.  
d. PPE dataset consists of person-cropped images. The PPE model is expected to operate on cropped person regions rather than full-frame images. So the person detection model is responsible for generating person crops at inference time.

---

## 4. Evaluation Constraint

Three evaluation videos will be provided strictly for generalization testing. These videos must not be used for training, fine-tuning, or model selection. Use of evaluation videos for any training-related purpose will result in disqualification.

---

## 5. Task

The take-home test is divided into five stages. Candidates are encouraged to structure their work according to these stages.

---

### a. Stage 1: Data Understanding & Design

#### 1. Dataset Exploration

Explore the four datasets and identify key differences. Define and justify your decisions on:

a. Annotation strategy  
b. Class definitions  
c. Data split strategy

#### 2. Deliverables

A short design document (~1 page) covering:

a. Chosen annotation strategy  
b. Assumptions and trade-offs

---

### b. Stage 2: Model Improvement Design

1. Define a basic automated QA approach to evaluate model performance.  
2. Describe how data from newly added cameras can be automatically incorporated into the training pipeline as the system scales.  
3. Focus on system design and decision-making rather than full implementation.

#### 4. Deliverables

a. Automated QA system design  
b. Training pipeline design  
c. Dataflow and data engineering design (assume continuous ingestion of new camera data)

---

### c. Stage 3: Model Development

1. Prepare annotations based on your chosen strategy.  
2. Train:

   a. Person detection model  
   b. PPE detection model

#### 3. Deliverables

a. Trained person detection model  
b. Trained PPE detection model

---

### d. Stage 4: Model Evaluation

#### 1. Analyze

a. Person detection training performance  
b. PPE detection training performance  
c. Failure cases across datasets (false positives and false negatives)

#### 2. Deliverables

a. Performance metrics (tables and/or plots)  
b. Brief summary of known limitations

---

### e. Stage 5: Generalization Test (Evaluation Videos)

1. Run trained models on the evaluation videos.  
2. Visually and qualitatively assess:

   a. Person detection  
   b. PPE violation detection (no helmet / no vest)

#### 3. Deliverables

a. Inference pipeline (script or notebook)  
b. Video inference results (screenshots or short clips are sufficient)

---

# 03 Final Deliverables

## 1. Submission Requirements

Please submit the following as part of your final submission:

### a. Stages

#### i. Stage 1

Short design document describing your approach and strategy.

#### ii. Stage 2

Universal model improvement pipeline and architecture diagram of:

1. Automated QA system design  
2. Training pipeline  
3. Dataflow design of automated QA system (assume continuous ingestion of new data)

#### iii. Stage 3

Trained models.

#### iv. Stage 4

Performance metrics, and a brief summary of known limitations.

#### v. Stage 5

Inference pipeline scripts, and video inference results.

---

### b. Format

i. All stages must be delivered  
ii. All documentation and architecture diagrams should be provided in Google Docs format.  
iii. Recorded video demo of the deliverables explanation, with brief voice narration.

---

### c. Timeframe

The expected duration of this exercise is 7 calendar days. Candidates are not expected to fully implement every component; thoughtful scoping and clear explanation of trade-offs are more important than completeness.

---

### d. Resources

i. Focus on problem scoping and decision-making rather than exhaustive implementation.  
ii. Start with pretrained YOLO weights and adapt them to the data.  
iii. Evaluate your solution across multiple camera sources, not just one.  
iv. Keep the solution simple, explainable, and well-documented.  
v. Clearly state assumptions, trade-offs, and limitations.  
vi. If time is limited, explain what you would improve next rather than implement everything.