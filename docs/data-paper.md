# Writing the Shopad data paper

A data paper describes a collection so another researcher can assess its quality and reuse it. A suitable working title is **Shopad, a sheet-indexed dataset of isolated handwritten Persian digits**. A Data Descriptor provides a useful structure for the manuscript. Check the target venue's repository, ethics, review and submission requirements before selecting it. [Scientific Data author guidelines](https://www.nature.com/sdata/publish/submission-guidelines)

## Draft abstract for v0.1

Shopad contains 16,318 normalized images of handwritten Persian digits extracted from 164 completed paper grids. Column position provides the intended label, and each record retains the source sheet ID and row. Perspective correction, grid removal and center-of-mass alignment produce 28 × 28 grayscale images while preserving the relative size of small digits. A deterministic sheet-level split assigns 13,318 images to training and 3,000 to testing. A nearest-class-mean classifier correctly classified 2,412 test images (80.40%). Shopad supports reproducible experiments on prompted, isolated Persian digits.

## Build the manuscript around the evidence

| Section | What to write and show |
| --- | --- |
| Background | Identify who needs isolated-digit data and why sheet-level provenance helps evaluation. Compare collection conditions, normalization, splits and licensing with HODA. Cite Khosravi and Kabir's [original Farsi digit dataset paper](https://doi.org/10.1016/j.patrec.2006.12.022). |
| Collection | Describe recruitment, dates, locations, number of distinct contributors, repeated sheets, instructions, devices and scan settings where recorded. Explain contributor permission for public reuse, credit preferences and any applicable institutional review. Identify unknowns explicitly. |
| Methods | Show a blank template, grid correction, cell extraction and crops from digits ۰ and ۵. Explain blank detection, the size cap and how a column becomes a label. Give the code revision and dependency versions. |
| Data records | Give version and DOI when issued, file paths, schema, pixel polarity and a loader example. Identify samples by sheet, row and label. Provide class counts by split and explain how new releases retain existing sheet assignments. |
| Technical validation | Report 82 omitted cells and their review method. Include the baseline confusion matrix. Train one class-average image per digit on training pixels only and predict the closest mean by squared Euclidean distance. Report accuracy and per-digit recall. The most frequent directional error was ۰ predicted as ۵ (47 of 300 zeros). |
| Limitations | Examine template effects, column-derived label errors, visual ambiguity and the population sampled. Test sheets are held out. Whether every test writer is held out depends on collection records. |
| Availability and credits | Cite the pinned dataset and preprocessing code separately. Record author roles, acknowledgements, funding and conflicts from the contributors. Use the dataset DOI for data and a separate article DOI if the paper is published. |

## Evidence still worth collecting

Have two reviewers independently read a reproducible sample of crops drawn across digits and sheets, with the intended label hidden. Record the sampling seed, sample size, disagreements and resolution. Review flagged blank cells against the source grids separately. Report both the denominator and error counts. Automated decoding and grid checks cannot measure semantic label accuracy.

Confirm how many people contributed and whether any completed multiple sheets. If a writer-to-sheet map exists, use it privately to measure writer overlap and report the result. Add a table of acquisition conditions and missing metadata. Keep signed permissions and personal identifiers outside the published dataset.

For a reproducible submission, archive the validation code and exact dataset revision, record the software environment and cite the permanent identifier. [Hugging Face DOI guidance](https://huggingface.co/docs/hub/doi)

## Reproduction record for v0.1

The extraction code was run at Git revision `24f260f` with Python 3.12.3, OpenCV 4.13.0 and NumPy 2.2.6. Packaging used PyArrow 22.0.0 and huggingface_hub 0.34.4. The baseline uses raw grayscale pixel values with no augmentation, parameter search or random initialization.
